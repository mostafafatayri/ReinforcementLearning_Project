"""
PPO with Pseudo-Count Exploration for Continuous State Spaces

Extends PPO with intrinsic rewards based on state hashing (pseudo-counts).
For continuous environments like PointMaze where exact state counting doesn't work.
"""

import torch
import torch.nn.functional as F
import numpy as np
import sys
import os

from torch_ac.format import default_preprocess_obss
from torch_ac.utils import DictList, ParallelEnv
from torch_ac.algos import PPOAlgo

# Import pseudo_counts directly to avoid circular import
import importlib.util
_pseudo_counts_path = os.path.join(os.path.dirname(__file__), '../../..', 'utils', 'pseudo_counts.py')
_spec = importlib.util.spec_from_file_location("pseudo_counts", _pseudo_counts_path)
_pseudo_counts_module = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_pseudo_counts_module)
PseudoCountExploration = _pseudo_counts_module.PseudoCountExploration


class PPOAlgoPseudoCount(PPOAlgo):
    """
    PPO with Pseudo-Count exploration for continuous state spaces.

    Uses state hashing to discretize continuous states, then counts visits
    to each discrete bin. Intrinsic reward = 1/sqrt(count).
    """

    def __init__(self, envs, acmodel, device=None, num_frames_per_proc=None, discount=0.99, lr=0.001, gae_lambda=0.95,
                 entropy_coef=0.01, value_loss_coef=0.5, max_grad_norm=0.5, recurrence=4,
                 adam_eps=1e-8, clip_eps=0.2, epochs=4, batch_size=256, singleton_env=False, RGB=False, preprocess_obss=None,
                 intrinsic_reward_coeff=0.0001, bins_per_dim=10,
                 reshape_reward=None):
        """
        Args:
            intrinsic_reward_coeff: Coefficient for intrinsic reward
            bins_per_dim: Number of bins per state dimension for hashing
        """

        super().__init__(envs, acmodel, device, num_frames_per_proc, discount, lr, gae_lambda,
                         entropy_coef, value_loss_coef, max_grad_norm, recurrence,
                         adam_eps, clip_eps, epochs, batch_size, singleton_env, RGB, preprocess_obss,
                         reshape_reward)

        self.intrinsic_reward_coeff = intrinsic_reward_coeff
        self.bins_per_dim = bins_per_dim

        # Initialize pseudo-count exploration
        # Get state dimension from environment
        # envs is a list of parallel environments, use first one
        first_env = envs[0] if isinstance(envs, list) else envs
        obs_space = first_env.observation_space

        # Handle dict observation space (wrapped continuous envs)
        if hasattr(obs_space, 'spaces') and 'image' in obs_space.spaces:
            obs_shape = obs_space.spaces['image'].shape
        else:
            obs_shape = obs_space.shape

        state_dim = obs_shape[0] if len(obs_shape) == 1 else np.prod(obs_shape)

        self.pseudo_counter = PseudoCountExploration(
            state_dim=state_dim,
            bins_per_dim=bins_per_dim
        )

        # Tracking
        shape = (self.num_frames_per_proc, self.num_procs)
        self.total_rewards = torch.zeros(*shape, device=self.device)
        self.intrinsic_rewards = torch.zeros(*shape, device=self.device)
        self.log_episode_return_int = torch.zeros(self.num_procs, device=self.device)
        self.log_return_int = [0] * self.num_procs

    def pass_models_parameters(self):
        """Return pseudo-counter for inspection."""
        return self.pseudo_counter

    def collect_experiences(self):
        """Collect experiences with pseudo-count intrinsic rewards."""

        shape = (self.num_frames_per_proc, self.num_procs)
        self.total_rewards = torch.zeros(*shape, device=self.device)
        self.intrinsic_rewards = torch.zeros(*shape, device=self.device)

        for i in range(self.num_frames_per_proc):
            self.total_frames += self.num_procs

            # Do one agent-environment interaction
            preprocessed_obs = self.preprocess_obss(self.obs, device=self.device)

            with torch.no_grad():
                if self.acmodel.recurrent:
                    dist, value, memory = self.acmodel(preprocessed_obs, self.memory * self.mask.unsqueeze(1))
                else:
                    dist, value = self.acmodel(preprocessed_obs)

            action = dist.sample()

            if self.vizualise_video == True:
                self.frames.append(np.moveaxis(self.env.envs[0].get_frame(), 2, 0))

            obs, reward, terminated, truncated, agent_loc, _ = self.env.step(action.cpu().numpy())

            # Compute intrinsic rewards using pseudo-counts
            temp_irewards = torch.zeros(self.num_procs, device=self.device).detach()

            for p in range(self.num_procs):
                # Extract state (flatten if needed)
                if isinstance(obs[p], dict) and 'image' in obs[p]:
                    # Grid-based observation (like MiniGrid)
                    state = obs[p]['image'].reshape(-1)
                elif isinstance(obs[p], np.ndarray):
                    # Direct state observation (like PointMaze)
                    state = obs[p].flatten()
                else:
                    # Default: try to convert to numpy
                    state = np.array(obs[p]).flatten()

                # Get intrinsic reward from pseudo-counter
                intrinsic_reward = self.pseudo_counter.add_transition(state)
                temp_irewards[p] = self.intrinsic_reward_coeff * intrinsic_reward

            self.intrinsic_rewards[i] = temp_irewards.clone().detach()
            self.intrinsic_reward_per_frame = (torch.mean(self.intrinsic_rewards[i])).item()

            done = tuple(a | b for a, b in zip(terminated, truncated))

            # Update experiences values
            self.obss[i] = self.obs
            self.obs = obs
            if self.acmodel.recurrent:
                self.memories[i] = self.memory
                self.memory = memory
            self.masks[i] = self.mask
            self.mask = 1 - torch.tensor(done, device=self.device, dtype=torch.float)
            self.actions[i] = action
            self.values[i] = value

            if self.reshape_reward is not None:
                self.rewards[i] = torch.tensor([
                    self.reshape_reward(obs_, action_, reward_, done_)
                    for obs_, action_, reward_, done_ in zip(obs, action, reward, done)
                ], device=self.device)
            else:
                self.rewards[i] = torch.tensor(reward, device=self.device)

            # Combine extrinsic and intrinsic rewards
            self.total_rewards[i] = self.intrinsic_rewards[i] + self.rewards[i]
            self.total_rewards[i] /= (1 + self.intrinsic_reward_coeff)

            self.log_probs[i] = dist.log_prob(action)

            # Update log values
            self.log_episode_return += torch.tensor(reward, device=self.device, dtype=torch.float)
            self.log_episode_return_int += self.intrinsic_rewards[i].clone().detach()
            self.log_episode_reshaped_return += self.rewards[i]
            self.log_episode_num_frames += torch.ones(self.num_procs, device=self.device)

            for j, done_ in enumerate(done):
                if done_:
                    self.log_done_counter += 1
                    self.log_return.append(self.log_episode_return[j].item())
                    self.log_reshaped_return.append(self.log_episode_reshaped_return[j].item())
                    self.log_num_frames.append(self.log_episode_num_frames[j].item())
                    self.log_return_int.append(self.log_episode_return_int[j].item())

            self.log_episode_return *= self.mask  # Reset when episode is done
            self.log_episode_reshaped_return *= self.mask
            self.log_episode_return_int *= self.mask
            self.log_episode_num_frames *= self.mask

        # Compute advantages and returns (same as base PPO)
        preprocessed_obs = self.preprocess_obss(self.obs, device=self.device)
        with torch.no_grad():
            if self.acmodel.recurrent:
                _, next_value, _ = self.acmodel(preprocessed_obs, self.memory * self.mask.unsqueeze(1))
            else:
                _, next_value = self.acmodel(preprocessed_obs)

        for i in reversed(range(self.num_frames_per_proc)):
            next_mask = self.masks[i + 1] if i < self.num_frames_per_proc - 1 else self.mask
            next_value_i = self.values[i + 1] if i < self.num_frames_per_proc - 1 else next_value
            next_advantage = self.advantages[i + 1] if i < self.num_frames_per_proc - 1 else 0

            # Use total rewards (extrinsic + intrinsic) for advantage calculation
            delta = self.total_rewards[i] + self.discount * next_value_i * next_mask - self.values[i]
            self.advantages[i] = delta + self.discount * self.gae_lambda * next_advantage * next_mask

        # Prepare experiences for training
        exps = DictList()
        exps.obs = [self.obss[i][j]
                    for j in range(self.num_procs)
                    for i in range(self.num_frames_per_proc)]
        exps.obs = self.preprocess_obss(exps.obs, device=self.device)
        exps.action = self.actions.transpose(0, 1).reshape(-1)
        exps.value = self.values.transpose(0, 1).reshape(-1)
        exps.reward = self.total_rewards.transpose(0, 1).reshape(-1)
        exps.advantage = self.advantages.transpose(0, 1).reshape(-1)
        exps.returnn = exps.value + exps.advantage
        exps.log_prob = self.log_probs.transpose(0, 1).reshape(-1)

        if self.acmodel.recurrent:
            exps.memory = self.memories.transpose(0, 1).reshape((self.num_frames_per_proc * self.num_procs, -1))
            exps.mask = self.masks.transpose(0, 1).reshape(-1).unsqueeze(1)

        # Log information
        keep = max(self.log_done_counter, self.num_procs)

        # Get pseudo-count statistics
        pseudo_stats = self.pseudo_counter.get_statistics()

        logs = {
            "return_per_episode": self.log_return[-keep:],
            "return_int_per_episode": self.log_return_int[-keep:],
            "reshaped_return_per_episode": self.log_reshaped_return[-keep:],
            "num_frames_per_episode": self.log_num_frames[-keep:],
            "num_frames": self.total_frames,
            "episodes_done": self.log_done_counter,
            "intrinsic_reward_per_frame": self.intrinsic_reward_per_frame,
            # Pseudo-count specific
            "unique_states_visited": pseudo_stats['unique_states_seen'],
            "bins_per_dim": pseudo_stats['bins_per_dim'],
            # Compatibility fields for train.py (using pseudo-count coverage as state_coverage)
            "state_coverage": pseudo_stats['coverage'],
            "state_coverage_position": pseudo_stats['unique_states_seen'],
            "frame_first_reward": 0,  # Not tracked in pseudo-count
            "frame_second_reward": 0,  # Not tracked in pseudo-count
            "frame_third_reward": 0,  # Not tracked in pseudo-count
            "state_visitation_pos": {},  # Not tracked in pseudo-count
            "reward_int_per_frame": self.intrinsic_reward_per_frame,
            "ir_dict": {},  # Not tracked in pseudo-count
            "obs_visitation_dict": {},  # Not tracked in pseudo-count
            "found_reward": 0,  # Not tracked in pseudo-count
        }

        self.log_done_counter = 0
        self.log_return = self.log_return[-self.num_procs:]
        self.log_return_int = self.log_return_int[-self.num_procs:]
        self.log_reshaped_return = self.log_reshaped_return[-self.num_procs:]
        self.log_num_frames = self.log_num_frames[-self.num_procs:]

        return exps, logs, self.frames
