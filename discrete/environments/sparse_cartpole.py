"""
CartPole Environment with Sparse Rewards

Modified version of CartPole-v1 with sparse reward structure to test exploration strategies.

Standard CartPole: +1 reward every step the pole is balanced
Sparse CartPole: Reward only when certain conditions are met
"""

import numpy as np
from typing import Tuple, Optional

try:
    import gymnasium as gym
except ImportError:
    import gym


class SparseCartPole:
    """
    CartPole environment with sparse rewards

    Standard CartPole gives +1 reward every step. This makes exploration easy.
    Sparse CartPole only gives rewards when:
    - Episode reaches certain step thresholds (100, 200, etc.)
    - Final reward based on episode length

    This creates a sparse reward challenge where random exploration struggles.

    Args:
        reward_mode: Type of sparse reward structure
            'threshold': Large reward only when reaching step milestones
            'terminal': Reward only at episode end based on survival time
            'combo': Combination of threshold + terminal
        threshold_steps: Step count to reach for threshold reward
    """

    def __init__(
        self,
        reward_mode: str = 'threshold',
        threshold_steps: int = 100,
        max_episode_steps: int = 500
    ):
        # Create standard CartPole environment
        try:
            self.env = gym.make('CartPole-v1', max_episode_steps=max_episode_steps)
        except:
            # Fallback for older gym versions
            self.env = gym.make('CartPole-v1')
            self.env._max_episode_steps = max_episode_steps

        self.reward_mode = reward_mode
        self.threshold_steps = threshold_steps
        self.max_episode_steps = max_episode_steps

        # Track episode progress
        self.episode_steps = 0
        self.thresholds_reached = set()

        # Define reward thresholds
        self.reward_thresholds = [100, 200, 300, 400]

    def reset(self) -> np.ndarray:
        """Reset environment"""
        state = self.env.reset()
        # Handle both gym and gymnasium API
        if isinstance(state, tuple):
            state = state[0]

        self.episode_steps = 0
        self.thresholds_reached = set()
        return state

    def step(self, action: int) -> Tuple[np.ndarray, float, bool, dict]:
        """
        Take a step in the environment

        Args:
            action: Action to take (0 or 1)

        Returns:
            observation, reward, done, info
        """
        # Take step in base environment
        result = self.env.step(action)

        # Handle both gym and gymnasium API
        if len(result) == 5:  # gymnasium returns (obs, reward, terminated, truncated, info)
            state, base_reward, terminated, truncated, info = result
            done = terminated or truncated
        else:  # gym returns (obs, reward, done, info)
            state, base_reward, done, info = result

        self.episode_steps += 1

        # Compute sparse reward based on mode
        sparse_reward = self._compute_sparse_reward(done, base_reward)

        # Add step count to info
        info['episode_steps'] = self.episode_steps

        return state, sparse_reward, done, info

    def _compute_sparse_reward(self, done: bool, base_reward: float) -> float:
        """
        Compute sparse reward based on reward mode

        Args:
            done: Whether episode is done
            base_reward: Original reward from CartPole

        Returns:
            Sparse reward value
        """
        reward = 0.0

        if self.reward_mode == 'threshold':
            # Give large reward when reaching step thresholds
            for threshold in self.reward_thresholds:
                if self.episode_steps == threshold and threshold not in self.thresholds_reached:
                    reward += 50.0  # Threshold bonus
                    self.thresholds_reached.add(threshold)

            # Small negative reward each step to encourage efficiency
            reward -= 0.1

        elif self.reward_mode == 'terminal':
            # Only give reward at episode end
            if done:
                # Reward based on how long episode lasted
                reward = self.episode_steps / 10.0  # Scale down
            else:
                reward = -0.1  # Small negative to encourage efficiency

        elif self.reward_mode == 'combo':
            # Combination: threshold bonuses + terminal reward
            # Threshold bonuses
            for threshold in self.reward_thresholds:
                if self.episode_steps == threshold and threshold not in self.thresholds_reached:
                    reward += 50.0
                    self.thresholds_reached.add(threshold)

            # Terminal reward
            if done:
                reward += self.episode_steps / 10.0

            # Small negative per step
            reward -= 0.1

        else:
            raise ValueError(f"Unknown reward_mode: {self.reward_mode}")

        return reward

    @property
    def observation_space_dim(self) -> int:
        """Dimension of observation space"""
        return self.env.observation_space.shape[0]

    @property
    def action_space_dim(self) -> int:
        """Dimension of action space"""
        return self.env.action_space.n

    def render(self):
        """Render environment"""
        return self.env.render()

    def close(self):
        """Close environment"""
        self.env.close()


class VerySparsCartPole(SparseCartPole):
    """
    Even sparser variant of CartPole

    Only gives reward when pole balances for extended period (200+ steps)
    This is a very challenging exploration problem.
    """

    def __init__(self):
        super().__init__(reward_mode='threshold', threshold_steps=200)
        # Only reward at high thresholds
        self.reward_thresholds = [200, 400]

    def _compute_sparse_reward(self, done: bool, base_reward: float) -> float:
        """Very sparse reward: only at thresholds"""
        reward = 0.0

        # Large reward only at thresholds
        for threshold in self.reward_thresholds:
            if self.episode_steps == threshold and threshold not in self.thresholds_reached:
                reward += 100.0
                self.thresholds_reached.add(threshold)

        # Tiny negative reward to encourage efficiency
        reward -= 0.01

        return reward


# Example usage
if __name__ == '__main__':
    print("Testing SparseCartPole environment...\n")

    # Test different reward modes
    for mode in ['threshold', 'terminal', 'combo']:
        print(f"\n{'='*60}")
        print(f"Testing reward_mode='{mode}'")
        print(f"{'='*60}")

        env = SparseCartPole(reward_mode=mode)
        state = env.reset()

        total_reward = 0
        steps = 0
        done = False

        # Run random policy for one episode
        while not done and steps < 200:
            action = np.random.randint(0, 2)  # Random action
            state, reward, done, info = env.step(action)
            total_reward += reward
            steps += 1

            if reward != -0.1 and reward != -0.01:  # Print non-trivial rewards
                print(f"Step {steps}: reward={reward:.2f}")

        print(f"\nEpisode finished:")
        print(f"  Total steps: {steps}")
        print(f"  Total reward: {total_reward:.2f}")

        env.close()

    print("\n" + "="*60)
    print("Testing VerySparsCartPole")
    print("="*60)

    env = VerySparsCartPole()
    state = env.reset()

    total_reward = 0
    steps = 0
    done = False

    while not done and steps < 500:
        action = np.random.randint(0, 2)
        state, reward, done, info = env.step(action)
        total_reward += reward
        steps += 1

        if reward > 0:
            print(f"Step {steps}: reward={reward:.2f} (THRESHOLD REACHED!)")

    print(f"\nEpisode finished:")
    print(f"  Total steps: {steps}")
    print(f"  Total reward: {total_reward:.2f}")

    env.close()
