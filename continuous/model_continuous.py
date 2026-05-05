"""
Actor-Critic Model for Continuous State Spaces

Simple MLP-based model for vector observations (not grid-based).
Used for PointMaze, AntMaze, and other continuous environments.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.distributions.categorical import Categorical
from torch.distributions.normal import Normal
from torch.distributions import Independent
import torch_ac
from gymnasium import spaces


class ContinuousACModel(nn.Module, torch_ac.RecurrentACModel):
    """
    Actor-Critic model for continuous state observations.

    Uses simple MLP (Multi-Layer Perceptron) instead of CNN.
    Designed for vector inputs like [x, y, goal_x, goal_y].
    """

    def __init__(self, obs_space, action_space, use_memory=False, use_text=False):
        """
        Args:
            obs_space: Observation space (Dict with 'image' key containing vector)
            action_space: Action space (Discrete)
            use_memory: Whether to use LSTM (not needed for continuous tasks)
            use_text: Whether to use text (not needed for continuous tasks)
        """
        super().__init__()

        # Get input dimension from observation space
        # obs_space might be a dict from get_obss_preprocessor
        if isinstance(obs_space, dict):
            # Processed observation space (from get_obss_preprocessor)
            if 'image' in obs_space:
                image_shape = obs_space['image']
                # Flatten the shape tuple
                self.input_dim = image_shape[0] * image_shape[1] * image_shape[2]
            else:
                raise ValueError(f"Unknown obs_space dict structure: {obs_space}")
        elif hasattr(obs_space, 'spaces') and 'image' in obs_space.spaces:
            # Wrapped continuous environment
            image_shape = obs_space.spaces['image'].shape
            # Shape is (7, 7, 3) after wrapping, flatten it
            self.input_dim = image_shape[0] * image_shape[1] * image_shape[2]
        elif hasattr(obs_space, 'shape'):
            # Direct continuous observation
            self.input_dim = obs_space.shape[0]
        else:
            raise ValueError(f"Cannot determine input_dim from obs_space: {type(obs_space)}")

        # Detect action space type
        if isinstance(action_space, spaces.Discrete):
            self.continuous_actions = False
            self.action_dim = action_space.n
        elif isinstance(action_space, spaces.Box):
            self.continuous_actions = True
            self.action_dim = action_space.shape[0]
            # For continuous actions, we need log_std
            self.log_std = nn.Parameter(torch.zeros(self.action_dim))
        else:
            raise ValueError(f"Unsupported action space type: {type(action_space)}")

        self.use_memory = use_memory

        # Feature extractor (MLP encoder)
        self.encoder = nn.Sequential(
            nn.Linear(self.input_dim, 128),
            nn.ReLU(),
            nn.Linear(128, 128),
            nn.ReLU(),
            nn.Linear(128, 64),
            nn.ReLU()
        )

        # LSTM memory (optional, usually not needed for continuous tasks)
        if self.use_memory:
            self.memory_rnn = nn.LSTMCell(64, 64)

        # Actor head (policy)
        if self.continuous_actions:
            # For continuous actions: output mean of Gaussian
            self.actor = nn.Sequential(
                nn.Linear(64, 64),
                nn.Tanh(),
                nn.Linear(64, self.action_dim)
            )
        else:
            # For discrete actions: output logits
            self.actor = nn.Sequential(
                nn.Linear(64, 64),
                nn.Tanh(),
                nn.Linear(64, self.action_dim)
            )

        # Critic head (value function)
        self.critic = nn.Sequential(
            nn.Linear(64, 64),
            nn.Tanh(),
            nn.Linear(64, 1)
        )

        # Initialize weights
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.orthogonal_(m.weight, gain=nn.init.calculate_gain('relu'))
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)

    @property
    def memory_size(self):
        return 64 if self.use_memory else 0

    @property
    def semi_memory_size(self):
        return 64 if self.use_memory else 0

    @property
    def recurrent(self):
        return self.use_memory

    def forward(self, obs, memory=None):
        """
        Forward pass.

        Args:
            obs: Observations (batch of dicts with 'image' key)
            memory: LSTM memory (optional)

        Returns:
            dist: Action distribution
            value: Value estimate
            memory: Updated memory (if using LSTM)
        """
        # Extract observation from dict and flatten
        if isinstance(obs, dict) or hasattr(obs, 'image'):
            # Dict-like observation
            x = obs.image if hasattr(obs, 'image') else obs['image']
        else:
            # Direct tensor
            x = obs

        # Flatten to 1D vector
        batch_size = x.shape[0]
        x = x.reshape(batch_size, -1)

        # Feature extraction
        features = self.encoder(x)

        # LSTM memory (if enabled)
        if self.use_memory:
            if memory is None:
                memory = (
                    torch.zeros(batch_size, 64, device=x.device),
                    torch.zeros(batch_size, 64, device=x.device)
                )
            hidden, cell = self.memory_rnn(features, memory)
            features = hidden
            memory = (hidden, cell)

        # Policy (actor)
        if self.continuous_actions:
            # Continuous actions: Gaussian distribution
            mean = self.actor(features)
            std = torch.exp(self.log_std).expand_as(mean)
            # Use Independent to treat action dimensions as independent
            # This makes log_prob return a single scalar per batch item
            dist = Independent(Normal(mean, std), 1)
        else:
            # Discrete actions: Categorical distribution
            logits = self.actor(features)
            dist = Categorical(logits=F.log_softmax(logits, dim=1))

        # Value (critic)
        value = self.critic(features).squeeze(1)

        if self.use_memory:
            return dist, value, memory
        else:
            return dist, value


def create_continuous_model(obs_space, action_space, use_memory=False, use_text=False,
                            use_diayn=False, num_skills=None, RGB=False):
    """
    Factory function to create continuous model.

    Matches signature of create model in train.py for compatibility.
    """
    # Continuous models don't use DIAYN, text, or RGB
    return ContinuousACModel(obs_space, action_space, use_memory=use_memory, use_text=False)
