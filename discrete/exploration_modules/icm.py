"""
Intrinsic Curiosity Module (ICM)

Based on: Pathak et al., "Curiosity-driven Exploration by Self-supervised Prediction" (ICML 2017)

ICM consists of:
1. Forward model: predicts next state features given current state features and action
2. Inverse model: predicts action given current and next state features
3. Intrinsic reward: prediction error of forward model
"""

import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np


class FeatureEncoder(nn.Module):
    """Encodes states into feature representations"""

    def __init__(self, state_dim: int, feature_dim: int = 64):
        super(FeatureEncoder, self).__init__()
        self.encoder = nn.Sequential(
            nn.Linear(state_dim, 128),
            nn.ReLU(),
            nn.Linear(128, feature_dim)
        )

    def forward(self, state):
        return self.encoder(state)


class ForwardModel(nn.Module):
    """Predicts next state features given current features and action"""

    def __init__(self, feature_dim: int, action_dim: int):
        super(ForwardModel, self).__init__()
        self.model = nn.Sequential(
            nn.Linear(feature_dim + action_dim, 128),
            nn.ReLU(),
            nn.Linear(128, feature_dim)
        )

    def forward(self, features, action_onehot):
        x = torch.cat([features, action_onehot], dim=1)
        return self.model(x)


class InverseModel(nn.Module):
    """Predicts action given current and next state features"""

    def __init__(self, feature_dim: int, action_dim: int):
        super(InverseModel, self).__init__()
        self.model = nn.Sequential(
            nn.Linear(feature_dim * 2, 128),
            nn.ReLU(),
            nn.Linear(128, action_dim)
        )

    def forward(self, current_features, next_features):
        x = torch.cat([current_features, next_features], dim=1)
        return self.model(x)


class ICMExploration:
    """
    Intrinsic Curiosity Module for exploration

    Args:
        state_dim: Dimension of state space
        action_dim: Dimension of action space
        feature_dim: Dimension of learned feature space
        beta: Weight for intrinsic reward
        lr: Learning rate for ICM models
        eta: Weight for forward loss vs inverse loss
        epsilon_start: Initial exploration probability
        epsilon_end: Final exploration probability
        epsilon_decay: Decay steps for epsilon
        device: torch device
    """

    def __init__(
        self,
        state_dim: int,
        action_dim: int,
        feature_dim: int = 64,
        beta: float = 0.2,
        lr: float = 1e-3,
        eta: float = 0.2,
        epsilon_start: float = 1.0,
        epsilon_end: float = 0.1,
        epsilon_decay: int = 10000,
        device: str = 'cpu'
    ):
        self.state_dim = state_dim
        self.action_dim = action_dim
        self.feature_dim = feature_dim
        self.beta = beta
        self.eta = eta
        self.device = device

        self.epsilon_start = epsilon_start
        self.epsilon_end = epsilon_end
        self.epsilon_decay = epsilon_decay
        self.step_count = 0

        # Initialize models
        self.feature_encoder = FeatureEncoder(state_dim, feature_dim).to(device)
        self.forward_model = ForwardModel(feature_dim, action_dim).to(device)
        self.inverse_model = InverseModel(feature_dim, action_dim).to(device)

        # Optimizer for all ICM components
        icm_params = (
            list(self.feature_encoder.parameters()) +
            list(self.forward_model.parameters()) +
            list(self.inverse_model.parameters())
        )
        self.optimizer = optim.Adam(icm_params, lr=lr)

        self.forward_loss_fn = nn.MSELoss()
        self.inverse_loss_fn = nn.CrossEntropyLoss()

    def get_epsilon(self) -> float:
        """Get current epsilon value"""
        epsilon = self.epsilon_end + (self.epsilon_start - self.epsilon_end) * \
                  np.exp(-self.step_count / self.epsilon_decay)
        return epsilon

    def select_action(self, agent, state: np.ndarray) -> int:
        """Select action using ε-greedy policy"""
        epsilon = self.get_epsilon()
        self.step_count += 1
        return agent.select_action(state, epsilon=epsilon)

    def get_intrinsic_reward(
        self,
        state: np.ndarray,
        action: int,
        next_state: np.ndarray
    ) -> float:
        """
        Compute intrinsic reward as forward model prediction error

        Intrinsic reward = ||φ(s_{t+1}) - f(φ(s_t), a_t)||^2

        Where:
        - φ is the feature encoder
        - f is the forward model

        Args:
            state: Current state
            action: Action taken
            next_state: Next state

        Returns:
            Intrinsic reward (prediction error)
        """
        with torch.no_grad():
            # Convert to tensors
            state_tensor = torch.FloatTensor(state).unsqueeze(0).to(self.device)
            next_state_tensor = torch.FloatTensor(next_state).unsqueeze(0).to(self.device)
            action_onehot = torch.zeros(1, self.action_dim).to(self.device)
            action_onehot[0, action] = 1.0

            # Encode states
            state_features = self.feature_encoder(state_tensor)
            next_state_features = self.feature_encoder(next_state_tensor)

            # Predict next state features
            predicted_next_features = self.forward_model(state_features, action_onehot)

            # Compute prediction error (intrinsic reward)
            intrinsic_reward = torch.sum((predicted_next_features - next_state_features) ** 2, dim=1)
            intrinsic_reward = intrinsic_reward.item()

        return self.beta * intrinsic_reward

    def update(
        self,
        states: torch.Tensor,
        actions: torch.Tensor,
        next_states: torch.Tensor
    ) -> dict:
        """
        Update ICM models (forward and inverse)

        Total loss = (1 - eta) * L_inverse + eta * L_forward

        Args:
            states: Batch of states
            actions: Batch of actions
            next_states: Batch of next states

        Returns:
            Dictionary of losses
        """
        # One-hot encode actions
        action_onehot = torch.zeros(actions.size(0), self.action_dim).to(self.device)
        action_onehot.scatter_(1, actions.unsqueeze(1), 1.0)

        # Encode states
        state_features = self.feature_encoder(states)
        next_state_features = self.feature_encoder(next_states)

        # Forward model loss: predict next state features
        predicted_next_features = self.forward_model(state_features, action_onehot)
        forward_loss = self.forward_loss_fn(predicted_next_features, next_state_features.detach())

        # Inverse model loss: predict action
        predicted_actions = self.inverse_model(state_features, next_state_features)
        inverse_loss = self.inverse_loss_fn(predicted_actions, actions)

        # Total loss
        total_loss = (1 - self.eta) * inverse_loss + self.eta * forward_loss

        # Optimize
        self.optimizer.zero_grad()
        total_loss.backward()
        self.optimizer.step()

        return {
            'icm_total_loss': total_loss.item(),
            'icm_forward_loss': forward_loss.item(),
            'icm_inverse_loss': inverse_loss.item()
        }
