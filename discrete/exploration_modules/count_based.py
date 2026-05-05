"""
Count-Based Exploration

Provides intrinsic reward based on state visit counts: r_intrinsic = β / √(count(s))
"""

import numpy as np
from collections import defaultdict
from typing import Tuple


class CountBasedExploration:
    """
    Count-based exploration with intrinsic rewards

    Args:
        beta: Intrinsic reward scaling factor
        epsilon_start: Initial exploration probability
        epsilon_end: Final exploration probability
        epsilon_decay: Decay steps for epsilon
        state_bins: Number of bins per dimension for continuous state discretization
    """

    def __init__(
        self,
        beta: float = 0.1,
        epsilon_start: float = 1.0,
        epsilon_end: float = 0.1,
        epsilon_decay: int = 10000,
        state_bins: int = 10
    ):
        self.beta = beta
        self.epsilon_start = epsilon_start
        self.epsilon_end = epsilon_end
        self.epsilon_decay = epsilon_decay
        self.state_bins = state_bins
        self.step_count = 0

        # State visit counts
        self.state_counts = defaultdict(int)

    def discretize_state(self, state: np.ndarray) -> Tuple:
        """
        Discretize continuous state into bins for counting

        Args:
            state: Continuous state vector

        Returns:
            Tuple representing discretized state (hashable)
        """
        # Simple binning: assume state values are roughly in [-1, 1] or [0, 1]
        # Adjust bins based on state range
        discretized = []
        for val in state:
            # Bin the value
            bin_idx = int((val + 1) * self.state_bins / 2)  # Assumes [-1, 1] range
            bin_idx = max(0, min(self.state_bins - 1, bin_idx))  # Clamp to valid range
            discretized.append(bin_idx)
        return tuple(discretized)

    def get_epsilon(self) -> float:
        """Get current epsilon value"""
        epsilon = self.epsilon_end + (self.epsilon_start - self.epsilon_end) * \
                  np.exp(-self.step_count / self.epsilon_decay)
        return epsilon

    def select_action(self, agent, state: np.ndarray) -> int:
        """
        Select action using ε-greedy policy

        Args:
            agent: DQN agent
            state: Current state

        Returns:
            Selected action
        """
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
        Compute intrinsic reward based on visit count

        Intrinsic reward = β / √(count(state) + 1)

        Args:
            state: Current state
            action: Action taken
            next_state: Next state

        Returns:
            Intrinsic reward value
        """
        # Discretize state for counting
        state_key = self.discretize_state(next_state)

        # Get visit count
        count = self.state_counts[state_key]

        # Compute intrinsic reward: higher for less-visited states
        intrinsic_reward = self.beta / np.sqrt(count + 1)

        # Update count
        self.state_counts[state_key] += 1

        return intrinsic_reward

    def update(self, *args, **kwargs):
        """No learning required for count-based (counts are updated in get_intrinsic_reward)"""
        pass

    def get_statistics(self) -> dict:
        """Get exploration statistics"""
        return {
            'unique_states_visited': len(self.state_counts),
            'total_visits': sum(self.state_counts.values()),
            'max_visits_single_state': max(self.state_counts.values()) if self.state_counts else 0
        }
