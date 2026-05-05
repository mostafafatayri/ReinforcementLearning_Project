"""
Epsilon-Greedy Exploration (Baseline)
"""

import numpy as np


class EpsilonGreedyExploration:
    """
    Standard ε-greedy exploration strategy

    Args:
        epsilon_start: Initial exploration probability
        epsilon_end: Final exploration probability
        epsilon_decay: Number of steps over which to decay epsilon
    """

    def __init__(
        self,
        epsilon_start: float = 1.0,
        epsilon_end: float = 0.1,
        epsilon_decay: int = 10000
    ):
        self.epsilon_start = epsilon_start
        self.epsilon_end = epsilon_end
        self.epsilon_decay = epsilon_decay
        self.step_count = 0

    def get_epsilon(self) -> float:
        """Get current epsilon value based on decay schedule"""
        epsilon = self.epsilon_end + (self.epsilon_start - self.epsilon_end) * \
                  np.exp(-self.step_count / self.epsilon_decay)
        return epsilon

    def select_action(self, agent, state: np.ndarray) -> int:
        """
        Select action using ε-greedy policy

        Args:
            agent: DQN agent with select_action method
            state: Current state

        Returns:
            Selected action
        """
        epsilon = self.get_epsilon()
        self.step_count += 1
        return agent.select_action(state, epsilon=epsilon)

    def get_intrinsic_reward(self, *args, **kwargs) -> float:
        """No intrinsic reward for ε-greedy"""
        return 0.0

    def update(self, *args, **kwargs):
        """No learning required for ε-greedy"""
        pass
