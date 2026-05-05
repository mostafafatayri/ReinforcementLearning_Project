"""
Simple Grid-World Maze with Sparse Rewards

A minimal maze environment for testing exploration strategies.
"""

import numpy as np
from typing import Tuple, Optional


class SparseMaze:
    """
    Grid-world maze environment with sparse terminal reward

    State: (x, y) position in grid
    Actions: 0=up, 1=right, 2=down, 3=left
    Reward: -1 per step, +100 at goal
    """

    def __init__(self, size: int = 10, goal_pos: Optional[Tuple[int, int]] = None):
        """
        Args:
            size: Grid size (size x size)
            goal_pos: Goal position (x, y). If None, placed at bottom-right
        """
        self.size = size
        self.goal_pos = goal_pos if goal_pos else (size - 1, size - 1)
        self.start_pos = (0, 0)

        self.state = None
        self.step_count = 0
        self.max_steps = size * size * 2  # Generous step limit

        # Action mappings
        self.action_effects = {
            0: (-1, 0),  # up
            1: (0, 1),   # right
            2: (1, 0),   # down
            3: (0, -1)   # left
        }

    def reset(self) -> np.ndarray:
        """Reset environment to start state"""
        self.state = self.start_pos
        self.step_count = 0
        return self._get_obs()

    def step(self, action: int) -> Tuple[np.ndarray, float, bool, dict]:
        """
        Take a step in the environment

        Args:
            action: Action index (0-3)

        Returns:
            observation, reward, done, info
        """
        # Get action effect
        dx, dy = self.action_effects[action]

        # Compute new position (clip to boundaries)
        new_x = max(0, min(self.size - 1, self.state[0] + dx))
        new_y = max(0, min(self.size - 1, self.state[1] + dy))

        self.state = (new_x, new_y)
        self.step_count += 1

        # Compute reward
        if self.state == self.goal_pos:
            reward = 100.0
            done = True
        else:
            reward = -1.0
            done = False

        # Check step limit
        if self.step_count >= self.max_steps:
            done = True

        info = {
            'position': self.state,
            'goal': self.goal_pos,
            'steps': self.step_count
        }

        return self._get_obs(), reward, done, info

    def _get_obs(self) -> np.ndarray:
        """Get observation (normalized position)"""
        # Normalize position to [0, 1]
        obs = np.array([
            self.state[0] / (self.size - 1),
            self.state[1] / (self.size - 1)
        ], dtype=np.float32)
        return obs

    @property
    def observation_space_dim(self) -> int:
        """Dimension of observation space"""
        return 2

    @property
    def action_space_dim(self) -> int:
        """Dimension of action space"""
        return 4

    def render(self) -> str:
        """Simple text rendering"""
        grid = [['.' for _ in range(self.size)] for _ in range(self.size)]

        # Mark goal
        grid[self.goal_pos[0]][self.goal_pos[1]] = 'G'

        # Mark agent
        grid[self.state[0]][self.state[1]] = 'A'

        # Convert to string
        return '\n'.join([''.join(row) for row in grid])
