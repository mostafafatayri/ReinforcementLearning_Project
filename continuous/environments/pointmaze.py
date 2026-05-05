"""
PointMaze Environment - Continuous 2D Navigation with Sparse Rewards

A simple continuous-state environment for testing exploration methods.
Agent must navigate to a goal position in a 2D space with obstacles.
"""

import numpy as np
import gymnasium as gym
from gymnasium import spaces


class PointMazeEnv(gym.Env):
    """
    Continuous 2D point navigation environment.

    State: [agent_x, agent_y, goal_x, goal_y] (continuous)
    Actions: 4 discrete directions (up, down, left, right)
    Reward: Sparse binary (0 at goal, -1 otherwise)
    """

    metadata = {'render_modes': ['human', 'rgb_array']}

    def __init__(self, goal_distance=10, grid_size=50, goal_threshold=1.0, render_mode=None):
        """
        Args:
            goal_distance: Manhattan distance to goal (5, 10, 15, or 20)
            grid_size: Size of the environment (50x50 continuous space)
            goal_threshold: Distance threshold to consider goal reached
            render_mode: Rendering mode (not used, for compatibility)
        """
        super().__init__()
        self.render_mode = render_mode

        self.grid_size = grid_size
        self.goal_distance = goal_distance
        self.goal_threshold = goal_threshold
        self.step_size = 1.0  # How far agent moves per action

        # Observation: [agent_x, agent_y, goal_x, goal_y]
        self.observation_space = spaces.Box(
            low=0.0,
            high=float(self.grid_size),
            shape=(4,),
            dtype=np.float32
        )

        # Actions: 0=up, 1=down, 2=left, 3=right
        self.action_space = spaces.Discrete(4)

        # State
        self.agent_pos = None
        self.goal_pos = None
        self.max_steps = goal_distance * 10  # 10x the goal distance
        self.current_step = 0

    @property
    def agent_pos_tuple(self):
        """Return agent position as hashable tuple."""
        if self.agent_pos is None:
            return None
        return tuple(self.agent_pos.tolist())

    def reset(self, seed=None, options=None):
        """Reset environment to initial state."""
        super().reset(seed=seed)

        # Place agent in center
        self.agent_pos = np.array([self.grid_size / 2, self.grid_size / 2], dtype=np.float32)

        # Place goal at specified Manhattan distance
        self.goal_pos = self._sample_goal_at_distance(self.goal_distance)

        self.current_step = 0

        obs = self._get_obs()
        info = {}

        return obs, info

    def _sample_goal_at_distance(self, distance):
        """Sample a goal position at approximately the given Manhattan distance."""
        # Random direction
        angle = self.np_random.uniform(0, 2 * np.pi)

        # Place at distance (Manhattan approximation)
        dx = distance * np.cos(angle)
        dy = distance * np.sin(angle)

        goal_x = self.agent_pos[0] + dx
        goal_y = self.agent_pos[1] + dy

        # Clip to bounds
        goal_x = np.clip(goal_x, 2, self.grid_size - 2)
        goal_y = np.clip(goal_y, 2, self.grid_size - 2)

        return np.array([goal_x, goal_y], dtype=np.float32)

    def _get_obs(self):
        """Get current observation."""
        return np.concatenate([self.agent_pos, self.goal_pos]).astype(np.float32)

    def _get_distance_to_goal(self):
        """Euclidean distance to goal."""
        return np.linalg.norm(self.agent_pos - self.goal_pos)

    def step(self, action):
        """Execute one step."""
        self.current_step += 1

        # Move agent
        if action == 0:  # up
            self.agent_pos[1] = min(self.grid_size, self.agent_pos[1] + self.step_size)
        elif action == 1:  # down
            self.agent_pos[1] = max(0, self.agent_pos[1] - self.step_size)
        elif action == 2:  # left
            self.agent_pos[0] = max(0, self.agent_pos[0] - self.step_size)
        elif action == 3:  # right
            self.agent_pos[0] = min(self.grid_size, self.agent_pos[0] + self.step_size)

        # Check if goal reached
        distance = self._get_distance_to_goal()
        reached_goal = distance < self.goal_threshold

        # Sparse reward
        reward = 0.0 if reached_goal else -1.0

        # Episode ends on success or timeout
        terminated = reached_goal
        truncated = self.current_step >= self.max_steps

        obs = self._get_obs()
        info = {
            'distance': distance,
            'success': reached_goal
        }

        return obs, reward, terminated, truncated, info

    def render(self):
        """Render environment (optional)."""
        pass


# Register with gymnasium
from gymnasium.envs.registration import register

register(
    id='PointMaze-v0',
    entry_point='environments.pointmaze:PointMazeEnv',
    max_episode_steps=500,
)
