"""
Wrapper to make continuous environments compatible with MiniGrid-style model.

Converts Box observations to dict format expected by ACModel.
"""

import numpy as np
import gymnasium as gym
from gymnasium import spaces


class ContinuousToGridWrapper(gym.Wrapper):
    """
    Wraps continuous environments to have MiniGrid-like dict observations.

    Converts Box(n,) -> Dict(image=Box(1, 1, n))
    This allows using the same ACModel for both MiniGrid and continuous envs.
    """

    def __init__(self, env):
        super().__init__(env)

        # Get original observation space
        if isinstance(env.observation_space, spaces.Box):
            original_shape = env.observation_space.shape
            original_low = env.observation_space.low
            original_high = env.observation_space.high

            # Create dict observation space with 'image' key
            # Shape: (7, 7, 3) to match MiniGrid's default observations
            # This allows using the same CNN model architecture
            self.observation_space = spaces.Dict({
                'image': spaces.Box(
                    low=original_low.flatten()[0],  # Use first value as min
                    high=original_high.flatten()[0],  # Use first value as max
                    shape=(7, 7, 3),  # MiniGrid standard shape
                    dtype=np.float32
                )
            })

            self.continuous_mode = True
            self.original_n = int(np.prod(original_shape))
        else:
            # Already dict format, no wrapping needed
            self.observation_space = env.observation_space
            self.continuous_mode = False

    def reset(self, **kwargs):
        obs, info = self.env.reset(**kwargs)

        if self.continuous_mode:
            obs = self._wrap_obs(obs)

        return obs, info

    def step(self, action):
        obs, reward, terminated, truncated, info = self.env.step(action)

        if self.continuous_mode:
            obs = self._wrap_obs(obs)

        return obs, reward, terminated, truncated, info

    def _wrap_obs(self, obs):
        """Convert continuous Box obs to dict with 'image' key.

        Reshape to (7, 7, 3) to match MiniGrid's default observation shape.
        This allows using the same CNN model.
        """
        # Flatten continuous observation
        obs_flat = obs.flatten().astype(np.float32)

        # Reshape to (7, 7, 3) - MiniGrid's default shape
        # We'll tile/pad the observation to fill this shape
        target_shape = (7, 7, 3)
        target_size = np.prod(target_shape)

        # Repeat/tile observation to fill target size
        if len(obs_flat) < target_size:
            # Pad by repeating
            repeats = int(np.ceil(target_size / len(obs_flat)))
            obs_tiled = np.tile(obs_flat, repeats)[:target_size]
        else:
            # Truncate if too large
            obs_tiled = obs_flat[:target_size]

        # Reshape to (7, 7, 3)
        obs_reshaped = obs_tiled.reshape(target_shape)

        return {
            'image': obs_reshaped,
            'mission': 'reach goal'  # Dummy mission for compatibility
        }
