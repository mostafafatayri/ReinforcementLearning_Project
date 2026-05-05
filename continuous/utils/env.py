import gymnasium as gym
from minigrid.wrappers import RGBImgObsWrapper, RGBImgPartialObsWrapper, ImgObsWrapper
from PIL import Image

# Import and register custom continuous environments
import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))
from environments.pointmaze import PointMazeEnv
from environments.antmaze import SimplifiedAntMaze, create_antmaze
from utils.continuous_wrapper import ContinuousToGridWrapper
from gymnasium.envs.registration import register

# Register PointMaze variants
for distance in [5, 10, 15, 20]:
    register(
        id=f'PointMaze-d{distance}-v0',
        entry_point='environments.pointmaze:PointMazeEnv',
        kwargs={'goal_distance': distance},
        max_episode_steps=distance * 10,
    )

# Register SimplifiedAntMaze variants
for distance in [10, 15, 20, 30]:
    register(
        id=f'SimplifiedAntMaze-d{distance}-v0',
        entry_point='environments.antmaze:SimplifiedAntMaze',
        kwargs={'goal_distance': distance},
        max_episode_steps=distance * 15,
    )


def make_env(env_key, seed=None, RGB='False', render_mode=None):

    env = gym.make(env_key, render_mode=render_mode)
    if RGB == 'True':
        env = RGBImgPartialObsWrapper(env)

    # Wrap continuous environments to match MiniGrid observation format
    if 'PointMaze' in env_key or 'AntMaze' in env_key:
        env = ContinuousToGridWrapper(env)

    obs,_=env.reset(seed=seed)
    return env
def singleton_make_env(env_key, seed=10005, RGB='False', render_mode=None):

    env = gym.make(env_key, render_mode=render_mode)
    if RGB == 'True':
        env = RGBImgPartialObsWrapper(env)

    # Wrap continuous environments to match MiniGrid observation format
    if 'PointMaze' in env_key or 'AntMaze' in env_key:
        env = ContinuousToGridWrapper(env)

    env.reset(seed=10005)
    obs, _ = env.reset(seed=10005)

    # Save the image using PIL (skip for continuous envs)
    if 'PointMaze' not in env_key and 'AntMaze' not in env_key:
        image = Image.fromarray(obs['image'])
        image.save('image_env'+'.png')

    return env