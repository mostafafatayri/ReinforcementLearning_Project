"""
AntMaze Environment - Complex Continuous Navigation

A more challenging continuous environment than PointMaze.
Uses a 2D ant with inertia and obstacles.

Two implementations:
1. Simplified AntMaze (custom, lighter)
2. Gymnasium-Robotics AntMaze wrapper (if installed)
"""

import numpy as np
import gymnasium as gym
from gymnasium import spaces


class SimplifiedAntMaze(gym.Env):
    """
    Simplified Ant navigation in a maze with obstacles.

    More complex than PointMaze:
    - Ant has velocity (inertia)
    - Walls and obstacles
    - Larger state space (position + velocity)
    - Continuous actions (force, not discrete)

    State: [x, y, vx, vy, goal_x, goal_y] (6D)
    Actions: [fx, fy] (continuous force)
    """

    metadata = {'render_modes': ['human', 'rgb_array']}

    def __init__(self, goal_distance=15, grid_size=100, goal_threshold=2.0,
                 max_velocity=5.0, friction=0.9, render_mode=None):
        """
        Args:
            goal_distance: Distance to goal
            grid_size: Environment size
            goal_threshold: Distance to consider goal reached
            max_velocity: Maximum velocity
            friction: Friction coefficient (< 1.0)
            render_mode: Rendering mode
        """
        super().__init__()
        self.render_mode = render_mode

        self.grid_size = grid_size
        self.goal_distance = goal_distance
        self.goal_threshold = goal_threshold
        self.max_velocity = max_velocity
        self.friction = friction
        self.dt = 0.1  # Time step

        # State: [x, y, vx, vy, goal_x, goal_y]
        self.observation_space = spaces.Box(
            low=np.array([0, 0, -max_velocity, -max_velocity, 0, 0]),
            high=np.array([grid_size, grid_size, max_velocity, max_velocity,
                          grid_size, grid_size]),
            dtype=np.float32
        )

        # Actions: [fx, fy] continuous forces
        self.action_space = spaces.Box(
            low=-1.0,
            high=1.0,
            shape=(2,),
            dtype=np.float32
        )

        # Obstacles (walls)
        self.walls = self._create_maze_walls()

        # State variables
        self.ant_pos = None
        self.ant_vel = None
        self.goal_pos = None
        self.max_steps = goal_distance * 15
        self.current_step = 0

    def _create_maze_walls(self):
        """Create simple maze structure."""
        walls = []

        # Outer walls
        walls.append(('vertical', 0, 0, self.grid_size))      # Left wall
        walls.append(('vertical', self.grid_size, 0, self.grid_size))  # Right wall
        walls.append(('horizontal', 0, 0, self.grid_size))    # Bottom wall
        walls.append(('horizontal', 0, self.grid_size, self.grid_size))  # Top wall

        # Internal obstacles (U-shaped barrier)
        mid = self.grid_size // 2
        walls.append(('vertical', mid, mid//2, mid + mid//2))  # Vertical barrier

        return walls

    def _check_wall_collision(self, pos):
        """Check if position collides with walls."""
        x, y = pos

        # Check bounds
        if x < 2 or x > self.grid_size - 2:
            return True
        if y < 2 or y > self.grid_size - 2:
            return True

        # Check internal walls
        mid = self.grid_size // 2
        tolerance = 2

        # Vertical barrier
        if abs(x - mid) < tolerance and mid//2 < y < mid + mid//2:
            return True

        return False

    def reset(self, seed=None, options=None):
        """Reset environment."""
        super().reset(seed=seed)

        # Start position (left side)
        self.ant_pos = np.array([self.grid_size / 4, self.grid_size / 2], dtype=np.float32)
        self.ant_vel = np.array([0.0, 0.0], dtype=np.float32)

        # Goal position (right side, at distance)
        angle = self.np_random.uniform(-np.pi/4, np.pi/4)
        self.goal_pos = self.ant_pos + self.goal_distance * np.array([np.cos(angle), np.sin(angle)])

        # Clip goal to bounds
        self.goal_pos = np.clip(self.goal_pos, 5, self.grid_size - 5)

        self.current_step = 0

        return self._get_obs(), {}

    def _get_obs(self):
        """Get observation."""
        return np.concatenate([
            self.ant_pos,
            self.ant_vel,
            self.goal_pos
        ]).astype(np.float32)

    def _get_distance_to_goal(self):
        """Euclidean distance to goal."""
        return np.linalg.norm(self.ant_pos - self.goal_pos)

    def step(self, action):
        """Execute one step with physics."""
        self.current_step += 1

        # Apply force (with limits)
        force = np.clip(action, -1.0, 1.0)

        # Update velocity (F = ma, assume m=1)
        self.ant_vel += force * self.dt

        # Apply friction
        self.ant_vel *= self.friction

        # Clip velocity
        self.ant_vel = np.clip(self.ant_vel, -self.max_velocity, self.max_velocity)

        # Update position
        new_pos = self.ant_pos + self.ant_vel * self.dt

        # Check wall collisions
        if self._check_wall_collision(new_pos):
            # Bounce off wall (reverse velocity)
            self.ant_vel *= -0.5
        else:
            self.ant_pos = new_pos

        # Clip to bounds
        self.ant_pos = np.clip(self.ant_pos, 0, self.grid_size)

        # Check goal
        distance = self._get_distance_to_goal()
        reached_goal = distance < self.goal_threshold

        # Sparse reward
        reward = 0.0 if reached_goal else -1.0

        terminated = reached_goal
        truncated = self.current_step >= self.max_steps

        obs = self._get_obs()
        info = {
            'distance': distance,
            'success': reached_goal,
            'velocity': np.linalg.norm(self.ant_vel)
        }

        return obs, reward, terminated, truncated, info

    def render(self):
        """Render environment (optional)."""
        pass


class GymnasiumAntMazeWrapper(gym.Env):
    """
    Wrapper for Gymnasium-Robotics AntMaze.

    Requires: pip install gymnasium-robotics

    Uses pre-built MuJoCo ant in maze environments.
    Much more complex (111D state) but more realistic.
    """

    def __init__(self, maze_type="umaze", goal_distance=None,
                 continuing_task=False, render_mode=None):
        """
        Args:
            maze_type: 'umaze', 'medium', 'large'
            goal_distance: Ignored (maze has fixed structure)
            continuing_task: Whether task continues after goal
            render_mode: Rendering mode
        """
        super().__init__()

        try:
            import gymnasium_robotics
            gym.register_envs(gymnasium_robotics)
        except ImportError:
            raise ImportError(
                "gymnasium-robotics not installed. "
                "Install with: pip install gymnasium-robotics"
            )

        # Create base environment
        env_id = f"AntMaze_{maze_type.capitalize()}-v4"
        self.env = gym.make(env_id,
                           continuing_task=continuing_task,
                           render_mode=render_mode)

        self.observation_space = self.env.observation_space
        self.action_space = self.env.action_space
        self.render_mode = render_mode

    def reset(self, seed=None, options=None):
        return self.env.reset(seed=seed, options=options)

    def step(self, action):
        return self.env.step(action)

    def render(self):
        return self.env.render()

    def close(self):
        return self.env.close()


# Helper function to create AntMaze
def create_antmaze(use_gymnasium=False, **kwargs):
    """
    Create AntMaze environment.

    Args:
        use_gymnasium: If True, use Gymnasium-Robotics (requires install)
                      If False, use simplified custom version
        **kwargs: Environment-specific parameters

    Returns:
        AntMaze environment
    """
    if use_gymnasium:
        try:
            return GymnasiumAntMazeWrapper(**kwargs)
        except ImportError:
            print("⚠️  Gymnasium-Robotics not available, using simplified version")
            return SimplifiedAntMaze(**kwargs)
    else:
        return SimplifiedAntMaze(**kwargs)


# Register environments
from gymnasium.envs.registration import register

# Simplified AntMaze variants
for distance in [10, 15, 20, 30]:
    register(
        id=f'SimplifiedAntMaze-d{distance}-v0',
        entry_point='environments.antmaze:SimplifiedAntMaze',
        kwargs={'goal_distance': distance},
        max_episode_steps=distance * 15,
    )

# Try to register Gymnasium-Robotics AntMaze
try:
    import gymnasium_robotics
    gym.register_envs(gymnasium_robotics)

    # Wrapper for easier use
    for maze_type in ['umaze', 'medium', 'large']:
        register(
            id=f'AntMaze-{maze_type}-v0',
            entry_point='environments.antmaze:GymnasiumAntMazeWrapper',
            kwargs={'maze_type': maze_type},
            max_episode_steps=1000,
        )
except ImportError:
    pass  # Gymnasium-Robotics not installed, only simplified available
