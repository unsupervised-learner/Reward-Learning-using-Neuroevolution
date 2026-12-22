import math
import numpy as np
import gymnasium as gym
from env_def import MAX_LIDAR_RANGE, MAX_ARENA_DIAG, MAX_STEPS


class NEATRewardWrapper(gym.Wrapper):
    """
    Wraps LidarNavEnv so non-terminal step rewards are computed by an evolved
    NEAT neural network, while terminal rewards (+100 goal, -50 collision)
    and true task metrics (is_success, is_collision) remain anchored.
    """

    def __init__(self, env: gym.Env, reward_net=None, neat_scale: float = 1.0):
        super().__init__(env)
        self.reward_net = reward_net
        self.neat_scale = neat_scale
        self.prev_dist = 0.0

    def set_reward_net(self, reward_net):
        self.reward_net = reward_net

    def _extract_reward_features(self, obs: np.ndarray) -> list:
        """
        Extracts 5 compact, normalized features from the 20-D observation:
          0: norm_goal_dist     [0, 1]   (current distance to goal)
          1: norm_dist_delta    [-1, 1]  (progress toward goal since last step)
          2: cos_rel_angle      [-1, 1]  (1.0 = pointing straight at goal)
          3: min_lidar_norm     [0, 1]   (closest obstacle clearance in any direction)
          4: front_lidar_norm   [0, 1]   (forward obstacle clearance along heading)
        """
        lidar_norm = obs[:-2]
        dist_norm = float(obs[-2])
        rel_angle_rad = float(obs[-1]) * math.pi

        dist_delta = float(np.clip((self.prev_dist - dist_norm) * 50.0, -1.0, 1.0))
        cos_heading = math.cos(rel_angle_rad)
        min_lidar = float(np.min(lidar_norm))
        front_lidar = float(lidar_norm[0])  # Ray 0 points directly along agent_angle

        return [dist_norm, dist_delta, cos_heading, min_lidar, front_lidar]

    def reset(self, **kwargs):
        obs, info = self.env.reset(**kwargs)
        self.prev_dist = float(obs[-2])
        return obs, info

    def step(self, action):
        obs, _base_reward, terminated, truncated, info = self.env.step(action)

        if info.get("is_success", False):
            reward = 100.0
        elif info.get("is_collision", False):
            reward = -50.0
        elif self.reward_net is not None:
            features = self._extract_reward_features(obs)
            raw_out = self.reward_net.activate(features)[0]
            # Bound shaped step reward to [-1.0, 1.0] * neat_scale for SAC critic stability
            reward = float(np.tanh(raw_out)) * self.neat_scale
        else:
            reward = 0.0

        self.prev_dist = float(obs[-2])
        return obs, reward, terminated, truncated, info
