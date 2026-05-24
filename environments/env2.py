import gymnasium as gym
from typing import Optional
import numpy as np


class RandomObsBinaryRewardEnv(gym.Env):
    def __init__(self):
        self.states = [-1, 1]
        self.actions = [-1, 1]
        self.observation_space = gym.spaces.Box(
            low=-1,
            high=1,
            shape=(),
            dtype=np.int8,
        )
        self.action_space = gym.spaces.Discrete(len(self.actions))
        self.observation = np.array(1, dtype=np.int8)
        self.name = "RandomObsBinaryRewardEnv"

    def _get_obs(self):
        return self.observation

    def _get_info(self):
        return {}

    def reset(self, *, seed: Optional[int] = None, options: Optional[dict] = None):
        super().reset(seed=seed)
        self.observation = np.array(self.np_random.choice([-1, 1]), dtype=np.int8)
        return self._get_obs(), self._get_info()

    def step(self, action):
        if action not in self.actions:
            raise ValueError(f"invalid action {action}; expected one of {self.actions}")
        return (
            self._get_obs(),
            int(self.observation),
            True,
            False,
            self._get_info(),
        )
