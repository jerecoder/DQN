import gymnasium as gym
from typing import Optional


class ConstantRewardEnv(gym.Env):
    def __init__(self):
        self.actions = [-1, 1]
        self.observation_space = gym.spaces.Discrete(1)
        self.action_space = gym.spaces.Discrete(len(self.actions))
        self.name = "ConstantRewardEnv"

    def _get_obs(self):
        return 0

    def _get_info(self):
        return {}

    def reset(self, *, seed: Optional[int] = None, options: Optional[dict] = None):
        super().reset(seed=seed)
        return self._get_obs(), self._get_info()

    def step(self, action):
        if action not in self.actions:
            raise ValueError(f"invalid action {action}; expected one of {self.actions}")
        return (
            self._get_obs(),
            1,
            True,
            False,
            self._get_info(),
        )
