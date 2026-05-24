import gymnasium as gym
from typing import Optional


class TwoStepDelayedRewardEnv(gym.Env):
    def __init__(self):
        self.actions = [-1, 1]
        self.observation_space = gym.spaces.Discrete(2)
        self.action_space = gym.spaces.Discrete(len(self.actions))
        self.step_count = 0
        self.max_steps = 2
        self.name = "TwoStepDelayedRewardEnv"

    def _get_obs(self):
        return min(1, self.step_count)

    def _get_info(self):
        return {}

    def reset(self, *, seed: Optional[int] = None, options: Optional[dict] = None):
        super().reset(seed=seed)
        self.step_count = 0
        return self._get_obs(), self._get_info()

    def step(self, action):
        if action not in self.actions:
            raise ValueError(f"invalid action {action}; expected one of {self.actions}")
        self.step_count += 1
        terminated = self.step_count == self.max_steps
        return (
            self._get_obs(),
            int(terminated),
            terminated,
            False,
            self._get_info(),
        )
