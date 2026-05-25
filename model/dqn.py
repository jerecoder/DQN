from typing import Any, Callable

import gymnasium as gym
import numpy as np
import torch
import torch.nn as nn
import utils

from ._common import (
    TrainingPlotHistory,
    advance_epsilon_schedule,
    init_epsilon_schedule,
    publish_public_api,
    window_mean,
)


class Buffer:
    def __init__(self, size: int, obs_shape):
        self.size = size
        self.states = np.zeros((size, *obs_shape), dtype=np.float32)
        self.actions = np.zeros(size, dtype=np.int64)
        self.rewards = np.zeros(size, dtype=np.float32)
        self.next_states = np.zeros((size, *obs_shape), dtype=np.float32)
        self.dones = np.zeros(size, dtype=np.float32)
        self.next_idx = 0
        self.count = 0

    def append(self, state, action, reward, next_state, done):
        self.states[self.next_idx] = state
        self.actions[self.next_idx] = action
        self.rewards[self.next_idx] = reward
        self.next_states[self.next_idx] = next_state
        self.dones[self.next_idx] = done
        self.next_idx = (self.next_idx + 1) % self.size
        self.count = min(self.count + 1, self.size)

    def sample(self, batch_size: int):
        idxs = np.random.choice(self.count, size=batch_size, replace=False)
        return (
            self.states[idxs],
            self.actions[idxs],
            self.rewards[idxs],
            self.next_states[idxs],
            self.dones[idxs],
        )

    def clear(self):
        self.next_idx = 0
        self.count = 0

    def __len__(self) -> int:
        return self.count


class DQN(nn.Module):
    def __init__(
        self,
        input_dim: int,
        output_dim: int,
        lr: float,
        optimizer=torch.optim.Adam,
        loss=nn.SmoothL1Loss,
    ):
        super().__init__()
        self.stack = nn.Sequential(
            nn.Linear(input_dim, 64),
            nn.ReLU(),
            nn.Linear(64, 64),
            nn.ReLU(),
            nn.Linear(64, output_dim),
        )
        self.optimizer = optimizer(self.parameters(), lr=lr)
        self.loss = loss()

    def forward(self, x):
        return self.stack(x)


class DQNAgent:
    def __init__(
        self,
        observation_space: gym.spaces.Space,
        action_space: gym.spaces.Space,
        lr: float,
        gamma: float,
        eps: float,
        eps_decay: float = 0.0,
        min_eps: float = 0.0,
        target_update_freq: int = 500,
        optimizer=torch.optim.Adam,
        loss=nn.SmoothL1Loss,
    ):
        obs_dim = int(np.prod(observation_space.shape))  # type: ignore
        actions = list(range(action_space.n))  # type: ignore
        self.obs_dim = obs_dim
        self.actions = actions
        self.action_to_idx = {action: idx for idx, action in enumerate(actions)}

        self.Q_network = DQN(obs_dim, len(actions), lr, optimizer, loss)
        self.target_network = DQN(obs_dim, len(actions), lr, optimizer, loss)
        self.target_network.load_state_dict(self.Q_network.state_dict())
        self.n_steps = 0
        self.lr = lr
        self.gamma = gamma
        init_epsilon_schedule(self, eps, eps_decay, min_eps)
        self.target_update_freq = target_update_freq

    def _action_index(self, action: int) -> int:
        return self.action_to_idx[int(np.asarray(action).item())]

    def _obs_tensor(self, obs: Any) -> torch.Tensor:
        return torch.as_tensor(obs, dtype=torch.float32).reshape(self.obs_dim)

    def act(self, obs: Any) -> int:
        with torch.no_grad():
            q_values = self.Q_network(self._obs_tensor(obs).unsqueeze(0))[0]
        best = int(torch.argmax(q_values).item())
        rand = torch.randint(len(self.actions), (1,)).item()
        return self.actions[rand if torch.rand(1).item() < self.eps else best]  # type: ignore

    def update(self, states, actions, rewards, next_states, dones):
        states = torch.as_tensor(states, dtype=torch.float32).reshape(-1, self.obs_dim)
        actions = torch.as_tensor(actions, dtype=torch.int64).reshape(-1, 1)
        rewards = torch.as_tensor(rewards, dtype=torch.float32)
        next_states = torch.as_tensor(next_states, dtype=torch.float32).reshape(
            -1, self.obs_dim
        )
        dones = torch.as_tensor(dones, dtype=torch.float32)

        current = self.Q_network(states).gather(1, actions).squeeze(1)

        with torch.no_grad():
            next_actions = self.Q_network(next_states).argmax(dim=1, keepdim=True)
            next_values = (
                self.target_network(next_states).gather(1, next_actions).squeeze(1)
            )
            target = rewards + self.gamma * next_values * (1.0 - dones)

        loss = self.Q_network.loss(current, target)
        self.Q_network.optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(self.Q_network.parameters(), 1.0)
        self.Q_network.optimizer.step()
        self.n_steps += 1

        if self.n_steps % self.target_update_freq == 0:
            self.target_network.load_state_dict(self.Q_network.state_dict())

        return float(loss.item())

    def end_episode(self) -> None:
        advance_epsilon_schedule(self)


def evaluate_dqn(
    agent: DQNAgent,
    make_env: Callable[[], gym.Env],
    n_episodes: int = 20,
    seed: int = 42,
    eps: float = 0.0,
) -> list[float]:
    old_eps = agent.eps
    agent.eps = eps
    returns = []
    try:
        for i in range(n_episodes):
            env = make_env()
            obs, _ = env.reset(seed=seed + i)
            env.action_space.seed(seed + i)
            terminated = truncated = False
            total_reward = 0.0
            while not (terminated or truncated):
                action = agent.act(obs)
                obs, reward, terminated, truncated, _ = env.step(action)
                total_reward += float(reward)
            env.close()
            returns.append(total_reward)
    finally:
        agent.eps = old_eps
    return returns


def DQNLearning(
    env: gym.Env,
    episodes: int = 500,
    buffer_size: int = 10_000,
    batch_size: int = 64,
    gamma: float = 0.99,
    lr: float = 2e-3,
    eps: float = 1.0,
    min_eps: float = 0.02,
    eps_decay: float = 1e-2,
    target_update_freq: int = 250,
    optimizer=torch.optim.Adam,
    loss=nn.SmoothL1Loss,
    plot_reward: bool = True,
    plot_loss: bool = True,
    plot_window: int = 100,
    plot_path: str | None = None,
    learning_starts: int = 1_000,
) -> tuple[DQNAgent, list[float], list[float]]:
    agent = DQNAgent(
        env.observation_space,
        env.action_space,
        lr,
        gamma,
        eps,
        eps_decay,
        min_eps,
        target_update_freq,
        optimizer,
        loss,
    )
    buffer = Buffer(buffer_size, env.observation_space.shape)  # type: ignore

    Js = []
    losses = []
    plots_enabled = plot_reward or plot_loss
    plot_history = TrainingPlotHistory(plot_window)

    for episode in range(1, episodes + 1):
        J = 0.0
        obs, _ = env.reset()
        terminated, truncated = False, False
        while not (terminated or truncated):
            action = agent.act(obs)
            obs_, reward, terminated, truncated, _ = env.step(action)
            buffer.append(obs, action, float(reward), obs_, terminated)
            if len(buffer) >= batch_size and len(buffer) >= learning_starts:
                loss = agent.update(*buffer.sample(batch_size))
                losses.append(loss)
            J += float(reward)
            obs = obs_
        Js.append(J)
        advance_epsilon_schedule(agent)

        reached_episode_limit = episode == episodes
        if plots_enabled and plot_history.should_record(
            episode, reached_episode_limit=reached_episode_limit
        ):
            metric_values = {}
            if plot_reward:
                metric_values["reward"] = window_mean(Js, plot_history.window)
            if plot_loss:
                recent_losses = losses[-plot_history.window :]
                metric_values["loss"] = (
                    float(np.mean(recent_losses)) if recent_losses else 0.0
                )
            plot_history = plot_history.record(episode, metric_values)
            utils.plot_dqn_training_diagnostics(
                plot_history.episodes_for_plot(),
                plot_history.metric_values("reward", enabled=plot_reward),
                plot_history.metric_values("loss", enabled=plot_loss),
                plot_path,
            )

    return agent, Js, losses


publish_public_api(
    __package__,
    globals(),
    ("Buffer", "DQN", "DQNAgent", "DQNLearning", "evaluate_dqn"),
)
