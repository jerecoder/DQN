from typing import Any, Callable

import gymnasium as gym
import numpy as np
import utils

from ._common import (
    TrainingPlotHistory,
    advance_epsilon_schedule,
    init_epsilon_schedule,
    publish_public_api,
    window_mean,
)


class QLearner:
    def __init__(
        self,
        observation_space: gym.spaces.Space,
        action_space: gym.spaces.Space,
        lr: float,
        gamma: float,
        eps: float,
        eps_decay: float = 0.0,
        min_eps: float = 0.0,
        states: list[int] | None = None,
        actions: list[int] | None = None,
    ):
        if states is None:
            states = list(range(observation_space.n))  # type: ignore
        if actions is None:
            actions = list(range(action_space.n))  # type: ignore

        self.states = states
        self.actions = actions
        self.state_to_idx = {state: idx for idx, state in enumerate(states)}
        self.action_to_idx = {action: idx for idx, action in enumerate(actions)}

        self.Q_table = np.zeros((len(states), len(actions)), dtype=np.float32)
        self.n_steps = 0
        self.lr = lr
        self.gamma = gamma
        init_epsilon_schedule(self, eps, eps_decay, min_eps)

    def _state_index(self, state: Any) -> int:
        return self.state_to_idx[int(np.asarray(state).item())]

    def _action_index(self, action: int) -> int:
        return self.action_to_idx[int(np.asarray(action).item())]

    def act(self, obs: Any) -> int:
        obs_idx = self._state_index(obs)
        q_values = self.Q_table[obs_idx]
        best = int(np.argmax(q_values))
        rand = int(np.random.randint(len(self.actions)))
        return self.actions[rand if np.random.rand() < self.eps else best]

    def update(self, state, action, reward, next_state, done):
        state_idx = self._state_index(state)
        action_idx = self._action_index(action)
        next_value = (
            0.0 if done else float(np.max(self.Q_table[self._state_index(next_state)]))
        )
        current = self.Q_table[state_idx, action_idx]
        target = reward + self.gamma * next_value
        self.Q_table[state_idx, action_idx] = current + self.lr * (target - current)

    def end_episode(self) -> None:
        advance_epsilon_schedule(self)

EpisodeCallback = Callable[[QLearner, int, float, float, bool, bool], None]
HyperparamConfig = tuple[str, dict[str, float]]


def evaluate(
    ql: QLearner,
    make_env: Callable[[int], gym.Env],
    n_episodes: int = 100,
    seed: int = 42,
    eps: float = 0.0,
) -> tuple[float, float]:
    old_eps = ql.eps
    rng_state = np.random.get_state()
    ql.eps = eps
    np.random.seed(seed)
    wins = 0
    returns = []
    for i in range(n_episodes):
        episode_seed = seed + i
        env = make_env(episode_seed)
        obs, _ = env.reset(seed=episode_seed)
        terminated, truncated = False, False
        total_reward = 0.0

        while not (terminated or truncated):
            action = ql.act(obs)
            obs, reward, terminated, truncated, _ = env.step(action)
            total_reward += float(reward)

        env.close()
        wins += total_reward > 0
        returns.append(total_reward)
    ql.eps = old_eps
    np.random.set_state(rng_state)

    return wins / n_episodes, float(np.mean(returns))


def QLearning(
    env: gym.Env,
    convergence_tol: float | None = None,
    episodes: int | None = None,
    eps_decay: float = 0.0,
    min_eps: float = 0.0,
    lr: float = 2.4e-2,
    gamma: float = 0.99,
    eps: float = 0.4,
    on_episode: EpisodeCallback | None = None,
) -> tuple[QLearner, list[float]]:

    ql = QLearner(
        env.observation_space,
        env.action_space,
        lr,
        gamma,
        eps,
        eps_decay,
        min_eps,
        getattr(env, "states", None),
        getattr(env, "actions", None),
    )

    Js = []
    episode = 0
    while True:
        old_Q = ql.Q_table.copy()
        J, gT = 0, 1
        obs, terminated, truncated = env.reset()[0], False, False
        while not (terminated or truncated):
            action = ql.act(obs)
            obs_, reward, terminated, truncated, _ = env.step(action)
            J += gT * float(reward)
            gT *= ql.gamma
            ql.update(obs, action, float(reward), obs_, terminated or truncated)
            obs = obs_
        Js.append(J)
        episode += 1
        ql.end_episode()
        q_change = np.max(np.abs(ql.Q_table - old_Q))
        converged = convergence_tol is not None and q_change < convergence_tol
        reached_episode_limit = episodes is not None and episode >= episodes
        if on_episode is not None:
            on_episode(
                ql, episode, J, float(q_change), converged, reached_episode_limit
            )
        if converged or reached_episode_limit:
            break

    return ql, Js


def compare_hyperparams(
    make_env: Callable[[int | None], gym.Env],
    configs: list[HyperparamConfig],
    episodes: int,
    eval_every: int = 250,
    eval_episodes: int = 100,
    seed: int = 42,
    eval_seed_offset: int = 0,
) -> list[dict[str, float | str]]:
    if episodes <= 0:
        raise ValueError("episodes must be positive")
    if eval_every <= 0:
        raise ValueError("eval_every must be positive")

    rows: list[dict[str, float | str]] = []
    for label, config in configs:
        train_seed = seed
        np.random.seed(train_seed)
        env = make_env(train_seed)

        def on_episode(
            ql: QLearner,
            episode: int,
            J: float,
            q_change: float,
            converged: bool,
            reached_episode_limit: bool,
        ):
            if episode % eval_every != 0 and not reached_episode_limit:
                return

            success_rate, avg_return = evaluate(
                ql,
                make_env,
                n_episodes=eval_episodes,
                seed=train_seed + eval_seed_offset,
            )
            row: dict[str, float | str] = {
                "label": label,
                "episode": episode,
                "success_rate": success_rate,
                "avg_return": avg_return,
                "train_return": J,
            }
            row.update(config)
            rows.append(row)

        try:
            QLearning(
                env,
                episodes=episodes,
                on_episode=on_episode,
                **config,
            )
        finally:
            env.close()

    return rows


def QLearningWithPlots(
    env: gym.Env,
    convergence_tol: float | None = None,
    episodes: int | None = None,
    eps_decay: float = 0.0,
    min_eps: float = 0.0,
    plot_error: bool = False,
    plot_success: bool = False,
    plot_window: int = 100,
    plot_path: str | None = None,
    eval_make_env: Callable[[int], gym.Env] | None = None,
    eval_episodes: int = 100,
    lr: float = 2.4e-2,
    gamma: float = 0.99,
    eps: float = 0.4,
) -> tuple[QLearner, list[float]]:
    make_eval_env = eval_make_env
    if plot_success and make_eval_env is None:
        raise ValueError("eval_make_env is required when plot_success=True")

    plot_history = TrainingPlotHistory(plot_window)
    plots_enabled = plot_error or plot_success
    errors = []

    def on_episode(
        ql: QLearner,
        episode: int,
        J: float,
        q_change: float,
        converged: bool,
        reached_episode_limit: bool,
    ):
        nonlocal plot_history
        errors.append(q_change)
        if not plots_enabled:
            return
        if not plot_history.should_record(
            episode, converged, reached_episode_limit
        ):
            return

        metric_values = {}
        if plot_error:
            metric_values["error"] = window_mean(errors, plot_history.window)
        if plot_success:
            success_rate, _ = evaluate(
                ql,
                make_eval_env,
                n_episodes=eval_episodes,
            )
            metric_values["success"] = success_rate
        plot_history = plot_history.record(episode, metric_values)
        utils.plot_training_diagnostics(
            plot_history.episodes_for_plot(),
            plot_history.metric_values("error", enabled=plot_error),
            convergence_tol,
            plot_history.metric_values("success", enabled=plot_success),
            plot_path,
        )

    return QLearning(
        env,
        convergence_tol=convergence_tol,
        episodes=episodes,
        eps_decay=eps_decay,
        min_eps=min_eps,
        lr=lr,
        gamma=gamma,
        eps=eps,
        on_episode=on_episode if plots_enabled else None,
    )


publish_public_api(
    __package__,
    globals(),
    ("QLearner", "QLearning", "QLearningWithPlots", "compare_hyperparams", "evaluate"),
)
