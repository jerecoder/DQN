from typing import Any
import gymnasium as gym
import numpy as np


class Trans:
    def __init__(self, s: Any, a: int, r: float, s_: Any, done: bool = False):
        self.s = s
        self.a = a
        self.r = r
        self.s_ = s_
        self.done = done


class Buffer:
    def __init__(self, size: int):
        self.size: int = size
        self.block: list[Trans | None] = [None for _ in range(size)]
        self.next_idx: int = 0
        self.count: int = 0

    def append(self, t: Trans):
        self.block[self.next_idx] = t
        self.next_idx = (self.next_idx + 1) % self.size
        self.count = min(self.count + 1, self.size)

    def sample(self, batch_size: int) -> list[Trans]:
        idxs = np.random.choice(self.count, size=batch_size, replace=False)
        batch = [self.block[i] for i in idxs]
        if any(trans is None for trans in batch):
            raise RuntimeError("buffer contains empty slots in sampled batch")
        return [trans for trans in batch if trans is not None]

    def clear(self):
        self.block = [None for _ in range(self.size)]
        self.next_idx = 0
        self.count = 0

    def __len__(self) -> int:
        return self.count


class QLearner:
    def __init__(
        self, states: list[int], actions: list[int], lr: float, gamma: float, eps: float
    ):
        self.states = states
        self.actions = actions
        self.state_to_idx = {state: idx for idx, state in enumerate(states)}
        self.action_to_idx = {action: idx for idx, action in enumerate(actions)}

        self.Q_table = np.zeros((len(states), len(actions)), dtype=np.float32)
        self.n_steps = 0
        self.lr = lr
        self.gamma = gamma
        self.eps = eps

    def _state_index(self, state: Any) -> int:
        return self.state_to_idx[int(np.asarray(state).item())]

    def _action_index(self, action: int) -> int:
        return self.action_to_idx[int(np.asarray(action).item())]

    def act(self, obs: Any) -> int:
        obs_idx = self._state_index(obs)
        q_values = self.Q_table[obs_idx]
        best = int(np.argmax(q_values))
        rand = int(np.random.randint(len(self.actions)))
        return self.actions[best if np.random.rand() < self.eps else rand]

    def update(self, t: Trans):
        state_idx = self._state_index(t.s)
        action_idx = self._action_index(t.a)
        next_value = (
            0.0 if t.done else float(np.max(self.Q_table[self._state_index(t.s_)]))
        )
        current = self.Q_table[state_idx, action_idx]
        target = t.r + self.gamma * next_value
        self.Q_table[state_idx, action_idx] = current + self.lr * (target - current)


def _plot_metric(
    ax, values: list[float], label: str, ylabel: str, title: str, color: str
):
    ax.plot(values, label=label, color=color)
    ax.set_xlabel("frame")
    ax.set_ylabel(ylabel)
    ax.set_title(title)
    ax.grid(True, alpha=0.3)
    ax.legend()


def _plot_training(
    error_avgs: list[float] | None,
    convergence_tol: float | None,
    J_avgs: list[float] | None,
):
    import matplotlib.pyplot as plt
    from IPython.display import clear_output, display

    clear_output(wait=True)
    n_plots = int(error_avgs is not None) + int(J_avgs is not None)
    fig, axs = plt.subplots(n_plots, 1, figsize=(6, 3 * n_plots), squeeze=False)
    ax_idx = 0

    if error_avgs is not None:
        ax = axs[ax_idx][0]
        _plot_metric(
            ax,
            error_avgs,
            "rolling mean max |Q_new - Q_old|",
            "Q change",
            f"Q convergence error: {error_avgs[-1]:.3e}",
            "tab:blue",
        )
        if convergence_tol is not None:
            ax.axhline(
                convergence_tol, color="tab:red", linestyle="--", label="threshold"
            )
            ax.legend()
        ax_idx += 1

    if J_avgs is not None:
        _plot_metric(
            axs[ax_idx][0],
            J_avgs,
            "rolling mean J",
            "J",
            f"Average J: {J_avgs[-1]:.3e}",
            "tab:green",
        )

    fig.tight_layout()
    display(fig)
    plt.close(fig)


def _should_plot_frame(
    episode: int, converged: bool, reached_episode_limit: bool
) -> bool:
    return episode == 1 or episode % 25 == 0 or converged or reached_episode_limit


def _window_mean(values: list[float], window: int) -> float:
    return float(np.mean(values[-window:]))


def QLearning(
    env: gym.Env,
    convergence_tol: float | None = 1e-6,
    episodes: int | None = None,
    plot_error: bool = False,
    plot_J: bool = False,
    plot_window: int = 100,
    lr: float = 2.4e-2,
    gamma: float = 0.99,
    eps: float = 0.4,
) -> tuple[QLearner, list[float]]:

    states = getattr(env, "states", None)
    actions = getattr(env, "actions", None)
    if states is None:
        states = list(range(env.observation_space.n))  # type: ignore
    if actions is None:
        actions = list(range(env.action_space.n))  # type: ignore

    ql = QLearner(states, actions, lr, gamma, eps)
    plot_window = max(1, plot_window)

    Js = []
    errors = []
    error_avgs = []
    J_avgs = []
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
            ql.update(Trans(obs, action, float(reward), obs_, terminated or truncated))
            obs = obs_
        Js.append(J)
        episode += 1
        q_change = np.max(np.abs(ql.Q_table - old_Q))
        errors.append(float(q_change))
        converged = convergence_tol is not None and q_change < convergence_tol
        reached_episode_limit = episodes is not None and episode >= episodes
        if (plot_error or plot_J) and _should_plot_frame(
            episode, converged, reached_episode_limit
        ):
            if plot_error:
                error_avgs.append(_window_mean(errors, plot_window))
            if plot_J:
                J_avgs.append(_window_mean(Js, plot_window))
            _plot_training(
                error_avgs if plot_error else None,
                convergence_tol,
                J_avgs if plot_J else None,
            )
        if converged or reached_episode_limit:
            break

    return ql, Js
