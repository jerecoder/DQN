from pathlib import Path
from typing import Callable

import gymnasium as gym
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


def _plot_metric(ax, episodes, values, label, ylabel, title, color):
    ax.plot(episodes, values, label=label, color=color)
    ax.set_xlabel("episode")
    ax.set_ylabel(ylabel)
    ax.set_title(title)
    ax.grid(True, alpha=0.3)
    ax.legend()


def plot_live_metrics(
    episodes: list[int],
    metrics,
    save_path: str | Path | None = None,
):
    from IPython.display import clear_output, display

    clear_output(wait=True)
    fig, axs = plt.subplots(
        len(metrics), 1, figsize=(9, 3.8 * len(metrics)), squeeze=False
    )

    for ax, metric in zip(axs[:, 0], metrics):
        values, label, ylabel, title, color = metric[:5]
        _plot_metric(ax, episodes, values, label, ylabel, title, color)
        if len(metric) > 5 and metric[5] is not None:
            ax.axhline(metric[5], color="tab:red", linestyle="--", label="threshold")
            ax.legend()

    fig.tight_layout()
    if save_path is not None:
        path = Path(save_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(path, dpi=160, bbox_inches="tight")
    display(fig)
    plt.close(fig)


def plot_training_diagnostics(
    plot_episodes: list[int],
    error_avgs: list[float] | None,
    convergence_tol: float | None,
    success_rates: list[float] | None,
    save_path: str | Path | None = None,
):
    metrics = []

    if error_avgs is not None:
        metrics.append(
            (
                error_avgs,
                "rolling mean max |Q_new - Q_old|",
                "Q change",
                f"Q convergence error: {error_avgs[-1]:.3e}",
                "tab:blue",
                convergence_tol,
            )
        )

    if success_rates is not None:
        metrics.append(
            (
                success_rates,
                "greedy success rate",
                "success rate",
                f"Greedy success rate: {success_rates[-1]:.3f}",
                "tab:green",
            )
        )

    plot_live_metrics(plot_episodes, metrics, save_path)


def plot_dqn_training_diagnostics(
    plot_episodes: list[int],
    reward_avgs: list[float] | None,
    loss_avgs: list[float] | None,
    save_path: str | Path | None = None,
):
    metrics = []

    if reward_avgs is not None:
        metrics.append(
            (
                reward_avgs,
                "rolling mean episode reward",
                "reward",
                f"Average reward: {reward_avgs[-1]:.3f}",
                "tab:green",
            )
        )

    if loss_avgs is not None:
        metrics.append(
            (
                loss_avgs,
                "rolling mean loss",
                "loss",
                f"Average loss: {loss_avgs[-1]:.3e}",
                "tab:blue",
            )
        )

    plot_live_metrics(plot_episodes, metrics, save_path)


def plot_hyperparam_comparison(
    comparison_df: pd.DataFrame,
    name: str,
    eval_episodes: int,
    save_path: Path | None = None,
):
    fig, ax = plt.subplots(figsize=(10.5, 5.8))
    for label, group in comparison_df.groupby("label", sort=False):
        ax.plot(
            group["episode"],
            group["success_rate"],
            marker="o",
            linewidth=2,
            markersize=4,
            label=label,
        )

    ax.set_xlabel("episode")
    ax.set_ylabel(f"greedy success rate ({eval_episodes} episodes)")
    ax.set_title(f"Part 2.2 - hyperparameter comparison: {name}")
    ax.set_ylim(-0.03, 1.03)
    ax.grid(True, alpha=0.3)
    ax.legend(loc="best")
    fig.tight_layout()

    if save_path is not None:
        fig.savefig(save_path, dpi=180, bbox_inches="tight")

    return fig


def _block_average(values: np.ndarray, block_size: int):
    xs = []
    ys = []
    for start in range(0, len(values), block_size):
        end = min(start + block_size, len(values))
        xs.append(end)
        ys.append(float(np.mean(values[start:end])))
    return xs, ys


def plot_epsilon_schedule(
    rewards: list[float],
    decay_config: dict[str, float],
    reward_block_size: int = 100,
    save_path: Path | None = None,
):
    rewards_array = np.asarray(rewards, dtype=float)
    reward_xs, reward_avgs = _block_average(rewards_array, reward_block_size)
    eps_xs = np.arange(len(rewards_array) + 1)
    eps_values = decay_config["min_eps"] + (
        decay_config["eps"] - decay_config["min_eps"]
    ) * np.exp(-decay_config["eps_decay"] * eps_xs)

    fig, axs = plt.subplots(2, 1, figsize=(10.5, 8.0), sharex=True)

    axs[0].plot(reward_xs, reward_avgs, color="tab:green", linewidth=2)
    axs[0].set_ylabel(f"avg training return per {reward_block_size} episodes")
    axs[0].set_title("Part 2.5 - decaying epsilon")
    axs[0].set_ylim(bottom=min(-0.01, float(np.min(reward_avgs)) - 0.01))
    axs[0].grid(True, alpha=0.3)

    axs[1].plot(eps_xs, eps_values, color="tab:orange", linewidth=2)
    axs[1].set_xlabel("episode")
    axs[1].set_ylabel("epsilon")
    axs[1].set_ylim(-0.03, 1.03)
    axs[1].grid(True, alpha=0.3)

    fig.tight_layout()
    if save_path is not None:
        fig.savefig(save_path, dpi=180, bbox_inches="tight")

    return fig


def plot_frozenlake_policy(
    ql,
    make_env: Callable[[int | None], gym.Env],
    save_path: Path | None = None,
):
    env = make_env(None)
    desc = env.unwrapped.desc.astype(str)
    env.close()
    n_rows, n_cols = desc.shape

    state_values = np.zeros(n_rows * n_cols)
    greedy_actions = np.zeros(n_rows * n_cols, dtype=int)
    for state in range(n_rows * n_cols):
        q_row = ql.Q_table[ql._state_index(state)]
        best_idx = int(np.argmax(q_row))
        state_values[state] = float(q_row[best_idx])
        greedy_actions[state] = int(ql.actions[best_idx])

    value_grid = state_values.reshape(n_rows, n_cols)
    arrow_delta = {
        0: (-0.34, 0.00),
        1: (0.00, 0.34),
        2: (0.34, 0.00),
        3: (0.00, -0.34),
    }

    fig, ax = plt.subplots(figsize=(7.2, 6.2))
    im = ax.imshow(value_grid, cmap="YlGnBu", interpolation="nearest")

    for row in range(n_rows):
        for col in range(n_cols):
            state = row * n_cols + col
            tile = desc[row, col]
            q_value = value_grid[row, col]
            color_level = im.norm(q_value)
            arrow_color = "white" if color_level > 0.55 else "#172033"

            if tile == "H":
                ax.add_patch(
                    plt.Rectangle(
                        (col - 0.5, row - 0.5),
                        1,
                        1,
                        fill=False,
                        hatch="///",
                        edgecolor="#b42318",
                        linewidth=2.2,
                    )
                )
                ax.scatter(
                    col, row, marker="x", s=170, color="#b42318", linewidths=3
                )
            elif tile == "G":
                ax.scatter(
                    col,
                    row,
                    marker="*",
                    s=430,
                    color="#f4c430",
                    edgecolor="#3a2a00",
                    linewidth=1.4,
                )
            else:
                dx, dy = arrow_delta[greedy_actions[state]]
                ax.annotate(
                    "",
                    xy=(col + dx, row + dy),
                    xytext=(col - 0.45 * dx, row - 0.45 * dy),
                    arrowprops={
                        "arrowstyle": "-|>",
                        "lw": 2.6,
                        "color": arrow_color,
                        "mutation_scale": 22,
                        "shrinkA": 0,
                        "shrinkB": 0,
                    },
                )
                if tile == "S":
                    ax.scatter(
                        col - 0.31,
                        row - 0.31,
                        s=90,
                        facecolor="none",
                        edgecolor="#1d4ed8",
                        linewidth=2.2,
                    )

    ax.set_title("FrozenLake greedy policy and learned Q values", pad=14)
    ax.set_xticks(np.arange(n_cols))
    ax.set_yticks(np.arange(n_rows))
    ax.set_xticklabels([])
    ax.set_yticklabels([])
    ax.set_xticks(np.arange(-0.5, n_cols, 1), minor=True)
    ax.set_yticks(np.arange(-0.5, n_rows, 1), minor=True)
    ax.grid(which="minor", color="white", linewidth=2.2)
    ax.tick_params(which="both", bottom=False, left=False)
    for spine in ax.spines.values():
        spine.set_visible(False)

    cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    cbar.set_label("max Q(s, a)")
    legend_handles = [
        plt.Rectangle(
            (0, 0),
            1,
            1,
            fill=False,
            hatch="///",
            edgecolor="#b42318",
            linewidth=2.2,
            label="hole",
        ),
        ax.scatter(
            [],
            [],
            marker="*",
            s=180,
            color="#f4c430",
            edgecolor="#3a2a00",
            linewidth=1.1,
            label="goal",
        ),
        ax.scatter(
            [],
            [],
            s=80,
            facecolor="none",
            edgecolor="#1d4ed8",
            linewidth=2.0,
            label="start",
        ),
    ]
    ax.legend(
        handles=legend_handles,
        loc="lower center",
        bbox_to_anchor=(0.5, -0.12),
        ncol=3,
        frameon=False,
    )

    fig.tight_layout(rect=(0, 0.05, 1, 1))
    if save_path is not None:
        fig.savefig(save_path, dpi=180, bbox_inches="tight")

    return fig
