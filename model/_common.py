from collections.abc import Mapping
from dataclasses import dataclass, field
import sys

import numpy as np


class EpsilonScheduleMixin:
    def _init_epsilon_schedule(
        self,
        eps: float,
        eps_decay: float,
        min_eps: float,
    ) -> None:
        init_epsilon_schedule(self, eps, eps_decay, min_eps)

    def end_episode(self) -> None:
        advance_epsilon_schedule(self)


def init_epsilon_schedule(
    agent,
    eps: float,
    eps_decay: float,
    min_eps: float,
) -> None:
    agent.n_episodes = 0
    agent.eps = eps
    agent.initial_eps = eps
    agent.eps_decay = eps_decay
    agent.min_eps = min_eps


def advance_epsilon_schedule(agent) -> None:
    agent.n_episodes += 1
    if agent.eps_decay != 0:
        agent.eps = agent.min_eps + (agent.initial_eps - agent.min_eps) * np.exp(
            -agent.eps_decay * agent.n_episodes
        )


def should_plot_frame(
    episode: int, converged: bool, reached_episode_limit: bool
) -> bool:
    return episode == 1 or episode % 50 == 0 or converged or reached_episode_limit


@dataclass(frozen=True)
class TrainingPlotHistory:
    window: int = 100
    episodes: tuple[int, ...] = ()
    values_by_metric: Mapping[str, tuple[float, ...]] = field(default_factory=dict)

    def __post_init__(self) -> None:
        object.__setattr__(self, "window", max(1, self.window))

    def should_record(
        self,
        episode: int,
        converged: bool = False,
        reached_episode_limit: bool = False,
    ) -> bool:
        return should_plot_frame(episode, converged, reached_episode_limit)

    def record(
        self,
        episode: int,
        metric_values: Mapping[str, float],
    ) -> "TrainingPlotHistory":
        values_by_metric = dict(self.values_by_metric)
        for metric_name, value in metric_values.items():
            values_by_metric[metric_name] = (
                *values_by_metric.get(metric_name, ()),
                float(value),
            )

        return type(self)(
            window=self.window,
            episodes=(*self.episodes, int(episode)),
            values_by_metric=values_by_metric,
        )

    def episodes_for_plot(self) -> list[int]:
        return list(self.episodes)

    def metric_values(
        self, metric_name: str, enabled: bool = True
    ) -> list[float] | None:
        if not enabled:
            return None
        return list(self.values_by_metric[metric_name])


def window_mean(values: list[float], window: int) -> float:
    return float(np.mean(values[-window:]))


def publish_public_api(
    package_name: str,
    namespace: Mapping[str, object],
    names: tuple[str, ...],
) -> None:
    package = sys.modules.get(package_name)
    if package is None:
        return
    for name in names:
        setattr(package, name, namespace[name])
