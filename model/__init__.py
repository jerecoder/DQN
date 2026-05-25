from importlib import import_module

from .dqn import (
    Buffer,
    DQN,
    DQNAgent,
    DQNLearning,
    evaluate_dqn,
)
from .tabular import (
    QLearner,
    QLearning,
    QLearningWithPlots,
    compare_hyperparams,
    evaluate,
)

__all__ = [
    "Buffer",
    "DQN",
    "DQNAgent",
    "DQNLearning",
    "evaluate_dqn",
    "QLearner",
    "QLearning",
    "QLearningWithPlots",
    "compare_hyperparams",
    "evaluate",
]

_EXPORT_MODULES = {
    "Buffer": ".dqn",
    "DQN": ".dqn",
    "DQNAgent": ".dqn",
    "DQNLearning": ".dqn",
    "evaluate_dqn": ".dqn",
    "QLearner": ".tabular",
    "QLearning": ".tabular",
    "QLearningWithPlots": ".tabular",
    "compare_hyperparams": ".tabular",
    "evaluate": ".tabular",
}


def __getattr__(name: str):
    module_name = _EXPORT_MODULES.get(name)
    if module_name is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    value = getattr(import_module(module_name, __name__), name)
    globals()[name] = value
    return value
