"""PopFS: population-aware welfare-aware feature selection.

Public API
----------
Users interact with four selector classes (all share the same ``.fit(populations)``
signature), the :class:`Population` input dataclass, and the :func:`evaluate`
function for method-agnostic scoring.

Basic usage::

    from popfs import Population, PopFS, evaluate

    populations = [
        Population(X_train, X_val, X_test, y_train, y_val, y_test,
                   name="P0", task="regression"),
        ...,
    ]

    selector = PopFS(k=6, welfare_alpha=1.0, seed=0)
    result = selector.fit(populations)
    print(result.selected_indices)

    scores = evaluate(result.selected_indices, populations)
    print(scores.summary)
"""
from ._types import Population, SelectionResult, EvaluationResult
from ._evaluate import evaluate
from ._welfare import power_welfare, power_welfare_gain
from ._teachers import fit_population_teachers
from .methods import PopFS, PopFSScreen, Lasso, XGBoost

__version__ = "0.1.0"

__all__ = [
    "__version__",
    # Data / result dataclasses
    "Population",
    "SelectionResult",
    "EvaluationResult",
    # Selector classes
    "PopFS",
    "PopFSScreen",
    "Lasso",
    "XGBoost",
    # Free functions
    "evaluate",
    "power_welfare",
    "power_welfare_gain",
    "fit_population_teachers",
]
