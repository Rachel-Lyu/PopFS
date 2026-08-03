"""Public dataclasses describing populations and selection outputs."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Literal, Optional, Sequence

import numpy as np


Task = Literal["regression", "classification"]


@dataclass
class Population:
    """One subpopulation with train / val / test arrays.

    A PopFS selector expects a list of these — one per subpopulation. The
    population membership is *given* (a domain choice by the user); PopFS does
    not discover populations on its own.

    All arrays should share the same feature ordering across populations.
    Continuous features are standardized inside the selector by default.

    Parameters
    ----------
    X_train, X_val, X_test : ndarray of shape (n_split, p)
        Feature matrices.
    y_train, y_val, y_test : ndarray of shape (n_split,)
        Targets. For ``task="regression"`` these are continuous; for
        ``task="classification"`` these are binary in {0, 1}.
    name : str
        Human-readable identifier for this population (e.g. ``"female"``,
        ``"state=CA"``).
    task : {"regression", "classification"}
        Downstream task type. Determines student/teacher families used
        internally.

    Notes
    -----
    - The ``y_mean`` and ``y_std`` fields are populated by the selector after
      standardization for regression tasks and can be used to invert the scale
      of predictions. They are not required from the caller.
    - The ``teacher_*`` fields are filled in by the selector's teacher-fitting
      step and should be treated as internal state.
    """

    X_train: np.ndarray
    X_val: np.ndarray
    X_test: np.ndarray
    y_train: np.ndarray
    y_val: np.ndarray
    y_test: np.ndarray
    name: str = "pop"
    task: Task = "regression"
    # Populated by the selector; not user-provided.
    y_mean: float = 0.0
    y_std: float = 1.0
    teacher_train: Optional[np.ndarray] = None
    teacher_val: Optional[np.ndarray] = None
    teacher_test: Optional[np.ndarray] = None

    def __post_init__(self) -> None:
        # Light validation. Deliberately not exhaustive; heavy-handed checks
        # elsewhere obscure user error.
        arrays = {
            "X_train": self.X_train, "X_val": self.X_val, "X_test": self.X_test,
            "y_train": self.y_train, "y_val": self.y_val, "y_test": self.y_test,
        }
        for k, arr in arrays.items():
            if not isinstance(arr, np.ndarray):
                arrays[k] = np.asarray(arr)
        self.X_train = np.asarray(self.X_train)
        self.X_val = np.asarray(self.X_val)
        self.X_test = np.asarray(self.X_test)
        self.y_train = np.asarray(self.y_train).ravel()
        self.y_val = np.asarray(self.y_val).ravel()
        self.y_test = np.asarray(self.y_test).ravel()
        # Cross-array shape checks
        p = self.X_train.shape[1]
        if self.X_val.shape[1] != p or self.X_test.shape[1] != p:
            raise ValueError(
                f"[{self.name}] X_train, X_val, X_test must have the same "
                f"number of columns; got {self.X_train.shape[1]}, "
                f"{self.X_val.shape[1]}, {self.X_test.shape[1]}."
            )
        for split, X, y in (
            ("train", self.X_train, self.y_train),
            ("val", self.X_val, self.y_val),
            ("test", self.X_test, self.y_test),
        ):
            if X.shape[0] != y.shape[0]:
                raise ValueError(
                    f"[{self.name}] X_{split} and y_{split} row counts "
                    f"disagree ({X.shape[0]} vs {y.shape[0]})."
                )
        if self.task not in ("regression", "classification"):
            raise ValueError(
                f"[{self.name}] task must be 'regression' or 'classification', "
                f"got {self.task!r}."
            )
        if self.task == "classification":
            uniq = np.unique(np.concatenate([self.y_train, self.y_val, self.y_test]))
            if not set(uniq.tolist()).issubset({0, 1, 0.0, 1.0}):
                raise ValueError(
                    f"[{self.name}] classification targets must be in {{0, 1}}."
                )


@dataclass
class SelectionResult:
    """Return value of a selector's ``fit`` method.

    Attributes
    ----------
    selected_indices : list[int]
        Feature indices chosen (length k).
    selected_features : list[str]
        Feature names when available, else stringified indices.
    method : str
        Selector class name ("PopFS", "PopFSScreen", "Lasso", "XGBoost").
    history : list[dict]
        Per-step trace (used by PopFS for greedy + swap history; empty for
        one-shot methods).
    diagnostics : dict
        Selector-specific extras (e.g. screening lambdas, teacher metrics).
    """

    selected_indices: List[int]
    selected_features: List[str]
    method: str
    history: List[Dict[str, Any]] = field(default_factory=list)
    diagnostics: Dict[str, Any] = field(default_factory=dict)


@dataclass
class EvaluationResult:
    """Return value of :func:`popfs.evaluate`.

    Attributes
    ----------
    summary : dict
        Method-level metrics: ``avg_teacher_mse``, ``worst_teacher_mse``,
        ``teacher_power_welfare``, ``avg_label_mse``, ``worst_label_mse``,
        ``label_power_welfare``, and the utility variants.
    per_population : list[dict]
        One row per population with the same metric fields plus ``pop_id``.
    """

    summary: Dict[str, Any]
    per_population: List[Dict[str, Any]]
