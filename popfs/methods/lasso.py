"""Pooled Lasso / L1-logistic baseline.

Fits an L1-regularized model to the pooled (all populations concatenated)
training data and keeps the top-k features by coefficient magnitude. Adapts
to the task type of the populations:

  * regression -> :class:`sklearn.linear_model.Lasso`
  * classification (binary) -> :class:`sklearn.linear_model.LogisticRegression`
    with L1 penalty (saga solver)

Populations must share a task type; mixing regression + classification is
not supported by this baseline.
"""
from __future__ import annotations

import warnings
from typing import List, Optional, Sequence

import numpy as np
from sklearn.linear_model import Lasso as _SklearnLasso
from sklearn.linear_model import LogisticRegression

from .._types import Population, SelectionResult
from .._utils import topk_indices, EPS


class Lasso:
    """Pooled Lasso baseline for feature selection across populations.

    Parameters
    ----------
    k : int
    alpha : float, default 1e-3
        Regression: L1 penalty for ``sklearn.linear_model.Lasso``.
        Classification: ``C = 1 / alpha`` for :class:`LogisticRegression(penalty='l1')`.
    max_iter : int, default 10000
    tol : float, default 1e-4
    seed : int, default 0
    """

    def __init__(
        self,
        k: int,
        *,
        alpha: float = 1e-3,
        max_iter: int = 10000,
        tol: float = 1e-4,
        seed: int = 0,
    ) -> None:
        if k <= 0:
            raise ValueError(f"k must be positive; got {k!r}")
        self.k = int(k)
        self.alpha = float(alpha)
        self.max_iter = int(max_iter)
        self.tol = float(tol)
        self.seed = int(seed)

        self.selected_indices_: Optional[List[int]] = None
        self.selected_features_: Optional[List[str]] = None
        self.result_: Optional[SelectionResult] = None

    def fit(
        self,
        populations: List[Population],
        feature_names: Optional[Sequence[str]] = None,
    ) -> SelectionResult:
        if not populations:
            raise ValueError("populations must be non-empty.")
        tasks = {pop.task for pop in populations}
        if len(tasks) != 1:
            raise ValueError(
                f"Lasso baseline requires all populations to share a task type; "
                f"got {sorted(tasks)}."
            )
        task = tasks.pop()
        p = populations[0].X_train.shape[1]
        if self.k > p:
            raise ValueError(f"k={self.k} exceeds feature count p={p}.")

        X_all = np.vstack([pop.X_train for pop in populations])
        y_all = np.concatenate([pop.y_train for pop in populations])

        if task == "regression":
            model = _SklearnLasso(
                alpha=self.alpha,
                fit_intercept=True,
                max_iter=self.max_iter,
                tol=self.tol,
                random_state=self.seed,
            )
            model.fit(X_all, y_all)
            coef = np.asarray(model.coef_, dtype=float)
            # Degenerate all-zero case: fall back to marginal absolute correlation.
            if not np.any(np.abs(coef) > 0):
                y0 = y_all - np.mean(y_all)
                coef = np.asarray(X_all.T @ y0 / max(1, X_all.shape[0]), dtype=float)
            scores = np.abs(coef)
        else:
            # L1-logistic. C = 1/alpha so 'alpha' has the usual "stronger = smaller coef" sense.
            C = 1.0 / max(float(self.alpha), EPS)
            with warnings.catch_warnings():
                # sklearn >=1.8 deprecates penalty= in favor of l1_ratio=; the
                # deprecated API still yields identical L1 behavior, so silence
                # the deprecation for a clean user experience across versions.
                warnings.filterwarnings(
                    "ignore",
                    category=FutureWarning,
                    module="sklearn.linear_model._logistic",
                )
                warnings.filterwarnings(
                    "ignore",
                    category=UserWarning,
                    module="sklearn.linear_model._logistic",
                )
                model = LogisticRegression(
                    penalty="l1",
                    C=C,
                    solver="saga",
                    max_iter=self.max_iter,
                    tol=self.tol,
                    random_state=self.seed,
                    fit_intercept=True,
                )
                model.fit(X_all, y_all)
            coef = np.asarray(model.coef_, dtype=float).ravel()
            if not np.any(np.abs(coef) > 0):
                # Fallback: signed marginal
                y0 = y_all - np.mean(y_all)
                coef = np.asarray(X_all.T @ y0 / max(1, X_all.shape[0]), dtype=float)
            scores = np.abs(coef)

        S = topk_indices(scores, self.k, largest=True).tolist()
        S = [int(j) for j in S]
        names = (
            [feature_names[j] if j < len(feature_names) else str(j) for j in S]
            if feature_names is not None else [str(j) for j in S]
        )
        result = SelectionResult(
            selected_indices=S,
            selected_features=names,
            method="Lasso",
            history=[],
            diagnostics={
                "alpha": self.alpha,
                "task": task,
                "nonzero_count": int(np.sum(np.abs(coef) > 0)),
            },
        )
        self.selected_indices_ = S
        self.selected_features_ = names
        self.result_ = result
        return result
