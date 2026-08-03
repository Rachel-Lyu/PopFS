"""Pooled XGBoost / ExtraTrees feature-importance baseline.

Fits a boosted-tree (or ExtraTrees fallback) on the pooled training data and
returns the top-k features by mean-decrease-in-impurity / gain importance.

If ``xgboost`` is installed we use it; otherwise we transparently fall back
to :class:`sklearn.ensemble.ExtraTreesRegressor` /
:class:`sklearn.ensemble.ExtraTreesClassifier`.
"""
from __future__ import annotations

from typing import List, Optional, Sequence

import numpy as np
from sklearn.ensemble import ExtraTreesClassifier, ExtraTreesRegressor

from .._types import Population, SelectionResult
from .._utils import topk_indices, EPS


def _try_import_xgboost():
    try:
        import xgboost as xgb  # type: ignore
        return xgb
    except Exception:
        return None


class XGBoost:
    """Pooled tree-importance baseline for feature selection across populations.

    Parameters
    ----------
    k : int
    n_estimators : int, default 200
    max_depth : int, default 6
    learning_rate : float, default 0.05
        Boosting learning rate (ignored by ExtraTrees fallback).
    subsample : float, default 0.9
    colsample_bytree : float, default 0.9
    reg_lambda : float, default 1.0
    seed : int, default 0
    force_extra_trees : bool, default False
        If True, skip XGBoost detection and always use ExtraTrees. Useful for
        deterministic reproducibility across environments.
    """

    def __init__(
        self,
        k: int,
        *,
        n_estimators: int = 200,
        max_depth: int = 6,
        learning_rate: float = 0.05,
        subsample: float = 0.9,
        colsample_bytree: float = 0.9,
        reg_lambda: float = 1.0,
        seed: int = 0,
        force_extra_trees: bool = False,
    ) -> None:
        if k <= 0:
            raise ValueError(f"k must be positive; got {k!r}")
        self.k = int(k)
        self.n_estimators = int(n_estimators)
        self.max_depth = int(max_depth)
        self.learning_rate = float(learning_rate)
        self.subsample = float(subsample)
        self.colsample_bytree = float(colsample_bytree)
        self.reg_lambda = float(reg_lambda)
        self.seed = int(seed)
        self.force_extra_trees = bool(force_extra_trees)

        self.selected_indices_: Optional[List[int]] = None
        self.selected_features_: Optional[List[str]] = None
        self.result_: Optional[SelectionResult] = None

    def _fit_importance(self, X: np.ndarray, y: np.ndarray, classification: bool) -> np.ndarray:
        xgb = None if self.force_extra_trees else _try_import_xgboost()
        used = "extratrees"
        if xgb is not None:
            try:
                if classification:
                    model = xgb.XGBClassifier(
                        objective="binary:logistic",
                        n_estimators=self.n_estimators,
                        max_depth=self.max_depth,
                        learning_rate=self.learning_rate,
                        subsample=self.subsample,
                        colsample_bytree=self.colsample_bytree,
                        reg_lambda=self.reg_lambda,
                        n_jobs=-1,
                        random_state=self.seed,
                        verbosity=0,
                        eval_metric="logloss",
                    )
                else:
                    model = xgb.XGBRegressor(
                        objective="reg:squarederror",
                        n_estimators=self.n_estimators,
                        max_depth=self.max_depth,
                        learning_rate=self.learning_rate,
                        subsample=self.subsample,
                        colsample_bytree=self.colsample_bytree,
                        reg_lambda=self.reg_lambda,
                        n_jobs=-1,
                        random_state=self.seed,
                        verbosity=0,
                    )
                model.fit(X, y)
                imp = np.asarray(model.feature_importances_, dtype=float)
                used = "xgboost"
            except Exception:
                imp = None
        else:
            imp = None
        if imp is None:
            if classification:
                model = ExtraTreesClassifier(
                    n_estimators=max(self.n_estimators, 128),
                    max_depth=self.max_depth,
                    min_samples_leaf=2,
                    n_jobs=-1,
                    random_state=self.seed,
                )
            else:
                model = ExtraTreesRegressor(
                    n_estimators=max(self.n_estimators, 128),
                    max_depth=self.max_depth,
                    min_samples_leaf=2,
                    n_jobs=-1,
                    random_state=self.seed,
                )
            model.fit(X, y)
            imp = np.asarray(model.feature_importances_, dtype=float)
        if not np.all(np.isfinite(imp)) or float(np.sum(imp)) <= 0:
            imp = np.ones(X.shape[1], dtype=float)
        imp = imp / max(float(np.sum(imp)), EPS)
        self._used_ = used  # for diagnostics
        return imp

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
                f"XGBoost baseline requires all populations to share a task type; "
                f"got {sorted(tasks)}."
            )
        task = tasks.pop()
        p = populations[0].X_train.shape[1]
        if self.k > p:
            raise ValueError(f"k={self.k} exceeds feature count p={p}.")

        X_all = np.vstack([pop.X_train for pop in populations])
        y_all = np.concatenate([pop.y_train for pop in populations])
        imp = self._fit_importance(X_all, y_all, classification=(task == "classification"))
        S = topk_indices(imp, self.k, largest=True).tolist()
        S = [int(j) for j in S]
        names = (
            [feature_names[j] if j < len(feature_names) else str(j) for j in S]
            if feature_names is not None else [str(j) for j in S]
        )
        result = SelectionResult(
            selected_indices=S,
            selected_features=names,
            method="XGBoost",
            history=[],
            diagnostics={"backend": getattr(self, "_used_", "unknown"), "task": task},
        )
        self.selected_indices_ = S
        self.selected_features_ = names
        self.result_ = result
        return result
