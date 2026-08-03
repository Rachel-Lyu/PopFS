"""Full-feature teacher models per population.

Each population gets its own teacher fit on the full feature matrix; the
teacher's predictions on train/val/test are stored on the Population and are
used as denoised targets during selection. This isolates "signal quality"
from "how many features you keep".
"""
from __future__ import annotations

from typing import List

import numpy as np
from sklearn.ensemble import (
    ExtraTreesClassifier,
    ExtraTreesRegressor,
    HistGradientBoostingClassifier,
    HistGradientBoostingRegressor,
    RandomForestClassifier,
    RandomForestRegressor,
)
from sklearn.linear_model import LogisticRegression, RidgeCV

from ._types import Population


def _make_teacher(kind: str, seed: int, classification: bool):
    kind = kind.lower()
    if classification:
        if kind == "ridge":
            # LR at moderate L2 regularization (L2 is the sklearn default).
            return LogisticRegression(C=1.0, solver="lbfgs", max_iter=500)
        if kind == "rf":
            return RandomForestClassifier(
                n_estimators=40, max_depth=8, min_samples_leaf=3, n_jobs=-1, random_state=seed,
            )
        if kind == "extratrees":
            return ExtraTreesClassifier(
                n_estimators=64, max_depth=10, min_samples_leaf=2, n_jobs=-1, random_state=seed,
            )
        if kind == "hgb":
            return HistGradientBoostingClassifier(max_iter=80, max_leaf_nodes=31, random_state=seed)
        raise ValueError(f"Unknown classification teacher: {kind!r}")

    if kind == "ridge":
        return RidgeCV(alphas=np.logspace(-3, 3, 9))
    if kind == "rf":
        return RandomForestRegressor(
            n_estimators=40, max_depth=8, min_samples_leaf=3, n_jobs=-1, random_state=seed,
        )
    if kind == "extratrees":
        return ExtraTreesRegressor(
            n_estimators=64, max_depth=10, min_samples_leaf=2, n_jobs=-1, random_state=seed,
        )
    if kind == "hgb":
        return HistGradientBoostingRegressor(max_iter=80, max_leaf_nodes=31, random_state=seed)
    raise ValueError(f"Unknown regression teacher: {kind!r}")


def _predict_teacher(model, X: np.ndarray, classification: bool) -> np.ndarray:
    """Return real-valued teacher signal: probability for classification, prediction for regression."""
    if classification:
        proba = model.predict_proba(X)
        return np.asarray(proba[:, 1], dtype=float)
    return np.asarray(model.predict(X), dtype=float)


def fit_population_teachers(pops: List[Population], teacher_kind: str, seed: int) -> None:
    """Fit a full-feature teacher on each population and write its predictions.

    Populates ``teacher_train``, ``teacher_val``, and ``teacher_test`` in place
    on every :class:`Population` in ``pops``.
    """
    for i, pop in enumerate(pops):
        classification = pop.task == "classification"
        model = _make_teacher(teacher_kind, seed=seed + i, classification=classification)
        model.fit(pop.X_train, pop.y_train)
        pop.teacher_train = _predict_teacher(model, pop.X_train, classification)
        pop.teacher_val = _predict_teacher(model, pop.X_val, classification)
        pop.teacher_test = _predict_teacher(model, pop.X_test, classification)
