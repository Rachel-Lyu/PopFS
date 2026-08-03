"""Downstream students (Ridge / trees / HGB) and cached subset-loss evaluation.

The "student" is a small downstream model fit to the *subset* of features
under consideration, used both:

  * during selection, to score candidate subsets on the validation split
    (``loss_for_subset``); and
  * during final evaluation, to report test-set MSE / cross-entropy.

Regression uses squared error. Classification uses log loss on predicted
probabilities in [eps, 1-eps].
"""
from __future__ import annotations

from typing import Any, Dict, Optional, Sequence, Tuple

import numpy as np
from sklearn.ensemble import (
    ExtraTreesClassifier,
    ExtraTreesRegressor,
    HistGradientBoostingClassifier,
    HistGradientBoostingRegressor,
    RandomForestClassifier,
    RandomForestRegressor,
)
from sklearn.linear_model import LogisticRegression, Ridge

from ._utils import EPS
from ._types import Population


_LOSS_CACHE: Dict[Tuple[Any, ...], float] = {}


def _clip_prob(p: np.ndarray, eps: float = 1e-6) -> np.ndarray:
    return np.clip(np.asarray(p, dtype=float), eps, 1.0 - eps)


def _make_student(kind: str, alpha: float, seed: int, classification: bool):
    """Instantiate a student model. ``alpha`` is only used by Ridge (L2 strength)."""
    kind = kind.lower()
    if classification:
        if kind == "ridge":
            # Logistic regression with L2 = 1/alpha (larger alpha -> more regularization).
            # penalty defaults to L2 in sklearn; setting it explicitly triggers
            # a deprecation warning in sklearn>=1.8.
            C = 1.0 / max(float(alpha), EPS)
            return LogisticRegression(C=C, solver="lbfgs", max_iter=500)
        if kind == "hgb":
            return HistGradientBoostingClassifier(max_iter=80, max_leaf_nodes=31, random_state=seed)
        if kind == "rf":
            return RandomForestClassifier(
                n_estimators=80, max_depth=8, min_samples_leaf=3, n_jobs=-1, random_state=seed,
            )
        if kind == "extratrees":
            return ExtraTreesClassifier(
                n_estimators=96, max_depth=10, min_samples_leaf=2, n_jobs=-1, random_state=seed,
            )
        raise ValueError(f"Unknown classification student: {kind!r}")

    if kind == "ridge":
        return Ridge(alpha=alpha, fit_intercept=True)
    if kind == "hgb":
        return HistGradientBoostingRegressor(max_iter=80, max_leaf_nodes=31, random_state=seed)
    if kind == "rf":
        return RandomForestRegressor(
            n_estimators=80, max_depth=8, min_samples_leaf=3, n_jobs=-1, random_state=seed,
        )
    if kind == "extratrees":
        return ExtraTreesRegressor(
            n_estimators=96, max_depth=10, min_samples_leaf=2, n_jobs=-1, random_state=seed,
        )
    raise ValueError(f"Unknown regression student: {kind!r}")


def fit_predict_student(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_eval: np.ndarray,
    alpha: float = 1.0,
    kind: str = "ridge",
    seed: int = 0,
    classification: bool = False,
) -> np.ndarray:
    """Fit a student on (X_train, y_train) and predict on X_eval.

    Regression: returns real-valued predictions.
    Classification: returns predicted probabilities for the positive class.

    If ``X_train`` has zero columns, returns the constant baseline
    (mean(y_train) for regression, mean-prob for classification).
    """
    if X_train.shape[1] == 0:
        if classification:
            base = float(np.clip(np.mean(y_train), 1e-6, 1.0 - 1e-6))
            return np.full(X_eval.shape[0], base, dtype=float)
        return np.full(X_eval.shape[0], float(np.mean(y_train)), dtype=float)

    model = _make_student(kind, alpha=alpha, seed=seed, classification=classification)
    model.fit(X_train, y_train)
    if classification:
        proba = model.predict_proba(X_eval)
        # Positive class column
        return _clip_prob(proba[:, 1])
    return np.asarray(model.predict(X_eval), dtype=float)


def _target_values(pop: Population, split: str, target: str) -> np.ndarray:
    """Return the target vector for ``pop`` on the requested split ('train'/'val'/'test').

    ``target`` is 'teacher' (denoised prediction from a full-feature teacher) or
    'label' (raw supervised target).
    """
    target = target.lower()
    if target == "teacher":
        arr = pop.teacher_val if split == "val" else pop.teacher_test if split == "test" else pop.teacher_train
    elif target == "label":
        arr = pop.y_val if split == "val" else pop.y_test if split == "test" else pop.y_train
    else:
        raise ValueError(f"target must be 'teacher' or 'label', got {target!r}")
    if arr is None:
        raise RuntimeError(f"Missing {target} values for split={split}")
    return np.asarray(arr, dtype=float)


def _binary_loss(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Log loss when y_pred is a probability, MSE when y_pred is real-valued."""
    y_pred = np.asarray(y_pred, dtype=float)
    y_true = np.asarray(y_true, dtype=float)
    if np.all((y_pred >= 0) & (y_pred <= 1)):
        p = _clip_prob(y_pred)
        return float(-np.mean(y_true * np.log(p) + (1 - y_true) * np.log(1 - p)))
    return float(np.mean((y_true - y_pred) ** 2))


def loss_for_subset(
    pop: Population,
    S: Sequence[int],
    alpha: float,
    split: str = "val",
    target: str = "teacher",
    student_kind: str = "ridge",
    seed: int = 0,
) -> float:
    """Fit + evaluate a student on ``pop`` restricted to features ``S``.

    Uses a module-level cache keyed on (pop.name, subset, alpha, split, target,
    kind, seed). The cache is cleared by :func:`clear_loss_cache`.

    For teacher targets, the loss is always squared error (teachers are
    regression proxies). For label targets, the loss adapts to the population's
    task type (log loss for classification, MSE for regression).
    """
    S_key = tuple(sorted(int(j) for j in S))
    key = (pop.name, S_key, float(alpha), split, target, student_kind, int(seed))
    if key in _LOSS_CACHE:
        return _LOSS_CACHE[key]

    y_train = _target_values(pop, "train", target)
    y_eval = _target_values(pop, split, target)
    X_train_sub = pop.X_train[:, S_key]
    X_eval_sub = (
        pop.X_val[:, S_key] if split == "val"
        else pop.X_test[:, S_key] if split == "test"
        else pop.X_train[:, S_key]
    )
    classification = (pop.task == "classification") and (target == "label")
    pred = fit_predict_student(
        X_train_sub, y_train, X_eval_sub,
        alpha=alpha, kind=student_kind, seed=seed, classification=classification,
    )
    if target == "teacher":
        val = float(np.mean((y_eval - pred) ** 2))
    else:
        val = _binary_loss(y_eval, pred)
    _LOSS_CACHE[key] = val
    return val


def clear_loss_cache() -> None:
    """Empty the per-subset loss cache. Called by each selector's ``fit``."""
    _LOSS_CACHE.clear()
