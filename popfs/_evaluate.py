"""Method-agnostic evaluation of a selected feature subset.

Given a subset ``selected_indices`` and a list of populations, fit a downstream
student per population on both the teacher and the label target, then compute:

  * per-population MSE (teacher) and log-loss / MSE (label);
  * per-population utility = empty_loss - subset_loss (floored above zero);
  * summary statistics: mean, max (worst), and power-welfare aggregates.

The result is symmetric across methods: identical hyperparameters are used
regardless of who picked the subset.
"""
from __future__ import annotations

from typing import List, Optional, Sequence

import numpy as np

from ._welfare import power_welfare
from ._student import fit_predict_student, _clip_prob
from ._types import EvaluationResult, Population


def _regression_mse(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    return float(np.mean((np.asarray(y_true, dtype=float) - np.asarray(y_pred, dtype=float)) ** 2))


def _classification_logloss(y_true: np.ndarray, y_pred_proba: np.ndarray) -> float:
    p = _clip_prob(y_pred_proba)
    y = np.asarray(y_true, dtype=float)
    return float(-np.mean(y * np.log(p) + (1.0 - y) * np.log(1.0 - p)))


def evaluate(
    selected_indices: Sequence[int],
    populations: List[Population],
    welfare_alpha: float = 1.0,
    eval_student: str = "ridge",
    ridge_alpha: float = 1.0,
    seed: int = 0,
    feature_names: Optional[Sequence[str]] = None,
    method: str = "unknown",
) -> EvaluationResult:
    """Fit a fresh student on the selected features and report per-population + summary metrics.

    Parameters
    ----------
    selected_indices : sequence of int
        Feature indices to evaluate. Duplicates are silently deduplicated,
        preserving order.
    populations : list[Population]
        Populations, with teachers already fitted (call
        :func:`popfs._teachers.fit_population_teachers` first if not).
    welfare_alpha : float, default 1.0
        Alpha for the power-welfare aggregate on utilities.
    eval_student : {'ridge', 'hgb', 'rf', 'extratrees'}
        Downstream student used for both teacher and label evaluation.
    ridge_alpha : float
        L2 strength for the Ridge student.
    seed : int
    feature_names : sequence of str, optional
        Feature names to attach to the summary. If omitted, string indices are used.
    method : str
        Free-form method label for the ``method`` field of the output.

    Returns
    -------
    EvaluationResult
    """
    S = list(dict.fromkeys(int(j) for j in selected_indices))
    if not populations:
        raise ValueError("populations must be non-empty.")
    per_pop = []
    teacher_empty_losses, teacher_losses = [], []
    label_empty_losses, label_losses = [], []

    for pop in populations:
        if pop.teacher_train is None:
            raise RuntimeError(
                f"Population '{pop.name}' has no teacher predictions; "
                f"call fit_population_teachers before evaluate()."
            )
        classification = pop.task == "classification"

        # Teacher evaluation is always regression (teacher signal is real-valued).
        pred_teacher = fit_predict_student(
            pop.X_train[:, S], pop.teacher_train, pop.X_test[:, S],
            alpha=ridge_alpha, kind=eval_student, seed=seed, classification=False,
        )
        teacher_empty = np.full_like(pop.teacher_test, float(np.mean(pop.teacher_train)))
        t_loss = float(np.mean((pop.teacher_test - pred_teacher) ** 2))
        t_empty = float(np.mean((pop.teacher_test - teacher_empty) ** 2))
        teacher_empty_losses.append(t_empty)
        teacher_losses.append(t_loss)

        # Label evaluation matches the task.
        pred_y = fit_predict_student(
            pop.X_train[:, S], pop.y_train, pop.X_test[:, S],
            alpha=ridge_alpha, kind=eval_student, seed=seed, classification=classification,
        )
        if classification:
            base_p = float(np.clip(np.mean(pop.y_train), 1e-6, 1 - 1e-6))
            pred_y_empty = np.full_like(pop.y_test, base_p, dtype=float)
            y_loss = _classification_logloss(pop.y_test, pred_y)
            y_empty = _classification_logloss(pop.y_test, pred_y_empty)
        else:
            pred_y_empty = np.full_like(pop.y_test, float(np.mean(pop.y_train)))
            y_loss = _regression_mse(pop.y_test, pred_y)
            y_empty = _regression_mse(pop.y_test, pred_y_empty)
        label_empty_losses.append(y_empty)
        label_losses.append(y_loss)

        per_pop.append({
            "method": method,
            "pop_id": pop.name,
            "task": pop.task,
            "num_selected": len(S),
            "teacher_mse": t_loss,
            "teacher_empty_mse": t_empty,
            "teacher_utility": t_empty - t_loss,
            "label_loss": y_loss,
            "label_empty_loss": y_empty,
            "label_utility": y_empty - y_loss,
        })

    teacher_empty = np.asarray(teacher_empty_losses)
    teacher_loss = np.asarray(teacher_losses)
    label_empty = np.asarray(label_empty_losses)
    label_loss = np.asarray(label_losses)
    teacher_util = np.maximum(teacher_empty - teacher_loss + 1e-6, 1e-6)
    label_util = np.maximum(label_empty - label_loss + 1e-6, 1e-6)

    summary = {
        "method": method,
        "selected_indices": S,
        "selected_features": (
            [feature_names[j] if j < len(feature_names) else str(j) for j in S]
            if feature_names is not None else [str(j) for j in S]
        ),
        "avg_teacher_mse": float(np.mean(teacher_loss)),
        "worst_teacher_mse": float(np.max(teacher_loss)),
        "avg_teacher_utility": float(np.mean(teacher_util)),
        "min_teacher_utility": float(np.min(teacher_util)),
        "teacher_power_welfare": power_welfare(teacher_util, alpha=welfare_alpha),
        "avg_label_loss": float(np.mean(label_loss)),
        "worst_label_loss": float(np.max(label_loss)),
        "avg_label_utility": float(np.mean(label_util)),
        "min_label_utility": float(np.min(label_util)),
        "label_power_welfare": power_welfare(label_util, alpha=welfare_alpha),
    }
    return EvaluationResult(summary=summary, per_population=per_pop)
