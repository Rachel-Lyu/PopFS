"""Multi-population screening: Sure-Independence Screening (SIS) + multitask group-lasso.

SIS scores each feature by the *shared* squared correlation with the teacher
signal across populations. The top ``p0`` features form a candidate pool, on
which we run a row-sparse multitask squared-loss group-lasso to promote
features that predict the teacher jointly across populations. The final
ranking is by the row-norm of the fitted coefficient matrix.

The output is a full-feature ranking (length p), a full-feature row-norm
array (length p), and a small diagnostics dict.
"""
from __future__ import annotations

from typing import Any, Dict, List, Sequence, Tuple

import numpy as np

from ._utils import EPS, topk_indices
from ._types import Population


def sis_scores(pops: List[Population]) -> np.ndarray:
    """Sure-Independence Screening scores across populations.

    For each population, compute the mean-centered inner product between each
    feature and the (centered) teacher target, square it, and average across
    populations with equal weights. Returns the square root so scores are on
    the same scale as feature-target correlations.

    Requires that ``teacher_train`` is populated on every Population.
    """
    p = pops[0].X_train.shape[1]
    scores = np.zeros(p, dtype=float)
    r = len(pops)
    rho = np.ones(r) / r
    for weight, pop in zip(rho, pops):
        if pop.teacher_train is None:
            raise RuntimeError(
                f"Population '{pop.name}' has no teacher_train; "
                f"call fit_population_teachers first."
            )
        t = np.asarray(pop.teacher_train, dtype=float)
        tc = t - np.mean(t)
        Xc = pop.X_train - np.mean(pop.X_train, axis=0, keepdims=True)
        g = Xc.T @ tc / max(1, len(tc))
        scores += weight * g ** 2
    return np.sqrt(np.maximum(scores, 0.0))


def multitask_group_lasso_screen(
    pops: List[Population],
    candidates: np.ndarray,
    lam: float = 0.05,
    n_iter: int = 300,
    tol: float = 1e-5,
) -> Tuple[np.ndarray, np.ndarray, Dict[str, Any]]:
    """Row-sparse multitask group-lasso on teacher targets over ``candidates``.

    Fits

    .. math::
       \\min_B \\; \\sum_i \\rho_i \\frac{1}{2 n_i} \\| X_i B_i - t_i \\|^2
              + \\lambda \\sum_j \\| B_{j,:} \\|_2

    with proximal gradient (block-soft-thresholding). Row-sparsity encourages
    a *shared support* across populations.

    Parameters
    ----------
    pops : list[Population]
    candidates : ndarray of shape (d0,)
        Column indices restricting the design to a candidate pool (typically
        the top-p0 by SIS).
    lam : float
        L1/L2 group penalty strength.
    n_iter, tol : int, float
        Optimization budget and tolerance.

    Returns
    -------
    ranking : ndarray of shape (p,)
        Full-feature ranking (descending by row-norm; non-candidates get zero).
    full_norms : ndarray of shape (p,)
        Row-norms embedded back onto the full feature space.
    diagnostics : dict
    """
    p = pops[0].X_train.shape[1]
    C = np.asarray(candidates, dtype=int)
    d0 = len(C)
    r = len(pops)
    rho = np.ones(r) / r
    Xs, ts, lips = [], [], []
    for pop in pops:
        if pop.teacher_train is None:
            raise RuntimeError(
                f"Population '{pop.name}' has no teacher_train; "
                f"call fit_population_teachers first."
            )
        X = pop.X_train[:, C]
        X = X - np.mean(X, axis=0, keepdims=True)
        t = np.asarray(pop.teacher_train, dtype=float)
        t = t - np.mean(t)
        Xs.append(X)
        ts.append(t)
        try:
            s0 = np.linalg.svd(X, compute_uv=False)[0]
            lips.append((s0 ** 2) / max(1, X.shape[0]))
        except Exception:
            lips.append(np.linalg.norm(X, ord="fro") ** 2 / max(1, X.shape[0]))
    L = float(np.max(np.asarray(lips) * rho)) + EPS
    step = 1.0 / L
    B = np.zeros((d0, r), dtype=float)
    last_obj = np.inf
    history: List[float] = []

    for it in range(n_iter):
        G = np.zeros_like(B)
        loss = 0.0
        for i, (X, t) in enumerate(zip(Xs, ts)):
            resid = X @ B[:, i] - t
            loss += rho[i] * 0.5 * float(np.mean(resid ** 2))
            G[:, i] = rho[i] * (X.T @ resid) / max(1, X.shape[0])
        Z = B - step * G
        row_norm = np.linalg.norm(Z, axis=1)
        shrink = np.maximum(0.0, 1.0 - step * lam / (row_norm + EPS))
        B = Z * shrink[:, None]
        penalty = lam * float(np.sum(np.linalg.norm(B, axis=1)))
        obj = loss + penalty
        history.append(obj)
        if it > 5 and abs(last_obj - obj) <= tol * max(1.0, abs(last_obj)):
            break
        last_obj = obj

    row_norm_sub = np.linalg.norm(B, axis=1)
    full_norms = np.zeros(p)
    full_norms[C] = row_norm_sub
    ranking = np.argsort(-full_norms).astype(int)
    diag = {
        "iterations": it + 1,
        "final_objective": float(history[-1]) if history else float("nan"),
        "lambda": lam,
        "step": step,
    }
    return ranking, full_norms, diag


def run_sis_multitask_lasso(
    pops: List[Population],
    p0: int,
    d_screen: int,
    lam: float = 0.05,
    n_iter: int = 300,
    tol: float = 1e-5,
) -> Tuple[np.ndarray, np.ndarray, Dict[str, Any]]:
    """Two-stage screener: SIS filter to ``p0`` candidates, then MTLasso ranking.

    Returns
    -------
    ranking : ndarray of shape (p,)
        Full-feature ranking. The top ``d_screen`` entries form the pool for
        downstream greedy refinement.
    full_norms : ndarray of shape (p,)
    diagnostics : dict
    """
    p = pops[0].X_train.shape[1]
    p0 = min(int(p0), p)
    d_screen = min(int(d_screen), p)
    sis = sis_scores(pops)
    C0 = topk_indices(sis, p0, largest=True)
    ranking, norms, diag = multitask_group_lasso_screen(
        pops, C0, lam=lam, n_iter=n_iter, tol=tol,
    )
    diag.update({
        "p": p,
        "p0": int(p0),
        "d_screen": int(d_screen),
        "sis_top_k": C0[: min(20, len(C0))].tolist(),
        "mtlasso_top_d": ranking[:d_screen].tolist(),
    })
    return ranking, norms, diag
