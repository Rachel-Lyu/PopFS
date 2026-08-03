"""Welfare-aware Gauss-Newton greedy + swap refinement.

At each step we compute:

  * per-population *utility* u_i = (empty_loss_i - loss_S_i) / denom_i
    on the validation split, using the current subset S;
  * per-candidate *Gauss-Newton gain* delta u_i for adding feature j;
  * per-candidate *welfare gain* = W_alpha(u + delta u) - W_alpha(u).

We shortlist the top ``top_l`` candidates by welfare gain, then *validate*
each by refitting the downstream student on ``S + [j]`` and picking the
subset with the actual best validation welfare. This "GN shortlist + validate"
pattern is much cheaper than validating every candidate while still avoiding
GN's local-linear approximation being wrong.

The ``swap_refine`` variant does the same but with add/drop swap moves,
starting from the screening subset. This is the safer default: PopFS
initializes at the screen and swaps only when it can beat the screen on
validation welfare by ``gn_min_val_improvement``.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from ._utils import EPS
from ._welfare import power_welfare, power_welfare_gain
from ._student import fit_predict_student, loss_for_subset, _target_values
from ._types import Population


@dataclass(frozen=True)
class GreedyConfig:
    """Static configuration threaded through the greedy/swap code path.

    Users don't touch this directly; a selector fills it from its constructor.
    """

    k: int
    welfare_alpha: float
    ridge_alpha: float
    selection_objective: str  # 'teacher', 'label', or 'mixed'
    teacher_weight: float     # only used for 'mixed'
    top_l: int
    add_search: str           # 'shortlist' (default) or 'all'
    swap_iters: int
    swap_search: str          # 'shortlist' (default) or 'exhaustive'
    swap_tol: float
    selector_student: str
    seed: int
    gn_init: str              # 'screening' (default), 'empty', or 'both'
    gn_min_val_improvement: float


# ---------------------------------------------------------------------------
# Utility profiles
# ---------------------------------------------------------------------------


def utility_profile_target(
    pops: List[Population],
    S: Sequence[int],
    ridge_alpha: float,
    split: str,
    target: str,
    denom: Optional[np.ndarray] = None,
    selector_student: str = "ridge",
    seed: int = 0,
) -> np.ndarray:
    """Per-population utility = (empty_loss - loss_S) / denom, floored above zero."""
    vals: List[float] = []
    for ii, pop in enumerate(pops):
        empty_loss = loss_for_subset(
            pop, [], alpha=ridge_alpha, split=split, target=target,
            student_kind=selector_student, seed=seed + ii,
        )
        loss = loss_for_subset(
            pop, S, alpha=ridge_alpha, split=split, target=target,
            student_kind=selector_student, seed=seed + ii,
        )
        vals.append(empty_loss - loss)
    arr = np.asarray(vals, dtype=float)
    if denom is not None:
        arr = arr / np.maximum(denom, EPS)
    return np.maximum(arr + 1e-6, 1e-6)


def compute_reference_denominator(
    pops: List[Population],
    ref_features: Sequence[int],
    ridge_alpha: float,
    split: str = "val",
    target: str = "teacher",
    selector_student: str = "ridge",
    seed: int = 0,
) -> np.ndarray:
    """Per-population utility scale used to normalize gains across populations.

    Normalizes so populations where the reference subset achieves large utility
    do not dominate the welfare aggregate merely because their MSE scale is
    larger.
    """
    den: List[float] = []
    for ii, pop in enumerate(pops):
        empty_loss = loss_for_subset(
            pop, [], alpha=ridge_alpha, split=split, target=target,
            student_kind=selector_student, seed=seed + ii,
        )
        ref_loss = loss_for_subset(
            pop, ref_features, alpha=ridge_alpha, split=split, target=target,
            student_kind=selector_student, seed=seed + ii,
        )
        den.append(max(empty_loss - ref_loss, EPS))
    return np.asarray(den, dtype=float)


def combined_utility_profile(
    cfg: GreedyConfig,
    pops: List[Population],
    S: Sequence[int],
    split: str,
    denom_teacher: np.ndarray,
    denom_label: np.ndarray,
) -> np.ndarray:
    obj = cfg.selection_objective.lower()
    if obj in ("teacher", "mixed"):
        ut = utility_profile_target(
            pops, S, cfg.ridge_alpha, split, "teacher", denom_teacher,
            selector_student=cfg.selector_student, seed=cfg.seed,
        )
    if obj in ("label", "mixed"):
        ul = utility_profile_target(
            pops, S, cfg.ridge_alpha, split, "label", denom_label,
            selector_student=cfg.selector_student, seed=cfg.seed,
        )
    if obj == "teacher":
        return ut
    if obj == "label":
        return ul
    if obj == "mixed":
        beta = cfg.teacher_weight
        return beta * ut + (1.0 - beta) * ul
    raise ValueError(f"Unknown selection_objective: {cfg.selection_objective!r}")


# ---------------------------------------------------------------------------
# Gauss-Newton per-candidate gain
# ---------------------------------------------------------------------------


def gn_gain_for_pop_target(
    pop: Population,
    S: Sequence[int],
    j: int,
    ridge_alpha: float,
    target: str,
) -> float:
    """One-step Gauss-Newton (block) score for adding feature ``j``.

    Uses the current ridge student's train residual and evaluates a scalar
    Fisher-style score: ``0.5 * (X_j^T r / n)^2 / (X_j^T X_j / n + ridge_alpha)``.
    Cheap (no refit) and is used only to *shortlist* candidates; every
    shortlisted candidate is later validated exactly.
    """
    S = list(S)
    ytr = _target_values(pop, "train", target)
    pred_train = fit_predict_student(
        pop.X_train[:, S], ytr, pop.X_train[:, S],
        alpha=ridge_alpha, kind="ridge", seed=0,
        classification=False,
    )
    r = np.asarray(ytr - pred_train, dtype=float)
    x = np.asarray(pop.X_train[:, j], dtype=float)
    x = x - np.mean(x)  # intercept absorbed by ridge fit
    g = float(np.mean(x * r))
    H = float(np.mean(x * x) + ridge_alpha)
    return 0.5 * g * g / max(H, EPS)


def combined_gn_gains_for_candidate(
    cfg: GreedyConfig,
    pops: List[Population],
    S: Sequence[int],
    j: int,
    denom_teacher: np.ndarray,
    denom_label: np.ndarray,
) -> np.ndarray:
    obj = cfg.selection_objective.lower()
    if obj in ("teacher", "mixed"):
        gt = np.asarray([
            gn_gain_for_pop_target(pop, S, j, cfg.ridge_alpha, "teacher") for pop in pops
        ]) / np.maximum(denom_teacher, EPS)
    if obj in ("label", "mixed"):
        gl = np.asarray([
            gn_gain_for_pop_target(pop, S, j, cfg.ridge_alpha, "label") for pop in pops
        ]) / np.maximum(denom_label, EPS)
    if obj == "teacher":
        return gt
    if obj == "label":
        return gl
    if obj == "mixed":
        return cfg.teacher_weight * gt + (1.0 - cfg.teacher_weight) * gl
    raise ValueError(f"Unknown selection_objective: {cfg.selection_objective!r}")


def validation_welfare(
    cfg: GreedyConfig,
    pops: List[Population],
    S: Sequence[int],
    denom_teacher: np.ndarray,
    denom_label: np.ndarray,
) -> Tuple[float, np.ndarray]:
    u = combined_utility_profile(cfg, pops, S, split="val",
                                 denom_teacher=denom_teacher, denom_label=denom_label)
    rho = np.ones(len(pops)) / len(pops)
    return power_welfare(u, alpha=cfg.welfare_alpha, rho=rho), u


# ---------------------------------------------------------------------------
# Greedy add and swap moves
# ---------------------------------------------------------------------------


def greedy_from_start(
    cfg: GreedyConfig,
    pops: List[Population],
    Cscr: Sequence[int],
    S_init: Sequence[int],
    denom_teacher: np.ndarray,
    denom_label: np.ndarray,
    tag: str,
) -> Tuple[List[int], List[Dict[str, Any]]]:
    """Greedy add-only path: start from S_init, add best-welfare feature until |S|=k."""
    S = list(dict.fromkeys(int(j) for j in S_init if j in set(Cscr)))[: cfg.k]
    history: List[Dict[str, Any]] = []
    rho = np.ones(len(pops)) / len(pops)
    while len(S) < cfg.k:
        remaining = [j for j in Cscr if j not in S]
        if not remaining:
            break
        current_u = combined_utility_profile(cfg, pops, S, "val", denom_teacher, denom_label)
        scored: List[Tuple[int, float, List[float]]] = []
        for j in remaining:
            gains_norm = combined_gn_gains_for_candidate(cfg, pops, S, j, denom_teacher, denom_label)
            wgain = power_welfare_gain(current_u, gains_norm, alpha=cfg.welfare_alpha, rho=rho)
            scored.append((j, float(wgain), gains_norm.tolist()))
        scored.sort(key=lambda x: x[1], reverse=True)
        shortlist = scored if cfg.add_search == "all" else scored[: min(cfg.top_l, len(scored))]
        best_j, best_val, best_u = None, -np.inf, None
        for j, _, _ in shortlist:
            val, u = validation_welfare(cfg, pops, S + [j], denom_teacher, denom_label)
            if val > best_val:
                best_j, best_val, best_u = j, val, u
        if best_j is None:
            break
        S.append(int(best_j))
        history.append({
            "mode": tag, "step": len(S), "added": int(best_j),
            "validation_welfare": float(best_val),
            "validation_utilities": best_u.tolist() if best_u is not None else None,
            "shortlist": [
                {"feature": int(j), "gn_welfare_gain": float(w), "pop_gains_norm": g}
                for j, w, g in shortlist
            ],
        })
    return S, history


def swap_refine(
    cfg: GreedyConfig,
    pops: List[Population],
    Cscr: Sequence[int],
    S_start: Sequence[int],
    denom_teacher: np.ndarray,
    denom_label: np.ndarray,
) -> Tuple[List[int], List[Dict[str, Any]]]:
    """Local search over one-for-one swaps within ``Cscr``, starting at ``S_start``."""
    S = list(dict.fromkeys(int(j) for j in S_start))[: cfg.k]
    hist: List[Dict[str, Any]] = []
    current_val, current_u = validation_welfare(cfg, pops, S, denom_teacher, denom_label)
    rho = np.ones(len(pops)) / len(pops)
    Cscr = list(dict.fromkeys(int(j) for j in Cscr))

    for it in range(cfg.swap_iters):
        proposals: Dict[Tuple[int, int], float] = {}
        for a in list(S):
            base = [x for x in S if x != a]
            remaining = [j for j in Cscr if j not in base and j not in S]
            if cfg.swap_search == "exhaustive":
                for j in remaining:
                    proposals[(a, j)] = 0.0
            else:
                base_u = combined_utility_profile(cfg, pops, base, "val", denom_teacher, denom_label)
                scored = []
                for j in remaining:
                    gains = combined_gn_gains_for_candidate(cfg, pops, base, j, denom_teacher, denom_label)
                    scored.append((j, power_welfare_gain(base_u, gains, alpha=cfg.welfare_alpha, rho=rho)))
                scored.sort(key=lambda x: x[1], reverse=True)
                for j, score in scored[: min(cfg.top_l, len(scored))]:
                    proposals[(a, j)] = max(proposals.get((a, j), -np.inf), float(score))

        if cfg.swap_search == "exhaustive":
            proposal_items = sorted(proposals.items(), key=lambda kv: (kv[0][0], kv[0][1]))
        else:
            proposal_items = sorted(
                proposals.items(), key=lambda kv: kv[1], reverse=True
            )[: max(cfg.top_l, cfg.top_l * max(1, len(S) // 2))]

        best: Tuple[float, Optional[Tuple[int, int, float]], List[int], np.ndarray] = (
            current_val, None, S, current_u,
        )
        for (a, j), approx in proposal_items:
            cand = [x for x in S if x != a] + [j]
            val, u = validation_welfare(cfg, pops, cand, denom_teacher, denom_label)
            if val > best[0] + cfg.swap_tol:
                best = (val, (a, j, approx), cand, u)
        if best[1] is None:
            hist.append({"mode": "swap", "iteration": it + 1, "improved": False,
                         "validation_welfare": float(current_val)})
            break
        current_val, move, S, current_u = best
        a, j, approx = move
        hist.append({
            "mode": "swap", "iteration": it + 1, "improved": True,
            "removed": int(a), "added": int(j), "approx_gain": float(approx),
            "validation_welfare": float(current_val),
            "validation_utilities": current_u.tolist(),
        })
    return S, hist


def run_ours_full_gn(
    cfg: GreedyConfig,
    pops: List[Population],
    screen_ranking: np.ndarray,
    d_screen: int,
) -> Tuple[List[int], List[Dict[str, Any]]]:
    """PopFS full: refine the screening subset via GN greedy / swap search.

    Uses the safe-refinement rule: if a candidate initialization does not
    exceed the screening subset's validation welfare by ``gn_min_val_improvement``,
    fall back to the screening subset. This prevents GN over-fitting a single
    validation split on small samples.
    """
    Cscr = [int(j) for j in screen_ranking[: min(d_screen, len(screen_ranking))]]
    screen_k = [int(j) for j in screen_ranking[: cfg.k]]
    denom_teacher = compute_reference_denominator(
        pops, Cscr, cfg.ridge_alpha, split="val", target="teacher",
        selector_student=cfg.selector_student, seed=cfg.seed,
    )
    denom_label = compute_reference_denominator(
        pops, Cscr, cfg.ridge_alpha, split="val", target="label",
        selector_student=cfg.selector_student, seed=cfg.seed,
    )

    candidates: List[Tuple[str, List[int], float, List[Dict[str, Any]]]] = []
    val_screen, _ = validation_welfare(cfg, pops, screen_k, denom_teacher, denom_label)
    candidates.append(("screening_only_candidate", screen_k, val_screen, []))

    init = cfg.gn_init.lower()
    if init in {"empty", "both"}:
        S_empty, hist_empty = greedy_from_start(
            cfg, pops, Cscr, [], denom_teacher, denom_label, tag="greedy_empty",
        )
        val_empty, _ = validation_welfare(cfg, pops, S_empty, denom_teacher, denom_label)
        if cfg.swap_iters > 0:
            S_empty_ref, hist_sw = swap_refine(cfg, pops, Cscr, S_empty, denom_teacher, denom_label)
            val_empty_ref, _ = validation_welfare(cfg, pops, S_empty_ref, denom_teacher, denom_label)
            candidates.append(("greedy_empty_swap", S_empty_ref, val_empty_ref, hist_empty + hist_sw))
        else:
            candidates.append(("greedy_empty", S_empty, val_empty, hist_empty))
    if init in {"screening", "both"}:
        S_scr, hist_scr = swap_refine(cfg, pops, Cscr, screen_k, denom_teacher, denom_label)
        val_scr, _ = validation_welfare(cfg, pops, S_scr, denom_teacher, denom_label)
        candidates.append(("screening_swap", S_scr, val_scr, hist_scr))

    screen_val0 = val_screen
    safe_candidates = [
        cand for cand in candidates
        if cand[0] == "screening_only_candidate"
        or cand[2] >= screen_val0 + cfg.gn_min_val_improvement
    ]
    best_name, best_S, best_val, best_hist = max(safe_candidates, key=lambda x: x[2])
    best_hist = [{
        "chosen_path": best_name,
        "chosen_validation_welfare": float(best_val),
        "screening_validation_welfare": float(screen_val0),
        "gn_min_val_improvement": float(cfg.gn_min_val_improvement),
    }] + best_hist
    return best_S, best_hist
