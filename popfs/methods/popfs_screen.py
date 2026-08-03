"""PopFSScreen: SIS + multitask group-lasso screening only (no greedy refinement).

The screening-only ablation of :class:`popfs.PopFS`. Produces a ranking and
returns the top-k features. Useful as a fast baseline and as an ablation
lens on the value of the welfare-aware greedy step.
"""
from __future__ import annotations

from typing import List, Optional, Sequence

from .._types import Population, SelectionResult
from .._teachers import fit_population_teachers
from .._screening import run_sis_multitask_lasso
from .._student import clear_loss_cache


class PopFSScreen:
    """Screening-only variant of PopFS.

    Parameters
    ----------
    k : int
    p0 : int, default 200
        SIS candidate pool size.
    d_screen : int, default 50
        Multitask-lasso survivor pool (reported in diagnostics but not used
        for the returned selection since we take the top-k of the ranking).
    mtlasso_lambda : float, default 0.05
    mtlasso_iter : int, default 300
    mtlasso_tol : float, default 1e-5
    teacher_model : str, default 'hgb'
    seed : int, default 0
    """

    def __init__(
        self,
        k: int,
        *,
        p0: int = 200,
        d_screen: int = 50,
        mtlasso_lambda: float = 0.05,
        mtlasso_iter: int = 300,
        mtlasso_tol: float = 1e-5,
        teacher_model: str = "hgb",
        seed: int = 0,
    ) -> None:
        if k <= 0:
            raise ValueError(f"k must be positive; got {k!r}")
        self.k = int(k)
        self.p0 = int(p0)
        self.d_screen = int(d_screen)
        self.mtlasso_lambda = float(mtlasso_lambda)
        self.mtlasso_iter = int(mtlasso_iter)
        self.mtlasso_tol = float(mtlasso_tol)
        self.teacher_model = str(teacher_model)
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
        p = populations[0].X_train.shape[1]
        if self.k > p:
            raise ValueError(f"k={self.k} exceeds feature count p={p}.")

        needs_teachers = any(pop.teacher_train is None for pop in populations)
        if needs_teachers:
            fit_population_teachers(populations, self.teacher_model, seed=self.seed)
        clear_loss_cache()
        ranking, norms, diag = run_sis_multitask_lasso(
            populations,
            p0=self.p0,
            d_screen=self.d_screen,
            lam=self.mtlasso_lambda,
            n_iter=self.mtlasso_iter,
            tol=self.mtlasso_tol,
        )
        S = [int(j) for j in ranking[: self.k]]
        names = (
            [feature_names[j] if j < len(feature_names) else str(j) for j in S]
            if feature_names is not None else [str(j) for j in S]
        )
        result = SelectionResult(
            selected_indices=S,
            selected_features=names,
            method="PopFSScreen",
            history=[],
            diagnostics={"screening": diag, "row_norms_top": norms[ranking[:self.d_screen]].tolist()},
        )
        self.selected_indices_ = S
        self.selected_features_ = names
        self.result_ = result
        return result
