"""PopFS: SIS + multitask group-lasso screen + welfare-aware Gauss-Newton greedy."""
from __future__ import annotations

from typing import List, Optional, Sequence

import numpy as np

from .._types import Population, SelectionResult
from .._teachers import fit_population_teachers
from .._screening import run_sis_multitask_lasso
from .._greedy import GreedyConfig, run_ours_full_gn
from .._student import clear_loss_cache


class PopFS:
    """Population-aware, welfare-aware feature selector.

    Fits a full-feature teacher per population, screens features via
    Sure-Independence Screening followed by multitask group-lasso, then
    refines the top-``d_screen`` pool with a welfare-aware Gauss-Newton
    greedy + swap search on the validation split.

    Parameters
    ----------
    k : int
        Number of features to select.
    welfare_alpha : float, default 1.0
        Alpha for the power-welfare (generalized-mean) objective.
        Use ``-np.inf`` for Rawlsian max-min.
    p0 : int, default 200
        SIS candidate pool size.
    d_screen : int, default 50
        Multitask-lasso survivor pool used by the greedy step.
    top_l : int, default 8
        Gauss-Newton shortlist size at each add/swap step.
    mtlasso_lambda : float, default 0.05
        Multitask group-lasso penalty.
    mtlasso_iter : int, default 300
    mtlasso_tol : float, default 1e-5
    ridge_alpha : float, default 1.0
        L2 strength for the internal Ridge selector-student.
    teacher_model : {'hgb', 'rf', 'extratrees', 'ridge'}, default 'hgb'
        Full-feature teacher family.
    selector_student : {'ridge', 'hgb', 'rf', 'extratrees'}, default 'ridge'
        Downstream student used for validation-loss scoring during selection.
    selection_objective : {'teacher', 'label', 'mixed'}, default 'teacher'
        Whether utilities are computed from teacher-fit, label-fit, or a
        convex combination.
    teacher_weight : float, default 0.5
        Weight on the teacher objective when ``selection_objective='mixed'``.
    swap_iters : int, default 5
        Max iterations of the swap-refinement loop.
    swap_search : {'shortlist', 'exhaustive'}, default 'shortlist'
    swap_tol : float, default 1e-8
        Minimum welfare improvement to accept a swap.
    gn_init : {'screening', 'empty', 'both'}, default 'screening'
        Where the greedy path is initialized. ``'screening'`` refines the
        screening subset via swaps only; ``'empty'`` runs greedy-add from an
        empty set; ``'both'`` tries both and keeps whichever has the higher
        validation welfare.
    gn_min_val_improvement : float, default 0.0
        Safe-refinement threshold: a refined subset is only accepted if it
        exceeds the screening subset's validation welfare by at least this
        amount. Prevents GN overfitting on small validation splits.
    seed : int, default 0

    Attributes
    ----------
    selected_indices_ : list[int]
    selected_features_ : list[str]
    result_ : SelectionResult
    """

    def __init__(
        self,
        k: int,
        *,
        welfare_alpha: float = 1.0,
        p0: int = 200,
        d_screen: int = 50,
        top_l: int = 8,
        mtlasso_lambda: float = 0.05,
        mtlasso_iter: int = 300,
        mtlasso_tol: float = 1e-5,
        ridge_alpha: float = 1.0,
        teacher_model: str = "hgb",
        selector_student: str = "ridge",
        selection_objective: str = "teacher",
        teacher_weight: float = 0.5,
        swap_iters: int = 5,
        swap_search: str = "shortlist",
        swap_tol: float = 1e-8,
        gn_init: str = "screening",
        gn_min_val_improvement: float = 0.0,
        seed: int = 0,
    ) -> None:
        if k <= 0:
            raise ValueError(f"k must be positive; got {k!r}")
        self.k = int(k)
        self.welfare_alpha = float(welfare_alpha)
        self.p0 = int(p0)
        self.d_screen = int(d_screen)
        self.top_l = int(top_l)
        self.mtlasso_lambda = float(mtlasso_lambda)
        self.mtlasso_iter = int(mtlasso_iter)
        self.mtlasso_tol = float(mtlasso_tol)
        self.ridge_alpha = float(ridge_alpha)
        self.teacher_model = str(teacher_model)
        self.selector_student = str(selector_student)
        self.selection_objective = str(selection_objective)
        self.teacher_weight = float(teacher_weight)
        self.swap_iters = int(swap_iters)
        self.swap_search = str(swap_search)
        self.swap_tol = float(swap_tol)
        self.gn_init = str(gn_init)
        self.gn_min_val_improvement = float(gn_min_val_improvement)
        self.seed = int(seed)

        self.selected_indices_: Optional[List[int]] = None
        self.selected_features_: Optional[List[str]] = None
        self.result_: Optional[SelectionResult] = None

    def fit(
        self,
        populations: List[Population],
        feature_names: Optional[Sequence[str]] = None,
    ) -> SelectionResult:
        """Fit the selector and return the selected subset.

        Parameters
        ----------
        populations : list[Population]
        feature_names : sequence of str, optional
            Feature names to attach to the output. If omitted, indices are used.
        """
        if not populations:
            raise ValueError("populations must be non-empty.")
        p = populations[0].X_train.shape[1]
        for pop in populations[1:]:
            if pop.X_train.shape[1] != p:
                raise ValueError(
                    f"Populations have inconsistent feature counts: "
                    f"'{populations[0].name}' has p={p}, "
                    f"'{pop.name}' has p={pop.X_train.shape[1]}."
                )
        if self.k > p:
            raise ValueError(f"k={self.k} exceeds feature count p={p}.")

        # Fit teachers if any population is missing them.
        needs_teachers = any(pop.teacher_train is None for pop in populations)
        if needs_teachers:
            fit_population_teachers(populations, self.teacher_model, seed=self.seed)

        clear_loss_cache()
        ranking, norms, screen_diag = run_sis_multitask_lasso(
            populations,
            p0=self.p0,
            d_screen=self.d_screen,
            lam=self.mtlasso_lambda,
            n_iter=self.mtlasso_iter,
            tol=self.mtlasso_tol,
        )
        cfg = GreedyConfig(
            k=self.k,
            welfare_alpha=self.welfare_alpha,
            ridge_alpha=self.ridge_alpha,
            selection_objective=self.selection_objective,
            teacher_weight=self.teacher_weight,
            top_l=self.top_l,
            add_search="shortlist",
            swap_iters=self.swap_iters,
            swap_search=self.swap_search,
            swap_tol=self.swap_tol,
            selector_student=self.selector_student,
            seed=self.seed,
            gn_init=self.gn_init,
            gn_min_val_improvement=self.gn_min_val_improvement,
        )
        S, history = run_ours_full_gn(cfg, populations, ranking, d_screen=self.d_screen)

        S = [int(j) for j in S]
        names = (
            [feature_names[j] if j < len(feature_names) else str(j) for j in S]
            if feature_names is not None else [str(j) for j in S]
        )
        result = SelectionResult(
            selected_indices=S,
            selected_features=names,
            method="PopFS",
            history=history,
            diagnostics={"screening": screen_diag, "row_norms_top": norms[ranking[:self.d_screen]].tolist()},
        )
        self.selected_indices_ = S
        self.selected_features_ = names
        self.result_ = result
        return result
