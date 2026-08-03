"""Power-welfare (generalized-mean) functions.

The library uses the *generalized-mean* welfare aggregator (also called
Atkinson-family or CES welfare)::

    W_alpha(u) = ( sum_i rho_i * u_i^alpha ) ** (1 / alpha)          alpha != 0
    W_0(u)     = prod_i u_i^{rho_i}                                  (geometric mean, alpha = 0)
    W_-inf(u)  = min_i u_i                                           (Rawlsian, alpha = -inf)

At alpha = 1 this is the arithmetic (utilitarian) mean; at alpha -> -inf
it becomes the min (Rawlsian max-min). rho are non-negative weights that
sum to 1; by default uniform.
"""
from __future__ import annotations

from typing import Optional

import numpy as np

from ._utils import EPS


def power_welfare(
    u: np.ndarray,
    alpha: float = 1.0,
    rho: Optional[np.ndarray] = None,
) -> float:
    """Compute the (rho-weighted) power-welfare aggregate of utilities ``u``.

    Parameters
    ----------
    u : ndarray of shape (r,)
        Per-population utilities (must be non-negative in effect;
        values below ``EPS`` are clipped up to ``EPS``).
    alpha : float, default 1.0
        Welfare exponent. Use ``-np.inf`` for the Rawlsian minimum; use
        ``0.0`` for the geometric mean; use ``1.0`` for the arithmetic mean.
    rho : ndarray of shape (r,), optional
        Non-negative weights over populations; normalized to sum to 1.
        If ``None``, uniform weights are used.

    Returns
    -------
    float
        The welfare value W_alpha(u).
    """
    u = np.asarray(u, dtype=float)
    if rho is None:
        rho = np.ones_like(u) / max(1, len(u))
    else:
        rho = np.asarray(rho, dtype=float)
        s = float(np.sum(rho))
        if s <= 0:
            raise ValueError("rho must have a positive sum.")
        rho = rho / s
    u = np.maximum(u, EPS)
    if np.isneginf(alpha):
        return float(np.min(u))
    if abs(alpha) < 1e-12:
        return float(np.exp(np.sum(rho * np.log(u))))
    return float(np.power(np.sum(rho * np.power(u, alpha)), 1.0 / alpha))


def power_welfare_gain(
    current_u: np.ndarray,
    delta_u: np.ndarray,
    alpha: float,
    rho: Optional[np.ndarray] = None,
) -> float:
    """Change in welfare when utilities move from ``current_u`` to ``current_u + delta_u``."""
    return power_welfare(
        np.asarray(current_u) + np.asarray(delta_u), alpha=alpha, rho=rho
    ) - power_welfare(current_u, alpha=alpha, rho=rho)
