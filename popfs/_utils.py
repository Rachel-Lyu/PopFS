"""Internal utility helpers (seeding, top-k, JSON-safe conversion).

These are internal implementation details, not part of the public API.
"""
from __future__ import annotations

from typing import Any

import numpy as np


EPS: float = 1e-8


def set_seed(seed: int) -> np.random.Generator:
    """Seed numpy globally and return a fresh Generator.

    Parameters
    ----------
    seed : int
        Non-negative integer seed.

    Returns
    -------
    numpy.random.Generator
        Convenience RNG. Callers may ignore the return value and rely on
        ``np.random`` state directly.
    """
    np.random.seed(int(seed))
    return np.random.default_rng(int(seed))


def topk_indices(scores: np.ndarray, k: int, largest: bool = True) -> np.ndarray:
    """Return indices of the top-k entries of ``scores``.

    Ties are broken by numpy's default sort (stable when ``kind='mergesort'``
    is not used, i.e. usually by index).

    Parameters
    ----------
    scores : ndarray of shape (p,)
    k : int
        Number of indices to return; clamped to ``scores.size``.
    largest : bool, default True
        If False, return indices of the *smallest* k entries.
    """
    scores = np.asarray(scores)
    k = min(int(k), scores.size)
    if k <= 0:
        return np.array([], dtype=int)
    order = np.argsort(-scores if largest else scores)
    return order[:k].astype(int)


def as_jsonable(x: Any) -> Any:
    """Recursively convert numpy scalars/arrays/dicts/lists to JSON-safe Python.

    Numpy floats become ``float``, ints become ``int``, arrays become lists.
    Anything else is returned unchanged (the caller is responsible for JSON
    compatibility of leaf values not handled here).
    """
    if isinstance(x, dict):
        return {str(k): as_jsonable(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [as_jsonable(v) for v in x]
    if isinstance(x, np.ndarray):
        return x.tolist()
    if isinstance(x, np.integer):
        return int(x)
    if isinstance(x, np.floating):
        return float(x)
    if isinstance(x, np.bool_):
        return bool(x)
    return x
