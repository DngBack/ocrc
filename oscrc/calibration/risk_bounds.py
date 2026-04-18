from __future__ import annotations

import numpy as np


def weighted_mean(values: np.ndarray, weights: np.ndarray) -> float:
    v = np.asarray(values, dtype=np.float64).ravel()
    w = np.asarray(weights, dtype=np.float64).ravel()
    if v.size == 0:
        return 0.0
    if w.size != v.size:
        raise ValueError("weights must match values length")
    sw = float(w.sum())
    if sw <= 0:
        return float(np.mean(v))
    return float(np.sum(v * w) / sw)


def effective_sample_size(weights: np.ndarray, n_if_none: int | None = None) -> float:
    """ESS = (sum w)^2 / sum w^2 for nonnegative weights."""
    w = np.asarray(weights, dtype=np.float64).ravel()
    if w.size == 0:
        return float(n_if_none or 0)
    w = np.clip(w, 0.0, None)
    s1 = float(w.sum())
    if s1 <= 0:
        return float(n_if_none or w.size)
    s2 = float(np.sum(w**2))
    if s2 <= 1e-18:
        return float(n_if_none or w.size)
    return (s1 * s1) / s2
