from __future__ import annotations

import numpy as np


def class_threshold_set(
    probs: np.ndarray,
    lam: float,
    *,
    fallback_argmax: bool = True,
) -> set[int]:
    """C_lambda(x) = { c : p_c(x) >= lam }.

    For binary/multiclass softmax. If empty and fallback_argmax, returns {argmax p}.
    """
    p = np.asarray(probs, dtype=np.float64).reshape(-1)
    idx = np.where(p >= lam)[0]
    s = set(int(i) for i in idx)
    if not s and fallback_argmax:
        s = {int(np.argmax(p))}
    return s


def true_label_miss_loss(probs: np.ndarray, y: int, lam: float, *, fallback_argmax: bool = True) -> float:
    """0/1 loss: 1 if y not in C_lambda(x)."""
    cset = class_threshold_set(probs, lam, fallback_argmax=fallback_argmax)
    return 0.0 if int(y) in cset else 1.0


def miss_vector_for_grid(probs: np.ndarray, y: int, lambda_grid: np.ndarray) -> np.ndarray:
    """For one sample, miss indicators for each lambda (for CRC curves)."""
    return np.array([true_label_miss_loss(probs, y, float(lam)) for lam in lambda_grid], dtype=np.float64)
