from __future__ import annotations

import numpy as np


def bootstrap_ci_mean(
    values: np.ndarray,
    *,
    n_boot: int = 2000,
    alpha: float = 0.05,
    seed: int = 0,
) -> tuple[float, float, float]:
    """Return mean, lower, upper for (1-alpha) percentile bootstrap CI of the mean."""
    x = np.asarray(values, dtype=np.float64).ravel()
    x = x[np.isfinite(x)]
    if x.size == 0:
        return float("nan"), float("nan"), float("nan")
    if x.size == 1:
        m = float(x[0])
        return m, m, m
    rng = np.random.default_rng(seed)
    boots = []
    n = x.size
    for _ in range(n_boot):
        s = rng.integers(0, n, size=n)
        boots.append(float(np.mean(x[s])))
    boots_arr = np.asarray(boots, dtype=np.float64)
    lo = float(np.quantile(boots_arr, alpha / 2))
    hi = float(np.quantile(boots_arr, 1 - alpha / 2))
    return float(np.mean(x)), lo, hi


def summarize_with_uncertainty(values: np.ndarray, *, n_boot: int = 2000, seed: int = 0) -> dict[str, float]:
    m, lo, hi = bootstrap_ci_mean(values, n_boot=n_boot, seed=seed)
    std = float(np.std(np.asarray(values, dtype=np.float64), ddof=1)) if np.asarray(values).size > 1 else 0.0
    return {"mean": m, "std": std, "ci_lo": lo, "ci_hi": hi}
