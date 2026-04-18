from __future__ import annotations

from typing import Any, List, Tuple

import numpy as np

from oscrc.calibration.subset_policy_window import History

EPS = 1e-12


def select_weighted(
    history: History,
    current_meta: dict[str, Any],
    *,
    decay: float,
    similarity_beta: float,
) -> Tuple[list[int], np.ndarray]:
    """All history indices with weights = recency * exp(-beta * (s - s_t)^2)."""
    n = len(history)
    if n == 0:
        return [], np.array([], dtype=np.float64)
    idx = list(range(n))
    ages = np.arange(n, dtype=np.float64)  # 0 oldest ... n-1 newest
    recency = np.power(float(decay), ages[::-1])  # newest highest
    cur = float(current_meta.get("selector_score", 0.0))
    scores = np.array([float(h["selector_score"]) for h in history], dtype=np.float64)
    sim = np.exp(-similarity_beta * (scores - cur) ** 2)
    w = recency * sim
    w = np.clip(w, EPS, None)
    return idx, w
