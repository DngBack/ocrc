from __future__ import annotations

from typing import Any, List, Tuple

import numpy as np

from oscrc.calibration.subset_policy_window import History, select_window


def _bin_index(score: float, edges: np.ndarray) -> int:
    return int(np.searchsorted(edges, score, side="right") - 1)


def select_strict(
    history: History,
    current_meta: dict[str, Any],
    *,
    min_size: int,
    n_bins: int,
) -> Tuple[list[int], None, bool]:
    """Match selector_score bin + safe_mode; relax bins then fall back to window."""
    used_fallback = False
    if len(history) < min_size:
        idx, _ = select_window(history, current_meta, window_size=max(min_size, len(history)))
        return idx, None, True

    scores = np.array([float(h["selector_score"]) for h in history], dtype=np.float64)
    qs = np.quantile(scores, np.linspace(0, 1, n_bins + 1))
    qs[0] = -np.inf
    qs[-1] = np.inf
    cur_score = float(current_meta.get("selector_score", 0.0))
    cur_safe = bool(current_meta.get("safe_mode", False))
    b = _bin_index(cur_score, qs)

    def filt(relax: int) -> list[int]:
        out = []
        for i, h in enumerate(history):
            sb = _bin_index(float(h["selector_score"]), qs)
            if abs(sb - b) <= relax and bool(h.get("safe_mode", False)) == cur_safe:
                out.append(i)
        return out

    relax = 0
    idx = filt(relax)
    while len(idx) < min_size and relax < n_bins:
        relax += 1
        idx = filt(relax)
    if len(idx) < min_size:
        idx, _ = select_window(history, current_meta, window_size=max(min_size, len(history)))
        used_fallback = True
    return idx, None, used_fallback
