from __future__ import annotations

from typing import Any, List, Tuple

History = List[dict[str, Any]]


def select_window(history: History, current_meta: dict[str, Any], window_size: int) -> Tuple[list[int], None]:
    """Last W accepted calibration records (indices into `history`)."""
    n = len(history)
    if n == 0:
        return [], None
    w = min(window_size, n)
    idx = list(range(n - w, n))
    return idx, None
