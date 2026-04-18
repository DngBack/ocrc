from __future__ import annotations

from typing import Any, List, Tuple

from oscrc.calibration.subset_policy_window import History, select_window


def select_oracle_regime(
    history: History,
    current_meta: dict[str, Any],
    *,
    window_size: int,
    min_size: int,
) -> Tuple[list[int], None, bool]:
    """Use calibration points from the same discrete regime_id as current; fall back to window."""
    rid = int(current_meta.get("regime_id", 0))
    idx = [i for i, h in enumerate(history) if int(h.get("regime_id", -1)) == rid]
    used_fallback = False
    if len(idx) < min_size:
        idx, _ = select_window(history, current_meta, max(window_size, min_size))
        used_fallback = True
    return idx, None, used_fallback
