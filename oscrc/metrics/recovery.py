from __future__ import annotations

import numpy as np
import pandas as pd


def _rolling_selective_risk(df: pd.DataFrame, window: int) -> np.ndarray:
    out = np.full(len(df), np.nan, dtype=np.float64)
    for t in range(len(df)):
        lo = max(0, t - window + 1)
        chunk = df.iloc[lo : t + 1]
        m = chunk["accepted"].astype(bool) & chunk["loss"].notna()
        if not bool(m.any()):
            continue
        out[t] = float(chunk.loc[m, "loss"].astype(float).mean())
    return out


def recovery_delay_stats(
    df: pd.DataFrame,
    *,
    alpha: float,
    eps: float = 0.02,
    risk_window: int = 200,
    stable_steps: int = 50,
) -> dict[str, float]:
    """Steps after regime_id change until rolling selective risk stays below alpha+eps for stable_steps."""
    if "regime_id" not in df.columns or len(df) < risk_window + 5:
        return {"mean_recovery_delay": float("nan"), "max_recovery_delay": float("nan"), "n_shifts": 0.0}

    rid = df["regime_id"].to_numpy(dtype=int)
    roll = _rolling_selective_risk(df, risk_window)
    thr = alpha + eps

    shifts = (np.where(np.diff(rid) != 0)[0] + 1).tolist()
    delays: list[int] = []
    for t0 in shifts:
        ok_from = None
        for t in range(t0 + risk_window, len(df)):
            v = roll[t]
            if np.isnan(v):
                ok_from = None
                continue
            if v <= thr:
                if ok_from is None:
                    ok_from = t
                if t - ok_from + 1 >= stable_steps:
                    delays.append(int(ok_from - t0))
                    break
            else:
                ok_from = None
    if not delays:
        return {"mean_recovery_delay": float("nan"), "max_recovery_delay": float("nan"), "n_shifts": float(len(shifts))}
    return {
        "mean_recovery_delay": float(np.mean(delays)),
        "max_recovery_delay": float(np.max(delays)),
        "n_shifts": float(len(shifts)),
    }
