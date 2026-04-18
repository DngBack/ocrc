from __future__ import annotations

import numpy as np
import pandas as pd

from oscrc.metrics.augrc import compute_augrc
from oscrc.metrics.recovery import recovery_delay_stats


def rolling_mean(x: np.ndarray, window: int) -> np.ndarray:
    x = np.asarray(x, dtype=np.float64)
    if window <= 1:
        return x.copy()
    out = np.full_like(x, np.nan)
    c = np.cumsum(np.insert(x, 0, 0.0))
    out[window - 1 :] = (c[window:] - c[:-window]) / window
    return out


def summarize_stream(df: pd.DataFrame, *, alpha: float, eps: float = 0.02, risk_window: int = 200) -> dict[str, float]:
    acc_mask = df["accepted"].astype(bool)
    n = len(df)
    n_acc = int(acc_mask.sum())
    losses = df.loc[acc_mask, "loss"].astype(float)
    selective_risk = float(losses.sum() / max(1, n_acc))
    acceptance_rate = float(n_acc / max(1, n))
    generalized_risk = float(losses.sum() / max(1, n)) if n_acc else 0.0
    avg_set_size = float(df.loc[acc_mask, "set_size"].astype(float).mean()) if n_acc else 0.0
    alarm_rate = float(df["alarm"].astype(bool).mean()) if "alarm" in df.columns else 0.0

    a = df["accepted"].astype(bool).to_numpy()
    acc_idx = np.where(a)[0]
    if acc_idx.size == 0:
        violation_rate = 0.0
    else:
        vals = []
        for i in range(0, acc_idx.size, risk_window):
            chunk = losses.iloc[i : i + risk_window]
            if len(chunk) == 0:
                continue
            vals.append(float(chunk.mean()))
        violation_rate = float(np.mean([v > alpha + eps for v in vals])) if vals else 0.0

    sub = df.loc[acc_mask & df["loss"].notna(), ["selector_score", "loss"]]
    if len(sub) > 0:
        augrc = compute_augrc(sub["selector_score"].to_numpy(), sub["loss"].to_numpy())
    else:
        augrc = 0.0
    rec = recovery_delay_stats(df, alpha=alpha, risk_window=risk_window)

    out = {
        "selective_risk": selective_risk,
        "acceptance_rate": acceptance_rate,
        "generalized_risk": generalized_risk,
        "avg_set_size_accepted": avg_set_size,
        "alarm_rate": alarm_rate,
        "window_violation_rate": violation_rate,
        "augrc": float(augrc),
        "mean_recovery_delay": float(rec["mean_recovery_delay"]),
        "max_recovery_delay": float(rec["max_recovery_delay"]),
        "n_regime_shifts": float(rec["n_shifts"]),
        "n": float(n),
        "n_accepted": float(n_acc),
    }
    return out
