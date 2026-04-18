from __future__ import annotations

from typing import Any

import pandas as pd

from oscrc.metrics.recovery import recovery_delay_stats


def summarize_by_regime(df: pd.DataFrame, *, alpha: float) -> pd.DataFrame:
    """Per-regime selective risk, acceptance, avg set size, alarm count."""
    rows = []
    for rid, g in df.groupby("regime_id"):
        acc = g["accepted"].astype(bool)
        n = len(g)
        n_acc = int(acc.sum())
        losses = g.loc[acc, "loss"].astype(float)
        sel_risk = float(losses.sum() / max(1, n_acc))
        acc_rate = float(n_acc / max(1, n))
        avg_set = float(g.loc[acc, "set_size"].astype(float).mean()) if n_acc else 0.0
        alarms = int(g["alarm"].astype(bool).sum()) if "alarm" in g.columns else 0
        rows.append(
            {
                "regime_id": int(rid),
                "selective_risk": sel_risk,
                "acceptance_rate": acc_rate,
                "avg_set_size": avg_set,
                "alarm_count": alarms,
                "n": n,
            }
        )
    return pd.DataFrame(rows).sort_values("regime_id")


def regime_recovery_table(df: pd.DataFrame, *, alpha: float) -> dict[str, Any]:
    return recovery_delay_stats(df, alpha=alpha)
