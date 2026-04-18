from __future__ import annotations

import numpy as np
import pandas as pd


def matched_acceptance_point(
    df: pd.DataFrame,
    *,
    target_accept: float,
    num_grid: int = 120,
) -> dict[str, float]:
    """Virtual threshold on selector_score to hit target acceptance; report selective risk on virtual mask."""
    s = df["selector_score"].astype(float).to_numpy()
    ell = df["loss"].to_numpy(dtype=np.float64)
    ell_f = np.where(np.isfinite(ell), ell, 1.0)
    smin, smax = float(np.min(s)), float(np.max(s))
    if smax <= smin:
        m = s >= smin
        return {
            "eta": float(smin),
            "acceptance": float(np.mean(m)),
            "selective_risk": float(ell_f[m].sum() / max(1, int(m.sum()))),
        }
    qs = np.linspace(smin, smax, num_grid)
    best_eta, best_err = smin, 1e9
    for eta in qs:
        m = s >= eta
        ar = float(np.mean(m))
        err = abs(ar - target_accept)
        if err < best_err:
            best_err = err
            best_eta = float(eta)
    m = s >= best_eta
    sel_risk = float(ell_f[m].sum() / max(1, int(m.sum())))
    return {"eta": float(best_eta), "acceptance": float(np.mean(m)), "selective_risk": sel_risk}


def matched_set_size_point(df: pd.DataFrame, *, target_avg_set: float) -> dict[str, float]:
    """Among accepted points, cap max set_size to approximate target average set size."""
    sub = df[df["accepted"] == True].copy()
    if sub.empty:
        return {"avg_set_size": float("nan"), "selective_risk": float("nan"), "n": 0.0}
    sizes = np.sort(sub["set_size"].astype(float).unique())
    best_m = None
    best_err = 1e9
    for cap in sizes:
        m = (sub["set_size"].astype(float) <= float(cap)).to_numpy()
        if not np.any(m):
            continue
        avg_sz = float(sub.loc[m, "set_size"].mean())
        err = abs(avg_sz - target_avg_set)
        if err < best_err:
            best_err = err
            best_m = m
    if best_m is None:
        return {"avg_set_size": float("nan"), "selective_risk": float("nan"), "n": 0.0}
    sel = sub.loc[best_m]
    return {
        "avg_set_size": float(sel["set_size"].mean()),
        "selective_risk": float(sel["loss"].astype(float).mean()),
        "n": float(len(sel)),
    }
