from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


def _shade_regimes(ax, t: np.ndarray, regime: np.ndarray) -> None:
    if regime.size == 0:
        return
    changes = np.where(np.diff(regime) != 0)[0] + 1
    edges = np.concatenate([[0], changes, [len(t)]])
    cmap = plt.cm.tab10(np.linspace(0, 1, 10))
    for i in range(len(edges) - 1):
        a, b = int(edges[i]), int(edges[i + 1])
        rid = int(regime[a]) if a < len(regime) else 0
        ax.axvspan(t[a], t[b - 1], color=cmap[rid % 10], alpha=0.12, linewidth=0)


def _rolling_selective_risk(df: pd.DataFrame, window: int) -> np.ndarray:
    acc = df["accepted"].astype(bool).to_numpy()
    loss = df["loss"].to_numpy(dtype=np.float64)
    sel_loss = np.where(acc, loss, np.nan)
    r = np.full(len(df), np.nan)
    for i in range(len(df)):
        lo = max(0, i - window + 1)
        chunk = sel_loss[lo : i + 1]
        chunk = chunk[~np.isnan(chunk)]
        if chunk.size:
            r[i] = float(np.mean(chunk))
    return r


def _acceptance_ma(df: pd.DataFrame, window: int) -> np.ndarray:
    a = df["accepted"].astype(float).to_numpy()
    return np.convolve(a, np.ones(window) / window, mode="same")


def _risk_acceptance_frontier(df: pd.DataFrame, *, n_grid: int = 50) -> tuple[np.ndarray, np.ndarray]:
    s = df["selector_score"].astype(float).to_numpy()
    ell = df["loss"].to_numpy(dtype=np.float64)
    ell = np.where(np.isfinite(ell), ell, 1.0)
    qs = np.linspace(float(np.min(s)), float(np.max(s)), n_grid)
    accs, risks = [], []
    for eta in qs:
        m = s >= eta
        accs.append(float(np.mean(m)))
        risks.append(float(np.mean(ell[m])) if np.any(m) else 0.0)
    return np.array(accs), np.array(risks)


def export_figures(input_dir: str | Path, out_dir: str | Path, *, alpha: float = 0.1, window: int = 200) -> list[Path]:
    input_dir = Path(input_dir)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    paths: list[Path] = []
    for p in sorted(input_dir.rglob("stream_log.csv")):
        df = pd.read_csv(p)
        method = p.parent.name
        experiment = p.parent.parent.name
        slug = f"{experiment}__{method}"
        t = df["t"].to_numpy()
        regime = df["regime_id"].to_numpy() if "regime_id" in df.columns else np.zeros(len(df))

        r = _rolling_selective_risk(df, window)
        fig, ax = plt.subplots(figsize=(9, 4))
        _shade_regimes(ax, t, regime)
        ax.plot(t, r, color="C0", label="rolling selective risk")
        ax.axhline(alpha, color="k", linestyle="--", label=f"alpha={alpha}")
        ax.set_title(f"Rolling selective risk — {experiment} / {method}")
        ax.set_xlabel("t")
        ax.legend(loc="upper right")
        fig.tight_layout()
        outp = out_dir / f"rolling_risk_regime_{slug}.png"
        fig.savefig(outp, dpi=150)
        plt.close(fig)
        paths.append(outp)

        ma = _acceptance_ma(df, max(5, min(window, 50)))
        fig, ax = plt.subplots(figsize=(9, 3))
        _shade_regimes(ax, t, regime)
        ax.plot(t, ma, color="C1", label=f"acceptance MA (w={max(5, min(window, 50))})")
        ax.set_ylim(-0.05, 1.05)
        ax.set_title(f"Acceptance MA — {experiment} / {method}")
        ax.legend()
        fig.tight_layout()
        outp2 = out_dir / f"acceptance_ma_regime_{slug}.png"
        fig.savefig(outp2, dpi=150)
        plt.close(fig)
        paths.append(outp2)

        if "subset_size" in df.columns:
            acc = df["accepted"].astype(bool)
            fig, ax = plt.subplots(figsize=(9, 3))
            _shade_regimes(ax, t, regime)
            ax.plot(t, df["subset_size"].where(acc), color="C2", label="subset_size")
            if "ess" in df.columns:
                ax.plot(t, df["ess"].where(acc), color="C3", alpha=0.8, label="ESS")
            ax.set_title(f"Calibration subset / ESS — {experiment} / {method}")
            ax.legend()
            fig.tight_layout()
            outp3 = out_dir / f"subset_ess_{slug}.png"
            fig.savefig(outp3, dpi=150)
            plt.close(fig)
            paths.append(outp3)

        accs, risks = _risk_acceptance_frontier(df)
        fig, ax = plt.subplots(figsize=(5, 4))
        ax.plot(accs, risks, marker="o", ms=3)
        ax.set_xlabel("acceptance rate (virtual)")
        ax.set_ylabel("generalized risk (virtual)")
        ax.set_title(f"Risk–acceptance frontier — {experiment} / {method}")
        fig.tight_layout()
        outp4 = out_dir / f"frontier_{slug}.png"
        fig.savefig(outp4, dpi=150)
        plt.close(fig)
        paths.append(outp4)

        if "alarm" in df.columns and df["alarm"].astype(bool).any():
            fig, ax = plt.subplots(2, 1, figsize=(8, 5), sharex=True)
            ax[0].plot(df["t"], df.get("regime_id", 0), label="regime")
            ax[0].set_ylabel("regime")
            ax[1].plot(df["t"], df["alarm"].astype(int), color="C3", label="alarm")
            ax[1].set_ylabel("alarm")
            ax[1].set_xlabel("t")
            fig.suptitle(f"Alarm timeline — {experiment} / {method}")
            fig.tight_layout()
            outp5 = out_dir / f"alarm_timeline_{slug}.png"
            fig.savefig(outp5, dpi=150)
            plt.close(fig)
            paths.append(outp5)

    return paths
