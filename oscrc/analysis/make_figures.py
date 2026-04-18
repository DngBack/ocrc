from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


def export_figures(input_dir: str | Path, out_dir: str | Path, *, alpha: float = 0.1, window: int = 200) -> list[Path]:
    input_dir = Path(input_dir)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    paths: list[Path] = []
    for p in sorted(input_dir.rglob("stream_log.csv")):
        df = pd.read_csv(p)
        method = p.parent.name
        acc = df["accepted"].astype(bool).to_numpy()
        loss = df["loss"].to_numpy(dtype=np.float64)
        sel_loss = np.where(acc, loss, np.nan)
        # rolling selective risk: use accepted-only forward window
        r = np.full(len(df), np.nan)
        for i in range(len(df)):
            lo = max(0, i - window + 1)
            chunk = sel_loss[lo : i + 1]
            chunk = chunk[~np.isnan(chunk)]
            if chunk.size:
                r[i] = float(np.mean(chunk))
        fig, ax = plt.subplots(figsize=(8, 4))
        ax.plot(df["t"], r, label="rolling selective risk")
        ax.axhline(alpha, color="k", linestyle="--", label=f"alpha={alpha}")
        ax.set_title(f"Rolling selective risk — {method}")
        ax.set_xlabel("t")
        ax.legend()
        fig.tight_layout()
        outp = out_dir / f"rolling_risk_{method}.png"
        fig.savefig(outp, dpi=150)
        plt.close(fig)
        paths.append(outp)

        fig, ax = plt.subplots(figsize=(8, 3))
        ax.plot(df["t"], df["accepted"].astype(float), label="accepted")
        ax.set_ylim(-0.05, 1.05)
        ax.set_title(f"Acceptance — {method}")
        fig.tight_layout()
        outp2 = out_dir / f"acceptance_{method}.png"
        fig.savefig(outp2, dpi=150)
        plt.close(fig)
        paths.append(outp2)

        if "alarm" in df.columns and df["alarm"].any():
            fig, ax = plt.subplots(2, 1, figsize=(8, 5), sharex=True)
            ax[0].plot(df["t"], df.get("regime_id", 0), label="regime")
            ax[0].set_ylabel("regime")
            ax[1].plot(df["t"], df["alarm"].astype(int), color="C3", label="alarm")
            ax[1].set_ylabel("alarm")
            ax[1].set_xlabel("t")
            fig.suptitle(f"Alarm timeline — {method}")
            fig.tight_layout()
            outp3 = out_dir / f"alarm_timeline_{method}.png"
            fig.savefig(outp3, dpi=150)
            plt.close(fig)
            paths.append(outp3)

    return paths
