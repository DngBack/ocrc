from __future__ import annotations

from pathlib import Path

import pandas as pd

from oscrc.analysis.regime_analysis import summarize_by_regime
from oscrc.metrics.selective_metrics import summarize_stream


def _subset_calibration_stats(df: pd.DataFrame) -> dict[str, float]:
    needed = [
        "subset_size",
        "ess",
        "used_fallback_subset",
        "subset_avg_recency",
        "subset_avg_similarity",
        "weight_concentration",
    ]
    if any(c not in df.columns for c in needed):
        return {
            "avg_subset_size": float("nan"),
            "avg_ess": float("nan"),
            "fallback_rate": float("nan"),
            "avg_recency": float("nan"),
            "avg_similarity": float("nan"),
            "avg_weight_concentration": float("nan"),
        }
    acc = df["accepted"].astype(bool)
    sub = df.loc[acc]
    if sub.empty:
        return {
            "avg_subset_size": float("nan"),
            "avg_ess": float("nan"),
            "fallback_rate": float("nan"),
            "avg_recency": float("nan"),
            "avg_similarity": float("nan"),
            "avg_weight_concentration": float("nan"),
        }
    return {
        "avg_subset_size": float(sub["subset_size"].astype(float).mean()),
        "avg_ess": float(sub["ess"].astype(float).mean()),
        "fallback_rate": float(df["used_fallback_subset"].astype(float).mean()),
        "avg_recency": float(sub["subset_avg_recency"].astype(float).mean()),
        "avg_similarity": float(sub["subset_avg_similarity"].astype(float).mean()),
        "avg_weight_concentration": float(sub["weight_concentration"].astype(float).mean()),
    }


def export_tables(input_dir: str | Path, out_dir: str | Path, *, alpha: float = 0.1) -> list[Path]:
    input_dir = Path(input_dir)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    summaries = []
    subset_rows = []
    for p in sorted(input_dir.rglob("stream_log.csv")):
        df = pd.read_csv(p)
        method = p.parent.name
        experiment = p.parent.parent.name
        summ = summarize_stream(df, alpha=alpha)
        summ["experiment"] = experiment
        summ["method"] = method
        summ["file"] = str(p)
        summaries.append(summ)

        ss = _subset_calibration_stats(df)
        ss["experiment"] = experiment
        ss["method"] = method
        ss["file"] = str(p)
        subset_rows.append(ss)

        reg_dir = out_dir / "regime_summaries"
        reg_dir.mkdir(parents=True, exist_ok=True)
        if "regime_id" in df.columns:
            reg = summarize_by_regime(df, alpha=alpha)
            reg.to_csv(reg_dir / f"regime_{experiment}__{method}.csv", index=False)

    out = pd.DataFrame(summaries)
    p1 = out_dir / "main_results.csv"
    out.to_csv(p1, index=False)

    out2 = pd.DataFrame(subset_rows)
    p2 = out_dir / "subset_calibration_stats.csv"
    out2.to_csv(p2, index=False)
    return [p1, p2]
