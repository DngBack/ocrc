from __future__ import annotations

from pathlib import Path

import pandas as pd

from oscrc.metrics.selective_metrics import summarize_stream


def export_tables(input_dir: str | Path, out_dir: str | Path) -> Path:
    input_dir = Path(input_dir)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    summaries = []
    for p in sorted(input_dir.rglob("stream_log.csv")):
        df = pd.read_csv(p)
        method = p.parent.name
        summ = summarize_stream(df, alpha=0.1)
        summ["method"] = method
        summ["file"] = str(p)
        summaries.append(summ)
    out = pd.DataFrame(summaries)
    path = out_dir / "main_results.csv"
    out.to_csv(path, index=False)
    return path
