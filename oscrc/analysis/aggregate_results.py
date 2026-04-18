from __future__ import annotations

from pathlib import Path

import pandas as pd


def aggregate_runs(input_dir: str | Path) -> pd.DataFrame:
    """Collect all stream_log.csv under input_dir."""
    input_dir = Path(input_dir)
    rows = []
    for p in sorted(input_dir.rglob("stream_log.csv")):
        method = p.parent.name
        df = pd.read_csv(p)
        rows.append({"path": str(p), "method": method, "rows": len(df)})
    return pd.DataFrame(rows)
