from __future__ import annotations

from pathlib import Path
from typing import Any, Mapping

import pandas as pd

LOG_COLUMNS = [
    "t",
    "method",
    "accepted",
    "selector_score",
    "eta_t",
    "lambda_t",
    "loss",
    "set_size",
    "subset_size",
    "ess",
    "subset_avg_recency",
    "subset_avg_similarity",
    "weight_concentration",
    "martingale_value",
    "alarm",
    "safe_mode",
    "regime_id",
    "used_fallback_subset",
    "p_value",
    "weighted_miss_aux",
    "alpha_effective",
]


class CSVLogger:
    def __init__(self) -> None:
        self.rows: list[dict[str, Any]] = []

    def log(self, row: Mapping[str, Any]) -> None:
        self.rows.append(dict(row))

    def to_frame(self) -> pd.DataFrame:
        return pd.DataFrame(self.rows)

    def save(self, path: str | Path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        df = self.to_frame()
        for c in LOG_COLUMNS:
            if c not in df.columns:
                df[c] = None
        df = df[LOG_COLUMNS]
        df.to_csv(path, index=False)
