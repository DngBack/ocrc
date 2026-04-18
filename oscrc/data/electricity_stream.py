from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from oscrc.data.synthetic_stream import SplitData


@dataclass
class ElectricityConfig:
    seed: int = 0
    train_frac: float = 0.1
    calib_frac: float = 0.1


def _encode_labels(y) -> np.ndarray:
    import pandas as pd

    if hasattr(y, "cat"):
        y = y.astype(str).to_numpy()
    y = np.asarray(y)
    if y.dtype.kind in {"U", "S", "O"}:
        uniq = pd.Series(y).unique()
        m = {u: i for i, u in enumerate(uniq)}
        return np.array([m[v] for v in y], dtype=np.int64)
    return y.astype(np.int64)


def build_electricity_stream(cfg: ElectricityConfig) -> SplitData:
    """Time-ordered Electricity (OpenML); fallback to synthetic tabular if fetch fails."""
    rng = np.random.default_rng(cfg.seed)
    X = None
    y = None
    try:
        from sklearn.datasets import fetch_openml

        data = fetch_openml(data_id=151, parser="auto")  # Electricity
        X = np.asarray(data.data, dtype=np.float64)
        X = np.nan_to_num(X, nan=0.0, posinf=0.0, neginf=0.0)
        y_raw = data.target
        y = _encode_labels(y_raw)
    except Exception:
        n = 8000
        X = rng.normal(size=(n, 8)).astype(np.float64)
        logits = X @ rng.normal(size=8) + rng.normal(size=n) * 0.2
        y = (logits > 0).astype(np.int64)

    n = X.shape[0]
    n_train = int(n * cfg.train_frac)
    n_calib = int(n * cfg.calib_frac)
    n_stream = n - n_train - n_calib
    x_train, y_train = X[:n_train], y[:n_train]
    x_calib, y_calib = X[n_train : n_train + n_calib], y[n_train : n_train + n_calib]
    x_stream, y_stream = X[n_train + n_calib :], y[n_train + n_calib :]
    regime_ids = np.zeros(len(y_stream), dtype=np.int64)
    return SplitData(x_train, y_train, x_calib, y_calib, x_stream, y_stream, regime_ids)
