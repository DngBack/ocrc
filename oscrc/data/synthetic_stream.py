from __future__ import annotations

from dataclasses import dataclass
from typing import Tuple

import numpy as np


@dataclass
class SyntheticStreamConfig:
    seed: int = 0
    dim: int = 8
    n_train: int = 4000
    n_calib: int = 1500
    n_stream: int = 5000
    # regime alternates every `drift_period` steps in stream (for abrupt); gradual adds ramp
    drift_period: int = 800
    shift_strength: float = 1.2
    label_shift_strength: float = 0.8
    concept_rotation_deg: float = 25.0
    noise_std: float = 0.35
    enable_covariate_drift: bool = True
    enable_label_shift: bool = True
    enable_concept_drift: bool = True


@dataclass
class SplitData:
    x_train: np.ndarray
    y_train: np.ndarray
    x_calib: np.ndarray
    y_calib: np.ndarray
    x_stream: np.ndarray
    y_stream: np.ndarray
    regime_ids: np.ndarray


def _sigmoid(z: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(z, -30, 30)))


class SyntheticStreamBuilder:
    """Binary logistic stream with piecewise regimes (for alarm / shift analysis)."""

    def __init__(self, cfg: SyntheticStreamConfig):
        self.cfg = cfg
        rng = np.random.default_rng(cfg.seed)
        self._rng = rng
        self.w_base = rng.normal(0, 1.0, size=cfg.dim).astype(np.float64)
        self.w_base /= np.linalg.norm(self.w_base) + 1e-8

    def build(self) -> SplitData:
        cfg = self.cfg
        rng = self._rng

        def sample_xy(n: int, regime: int) -> Tuple[np.ndarray, np.ndarray]:
            x = rng.normal(0, 1.0, size=(n, cfg.dim)).astype(np.float64)
            w = self.w_base.copy()
            if cfg.enable_concept_drift and regime % 2 == 1:
                theta = np.deg2rad(cfg.concept_rotation_deg) * (1 if regime > 0 else 0)
                rot = rng.normal(0, 1, size=cfg.dim)
                rot /= np.linalg.norm(rot) + 1e-8
                w = np.cos(theta) * w + np.sin(theta) * rot
                w /= np.linalg.norm(w) + 1e-8
            if cfg.enable_covariate_drift:
                x = x + (regime * cfg.shift_strength) * np.linspace(0.1, 0.5, cfg.dim)
            logits = x @ w + rng.normal(0, cfg.noise_std, size=n)
            p = _sigmoid(logits)
            if cfg.enable_label_shift and regime >= 2:
                p = _sigmoid(logits + cfg.label_shift_strength * (regime - 1))
            y = (rng.random(n) < p).astype(np.int64)
            return x, y

        x_tr, y_tr = sample_xy(cfg.n_train, regime=0)
        x_ca, y_ca = sample_xy(cfg.n_calib, regime=0)

        xs, ys, regimes = [], [], []
        t = 0
        while len(xs) < cfg.n_stream:
            regime = (t // cfg.drift_period) % 4
            need = min(cfg.drift_period, cfg.n_stream - len(xs))
            xb, yb = sample_xy(need, regime=regime)
            xs.append(xb)
            ys.append(yb)
            regimes.append(np.full(need, regime, dtype=np.int64))
            t += need

        x_stream = np.concatenate(xs, axis=0)[: cfg.n_stream]
        y_stream = np.concatenate(ys, axis=0)[: cfg.n_stream]
        regime_ids = np.concatenate(regimes, axis=0)[: cfg.n_stream]
        return SplitData(x_tr, y_tr, x_ca, y_ca, x_stream, y_stream, regime_ids)
