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
    drift_period: int = 800
    shift_strength: float = 1.2
    label_shift_strength: float = 0.8
    concept_rotation_deg: float = 25.0
    noise_std: float = 0.35
    enable_covariate_drift: bool = True
    enable_label_shift: bool = True
    enable_concept_drift: bool = True
    # full | covariate | concept | recurring | selection_stress
    drift_mode: str = "full"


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
        mode = (cfg.drift_mode or "full").lower()

        enable_cov = cfg.enable_covariate_drift
        enable_lab = cfg.enable_label_shift
        enable_con = cfg.enable_concept_drift
        shift_s = cfg.shift_strength
        noise_std = cfg.noise_std
        drift_period = cfg.drift_period

        if mode == "covariate":
            enable_cov, enable_lab, enable_con = True, False, False
        elif mode == "concept":
            enable_cov, enable_lab, enable_con = False, False, True
        elif mode == "recurring":
            enable_cov, enable_lab, enable_con = True, False, False
            drift_period = min(drift_period, 600)
        elif mode == "selection_stress":
            enable_cov, enable_lab, enable_con = True, True, True
            shift_s = cfg.shift_strength * 1.85
            noise_std = cfg.noise_std * 1.25
            drift_period = max(400, cfg.drift_period // 2)

        def sample_xy(n: int, regime: int) -> Tuple[np.ndarray, np.ndarray]:
            x = rng.normal(0, 1.0, size=(n, cfg.dim)).astype(np.float64)
            w = self.w_base.copy()
            if enable_con and regime % 2 == 1:
                theta = np.deg2rad(cfg.concept_rotation_deg) * (1 if regime > 0 else 0)
                rot = rng.normal(0, 1, size=cfg.dim)
                rot /= np.linalg.norm(rot) + 1e-8
                w = np.cos(theta) * w + np.sin(theta) * rot
                w /= np.linalg.norm(w) + 1e-8
            if enable_cov:
                x = x + (regime * shift_s) * np.linspace(0.1, 0.5, cfg.dim)
            logits = x @ w + rng.normal(0, noise_std, size=n)
            p = _sigmoid(logits)
            if enable_lab and regime >= 2:
                p = _sigmoid(logits + cfg.label_shift_strength * (regime - 1))
            y = (rng.random(n) < p).astype(np.int64)
            return x, y

        x_tr, y_tr = sample_xy(cfg.n_train, regime=0)
        x_ca, y_ca = sample_xy(cfg.n_calib, regime=0)

        xs, ys, regimes = [], [], []
        filled = 0
        while filled < cfg.n_stream:
            if mode == "recurring":
                regime = (filled // drift_period) % 2
            else:
                regime = (filled // drift_period) % 4
            need = int(min(drift_period, cfg.n_stream - filled))
            if need <= 0:
                break
            xb, yb = sample_xy(need, regime=regime)
            xs.append(xb)
            ys.append(yb)
            regimes.append(np.full(need, regime, dtype=np.int64))
            filled += need

        x_stream = np.concatenate(xs, axis=0)[: cfg.n_stream]
        y_stream = np.concatenate(ys, axis=0)[: cfg.n_stream]
        regime_ids = np.concatenate(regimes, axis=0)[: cfg.n_stream]
        return SplitData(x_tr, y_tr, x_ca, y_ca, x_stream, y_stream, regime_ids)
