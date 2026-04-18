from __future__ import annotations

from dataclasses import dataclass
from typing import Any, List, Literal, Optional

import numpy as np

from oscrc.calibration.risk_bounds import effective_sample_size, weighted_mean
from oscrc.calibration.subset_policy_strict import select_strict
from oscrc.calibration.subset_policy_weighted import select_weighted
from oscrc.calibration.subset_policy_window import select_window

Method = Literal["naive", "window", "strict", "weighted", "weighted_monitor"]

History = List[dict[str, Any]]


@dataclass
class CRCDecision:
    lam: float
    subset_size: int
    ess: float
    used_fallback: bool
    risk_curve: np.ndarray  # shape [G]


def _miss_matrix(P: np.ndarray, y: np.ndarray, lam_grid: np.ndarray, *, fallback_argmax: bool = True) -> np.ndarray:
    """Shape (n, G): 0/1 miss indicators per calibration row and lambda."""
    n, _C = P.shape
    am = P.argmax(axis=1)
    py = P[np.arange(n, dtype=int), y.astype(int)]
    maxp = P.max(axis=1)
    LG = lam_grid[None, :]
    nonempty = maxp[:, None] >= LG
    miss_nonempty = (py[:, None] < LG).astype(np.float64)
    miss_empty = (y.astype(int)[:, None] != am[:, None]).astype(np.float64)
    if fallback_argmax:
        return np.where(nonempty, miss_nonempty, miss_empty)
    return np.where(nonempty, miss_nonempty, 1.0)


class OnlineCRC:
    def __init__(self, alpha: float, lambda_grid: list[float]):
        self.alpha = float(alpha)
        self.lambda_grid = np.array(sorted(lambda_grid), dtype=np.float64)

    def choose_lambda(
        self,
        history: History,
        current_meta: dict[str, Any],
        method: Method,
        *,
        window_size: int,
        strict_min_size: int,
        strict_n_bins: int,
        weighted_decay: float,
        weighted_similarity_beta: float,
        safe_lambda_cap: Optional[float] = None,
    ) -> CRCDecision:
        used_fallback = False
        weights: Optional[np.ndarray] = None

        if method in ("weighted", "weighted_monitor"):
            idx, w = select_weighted(
                history,
                current_meta,
                decay=weighted_decay,
                similarity_beta=weighted_similarity_beta,
            )
            weights = w
        elif method == "strict":
            idx, _, fb = select_strict(
                history,
                current_meta,
                min_size=strict_min_size,
                n_bins=strict_n_bins,
            )
            used_fallback = fb
        elif method == "window":
            idx, _ = select_window(history, current_meta, window_size)
        else:  # naive
            idx = list(range(len(history)))

        if len(idx) == 0:
            lam = float(self.lambda_grid[0])
            return CRCDecision(
                lam=lam,
                subset_size=0,
                ess=0.0,
                used_fallback=True,
                risk_curve=np.zeros(len(self.lambda_grid)),
            )

        sub = [history[i] for i in idx]
        P = np.stack([np.asarray(h["probs"], dtype=np.float64).ravel() for h in sub], axis=0)
        yv = np.array([int(h["y"]) for h in sub], dtype=np.int64)
        M = _miss_matrix(P, yv, self.lambda_grid, fallback_argmax=True)

        if weights is not None:
            ww = weights[np.array(idx, dtype=int)].astype(np.float64)
            ww = ww / (ww.sum() + 1e-12)
            risk_curve = (M.T @ ww).astype(np.float64)
        else:
            risk_curve = M.mean(axis=0).astype(np.float64)

        chosen = float(self.lambda_grid[0])
        for lam, r in zip(self.lambda_grid, risk_curve):
            if r <= self.alpha + 1e-9:
                chosen = float(lam)
        if safe_lambda_cap is not None:
            chosen = min(chosen, float(safe_lambda_cap))

        ww = None if weights is None else weights[np.array(idx, dtype=int)]
        ess = float(len(sub)) if ww is None else effective_sample_size(ww)

        return CRCDecision(
            lam=chosen,
            subset_size=len(sub),
            ess=ess,
            used_fallback=used_fallback,
            risk_curve=risk_curve,
        )
