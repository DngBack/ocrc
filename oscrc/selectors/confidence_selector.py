from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass
class SelectorDecision:
    accepted: bool
    score: float
    eta: float


class ConfidenceSelector:
    """Rule-based selector scores from softmax (frozen at stream time)."""

    def __init__(self, score_type: str = "max_softmax"):
        if score_type not in {"max_softmax", "negative_entropy", "margin", "atypicality"}:
            raise ValueError(f"Unknown score_type={score_type}")
        self.score_type = score_type

    def score(self, probs: np.ndarray) -> float:
        p = np.asarray(probs, dtype=np.float64).ravel()
        if self.score_type == "max_softmax":
            return float(np.max(p))
        if self.score_type == "negative_entropy":
            eps = 1e-12
            ent = float(-(p * np.log(p + eps)).sum())
            return float(-ent)
        if self.score_type == "atypicality":
            # Higher when distribution is flat / second mass is large (non-confidence signal)
            s = np.sort(p)
            if s.size < 2:
                return float(s[-1])
            return float(s[-2])
        # margin: top1 - top2
        s = np.sort(p)
        return float(s[-1] - s[-2]) if s.size >= 2 else float(s[-1])

    def decide(self, probs: np.ndarray, eta: float) -> SelectorDecision:
        sc = self.score(probs)
        return SelectorDecision(accepted=sc >= float(eta), score=sc, eta=float(eta))
