from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol

import numpy as np
import torch.nn as nn


@dataclass
class PredictionOutput:
    probs: np.ndarray  # [N, C]
    pred: np.ndarray  # [N]
    confidence: np.ndarray  # max prob [N]
    entropy: np.ndarray  # [N]
    margin: np.ndarray  # top1 - top2 [N]


class _ProbaModel(Protocol):
    def predict_proba(self, x: np.ndarray) -> np.ndarray: ...


class PredictorWrapper:
    """Wraps TabularMLP (or any predict_proba) for selectors and sets."""

    def __init__(self, model: nn.Module | _ProbaModel):
        self.model = model

    def __call__(self, x: np.ndarray) -> PredictionOutput:
        probs = self.model.predict_proba(x)
        pred = probs.argmax(axis=-1)
        confidence = probs.max(axis=-1)
        eps = 1e-12
        ent = -(probs * np.log(probs + eps)).sum(axis=-1)
        s = np.sort(probs, axis=-1)
        margin = s[:, -1] - s[:, -2] if probs.shape[1] >= 2 else confidence
        return PredictionOutput(
            probs=probs.astype(np.float64),
            pred=pred.astype(np.int64),
            confidence=confidence.astype(np.float64),
            entropy=ent.astype(np.float64),
            margin=margin.astype(np.float64),
        )
