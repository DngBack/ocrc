from __future__ import annotations

from collections import deque
from dataclasses import dataclass

import numpy as np


@dataclass
class SchedulerState:
    eta: float
    rolling_selective_risk: float


class AcceptanceThresholdScheduler:
    """Online update of acceptance threshold eta_t from rolling selective loss."""

    def __init__(
        self,
        eta_init: float,
        *,
        window: int = 200,
        target_accept: float | None = None,
        eta_min: float = 0.05,
        eta_max: float = 0.99,
        increase_on_high_risk: float = 0.02,
        decay: float = 0.001,
        risk_high: float = 0.15,
    ):
        self.eta = float(eta_init)
        self.window = int(window)
        self.target_accept = target_accept
        self.eta_min = eta_min
        self.eta_max = eta_max
        self.increase_on_high_risk = increase_on_high_risk
        self.decay = decay
        self.risk_high = risk_high
        self._buf: deque[float] = deque(maxlen=self.window)
        self._acc_buf: deque[float] = deque(maxlen=self.window)

    def update(self, accepted: bool, loss: float | None) -> SchedulerState:
        if accepted and loss is not None:
            self._buf.append(float(loss))
        self._acc_buf.append(1.0 if accepted else 0.0)
        roll = float(np.mean(self._buf)) if self._buf else 0.0
        if roll > self.risk_high:
            self.eta = min(self.eta_max, self.eta + self.increase_on_high_risk)
        else:
            self.eta = max(self.eta_min, self.eta - self.decay)
        if self.target_accept is not None and self._acc_buf:
            acc = float(np.mean(self._acc_buf))
            if acc < self.target_accept - 0.05:
                self.eta = max(self.eta_min, self.eta - 0.01)
            elif acc > self.target_accept + 0.05:
                self.eta = min(self.eta_max, self.eta + 0.01)
        return SchedulerState(eta=float(self.eta), rolling_selective_risk=roll)

    def boost(self, delta: float) -> None:
        self.eta = min(self.eta_max, self.eta + float(delta))
