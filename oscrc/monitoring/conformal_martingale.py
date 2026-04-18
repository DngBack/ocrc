from __future__ import annotations

import math


class PowerMartingale:
    """Simple multiplicative e-process style update on conformal p-values (power martingale sketch)."""

    def __init__(self, beta: float = 0.05):
        self.beta = float(beta)
        self._log_value = 0.0

    @property
    def value(self) -> float:
        return float(math.exp(min(self._log_value, 700.0)))  # avoid inf

    def update(self, p_value: float) -> float:
        p = float(min(max(p_value, 1e-9), 1.0 - 1e-9))
        # multiplicative factor p^{-beta} increases when p is small (evidence against exchangeability)
        self._log_value += -self.beta * math.log(p)
        return self.value

    def reset(self) -> None:
        self._log_value = 0.0
