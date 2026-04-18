from __future__ import annotations

from dataclasses import dataclass


@dataclass
class SafeModeState:
    active: bool
    cooldown_remaining: int


class SafeModeController:
    """On alarm: boost eta, cap lambda (upper bound), optional cooldown."""

    def __init__(
        self,
        *,
        eta_boost: float,
        lambda_cap: float,
        cooldown: int,
    ):
        self.eta_boost = float(eta_boost)
        self.lambda_cap = float(lambda_cap)
        self.cooldown = int(cooldown)
        self._remaining = 0
        self._active = False

    def on_alarm(self) -> None:
        self._active = True
        self._remaining = self.cooldown

    def step(self) -> SafeModeState:
        if self._remaining > 0:
            self._remaining -= 1
        if self._remaining == 0:
            self._active = False
        return SafeModeState(active=self._active, cooldown_remaining=self._remaining)

    @property
    def active(self) -> bool:
        return self._active

    def safe_lambda_cap(self) -> float | None:
        return self.lambda_cap if self._active else None
