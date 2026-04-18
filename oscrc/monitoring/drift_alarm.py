from __future__ import annotations


class DriftAlarm:
    """Fires once (rising edge) when martingale exceeds threshold after min_updates."""

    def __init__(self, threshold: float, min_updates: int = 0):
        self.threshold = float(threshold)
        self.min_updates = int(min_updates)
        self._n = 0
        self._latched = False

    def check(self, martingale_value: float) -> bool:
        self._n += 1
        if self._n < self.min_updates or self._latched:
            return False
        if float(martingale_value) >= self.threshold:
            self._latched = True
            return True
        return False

    def reset(self) -> None:
        self._latched = False
        self._n = 0
