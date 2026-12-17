"""Kill switch: Esc twice within 1 s stops everything. Pure logic + flag."""
from __future__ import annotations

import threading


class KillSwitch:
    def __init__(self, window_s: float = 1.0):
        self.window_s = window_s
        self._last_esc: float | None = None
        self._stopped = threading.Event()
        self.reason: str | None = None

    def on_escape(self, t: float) -> bool:
        """Feed an Esc key-down at time t (seconds). True if this triggers the stop."""
        if self._last_esc is not None and 0 <= t - self._last_esc <= self.window_s:
            self.trigger("Esc pressed twice")
            self._last_esc = None
            return True
        self._last_esc = t
        return False

    def trigger(self, reason: str) -> None:
        if not self._stopped.is_set():
            self.reason = reason
            self._stopped.set()

    def reset(self) -> None:
        """Re-arm after a stop. Hands-free mode (freefall listen) keeps the
        session alive across orders: Esc x2 stops the CURRENT task only, and
        the session re-arms the switch before the next order runs."""
        self._stopped.clear()
        self._last_esc = None
        self.reason = None

    @property
    def stopped(self) -> bool:
        return self._stopped.is_set()
