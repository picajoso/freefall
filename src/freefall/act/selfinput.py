"""Freefall's own Escape presses, so the Linux Esc-twice brake can skip them.

On Linux the brake is a Hyprland `bindn` on Escape that cannot tell who
pressed the key. The input backend calls mark_own_escape() right before it
posts an Escape key_down; the brake ignores a press seen within WINDOW_S.

wtype makes Hyprland fire the brake's bind once per call, so the input
backend wraps it in own_input(): presses seen while such a call runs — and
for WINDOW_S after it ends — are ignored too.
"""
from __future__ import annotations

import threading
import time
from contextlib import contextmanager

WINDOW_S = 0.25

_lock = threading.Lock()
_last: float | None = None
_active: int = 0  # nesting depth of own_input() contexts


def mark_own_escape(now: float | None = None) -> None:
    global _last
    with _lock:
        _last = time.monotonic() if now is None else now


@contextmanager
def own_input():
    """Mark a window of our own input: own_escape_recent() is True from entry
    until WINDOW_S after the exit, however the context ends."""
    global _active
    mark_own_escape()  # the start: presses from now on may be ours
    with _lock:
        _active += 1
    try:
        yield
    finally:
        with _lock:
            _active -= 1
        mark_own_escape()  # the window outlives the call


def own_escape_recent(now: float | None = None, window: float = WINDOW_S) -> bool:
    now = time.monotonic() if now is None else now
    with _lock:
        if _active > 0:
            return True  # an own_input() context is running right now
        return _last is not None and 0 <= now - _last <= window


def reset() -> None:
    """For tests."""
    global _last, _active
    with _lock:
        _last = None
        _active = 0
