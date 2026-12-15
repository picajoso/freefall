"""Freefall's own Escape presses, so the Linux Esc-twice brake can skip them.

On Linux the brake is a Hyprland `bindn` on Escape that cannot tell who
pressed the key. The input backend calls mark_own_escape() right before it
posts an Escape key_down; the brake ignores a press seen within WINDOW_S.
"""
from __future__ import annotations

import threading
import time

WINDOW_S = 0.25

_lock = threading.Lock()
_last: float | None = None


def mark_own_escape(now: float | None = None) -> None:
    global _last
    with _lock:
        _last = time.monotonic() if now is None else now


def own_escape_recent(now: float | None = None, window: float = WINDOW_S) -> bool:
    now = time.monotonic() if now is None else now
    with _lock:
        return _last is not None and 0 <= now - _last <= window


def reset() -> None:
    """For tests."""
    global _last
    with _lock:
        _last = None
