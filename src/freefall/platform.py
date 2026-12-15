"""Which OS this process runs on.

Every platform branch in Freefall goes through here. The IS_* constants are
computed once at import; the is_*() functions read sys.platform on every call
so tests can monkeypatch sys.platform.
"""
from __future__ import annotations

import sys

IS_WINDOWS = sys.platform == "win32"
IS_LINUX = sys.platform == "linux"
IS_MAC = not (IS_WINDOWS or IS_LINUX)


def is_windows() -> bool:
    return sys.platform == "win32"


def is_linux() -> bool:
    return sys.platform == "linux"


def is_mac() -> bool:
    return not (is_windows() or is_linux())


def os_name() -> str:
    if is_windows():
        return "Windows"
    if is_linux():
        return "Linux"
    return "macOS"


def primary_modifier() -> str:
    """The modifier the platform's shortcuts use: cmd on macOS, ctrl elsewhere."""
    return "cmd" if is_mac() else "ctrl"
