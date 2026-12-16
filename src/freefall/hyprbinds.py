"""This machine's Hyprland key binds (Linux), read once from `hyprctl binds -j`.

Used to tell the planner the real shortcuts, to spot toggles (pressing one
twice undoes it), to spot launch combos (their app needs a longer wait) and
to make the gate ask before binds that close windows, lock or power off.
Empty when hyprctl or a Hyprland session is unavailable.
"""
from __future__ import annotations

import json
import os
import re
import subprocess

# Freefall key names for Hyprland modmask bits: cmd = super, option = alt.
MOD_NAMES = ((64, "cmd"), (4, "control"), (8, "option"), (1, "shift"))
TOGGLE_WORDS = ("toggle", "cycle", "full screen", "fullscreen", "pop window out")
DESTRUCTIVE_WORDS = ("close", "kill", "power", "lock system", "log out", "logout", "shut down", "shutdown",
                     "reboot", "suspend")
# Descriptions of the binds that start an app or open the menu. The brain
# gives a launch combo a longer app-response wait: apps take seconds to
# appear and the short wait called a still loading terminal "no effect".
LAUNCH_WORDS = ("launch", "open", "terminal", "browser", "file manager", "launcher",
                "menu", "editor", "music", "email")

_binds: list[dict] | None = None


def load_binds() -> list[dict]:
    global _binds
    if _binds is not None:
        return _binds
    binds: list[dict] = []
    try:
        if os.environ.get("HYPRLAND_INSTANCE_SIGNATURE"):
            out = subprocess.run(["hyprctl", "binds", "-j"], capture_output=True, text=True, timeout=2).stdout
            binds = [b for b in json.loads(out) if isinstance(b, dict)]
    except Exception:
        binds = []
    _binds = binds
    return binds


def combo_keys(bind: dict) -> frozenset[str] | None:
    key = str(bind.get("key") or "").lower()
    if not key or bind.get("mouse"):
        return None
    mods = [n for m, n in MOD_NAMES if int(bind.get("modmask", 0)) & m]
    return frozenset(mods + [key])


def combos_matching(words: tuple[str, ...]) -> set[frozenset[str]]:
    """Key sets of the binds whose description contains one of `words`
    (whole words, case-insensitive)."""
    pattern = re.compile(r"(?<!\w)(" + "|".join(re.escape(w) for w in words) + r")(?!\w)", re.IGNORECASE)
    found = set()
    for b in load_binds():
        keys = combo_keys(b)
        if keys and pattern.search(str(b.get("description") or "")):
            found.add(keys)
    return found


def describe(keys: frozenset[str]) -> str:
    """The description of the bind with these keys, or ""."""
    for b in load_binds():
        if combo_keys(b) == keys:
            return str(b.get("description") or "")
    return ""


def is_launch_combo(keys: frozenset[str]) -> bool:
    """True when the bind with these keys starts an app or opens the menu.

    Toggles and destructive binds never count even when their description
    contains a launch word ("Toggle menu", "Power menu"): they change or
    close something rather than open it. "Close window" has no launch word
    to begin with, so it stays out by the word list itself."""
    if keys in combos_matching(TOGGLE_WORDS) or keys in combos_matching(DESTRUCTIVE_WORDS):
        return False
    return keys in combos_matching(LAUNCH_WORDS)
