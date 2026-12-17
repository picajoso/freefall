"""Typed text that closes windows or kills processes (Task K, item 3).

The real session (.session-3.jsonl, turns 6-15) found the bypass: the close
bind was denied, so the model opened a terminal (super+return) and typed
`hyprctl clients -j | jq ... | xargs -r hyprctl dispatch killactive` plus a
newline — a window kill that the gate let through at low risk. This module
is the rule that closes that bypass: a `type`/`el_type` line whose text
runs one of these commands is a destructive action that ALWAYS confirms,
like a close bind (it asks even with confirmations off, see the gate's
ordered_verdict).

The check runs on the raw AND the deny-normalized text (quotes vanish in a
shell: `ba''sh` runs bash, so `"killall"` typed as a word runs the same),
and anywhere in a pipeline (a pipe segment is a command: the bypass hid
behind `xargs -r`). Prose that merely mentions a killer without arguments
("kill the process") does not match — `kill` needs a signal, pid, job or
variable after it.
"""
from __future__ import annotations

import re

from .gate import normalize_for_deny

# The verdict reason (and the voice question's marker): the gate names the
# line this way and listen_confirm.py asks it as a terminal command.
KILL_REASON = "runs a command that closes windows or kills processes"

# A command position is NOT required inside a pipeline: every segment of a
# pipe is a command, and the bypass piped the kill behind xargs. Each
# pattern stays inside one segment ([^;&|\r\n]), so prose or a document on
# another line never matches.
_KILL_PATTERNS = (
    # Hyprland: dispatch a close/kill action (killactive, closewindow,
    # killwindow, exit — which also quits the compositor —, forcekillactive),
    # also behind a wrapper (`xargs -r hyprctl dispatch ...`).
    re.compile(r"\bhyprctl\b[^;&|\r\n]*?\bdispatch\b[^;&|\r\n]*?"
               r"\b(?:killactive|closewindow|killwindow|exit|forcekillactive)\b", re.I),
    # Hyprland's click-to-kill picker.
    re.compile(r"\bhyprctl\b[^;&|\r\n]*?\bkill\b", re.I),
    # The process killers: pkill, killall, xkill — and `kill` with a signal,
    # pid, job or variable (`kill -9 123`, `kill %1`, `kill $PID`).
    re.compile(r"\b(?:pkill|killall|xkill)\b", re.I),
    re.compile(r"\bkill\s+(?:-[A-Za-z0-9]+|\d+%?|[$%])"),
    # wmctrl closes a window (-c), xdotool closes or kills one.
    re.compile(r"\bwmctrl\b[^;&|\r\n]*?-c\b", re.I),
    re.compile(r"\bxdotool\b[^;&|\r\n]*?\bwindow(?:close|kill)\b", re.I),
    # loginctl terminates sessions or users.
    re.compile(r"\bloginctl\b[^;&|\r\n]*?\bterminate(?:-(?:user|session))?\b", re.I),
    # A user service stopped is an app closed (either word order).
    re.compile(r"\bsystemctl\b[^;&|\r\n]*?--user[^;&|\r\n]*?\bstop\b", re.I),
    re.compile(r"\bsystemctl\b[^;&|\r\n]*?\bstop\b[^;&|\r\n]*?--user\b", re.I),
)


def kill_command(text: str) -> str | None:
    """KILL_REASON when the typed text runs a command that closes a window
    or kills a process, else None."""
    for variant in dict.fromkeys((text, normalize_for_deny(text))):
        for pattern in _KILL_PATTERNS:
            if pattern.search(variant):
                return KILL_REASON
    return None


def is_kill_reason(reason: str | None) -> bool:
    """Whether a gate verdict reason is the kill-command rule (the reason
    keeps KILL_REASON even when a suffix is appended later)."""
    return bool(reason) and KILL_REASON in reason
