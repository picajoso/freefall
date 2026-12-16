"""Display enumeration and cursor position via Hyprland (`hyprctl`).

`hyprctl monitors -j` reports physical width/height but logical (scaled)
x/y, so dividing by the scale factor puts geometry back in logical pixels,
matching DisplayGeometry and the rectangles grim captures with.
"""
from __future__ import annotations

import json
import os
import subprocess

from ..types import DisplayGeometry

# hyprctl monitor id + 1 -> output name, refreshed by list_displays() for
# GrimBackend to pass to `grim -o`.
_NAMES: dict[int, str] = {}


def _hyprctl_json(args: list[str]):
    if not os.environ.get("HYPRLAND_INSTANCE_SIGNATURE"):
        raise OSError("HYPRLAND_INSTANCE_SIGNATURE is not set: hyprctl needs a running Hyprland session")
    try:
        proc = subprocess.run(["hyprctl", *args], capture_output=True, text=True, timeout=2)
    except FileNotFoundError as exc:
        raise OSError("hyprctl not found: install Hyprland and run Freefall inside a Hyprland session") from exc
    if proc.returncode != 0:
        raise OSError(f"hyprctl {' '.join(args)} failed: {proc.stderr.strip() or proc.returncode}")
    return json.loads(proc.stdout)


def list_displays() -> list[DisplayGeometry]:
    monitors = _hyprctl_json(["monitors", "-j"])
    found: list[DisplayGeometry] = []
    _NAMES.clear()
    for m in monitors:
        if m.get("disabled"):
            continue
        scale = float(m.get("scale") or 1.0)
        display_id = int(m["id"]) + 1
        _NAMES[display_id] = str(m.get("name") or "")
        found.append(
            DisplayGeometry(
                display_id=display_id,
                x=float(m["x"]),
                y=float(m["y"]),
                width_pt=float(m["width"]) / scale,
                height_pt=float(m["height"]) / scale,
                scale=scale,
                is_main=bool(m.get("focused")),
            )
        )
    found.sort(key=lambda d: (not d.is_main, d.x, d.y))
    return found


def monitor_name(display_id: int) -> str | None:
    """Output name of the display from the last list_displays() call, if any."""
    return _NAMES.get(display_id)


def cursor_position() -> tuple[float, float]:
    pos = _hyprctl_json(["cursorpos", "-j"])
    return float(pos["x"]), float(pos["y"])


def focused_window() -> str:
    """'class "title"' of the focused window, or "" when unknown. Window
    titles come from apps (a web page sets its own): untrusted text."""
    try:
        win = _hyprctl_json(["activewindow", "-j"])
    except Exception:
        return ""
    if not isinstance(win, dict) or not win.get("class"):
        return ""
    title = " ".join(str(win.get("title", "")).split())[:80]
    return f'{win["class"]} "{title}"'
