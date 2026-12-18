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


def focused_window() -> str | None:
    """'class "title"' of the focused window. "" when Hyprland answers but no
    window has the keyboard focus (an empty workspace returns {} or an object
    without a class); None when the focus cannot be known (hyprctl unavailable
    or failed). Window titles come from apps (a web page sets its own):
    untrusted text."""
    try:
        win = _hyprctl_json(["activewindow", "-j"])
    except Exception:
        return None  # no answer: the focus is unknown, not "none"
    if not isinstance(win, dict) or not win.get("class"):
        return ""  # answered: nothing is focused
    title = " ".join(str(win.get("title", "")).split())[:80]
    return f'{win["class"]} "{title}"'


def window_addresses() -> list[str]:
    """The address of every Hyprland client window, in hyprctl order.

    A launched app can open its window before the screenshot shows a change
    (the terminal of super+return takes seconds to appear), so the brain
    compares this list before and after a launch press: an address that was
    not there is the reaction. Raises when hyprctl is unavailable; callers
    guard."""
    clients = _hyprctl_json(["clients", "-j"])
    return [str(c["address"]) for c in clients if isinstance(c, dict) and c.get("address")]


def window_snapshot() -> list[dict]:
    """One dict per Hyprland client window: address, class, title.

    The brain's OS evidence (src/freefall/brain/loop.py, _os_evidence)
    compares two of these snapshots around an `expect` claim: an address
    that was not there is a window that appeared, a title that changed under
    one address is a retitled window. Titles are app text: untrusted.
    Raises when hyprctl is unavailable; callers guard and treat the failure
    as "unknown", never as "no windows"."""
    clients = _hyprctl_json(["clients", "-j"])
    snap = []
    for c in clients:
        if not isinstance(c, dict) or not c.get("address"):
            continue
        # Same visibility rule as window_list(): unmapped and hidden clients
        # are not on screen, so they are not part of what the evidence saw.
        if not c.get("mapped", True) or c.get("hidden"):
            continue
        snap.append(
            {
                "address": str(c["address"]),
                "class": str(c.get("class", "?")),
                "title": " ".join(str(c.get("title", "")).split())[:80],
            }
        )
    return snap


_SHELLS = {"bash", "sh", "zsh", "fish", "dash", "nu", "sudo", "login"}


def _identity(c: dict) -> dict:
    """What makes a window 'the same window': address, pid, class and geometry.

    Deliberately excludes the title (apps retitle themselves — a page load
    would look like a different window) and focusHistoryID (it changes with
    every focus change, which is not the target changing)."""
    at, size = c.get("at", (0, 0)), c.get("size", (0, 0))
    return {
        "address": str(c.get("address")),
        "pid": int(c.get("pid", 0) or 0),
        "class": str(c.get("class", "?")),
        "at": (int(at[0]), int(at[1])),
        "size": (int(size[0]), int(size[1])),
    }


def _on_screen(c: dict) -> bool:
    """Mapped and not hidden: the same visibility rule window_snapshot uses."""
    return bool(c.get("address")) and c.get("mapped", True) and not c.get("hidden")


def _client_box(c: dict) -> tuple[int, int, int, int] | None:
    """The client's (x, y, w, h) as ints, None when the fields are unusable."""
    at, size = c.get("at", (0, 0)), c.get("size", (0, 0))
    try:
        ax, ay = int(at[0]), int(at[1])
        w, h = int(size[0]), int(size[1])
    except (TypeError, ValueError, IndexError):
        return None
    return ax, ay, w, h


def _raw_at(clients: list, x: int, y: int) -> dict | None:
    """The RAW client dict of the topmost window covering (x, y), or None.

    Same selection rule as identity_at (highest focusHistoryID on top, list
    order as the fallback for older Hyprland) but keeping the whole client,
    so callers can read the title and pid identity_at deliberately drops."""
    best: dict | None = None
    best_key: tuple[int, int] | None = None
    for index, c in enumerate(clients):
        if not isinstance(c, dict) or not _on_screen(c):
            continue
        box = _client_box(c)
        if box is None:
            continue
        ax, ay, w, h = box
        if not (ax <= x < ax + w and ay <= y < ay + h):
            continue
        fh = c.get("focusHistoryID")
        key = (int(fh) if isinstance(fh, int) else -1, index)
        if best_key is None or key > best_key:
            best_key, best = key, c
    return best


def identity_at(clients: list, x: int, y: int) -> dict | None:
    """The identity of the topmost client covering (x, y), or None if none does.

    clients is the raw `hyprctl clients -j` list (or any list of client dicts).
    On overlap the topmost window wins: the highest focusHistoryID is on top,
    and when that field is absent (older Hyprland) hyprctl's list order is the
    fallback — later entries are more recently raised."""
    best = _raw_at(clients, x, y)
    return _identity(best) if best is not None else None


def visible_clients() -> list:
    """The on-screen clients from `hyprctl clients -j`, raw dicts.

    Raises when hyprctl is unavailable; callers must treat that as 'unknown',
    never as 'no windows'."""
    clients = _hyprctl_json(["clients", "-j"])
    return [c for c in clients if isinstance(c, dict) and _on_screen(c)]


def window_at(x: int, y: int) -> dict | None:
    """The identity of the window covering (x, y) right now, None when no
    window covers it (desktop). Raises when hyprctl is unavailable; callers
    treat the failure as 'unknown' and skip the check, never as 'changed'."""
    return identity_at(_hyprctl_json(["clients", "-j"]), x, y)


def focused_identity() -> dict | None:
    """The identity of the focused window via `activewindow -j`; None when the
    focus is unknown or nothing is focused (an empty workspace answers with {}
    or a class-less object). Raises when hyprctl is unavailable."""
    win = _hyprctl_json(["activewindow", "-j"])
    if not isinstance(win, dict) or not win.get("address"):
        return None
    return _identity(win)


def focused_window_box(frame_w: int, frame_h: int) -> tuple[tuple[int, int, int, int], str] | None:
    """The focused window's box in screenshot pixels, and its label
    ('class "title"', window_list's style for titles).

    Mapping is exactly window_list's: the capture is of the FIRST monitor
    (display 1), so the first monitor's logical space maps onto the frame
    (frame_w / (width/scale) per axis) and the focused client's at/size
    (logical px) become a frame box. None when the box is empty after
    clipping to the frame, when nothing is focused (activewindow answers {}
    or has no address) or when no monitor is listed. Raises OSError outside
    Hyprland; callers guard (brain/loop.py's _focused_window_box does).
    Titles are app text: untrusted."""
    monitors = _hyprctl_json(["monitors", "-j"])
    win = _hyprctl_json(["activewindow", "-j"])
    if not monitors or not isinstance(win, dict) or not win.get("address"):
        return None
    box = _client_box(win)
    if box is None:
        return None
    mon = monitors[0]
    sx = frame_w / max(1, mon.get("width", 1) / mon.get("scale", 1))
    sy = frame_h / max(1, mon.get("height", 1) / mon.get("scale", 1))
    x, y, w, h = box
    left = max(0, int((x - mon.get("x", 0)) * sx))
    top = max(0, int((y - mon.get("y", 0)) * sy))
    right = min(frame_w, int((x + w - mon.get("x", 0)) * sx))
    bottom = min(frame_h, int((y + h - mon.get("y", 0)) * sy))
    if right <= left or bottom <= top:
        return None  # the window is not on the captured monitor
    title = " ".join(str(win.get("title", "")).split())[:60]
    return (left, top, right, bottom), f'{win.get("class", "?")} "{title}"'


def _process_tree() -> tuple[dict[int, list[int]], dict[int, str]]:
    children: dict[int, list[int]] = {}
    names: dict[int, str] = {}
    for entry in os.listdir("/proc"):
        if not entry.isdigit():
            continue
        try:
            with open(f"/proc/{entry}/stat", "rb") as f:
                stat = f.read().decode(errors="replace")
        except OSError:
            continue
        # comm is in parentheses and may contain spaces; ppid follows the last ')'
        name = stat[stat.find("(") + 1:stat.rfind(")")]
        rest = stat[stat.rfind(")") + 2:].split()
        if len(rest) < 2:
            continue
        pid, ppid = int(entry), int(rest[1])
        names[pid] = name
        children.setdefault(ppid, []).append(pid)
    return children, names


def _running_in(pid: int, children: dict[int, list[int]], names: dict[int, str], limit: int = 3) -> list[str]:
    """Programs started inside a window's process (shells skipped), nearest first."""
    found: list[str] = []
    queue = list(children.get(pid, []))
    while queue and len(found) < limit:
        p = queue.pop(0)
        name = names.get(p, "")
        if name and name not in _SHELLS and name not in found:
            found.append(name)
        queue.extend(children.get(p, []))
    return found


# AI agents and agent multiplexers whose terminal is the user's own console:
# keys typed into such a window reach the agent as user messages, never a
# shell (the live failure brain/loop.py's agent_console guard exists for: the
# model typed mkdir into the foot terminal where herdr and Claude Code run,
# and Claude received it as a chat message). A window whose process tree
# contains one of these is protected — Freefall opens a NEW terminal instead.
# The one exception is a browser's native-messaging host (Chromium spawns
# Claude-in-Chrome as a child: claude --chrome-native-host): is_agent_console
# reads the candidate's cmdline and skips it — the browser is not the user's
# console (brain/loop.py's window-class gate keeps browsers out too).
PROTECTED_PROGRAMS = {"claude", "herdr", "opencode", "codex", "hermes", "aider"}

# is_agent_console's walk limits. A terminal's tree is shallow (window ->
# shell -> agent -> tool), and the caps keep a runaway descendant tree from
# stalling the live loop, which asks this on every type/return line.
_AGENT_CONSOLE_DEPTH = 8
_AGENT_CONSOLE_PROCS = 200


def _native_messaging_host(pid: int) -> bool:
    """Whether the process was launched as a browser native-messaging host.
    The live bug: Chromium spawns the Claude-in-Chrome host as a child
    (claude --chrome-native-host), so a BROWSER window's tree held a name
    from PROTECTED_PROGRAMS and the agent-console guard held every type and
    Enter while the browser was focused — the model could never type a URL.
    The host is not the user's agent console: keys typed into the browser
    reach the page, never the agent. Reads /proc/<pid>/cmdline only for
    candidates already named in PROTECTED_PROGRAMS (cheap); an argument
    after argv[0] carrying "native-host"/"native-messaging" marks the host
    (argv[0] is a path the distro chose, not what the process was asked to
    do). An unreadable cmdline answers False — the caller then keeps the
    candidate as before; the window-class gate in brain/loop already keeps
    browsers out, so this can never unhold one."""
    try:
        with open(f"/proc/{pid}/cmdline", "rb") as f:
            raw = f.read()
    except OSError:
        return False
    argv = [a for a in raw.decode(errors="replace").split("\x00") if a]
    return any("native-host" in arg or "native-messaging" in arg for arg in argv[1:])


def is_agent_console(pid: int) -> bool:
    """Whether the process of a window (the "pid" of hyprctl clients /
    activewindow) has an AI agent or agent multiplexer among its DESCENDANTS:
    the window is then the user's agent console and typing into it reaches
    the agent, not a shell. Only descendants count — the window process
    itself (foot, alacritty, ...) is the terminal; the agent runs inside it.
    A protected name that is a browser's native-messaging host
    (_native_messaging_host) does not count. Reuses _process_tree() (the
    same /proc walk window_list's "running prog" uses); any read error
    answers False, because the guard must never hold typing just because
    /proc could not be read."""
    if pid <= 0:
        return False
    try:
        children, names = _process_tree()
    except Exception:
        return False  # /proc unreadable: unknown is never "protected"
    frontier = [pid]
    seen = 0
    for _ in range(_AGENT_CONSOLE_DEPTH):
        nxt: list[int] = []
        for p in frontier:
            for child in children.get(p, ()):
                seen += 1
                if seen > _AGENT_CONSOLE_PROCS:
                    return False  # too big a tree: stop looking, never block
                if names.get(child) in PROTECTED_PROGRAMS \
                        and not _native_messaging_host(child):
                    return True
                nxt.append(child)
        if not nxt:
            return False
        frontier = nxt
    return False


def window_list(frame_w: int, frame_h: int, grid: bool = False, max_windows: int = 12) -> list[str]:
    """One line per window on the monitors' visible workspaces: its class,
    title, what runs inside it (for terminals: hermes, nvim, ...) and its
    center in screenshot coordinates (or on the 0-1000 grid). Titles are
    app text: untrusted. Empty when hyprctl is unavailable."""
    try:
        monitors = _hyprctl_json(["monitors", "-j"])
        clients = _hyprctl_json(["clients", "-j"])
    except Exception:
        return []
    if not monitors:
        return []
    # The capture is of the first monitor (display 1): map its logical space.
    mon = monitors[0]
    visible = {m.get("activeWorkspace", {}).get("id") for m in monitors}
    sx = frame_w / max(1, mon.get("width", 1) / mon.get("scale", 1))
    sy = frame_h / max(1, mon.get("height", 1) / mon.get("scale", 1))
    children, names = _process_tree()
    lines = []
    for c in clients:
        if not c.get("mapped", True) or c.get("hidden") or c.get("workspace", {}).get("id") not in visible:
            continue
        (x, y), (w, h) = c.get("at", (0, 0)), c.get("size", (0, 0))
        cx, cy = (x + w / 2 - mon.get("x", 0)) * sx, (y + h / 2 - mon.get("y", 0)) * sy
        if not (0 <= cx < frame_w and 0 <= cy < frame_h):
            continue
        if grid:
            cx, cy = cx * 1000 / frame_w, cy * 1000 / frame_h
        title = " ".join(str(c.get("title", "")).split())[:60]
        inside = _running_in(int(c.get("pid", 0) or 0), children, names)
        run = f", running {' > '.join(inside)}" if inside else ""
        float_ = ", floating" if c.get("floating") else ""
        lines.append(f'{c.get("class", "?")} "{title}"{run}{float_}, center {round(cx)} {round(cy)}')
        if len(lines) >= max_windows:
            break
    return lines


def monitor_reserved(display: DisplayGeometry) -> tuple[int, int, int, int] | None:
    """The monitor's reserved margins [left, top, right, bottom] in logical px
    (the "reserved" field of `hyprctl monitors -j`): the strips the desktop
    bar keeps for itself, which tiled windows never cover. The loop's pixel
    comparisons mask them out (brain/marks.py mask_rects): the bar's clock
    ticks every second and is never the action's effect. None when hyprctl is
    unavailable or the monitor is not listed; callers treat that as "unknown",
    never as "no bar"."""
    monitors = _hyprctl_json(["monitors", "-j"])
    for m in monitors:
        if not isinstance(m, dict) or int(m.get("id", -2)) + 1 != display.display_id:
            continue
        reserved = m.get("reserved")
        if not isinstance(reserved, list) or len(reserved) != 4:
            return None
        return tuple(int(v) for v in reserved)
    return None


def freefall_dialogs() -> list[dict]:
    """Every window Freefall has open right now asking the USER something —
    confirmation, ask and clarify all travel in these same windows — as rows
    with at/size in logical px, the global space Mapping.for_frame(frame)
    .to_global produces, so a frame point can be tested against them: the GTK
    script (class org.freefall.confirm, tools/confirm-dialog) or zenity asked
    with the exact title "Freefall" (gate.desktop_confirm for confirmations
    and asks, gate.desktop_ask_text's zenity --entry for clarify; the same
    convention as brain/loop.py _is_confirm_dialog, narrowed to the dialog's
    own windows). They float over the screen while the agent waits for an
    answer: the loop masks them out of its pixel comparisons and never lets
    the model act on them (the model answering its own question is the real
    failure). Raises when hyprctl is unavailable; callers guard and treat the
    failure as "unknown"."""
    clients = _hyprctl_json(["clients", "-j"])
    found = []
    for c in clients:
        if not isinstance(c, dict) or not c.get("address"):
            continue
        # Same visibility rule as window_snapshot(): hidden clients are not on
        # screen, so they mask nothing.
        if not c.get("mapped", True) or c.get("hidden"):
            continue
        cls = str(c.get("class", "")).lower()
        title = " ".join(str(c.get("title", "")).split())
        if cls != "org.freefall.confirm" and not (cls == "zenity" and title == "Freefall"):
            continue
        at, size = c.get("at"), c.get("size")
        if not isinstance(at, list) or len(at) != 2 or not isinstance(size, list) or len(size) != 2:
            continue
        found.append({"class": cls, "title": title,
                      "at": (float(at[0]), float(at[1])), "size": (float(size[0]), float(size[1]))})
    return found


def freefall_dialog_at(x: float, y: float) -> dict | None:
    """The dialog row from freefall_dialogs() covering the global point
    (x, y), None when no dialog covers it. brain/loop.py holds a pointer
    action whose point lands on one: the window is Freefall's own question
    to the user, and the answer is theirs alone. Raises when hyprctl is
    unavailable; callers guard and treat the failure as "unknown", never
    as "no dialog"."""
    for d in freefall_dialogs():
        ax, ay = d["at"]
        w, h = d["size"]
        if ax <= x < ax + w and ay <= y < ay + h:
            return d
    return None


def focused_window_detail() -> str | None:
    """The focused window as 'class "title", running prog'. "" when Hyprland
    answers and no window has the keyboard focus; None when it cannot be known
    (hyprctl unavailable or failed) — same split as focused_window()."""
    try:
        win = _hyprctl_json(["activewindow", "-j"])
    except Exception:
        return None
    if not isinstance(win, dict) or not win.get("class"):
        return ""
    children, names = _process_tree()
    inside = _running_in(int(win.get("pid", 0) or 0), children, names)
    title = " ".join(str(win.get("title", "")).split())[:60]
    return f'{win["class"]} "{title}"' + (f", running {' > '.join(inside)}" if inside else "")


def desktop_box() -> tuple[int, int, int, int] | None:
    """The bounding box (x0, y0, x1, y1) of all enabled monitors in Hyprland
    LOGICAL coordinates — the same space clients' at/size live in. The spoken
    confirmation question points at a window relative to the SCREEN ("de
    abajo a la derecha"), never at raw coordinates. None when the monitors
    cannot be read (no Hyprland session): the question then falls back to
    the title, never on a guess."""
    monitors = _hyprctl_json(["monitors", "-j"])
    x0s, y0s, x1s, y1s = [], [], [], []
    for m in monitors:
        if not isinstance(m, dict) or m.get("disabled"):
            continue
        scale = float(m.get("scale") or 1.0) or 1.0
        x, y = float(m.get("x", 0)), float(m.get("y", 0))
        w, h = float(m.get("width", 0)) / scale, float(m.get("height", 0)) / scale
        x0s.append(x)
        y0s.append(y)
        x1s.append(x + w)
        y1s.append(y + h)
    if not x0s:
        return None
    return int(min(x0s)), int(min(y0s)), int(max(x1s)), int(max(y1s))


def _window_row(c: dict) -> dict:
    """One client as the window-target row the confirmation needs: class,
    title (untrusted app text), the rectangle in Hyprland GLOBAL layout
    coordinates (exactly `at`/`size`, logical px, multi-monitor offsets
    included), pid and address."""
    at, size = c.get("at", (0, 0)), c.get("size", (0, 0))
    return {
        "class": str(c.get("class", "?")),
        "title": " ".join(str(c.get("title", "")).split())[:80],
        "at": (int(at[0]), int(at[1])),
        "size": (int(size[0]), int(size[1])),
        "pid": int(c.get("pid", 0) or 0),
        "address": str(c.get("address", "")),
    }


def window_target(point: tuple[int, int] | None = None) -> dict | None:
    """The window a confirmation would act on, with everything the spoken
    question and the status highlight need: the row of _window_row plus
    `peers`, the centers (x, y) of the OTHER visible windows sharing its
    class — the position words ("la de arriba a la derecha") exist only when
    2+ windows share the class.

    `point` None: the FOCUSED window (`activewindow -j` — what a key press
    acts on); else the topmost window covering the point (`clients -j`
    geometry — what a click acts on). None when the window cannot be known
    (hyprctl unavailable, nothing focused, no window at the point): callers
    then ask without naming a window, never on a guess. Titles and classes
    are untrusted app text."""
    if point is None:
        win = _hyprctl_json(["activewindow", "-j"])
        if not isinstance(win, dict) or not win.get("address"):
            return None
        row = _window_row(win)
    else:
        raw = _raw_at(_hyprctl_json(["clients", "-j"]), point[0], point[1])
        if raw is None:
            return None
        row = _window_row(raw)
    peers = []
    class_rows = []
    try:
        for c in _hyprctl_json(["clients", "-j"]):
            if not isinstance(c, dict) or not _on_screen(c):
                continue
            if str(c.get("class", "?")) != row["class"]:
                continue
            box = _client_box(c)
            if box is None:
                continue
            ax, ay, w, h = box
            if str(c.get("address", "")) == row["address"]:
                class_rows.append(row)  # the target itself, geometry included
                continue
            peers.append((ax + w // 2, ay + h // 2))
            class_rows.append(_window_row(c))
    except Exception:
        peers = []  # unknown peers: no position words, the name still stands
        class_rows = []
    if not any(r.get("address") == row["address"] for r in class_rows):
        class_rows.insert(0, row)  # the target is always in its own group
    row["peers"] = peers
    # Every visible window of the same class as rows (geometry included): the
    # spoken question counts the windows sharing its SPEAKABLE name (Task K
    # item 5 — "la primera de las tres"); the grouping is the caller's, the
    # geometry is this module's.
    row["class_rows"] = class_rows
    # The desktop bounding box (logical px): the spoken question points at
    # the window relative to the SCREEN ("de abajo a la derecha"), the
    # primary disambiguator. None when the monitors cannot be read.
    try:
        row["screen"] = desktop_box()
    except Exception:
        row["screen"] = None
    return row


def is_own_console(window_pid: int) -> bool:
    """Whether the window's process is an ANCESTOR of THIS Freefall process:
    the window is the terminal Freefall itself runs in, and closing it closes
    Freefall (the live failure: the model pressed the close bind on the foot
    terminal where `freefall listen` runs). Walks the /proc parent chain from
    os.getpid() up (reusing the same _process_tree walk as is_agent_console);
    any read error answers False — the guard never denies on a guess, it just
    cannot protect what it cannot see."""
    if window_pid <= 0:
        return False
    try:
        children, _names = _process_tree()
    except Exception:
        return False
    parents: dict[int, int] = {}
    for parent, kids in children.items():
        for child in kids:
            parents[child] = parent
    pid = os.getpid()
    for _ in range(64):  # the chain to init is short; the cap stops a loop
        if pid == window_pid:
            return True
        pid = parents.get(pid, 0)
        if pid <= 0:
            return False
    return False
