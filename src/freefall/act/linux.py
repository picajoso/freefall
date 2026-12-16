"""Live input injection on Linux (Hyprland/Wayland).

Wayland exposes no global injection API like CGEvent or SendInput, so the
backend combines the three pieces a Hyprland session leaves us:

- pointer position through hyprctl (integers in logical layout pixels, the
  same space as capture's DisplayGeometry): `eval "hl.dispatch(...)"` on
  Lua-config Hyprland (0.57+), falling back to `dispatch movecursor` on
  hyprlang builds,
- buttons, keys and wheel through a virtual evdev device on /dev/uinput,
- text through `wtype`, which types Unicode over the virtual-keyboard
  protocol independent of the keyboard layout (the user's layout is
  Spanish, so key codes would type the wrong characters).

uinput events cannot carry a "this is agent input" tag like CGEvent's source
user data, so the Linux Esc-twice brake uses act.selfinput instead.

The virtual device is created lazily, on the first event that needs it, and
destroyed by close() (also registered with atexit).
"""
from __future__ import annotations

import atexit
import fcntl
import os
from os import environ as _environ
import struct
import subprocess
import time

from . import selfinput
from .errors import CursorLandingError
from .events import OSEvent

# evdev / uinput constants (linux/input-event-codes.h, linux/uinput.h).
EV_SYN, EV_KEY, EV_REL = 0x00, 0x01, 0x02
SYN_REPORT = 0
BTN_LEFT, BTN_RIGHT, BTN_MIDDLE = 0x110, 0x111, 0x112
REL_X, REL_Y, REL_WHEEL, REL_HWHEEL = 0x00, 0x01, 0x08, 0x06
BUS_USB = 0x03

_UINPUT_PATH = "/dev/uinput"
_DEVICE_NAME = "freefall-virtual-input"
WTYPE_DELAY_MS = 12  # between keystrokes; FREEFALL_WTYPE_DELAY_MS overrides
_VENDOR_ID = 0x1234
_PRODUCT_ID = 0x5678
_SETUP_SLEEP_S = 0.3  # give the compositor time to notice the new device

# struct input_event on 64-bit Linux: timeval (two longs) + type/code/value.
_EVENT_FMT = "llHHi"
# struct uinput_setup: input_id (4 x u16) + char name[80] + u32 ff_effects_max.
_SETUP_FMT = "HHHH80sI"


def _ioc(direction: int, size: int, nr: int) -> int:
    """The Linux _IOC macro: dir << 30 | size << 16 | type << 8 | nr, type 'U'."""
    return (direction << 30) | (size << 16) | (ord("U") << 8) | nr


UI_SET_EVBIT = _ioc(1, 4, 100)  # _IOW('U', 100, int)
UI_SET_KEYBIT = _ioc(1, 4, 101)  # _IOW('U', 101, int)
UI_SET_RELBIT = _ioc(1, 4, 102)  # _IOW('U', 102, int)
UI_DEV_SETUP = _ioc(1, 92, 3)  # _IOW('U', 3, struct uinput_setup), size 92
UI_DEV_CREATE = _ioc(0, 0, 1)  # _IO('U', 1)
UI_DEV_DESTROY = _ioc(0, 0, 2)  # _IO('U', 2)

# Canonical key names from act/keys.py -> Linux evdev codes. "delete" is
# Backspace on a Mac keyboard, "forwarddelete" is Delete. fn and help have no
# Linux equivalent we post. "=" and "+" share one key, like on Windows.
LINUX_KEYCODES: dict[str, int] = {}
for _ch, _code in zip("qwertyuiop", range(16, 26)):
    LINUX_KEYCODES[_ch] = _code
for _ch, _code in zip("asdfghjkl", range(30, 39)):
    LINUX_KEYCODES[_ch] = _code
for _ch, _code in zip("zxcvbnm", range(44, 51)):
    LINUX_KEYCODES[_ch] = _code
for _ch, _code in zip("1234567890", range(2, 12)):
    LINUX_KEYCODES[_ch] = _code
LINUX_KEYCODES.update(
    {
        "=": 13, "+": 13, "-": 12, "[": 26, "]": 27, "'": 40, ";": 39,
        "\\": 43, ",": 51, "/": 53, ".": 52, "`": 41,
        "return": 28, "tab": 15, "space": 57, "delete": 14, "escape": 1,
        "forwarddelete": 111, "home": 102, "end": 107, "pageup": 104, "pagedown": 109,
        "left": 105, "right": 106, "down": 108, "up": 103, "capslock": 58,
        "f1": 59, "f2": 60, "f3": 61, "f4": 62, "f5": 63, "f6": 64, "f7": 65, "f8": 66,
        "f9": 67, "f10": 68, "f11": 87, "f12": 88,
        "volumeup": 115, "volumedown": 114, "mute": 113,
        # Meta/Super is called cmd in the shared grammar; option is Alt.
        "cmd": 125, "shift": 42, "option": 56, "control": 29,
        "rightcmd": 126, "rightshift": 54, "rightoption": 100, "rightcontrol": 97,
    }
)

BUTTON_CODES = {"left": BTN_LEFT, "right": BTN_RIGHT, "middle": BTN_MIDDLE}

# The pointer move is a request to the compositor, not a promise: hyprctl
# says "ok" when the dispatch ran, but a monitor switch or a compositor hiccup
# can leave the cursor elsewhere. A press lands wherever the cursor actually
# is, so we verify it arrived and only press when it did. Two pixels of slack
# cover the rounding Hyprland does on both sides; anything beyond that is a
# real miss and the press would hit the wrong window.
_LANDING_TOLERANCE_PX = 2


def _read_cursor() -> tuple[int, int] | None:
    """The real cursor position in Hyprland logical coordinates, or None.

    None means "no evidence": hyprctl missing, session gone, anything unread.
    Callers must treat it as unverifiable rather than as a miss."""
    try:
        from ..capture.displays_linux import cursor_position
        pos = cursor_position()
    except Exception:
        return None
    if pos is None:
        return None
    try:
        return int(pos[0]), int(pos[1])
    except (TypeError, ValueError):
        return None


class LinuxBackend:
    name = "uinput"

    def __init__(self) -> None:
        self._fd: int | None = None
        self._atexit_done = False
        # Which hyprctl move dispatch this Hyprland speaks; probed on first use.
        self._move_kind: str | None = None
        # A mouse_drag was posted since the last press: the next release is a
        # drag's endpoint and gets checked after the button goes up.
        self._saw_drag = False

    def _ensure_device(self) -> int:
        """Open and configure the virtual device once, on first use."""
        if self._fd is not None:
            return self._fd
        fd = os.open(_UINPUT_PATH, os.O_WRONLY | os.O_NONBLOCK)
        try:
            for evbit in (EV_KEY, EV_REL, EV_SYN):
                fcntl.ioctl(fd, UI_SET_EVBIT, evbit)
            for keybit in (BTN_LEFT, BTN_RIGHT, BTN_MIDDLE, *LINUX_KEYCODES.values()):
                fcntl.ioctl(fd, UI_SET_KEYBIT, keybit)
            for relbit in (REL_X, REL_Y, REL_WHEEL, REL_HWHEEL):
                fcntl.ioctl(fd, UI_SET_RELBIT, relbit)
            setup = struct.pack(
                _SETUP_FMT, BUS_USB, _VENDOR_ID, _PRODUCT_ID, 0, _DEVICE_NAME.encode("utf-8"), 0
            )
            fcntl.ioctl(fd, UI_DEV_SETUP, setup)
            fcntl.ioctl(fd, UI_DEV_CREATE)
        except BaseException:
            os.close(fd)
            raise
        self._fd = fd
        if not self._atexit_done:
            atexit.register(self.close)
            self._atexit_done = True
        time.sleep(_SETUP_SLEEP_S)  # let the compositor pick the device up
        return fd

    def _write(self, ev_type: int, code: int, value: int) -> None:
        # Timestamp 0: the kernel stamps the event when it reads it.
        fd = self._ensure_device()
        event = struct.pack(_EVENT_FMT, 0, 0, ev_type, code, value)
        syn = struct.pack(_EVENT_FMT, 0, 0, EV_SYN, SYN_REPORT, 0)
        os.write(fd, event + syn)

    @staticmethod
    def _move_eval_expr(px: int, py: int) -> str:
        # Hyprland with Lua config (0.57+): dispatch is a shortcut for
        # hl.dispatch(...), and hl.dsp.cursor.move takes ONE table.
        return f"hl.dispatch(hl.dsp.cursor.move({{x = {px}, y = {py}}}))"

    def _move_argv(self, px: int, py: int) -> list[str]:
        if self._move_kind == "dispatch":
            return ["hyprctl", "dispatch", "movecursor", str(px), str(py)]
        return ["hyprctl", "eval", self._move_eval_expr(px, py)]

    @staticmethod
    def _run_hyprctl(argv: list[str]):
        try:
            return subprocess.run(argv, capture_output=True, text=True, timeout=2)
        except FileNotFoundError as exc:
            raise OSError("hyprctl not found: install Hyprland and run Freefall inside a Hyprland session") from exc

    @staticmethod
    def _hyprctl_detail(proc) -> str:
        return proc.stdout.strip() or proc.stderr.strip() or f"exit {proc.returncode}"

    def _move(self, x: float, y: float) -> None:
        px, py = int(round(x)), int(round(y))
        if self._move_kind is None:
            self._move_first(px, py)
            return
        # The kind is cached: success is stdout "ok" only — hyprctl sometimes
        # returns 0 with an error on stdout, so the exit code proves nothing.
        proc = self._run_hyprctl(self._move_argv(px, py))
        if proc.stdout.strip() != "ok":
            raise OSError(f"hyprctl move failed: {self._hyprctl_detail(proc)}")

    def _move_first(self, px: int, py: int) -> None:
        """The first move of the instance also detects the dispatch style and
        caches it. Hyprland with Lua config answers `hyprctl eval "hl.dispatch
        (...)"` with "ok"; old hyprlang builds reject eval with "unknown
        request", where the classic movecursor dispatch is what works."""
        proc = self._run_hyprctl(["hyprctl", "eval", self._move_eval_expr(px, py)])
        out = proc.stdout.strip()
        if out == "ok":
            self._move_kind = "eval"
            return
        if out != "unknown request":
            raise OSError(f"hyprctl eval failed: {self._hyprctl_detail(proc)}")
        proc = self._run_hyprctl(["hyprctl", "dispatch", "movecursor", str(px), str(py)])
        if proc.stdout.strip() != "ok":
            raise OSError(f"hyprctl dispatch movecursor failed: {self._hyprctl_detail(proc)}")
        self._move_kind = "dispatch"

    def _type_text(self, text: str) -> None:
        if not text:
            return
        # wtype makes Hyprland fire the Esc brake's bind once per call: mark
        # the window as our own input (even on failure) so the brake ignores it.
        with selfinput.own_input():
            try:
                # Without a gap between keys Firefox drops some ("Mdrid").
                try:
                    delay = max(0, int(_environ.get("FREEFALL_WTYPE_DELAY_MS", WTYPE_DELAY_MS)))
                except ValueError:
                    delay = WTYPE_DELAY_MS
                proc = subprocess.run(["wtype", "-d", str(delay), "--", text], capture_output=True, text=True,
                                      timeout=10 + len(text) * delay / 1000)
            except FileNotFoundError as exc:
                raise OSError("wtype not found: install wtype to type text on Linux") from exc
            if proc.returncode != 0:
                detail = proc.stderr.strip() or f"exit {proc.returncode}"
                raise OSError(f"wtype failed: {detail}")

    @staticmethod
    def _landed(pos: tuple[int, int] | None, tx: int, ty: int) -> bool:
        """Whether a cursor reading is within the tolerance of the target.
        None (no reading) is a miss: we cannot prove the point was reached."""
        return pos is not None and abs(pos[0] - tx) <= _LANDING_TOLERANCE_PX and abs(pos[1] - ty) <= _LANDING_TOLERANCE_PX

    def _verify_landing(self, x: float, y: float, retry: bool = True) -> None:
        """Confirm the pointer actually sits at (x, y).

        Before a press (retry=True): move, read the real position, and retry
        the move once if it missed by more than the tolerance. A second miss
        (or no reading at all) raises CursorLandingError: pressing without
        evidence would act on whatever is under the cursor, which is exactly
        the failure the model cannot see. An unread cursor is treated as a
        miss — we cannot prove the press is safe, so we do not make it.

        After a drag's release (retry=False): one reading, no re-move. The
        drag is over and moving now would not redo it; the reference checks
        the endpoint the same way (linux-computer-use server.py:275-279) and
        reports the miss instead of preventing it."""
        tx, ty = int(round(x)), int(round(y))
        pos = _read_cursor()
        if retry and not self._landed(pos, tx, ty):
            self._move(x, y)
            pos = _read_cursor()
        if not self._landed(pos, tx, ty):
            detail = "position unreadable" if pos is None else f"cursor at {pos[0]}, {pos[1]}"
            raise CursorLandingError(
                f"cursor did not reach the target; observe before retrying "
                f"(target {tx}, {ty}; {detail})"
            )

    def post(self, e: OSEvent) -> None:
        if e.kind == "sleep":
            time.sleep(e.ms / 1000.0)
            return
        if e.kind in {"mouse_move", "mouse_drag", "mouse_down", "mouse_up", "scroll"}:
            # Mouse down/up/drag and scroll act at the cursor: position it
            # first when the event carries coordinates, like WindowsBackend.
            if e.x is not None and e.y is not None:
                self._move(e.x, e.y)
                if e.kind == "mouse_down":
                    # The press is verified before it goes out: it is the event
                    # that commits to a target. A new press also starts a new
                    # sequence, clearing any drag flag an interrupted drag left.
                    self._verify_landing(e.x, e.y)
                    self._saw_drag = False
            if e.kind == "mouse_drag":
                # The path of a drag: the backend moves for every step but only
                # the endpoint is checked (the reference checks once per drag,
                # not per step); the intermediate path follows the cursor and
                # the model sees where it ended on the next screenshot.
                self._saw_drag = True
            if e.kind in {"mouse_down", "mouse_up"}:
                button = BUTTON_CODES.get(e.button)
                if button is None:
                    raise ValueError(f"unknown mouse button {e.button!r}")
                self._write(EV_KEY, button, 1 if e.kind == "mouse_down" else 0)
                if e.kind == "mouse_up" and self._saw_drag:
                    self._saw_drag = False
                    if e.x is not None and e.y is not None:
                        # The drag endpoint, checked after the release is out:
                        # a stuck button would be worse than the miss it
                        # guards, so a miss is the command's error (the model
                        # observes and retries the drag), not a refusal.
                        self._verify_landing(e.x, e.y, retry=False)
            elif e.kind == "scroll":
                # OSEvent deltas are CGEvent line units: vertical negative =
                # down, horizontal positive = left. Linux wheel is positive =
                # up / positive = right, one wheel event per line.
                for _ in range(abs(e.dy)):
                    self._write(EV_REL, REL_WHEEL, 1 if e.dy > 0 else -1)
                for _ in range(abs(e.dx)):
                    self._write(EV_REL, REL_HWHEEL, 1 if e.dx < 0 else -1)
            return
        if e.kind in {"key_down", "key_up"}:
            code = LINUX_KEYCODES.get(e.key or "")  # already canonicalized by the parser
            if code is None:
                raise ValueError(f"unavailable key on Linux: {e.key!r}")
            if e.kind == "key_down" and e.key == "escape":
                # The Hyprland Esc-twice brake cannot tell who pressed Escape.
                selfinput.mark_own_escape()
            self._write(EV_KEY, code, 1 if e.kind == "key_down" else 0)
            return
        if e.kind == "unicode":
            self._type_text(e.text or "")
            return
        raise ValueError(f"unknown event kind {e.kind}")

    def close(self) -> None:
        """Destroy the virtual device; safe to call more than once."""
        fd, self._fd = self._fd, None
        if fd is None:
            return
        try:
            fcntl.ioctl(fd, UI_DEV_DESTROY)
        finally:
            os.close(fd)
