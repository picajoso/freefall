"""Linux Esc-twice brake: a Hyprland non-consuming Escape bind feeding a FIFO.

Reading /dev/input directly would need the `input` group, so Hyprland instead
runs a tiny script on every bare Escape press that writes one byte to the FIFO
when it exists: `[ -p F ] && printf e 1<>F`. The O_RDWR `1<>` open never
blocks on a FIFO, so a readerless FIFO cannot leave a stuck `sh` behind, and
`-p` means a missing FIFO is skipped instead of replaced by a regular file.

Hyprland 0.57+ configures itself in Lua and `hyprctl keyword` no longer
exists: it answers "unknown request" on stdout but exits 0, so trusting the
exit code would disable the brake silently. The bind is therefore installed
with `hyprctl eval` Lua — hl.bind("ESCAPE", hl.dsp.exec_cmd(cmd),
{non_consuming = true, device = ..., description = desc}) — and older
hyprlang Hyprland, which answers "unknown request" to eval, falls back to
`keyword bindn`. Both paths count as success only when hyprctl prints "ok"
AND `hyprctl binds -j` then shows the non-consuming bare-Escape bind;
anything else raises.

The Lua bind excludes the virtual keyboards (device = {inclusive = false,
list = EXCLUDED_DEVICES}): every `wtype` run used to make Hyprland fire the
bare-Escape bind once, so two typed text chunks became Esc x2 and the brake
tripped by itself. The hyprlang keyword syntax has no device field, so on
those builds the brake also hears wtype/uinput key events; the protection
there is act.selfinput around the key events Freefall itself injects (see
act/linux.py).

The bind keeps the key working for the desktop. Each byte read from the FIFO
is one user Escape: two within the KillSwitch window fire on_kill. A press
seen right after Freefall itself pressed Escape (selfinput.mark_own_escape)
is ignored. A bare-Escape bind left by a crashed Freefall is recognized by
the FIFO name in its description (Lua) or arg (hyprlang): if the pid it
names is gone it is an orphan and is removed and replaced; if the pid is
alive another Freefall holds the key and we stand down. Nothing here reads
/dev/input.
"""
from __future__ import annotations

import atexit
import json
import os
import re
import select
import shlex
import subprocess
import threading

from . import selfinput
from .interrupt import ESC_KEYCODE
from .linux import _DEVICE_NAME  # the uinput device name: one source of truth for EXCLUDED_DEVICES

POLL_S = 0.1  # how often the read loop re-checks the stop event
FIFO_PREFIX = "freefall-brake-"
FIFO_SUFFIX = ".fifo"
EVAL_OK = "ok"  # the only answer hyprctl gives when it really did the work
EVAL_UNKNOWN = "unknown request"  # this Hyprland does not have that method
# Virtual keyboards whose key events must not fire the brake: every `wtype`
# run made Hyprland fire the bare-Escape bind once, so two typed text chunks
# became Esc x2 and the brake tripped by itself; our own uinput device types
# keys too. `hyprctl devices -j` reports these names.
EXCLUDED_DEVICES = ("hl-virtual-keyboard-wtype", _DEVICE_NAME)
_ORPHAN_PID = re.compile(r"freefall-brake-(\d+)\.fifo")


def _hyprctl(args: list[str]) -> subprocess.CompletedProcess:
    return subprocess.run(["hyprctl", *args], capture_output=True, text=True, timeout=5)


def _lua_long_string(text: str) -> str:
    """Wrap text in a Lua long string so no quoting inside can break the script."""
    if "]==]" in text:
        raise RuntimeError("brake content contains ]==] and cannot be sent as Lua")
    return f"[==[{text}]==]"


def _pid_gone(pid: int) -> bool:
    """True only if no process with this pid exists; alive or unsure counts as alive."""
    if pid <= 0:
        return False
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return True
    except (PermissionError, OverflowError):
        return False  # the process exists (or the pid is unusable): leave it alone
    return False


def _fifo_path() -> str:
    runtime_dir = os.environ.get("XDG_RUNTIME_DIR")
    if not runtime_dir:
        raise RuntimeError("XDG_RUNTIME_DIR is not set; cannot create the brake FIFO")
    return os.path.join(runtime_dir, f"{FIFO_PREFIX}{os.getpid()}{FIFO_SUFFIX}")


def _bare_escape_binds() -> list[dict]:
    """The Hyprland binds on bare (no-modifier) Escape, from hyprctl binds -j."""
    proc = _hyprctl(["binds", "-j"])
    if proc.returncode != 0:
        raise RuntimeError(f"hyprctl binds failed: {(proc.stdout or proc.stderr).strip()}")
    try:
        binds = json.loads(proc.stdout)
    except ValueError as exc:
        raise RuntimeError(f"could not parse hyprctl binds output: {exc}") from exc
    if not isinstance(binds, list):
        raise RuntimeError("hyprctl binds did not return a list")
    return [
        b for b in binds
        if isinstance(b, dict) and b.get("modmask") == 0 and str(b.get("key", "")).lower() == "escape"
    ]


def _is_our_bind(bind: dict) -> bool:
    """A brake bind names our FIFO in its description (Lua) or arg (hyprlang)."""
    return any(FIFO_PREFIX in str(bind.get(field, "")) for field in ("description", "arg"))


def _bind_pid(bind: dict) -> int | None:
    """The Freefall pid named by one of our binds, or None if it names none."""
    for field in ("description", "arg"):
        match = _ORPHAN_PID.search(str(bind.get(field, "")))
        if match:
            return int(match.group(1))
    return None


def _unbind_escape() -> None:
    """Remove the bare-Escape bind: eval first, hyprland keyword as fallback."""
    proc = _hyprctl(["eval", 'hl.unbind("ESCAPE")'])
    text = (proc.stdout or "").strip()
    if text == EVAL_UNKNOWN:
        proc = _hyprctl(["keyword", "unbind", ",Escape"])
        text = (proc.stdout or "").strip()
    if text != EVAL_OK:
        raise RuntimeError(f"hyprctl refused to remove the Escape bind (stdout: {text!r})")


def _claim_escape_key() -> str:
    """Decide whether the brake may register: "ok", "user", or "busy".

    A bare-Escape bind without our FIFO marker belongs to the user and is
    never touched ("user"). Every bare-Escape bind that is ours is an orphan
    if the pid its description/arg names is gone ("ok" after removing them);
    if that pid is alive — or cannot be parsed — another Freefall is running
    with the brake and we must not steal its key ("busy").
    """
    bare = _bare_escape_binds()
    if not bare:
        return "ok"
    if any(not _is_our_bind(b) for b in bare):
        return "user"
    for bind in bare:
        pid = _bind_pid(bind)
        if pid is None or not _pid_gone(pid):
            return "busy"
    _unbind_escape()  # every bare bind is an orphan: remove them all
    return "ok"


def _brake_bind_registered() -> bool:
    """True if hyprctl binds -j now shows a non-consuming bare-Escape bind."""
    try:
        bare = _bare_escape_binds()
    except RuntimeError:
        return False
    return any(bool(b.get("non_consuming")) for b in bare)


def _register_bind(fifo: str) -> None:
    # The script is quoted twice: the path for the shell that runs the script,
    # and the whole script as sh -c's single argument. hyprctl joins every argv
    # element with spaces and eats any element starting with '-' as a flag
    # (-c is its config flag), so the Lua script and the bind value each go as
    # ONE argv element, and their contents ride in Lua long strings.
    quoted = shlex.quote(fifo)
    script = f"[ -p {quoted} ] && printf e 1<>{quoted}"
    cmd = f"sh -c {shlex.quote(script)}"
    description = f"freefall-brake {fifo}"
    devices = ", ".join(_lua_long_string(name) for name in EXCLUDED_DEVICES)
    # device = {inclusive = false, ...} keeps the bind away from the virtual
    # keyboards: without it, every wtype run fired the bare-Escape bind once.
    lua = (
        f'hl.bind("ESCAPE", hl.dsp.exec_cmd({_lua_long_string(cmd)}), '
        f"{{non_consuming = true, device = {{inclusive = false, list = {{{devices}}}}}, "
        f"description = {_lua_long_string(description)}}})"
    )
    proc = _hyprctl(["eval", lua])
    text = (proc.stdout or "").strip()
    if text == EVAL_UNKNOWN:
        # Old hyprlang Hyprland: no eval, but keyword still works. The
        # keyword syntax has no device field, so this fallback bind cannot
        # exclude the virtual keyboards and also hears wtype/uinput key
        # events; there the protection is act.selfinput around the key
        # events Freefall itself injects (see act/linux.py).
        proc = _hyprctl(["keyword", "bindn", f",Escape,exec,{cmd}"])
        text = (proc.stdout or "").strip()
    if text != EVAL_OK:
        raise RuntimeError(
            f"hyprctl did not accept the brake bind (stdout: {text!r}); the brake is NOT active"
        )
    if not _brake_bind_registered():
        raise RuntimeError(
            "hyprctl accepted the brake bind but hyprctl binds -j does not show it; "
            "the brake is NOT active"
        )


def _sweep_stale_fifos() -> None:
    """Delete brake FIFOs left behind by Freefall processes that no longer exist."""
    runtime_dir = os.environ.get("XDG_RUNTIME_DIR")
    if not runtime_dir:
        return
    try:
        names = os.listdir(runtime_dir)
    except OSError:
        return
    for name in names:
        if not name.startswith(FIFO_PREFIX) or not name.endswith(FIFO_SUFFIX):
            continue
        try:
            pid = int(name[len(FIFO_PREFIX):-len(FIFO_SUFFIX)])
        except ValueError:
            continue
        if _pid_gone(pid):
            try:
                os.unlink(os.path.join(runtime_dir, name))
            except OSError:
                pass


def _discard(fd: int, fifo: str) -> None:
    try:
        os.close(fd)
    except OSError:
        pass
    try:
        os.unlink(fifo)
    except FileNotFoundError:
        pass


def _read_loop(monitor, fd: int, stop: threading.Event) -> None:
    while not stop.is_set():
        try:
            readable, _, _ = select.select([fd], [], [], POLL_S)
        except (OSError, ValueError):
            return  # the fd was closed under us by stop_brake
        if not readable:
            continue
        try:
            data = os.read(fd, 64)
        except OSError:
            return
        for _ in data:  # the bind writes one byte per Escape press
            if selfinput.own_escape_recent():
                continue  # Freefall pressed it itself
            try:
                monitor.handle("key_down", ESC_KEYCODE, tagged=False)
            except Exception:
                pass


def run_brake(monitor) -> None:
    """Install the Hyprland brake and feed Esc presses to the monitor."""
    fifo = _fifo_path()
    _sweep_stale_fifos()
    os.mkfifo(fifo, 0o600)
    fd = os.open(fifo, os.O_RDWR)  # O_RDWR: our reads never see EOF
    try:
        status = _claim_escape_key()
        if status != "ok":
            if status == "busy":
                monitor.error = "another Freefall is running with the Esc brake"
            else:
                monitor.error = (
                    "Hyprland already binds bare Escape; Freefall will not register "
                    "its brake (remove or change that bind in your Hyprland config)"
                )
            _discard(fd, fifo)
            monitor._ready.set()
            return  # never clobber the user's bind or another Freefall's key
        _register_bind(fifo)
    except Exception:
        _discard(fd, fifo)
        raise
    stop = threading.Event()
    monitor._brake = {"fd": fd, "fifo": fifo, "stop": stop, "thread": threading.current_thread()}
    atexit.register(stop_brake, monitor)  # a normal exit always removes the bind
    monitor._ready.set()
    _read_loop(monitor, fd, stop)


def stop_brake(monitor) -> None:
    """Remove the bind and the FIFO and stop the read loop. Idempotent."""
    brake = getattr(monitor, "_brake", None)
    if brake is None:
        return
    monitor._brake = None
    try:  # best effort: cleanup must not raise even if Hyprland is gone
        _unbind_escape()
    except Exception:
        pass  # a leftover bind would only write to the FIFO we are deleting
    brake["stop"].set()
    thread = brake["thread"]
    if thread.is_alive() and thread is not threading.current_thread():
        thread.join(timeout=2.0)
    _discard(brake["fd"], brake["fifo"])
