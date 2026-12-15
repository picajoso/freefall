"""Linux Esc-twice brake: a Hyprland non-consuming bind (bindn) feeding a FIFO.

Reading /dev/input directly would need the `input` group, so Hyprland instead
runs a tiny script on every bare Escape press that writes one byte to the FIFO
when it exists: `[ -p F ] && printf e 1<>F`. The O_RDWR `1<>` open never
blocks on a FIFO, so a readerless FIFO cannot leave a stuck `sh` behind, and
`-p` means a missing FIFO is skipped instead of replaced by a regular file.
`bindn` keeps the key working for the desktop. Each byte read from the FIFO is
one user Escape: two within the KillSwitch window fire on_kill. A press seen
right after Freefall itself pressed Escape (selfinput.mark_own_escape) is
ignored. A bare-Escape bind left by a crashed Freefall is recognized by the
FIFO name in its arg, removed, and replaced. Nothing here reads /dev/input.
"""
from __future__ import annotations

import atexit
import json
import os
import select
import shlex
import subprocess
import threading

from . import selfinput
from .interrupt import ESC_KEYCODE

POLL_S = 0.1  # how often the read loop re-checks the stop event
FIFO_PREFIX = "freefall-brake-"
FIFO_SUFFIX = ".fifo"


def _hyprctl(args: list[str]) -> subprocess.CompletedProcess:
    return subprocess.run(["hyprctl", *args], capture_output=True, text=True, timeout=5)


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


def _claim_escape_key() -> bool:
    """True if the brake may register: no bare-Escape bind, or only orphans.

    A bare-Escape bind whose arg mentions our FIFO name is an orphan left by a
    crashed Freefall (atexit never ran): remove it and carry on. Any bare
    Escape bind that is not ours belongs to the user and is never touched.
    """
    bare = _bare_escape_binds()
    if not bare:
        return True
    if any(FIFO_PREFIX not in str(b.get("arg", "")) for b in bare):
        return False  # the user's bind stays
    proc = _hyprctl(["keyword", "unbind", ",Escape"])
    if proc.returncode != 0:
        raise RuntimeError(f"hyprctl keyword unbind failed: {(proc.stdout or proc.stderr).strip()}")
    return True


def _register_bind(fifo: str) -> None:
    # The script is quoted twice: the path for the shell that runs the script,
    # and the whole script as sh -c's single argument. hyprctl joins every argv
    # element with spaces and eats any element starting with '-' as a flag
    # (-c is its config flag), so the bind value goes as ONE argv element.
    quoted = shlex.quote(fifo)
    script = f"[ -p {quoted} ] && printf e 1<>{quoted}"
    bind = f",Escape,exec,sh -c {shlex.quote(script)}"
    proc = _hyprctl(["keyword", "bindn", bind])
    if proc.returncode != 0:
        raise RuntimeError(f"hyprctl keyword bindn failed: {(proc.stdout or proc.stderr).strip()}")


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
        if pid <= 0:
            continue
        try:
            os.kill(pid, 0)
        except ProcessLookupError:
            try:
                os.unlink(os.path.join(runtime_dir, name))
            except OSError:
                pass
        except (PermissionError, OverflowError):
            pass  # the process exists (or the pid is unusable): leave it alone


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
    """Install the Hyprland bindn brake and feed Esc presses to the monitor."""
    fifo = _fifo_path()
    _sweep_stale_fifos()
    os.mkfifo(fifo, 0o600)
    fd = os.open(fifo, os.O_RDWR)  # O_RDWR: our reads never see EOF
    try:
        if not _claim_escape_key():
            _discard(fd, fifo)
            monitor.error = (
                "Hyprland already binds bare Escape; Freefall will not register "
                "its brake (remove or change that bind in your Hyprland config)"
            )
            monitor._ready.set()
            return  # never clobber the user's bind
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
        _hyprctl(["keyword", "unbind", ",Escape"])
    except Exception:
        pass  # a leftover bind would only write to the FIFO we are deleting
    brake["stop"].set()
    thread = brake["thread"]
    if thread.is_alive() and thread is not threading.current_thread():
        thread.join(timeout=2.0)
    _discard(brake["fd"], brake["fifo"])
