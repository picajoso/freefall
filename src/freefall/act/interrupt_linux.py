"""Linux Esc-twice brake: a Hyprland non-consuming bind (bindn) feeding a FIFO.

Reading /dev/input directly would need the `input` group, so Hyprland instead
runs `sh -c 'printf e > <fifo>'` on every bare Escape press: `bindn` keeps the
key working for the desktop, and each byte read from the FIFO is one user
Escape. Two within the KillSwitch window fire on_kill. A press seen right
after Freefall itself pressed Escape (selfinput.mark_own_escape) is ignored.
Nothing here reads or writes /dev/input.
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


def _hyprctl(args: list[str]) -> subprocess.CompletedProcess:
    return subprocess.run(["hyprctl", *args], capture_output=True, text=True, timeout=5)


def _fifo_path() -> str:
    runtime_dir = os.environ.get("XDG_RUNTIME_DIR")
    if not runtime_dir:
        raise RuntimeError("XDG_RUNTIME_DIR is not set; cannot create the brake FIFO")
    return os.path.join(runtime_dir, f"freefall-brake-{os.getpid()}.fifo")


def _bare_escape_bound() -> bool:
    """True if Hyprland already has a bare (no-modifiers) Escape bind."""
    proc = _hyprctl(["binds", "-j"])
    if proc.returncode != 0:
        raise RuntimeError(f"hyprctl binds failed: {(proc.stdout or proc.stderr).strip()}")
    try:
        binds = json.loads(proc.stdout)
    except ValueError as exc:
        raise RuntimeError(f"could not parse hyprctl binds output: {exc}") from exc
    if not isinstance(binds, list):
        raise RuntimeError("hyprctl binds did not return a list")
    return any(
        isinstance(b, dict) and b.get("modmask") == 0 and str(b.get("key", "")).lower() == "escape"
        for b in binds
    )


def _register_bind(fifo: str) -> None:
    # hyprctl joins every argv element with spaces and eats any element that
    # starts with '-' as a flag (-c is its config flag), so the whole bind
    # value goes as ONE argv element; shlex.quote keeps the path shell-safe.
    bind = ",Escape,exec,sh -c " + shlex.quote(f"printf e > {fifo}")
    proc = _hyprctl(["keyword", "bindn", bind])
    if proc.returncode != 0:
        raise RuntimeError(f"hyprctl keyword bindn failed: {(proc.stdout or proc.stderr).strip()}")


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
    os.mkfifo(fifo, 0o600)
    fd = os.open(fifo, os.O_RDWR)  # O_RDWR: our reads never see EOF
    try:
        if _bare_escape_bound():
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