"""Linux Esc-twice brake: the FIFO byte protocol over a faked hyprctl.

No real `hyprctl keyword` ever runs (subprocess.run is faked) and no
/dev/input is touched; bytes written to the FIFO stand in for the Escape
presses the Hyprland bind would deliver.
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
import threading
import time
from types import SimpleNamespace

import pytest

from freefall.act import selfinput
from freefall.act.interrupt import UserInputMonitor
from freefall.act.interrupt_linux import run_brake, stop_brake
from freefall.safety.killswitch import KillSwitch

pytestmark = pytest.mark.skipif(sys.platform != "linux", reason="Linux-only")


@pytest.fixture(autouse=True)
def _fresh_selfinput():
    selfinput.reset()
    yield
    selfinput.reset()


@pytest.fixture
def brake(monkeypatch, tmp_path):
    """Faked hyprctl + XDG_RUNTIME_DIR in tmp_path; stops every brake it started.

    Depends on monkeypatch so its teardown (stop_brake -> fake subprocess.run)
    runs while the fake is still installed: no test can leave the real
    `hyprctl keyword unbind` to fire at interpreter exit via atexit.
    """
    calls: list[list[str]] = []
    state = SimpleNamespace(calls=calls, binds=[], tmp_path=tmp_path, started=[])

    def fake_run(argv, **kwargs):
        argv = [str(a) for a in argv]
        calls.append(argv)
        if "binds" in argv:
            return SimpleNamespace(returncode=0, stdout=json.dumps(state.binds), stderr="")
        return SimpleNamespace(returncode=0, stdout="", stderr="")

    def start(monitor):
        thread = threading.Thread(target=run_brake, args=(monitor,), daemon=True)
        thread.start()
        state.started.append((monitor, thread))
        assert monitor._ready.wait(2.0), monitor.error
        return monitor

    monkeypatch.setattr(subprocess, "run", fake_run)
    monkeypatch.setenv("XDG_RUNTIME_DIR", str(tmp_path))
    state.start = start
    yield state
    for monitor, thread in state.started:
        stop_brake(monitor)
        thread.join(timeout=2.0)


def _fifo(tmp_path):
    return tmp_path / f"freefall-brake-{os.getpid()}.fifo"


def test_two_bytes_fire_the_kill_switch(brake):
    ks = KillSwitch()
    killed = []
    monitor = UserInputMonitor(ks, on_kill=lambda: killed.append(1))
    brake.start(monitor)
    try:
        assert monitor.error is None
        fifo = _fifo(brake.tmp_path)
        assert fifo.exists()
        register = [c for c in brake.calls if c[:3] == ["hyprctl", "keyword", "bindn"]]
        assert len(register) == 1
        assert len(register[0]) == 4  # the whole bind value is ONE argv element
        assert register[0][3] == f",Escape,exec,sh -c '[ -p {fifo} ] && printf e 1<>{fifo}'"
        assert "[ -p " in register[0][3] and "1<>" in register[0][3]  # never blocks on a readerless FIFO
        with open(fifo, "wb") as f:
            f.write(b"ee")  # two Escape presses, quickly
        deadline = time.monotonic() + 2.0
        while not killed and time.monotonic() < deadline:
            time.sleep(0.01)
        assert killed == [1] and ks.stopped
    finally:
        stop_brake(monitor)


def test_own_escape_presses_are_ignored(brake):
    seen = []
    killed = []
    monitor = UserInputMonitor(KillSwitch(), on_user_input=seen.append, on_kill=lambda: killed.append(1))
    brake.start(monitor)
    try:
        fifo = _fifo(brake.tmp_path)
        selfinput.mark_own_escape()
        with open(fifo, "wb") as f:
            f.write(b"e")  # Freefall's own press, echoed back by the bind
        time.sleep(0.4)  # past selfinput.WINDOW_S: a late read would not be excused
        assert seen == [] and monitor.user_events == 0 and not killed
        with open(fifo, "wb") as f:
            f.write(b"e")  # a real press now must be seen (proves the loop lives)
        deadline = time.monotonic() + 2.0
        while not seen and time.monotonic() < deadline:
            time.sleep(0.01)
        assert seen == ["key_down"] and monitor.user_events == 1 and not killed
    finally:
        stop_brake(monitor)


def test_existing_bare_escape_bind_is_not_clobbered(brake):
    brake.binds.append({"modmask": 0, "key": "ESCAPE", "arg": "notify-send user bind"})  # uppercase like real hyprctl; no FIFO marker: the user's
    monitor = UserInputMonitor(KillSwitch())
    brake.start(monitor)
    assert monitor.error is not None and "Escape" in monitor.error
    assert not any("keyword" in c for c in brake.calls)  # never bind, never unbind
    assert not _fifo(brake.tmp_path).exists()


def test_orphan_brake_bind_is_removed_and_replaced(brake):
    # A crashed Freefall left its bind behind (atexit never ran): the arg
    # mentions our FIFO name, so it is ours to remove.
    brake.binds.append({
        "modmask": 0,
        "key": "ESCAPE",
        "arg": "sh -c '[ -p /run/user/1000/freefall-brake-4242.fifo ] && printf e 1<>/run/user/1000/freefall-brake-4242.fifo'",
    })
    monitor = UserInputMonitor(KillSwitch())
    brake.start(monitor)
    assert monitor.error is None
    firsts = [c[:3] for c in brake.calls]
    assert firsts.index(["hyprctl", "keyword", "unbind"]) < firsts.index(["hyprctl", "keyword", "bindn"])
    assert any(c[:3] == ["hyprctl", "keyword", "bindn"] for c in brake.calls)


def test_stale_fifos_of_dead_processes_are_swept(brake, monkeypatch):
    real_kill = os.kill

    def fake_kill(pid, sig):
        if pid == 424242:
            raise ProcessLookupError  # that Freefall is gone: its FIFO is stale
        return real_kill(pid, sig)

    monkeypatch.setattr(os, "kill", fake_kill)
    stale = brake.tmp_path / "freefall-brake-424242.fifo"
    stale.write_bytes(b"")
    kept = brake.tmp_path / "freefall-brake-1.fifo"  # pid 1 exists: never touched
    kept.write_bytes(b"")
    monitor = UserInputMonitor(KillSwitch())
    brake.start(monitor)
    assert monitor.error is None
    assert not stale.exists()
    assert kept.exists()


def test_modded_escape_bind_does_not_block_registration(brake):
    brake.binds.append({"modmask": 64, "key": "ESCAPE"})  # Shift+Escape is not a bare bind
    monitor = UserInputMonitor(KillSwitch())
    brake.start(monitor)
    assert monitor.error is None
    assert any(c[:3] == ["hyprctl", "keyword", "bindn"] for c in brake.calls)


def test_stop_brake_unbinds_and_removes_the_fifo(brake):
    monitor = UserInputMonitor(KillSwitch())
    brake.start(monitor)
    assert _fifo(brake.tmp_path).exists()
    stop_brake(monitor)
    unbinds = [c for c in brake.calls if c[:3] == ["hyprctl", "keyword", "unbind"]]
    assert unbinds == [["hyprctl", "keyword", "unbind", ",Escape"]]
    assert not _fifo(brake.tmp_path).exists()
    assert monitor._brake is None
    stop_brake(monitor)  # idempotent: a second stop changes nothing
    assert len([c for c in brake.calls if c[:3] == ["hyprctl", "keyword", "unbind"]]) == 1


def test_missing_xdg_runtime_dir_is_an_error(brake, monkeypatch):
    monkeypatch.delenv("XDG_RUNTIME_DIR", raising=False)
    monitor = UserInputMonitor(KillSwitch())
    with pytest.raises(RuntimeError):
        run_brake(monitor)
    assert brake.calls == []  # failed before touching hyprctl


def test_monitor_start_and_stop_wire_the_brake(brake):
    ks = KillSwitch()
    killed = []
    monitor = UserInputMonitor(ks, on_kill=lambda: killed.append(1))
    monitor.start()  # _run dispatches to run_brake on Linux
    try:
        assert monitor.error is None
        fifo = _fifo(brake.tmp_path)
        assert fifo.exists()
        with open(fifo, "wb") as f:
            f.write(b"ee")
        deadline = time.monotonic() + 2.0
        while not killed and time.monotonic() < deadline:
            time.sleep(0.01)
        assert killed == [1] and ks.stopped
    finally:
        monitor.stop()
    assert not fifo.exists()
    assert any(c[:3] == ["hyprctl", "keyword", "unbind"] for c in brake.calls)