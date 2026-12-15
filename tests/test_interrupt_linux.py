"""Linux Esc-twice brake: the FIFO byte protocol over a faked hyprctl.

No real `hyprctl eval` or `hyprctl keyword` ever runs (subprocess.run is
faked) and no /dev/input is touched; bytes written to the FIFO stand in for
the Escape presses the Hyprland bind would deliver. The fake hyprctl is
reactive like a real Hyprland: a successful register adds the non-consuming
bind to its table and a successful unbind strips bare-Escape binds from it,
so the module's binds -j verification sees exactly what it would see.
Setting eval_out/keyword_out to "unknown request" simulates the silent
failure where hyprctl answers that but exits 0.
"""
from __future__ import annotations

import json
import os
import re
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

FIFO_RE = re.compile(r"freefall-brake-\d+\.fifo")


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
    `hyprctl eval`/`hyprctl keyword` to fire at interpreter exit via atexit.
    """
    calls: list[list[str]] = []
    state = SimpleNamespace(
        calls=calls, binds=[], tmp_path=tmp_path, started=[],
        eval_out="ok", keyword_out="ok", add_on_register=True,
    )

    def _reply(stdout: str = "ok") -> SimpleNamespace:
        return SimpleNamespace(returncode=0, stdout=stdout, stderr="")

    def _bind_entry(payload: str) -> dict:
        match = FIFO_RE.search(payload)
        return {
            "modmask": 0,
            "key": "ESCAPE",
            "dispatcher": "exec",
            "arg": 0,  # on Lua Hyprland the arg is the dispatcher number, not the command
            "description": f"freefall-brake {match.group(0)}" if match else "",
            "non_consuming": True,
        }

    def fake_run(argv, **kwargs):
        argv = [str(a) for a in argv]
        calls.append(argv)
        if argv[1] == "binds":
            return _reply(json.dumps(state.binds))
        is_eval = argv[1] == "eval"
        payload = argv[2] if len(argv) > 2 else ""
        if (is_eval and "hl.unbind" in payload) or argv[1:3] == ["keyword", "unbind"]:
            out = state.eval_out if is_eval else state.keyword_out
            if out == "ok":  # the unbind removes every bare-Escape bind, like hl.unbind
                state.binds = [
                    b for b in state.binds
                    if not (b.get("modmask") == 0 and str(b.get("key", "")).lower() == "escape")
                ]
            return _reply(out)
        if (is_eval and "hl.bind" in payload) or argv[1:3] == ["keyword", "bindn"]:
            out = state.keyword_out if argv[1:3] == ["keyword", "bindn"] else state.eval_out
            if out == "ok" and state.add_on_register:
                state.binds.append(_bind_entry(payload))
            return _reply(out)
        return _reply()

    def start(monitor):
        thread = threading.Thread(target=run_brake, args=(monitor,), daemon=True)
        thread.start()
        state.started.append((monitor, thread))
        assert monitor._ready.wait(2.0), monitor.error
        return monitor

    def start_failing(monitor):
        """Run run_brake and return the exception it raised; it must raise."""
        box: dict = {}

        def target():
            try:
                run_brake(monitor)
            except BaseException as exc:  # noqa: BLE001 - the test asserts on it
                box["exc"] = exc

        thread = threading.Thread(target=target, daemon=True)
        thread.start()
        state.started.append((monitor, thread))
        thread.join(timeout=2.0)
        assert not thread.is_alive(), "run_brake did not fail and is now reading the FIFO"
        return box.get("exc")

    monkeypatch.setattr(subprocess, "run", fake_run)
    monkeypatch.setenv("XDG_RUNTIME_DIR", str(tmp_path))
    state.start = start
    state.start_failing = start_failing
    yield state
    for monitor, thread in state.started:
        stop_brake(monitor)
        thread.join(timeout=2.0)


def _fifo(tmp_path):
    return tmp_path / f"freefall-brake-{os.getpid()}.fifo"


def _evals(brake) -> list[list[str]]:
    return [c for c in brake.calls if c[:2] == ["hyprctl", "eval"]]


def test_two_bytes_fire_the_kill_switch(brake):
    ks = KillSwitch()
    killed = []
    monitor = UserInputMonitor(ks, on_kill=lambda: killed.append(1))
    brake.start(monitor)
    try:
        assert monitor.error is None
        fifo = _fifo(brake.tmp_path)
        assert fifo.exists()
        evals = _evals(brake)
        assert len(evals) == 1
        assert len(evals[0]) == 3  # the whole Lua script is ONE argv element
        script = evals[0][2]
        assert script.startswith('hl.bind("ESCAPE", hl.dsp.exec_cmd(')
        assert "non_consuming = true" in script
        cmd = f"sh -c '[ -p {fifo} ] && printf e 1<>{fifo}'"  # never blocks on a readerless FIFO
        assert f"[==[{cmd}]==]" in script
        assert f"[==[freefall-brake {fifo}]==]" in script  # the description names the FIFO
        assert not any(c[1] == "keyword" for c in brake.calls)  # Lua path: keyword is never used
        assert len([c for c in brake.calls if c[1] == "binds"]) >= 2  # claimed, then verified
        with open(fifo, "wb") as f:
            f.write(b"ee")  # two Escape presses, quickly
        deadline = time.monotonic() + 2.0
        while not killed and time.monotonic() < deadline:
            time.sleep(0.01)
        assert killed == [1] and ks.stopped
    finally:
        stop_brake(monitor)


def test_the_lua_bind_excludes_the_virtual_keyboards(brake):
    # Real Drive mode: every `wtype` run made Hyprland fire the bare-Escape
    # bind once, so two typed text chunks became Esc x2 and the brake tripped
    # by itself. The registered Lua must exclude both virtual input devices
    # by name, exactly as `hyprctl devices -j` reports them.
    monitor = UserInputMonitor(KillSwitch())
    brake.start(monitor)
    script = _evals(brake)[0][2]
    assert "device = {inclusive = false, list = {" in script
    assert "[==[hl-virtual-keyboard-wtype]==]" in script  # wtype's virtual keyboard
    assert "[==[freefall-virtual-input]==]" in script  # our uinput device (act/linux.py)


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
    assert not any(c[1] in ("keyword", "eval") for c in brake.calls)  # never bind, never unbind
    assert not _fifo(brake.tmp_path).exists()


@pytest.mark.parametrize("field", ["description", "arg"])
def test_orphan_brake_bind_with_dead_pid_is_removed_and_replaced(brake, monkeypatch, field):
    # A crashed Freefall left its bind behind (atexit never ran). The Lua
    # description (or, on hyprlang, the arg) names a FIFO whose pid is gone,
    # so the bind is ours to remove and replace.
    real_kill = os.kill

    def fake_kill(pid, sig):
        if pid == 4242:
            raise ProcessLookupError  # that Freefall is gone
        return real_kill(pid, sig)

    monkeypatch.setattr(os, "kill", fake_kill)
    orphan = {
        "modmask": 0,
        "key": "ESCAPE",
        "dispatcher": "exec",
        "arg": 0,  # on Lua Hyprland the arg is a number, not the command
        "description": "freefall-brake /run/user/1000/freefall-brake-4242.fifo",
        "non_consuming": True,
    }
    if field == "arg":  # the hyprlang shape: the command lives in the arg
        orphan["arg"] = (
            "sh -c '[ -p /run/user/1000/freefall-brake-4242.fifo ] && "
            "printf e 1<>/run/user/1000/freefall-brake-4242.fifo'"
        )
        orphan["description"] = ""
    brake.binds.append(orphan)
    monitor = UserInputMonitor(KillSwitch())
    brake.start(monitor)
    assert monitor.error is None
    evals = _evals(brake)
    assert len(evals) == 2  # unbind the orphan first, then register the new bind
    assert "hl.unbind" in evals[0][2] and "hl.bind" in evals[1][2]
    assert len(brake.binds) == 1  # the orphan is gone, only our new bind remains
    assert str(os.getpid()) in brake.binds[0]["description"]


def test_live_freefall_holds_the_key_and_we_stand_down(brake):
    # The bare-Escape bind is ours (the description names our FIFO) but the
    # pid it names is alive: another Freefall is running with the brake.
    # Do not touch its bind, do not register ours.
    brake.binds.append({
        "modmask": 0,
        "key": "ESCAPE",
        "dispatcher": "exec",
        "arg": 0,
        "description": f"freefall-brake /run/user/1000/freefall-brake-{os.getpid()}.fifo",
        "non_consuming": True,
    })
    monitor = UserInputMonitor(KillSwitch())
    brake.start(monitor)
    assert monitor.error == "another Freefall is running with the Esc brake"
    assert len(brake.binds) == 1  # the other Freefall's bind is untouched
    assert not any(c[1] in ("keyword", "eval") for c in brake.calls)  # never bind, never unbind
    assert not _fifo(brake.tmp_path).exists()  # the fresh FIFO was discarded


def test_eval_unknown_request_falls_back_to_keyword(brake):
    brake.eval_out = "unknown request"  # hyprlang Hyprland: eval does not exist
    monitor = UserInputMonitor(KillSwitch())
    brake.start(monitor)
    try:
        assert monitor.error is None
        assert len(_evals(brake)) >= 1  # eval was tried first
        bindn = [c for c in brake.calls if c[:3] == ["hyprctl", "keyword", "bindn"]]
        assert len(bindn) == 1
        assert len(bindn[0]) == 4  # the whole bind value is ONE argv element
        fifo = _fifo(brake.tmp_path)
        assert bindn[0][3] == f",Escape,exec,sh -c '[ -p {fifo} ] && printf e 1<>{fifo}'"
        assert len(brake.binds) == 1 and brake.binds[0]["non_consuming"]  # verified via binds -j
        with open(fifo, "wb") as f:
            f.write(b"e")  # the byte protocol still works through the keyword bind
        deadline = time.monotonic() + 2.0
        while not monitor.user_events and time.monotonic() < deadline:
            time.sleep(0.01)
        assert monitor.user_events == 1
    finally:
        stop_brake(monitor)
        unbinds = [c for c in brake.calls if c[:3] == ["hyprctl", "keyword", "unbind"]]
        assert unbinds == [["hyprctl", "keyword", "unbind", ",Escape"]]  # fallback also on unbind


def test_both_methods_unknown_request_raises_not_silently_disabled(brake):
    brake.eval_out = "unknown request"
    brake.keyword_out = "unknown request"  # the old bug: exit 0, nothing registered
    monitor = UserInputMonitor(KillSwitch())
    exc = brake.start_failing(monitor)
    assert isinstance(exc, RuntimeError)
    assert "unknown request" in str(exc)
    assert monitor.error is None  # a failure must never look like a working brake
    assert not _fifo(brake.tmp_path).exists()


def test_ok_but_bind_missing_from_binds_raises(brake):
    brake.add_on_register = False  # hyprctl says "ok" but the bind never appears
    monitor = UserInputMonitor(KillSwitch())
    exc = brake.start_failing(monitor)
    assert isinstance(exc, RuntimeError)
    assert "does not show" in str(exc)
    assert monitor.error is None
    assert not _fifo(brake.tmp_path).exists()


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
    assert any(c[:2] == ["hyprctl", "eval"] for c in brake.calls)


def test_stop_brake_unbinds_and_removes_the_fifo(brake):
    monitor = UserInputMonitor(KillSwitch())
    brake.start(monitor)
    assert _fifo(brake.tmp_path).exists()
    stop_brake(monitor)
    unbinds = [c for c in brake.calls if c[:2] == ["hyprctl", "eval"] and "hl.unbind" in c[2]]
    assert unbinds == [["hyprctl", "eval", 'hl.unbind("ESCAPE")']]
    assert not _fifo(brake.tmp_path).exists()
    assert monitor._brake is None
    stop_brake(monitor)  # idempotent: a second stop changes nothing
    assert len([c for c in brake.calls if c[:2] == ["hyprctl", "eval"] and "hl.unbind" in c[2]]) == 1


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
    assert any(c[:2] == ["hyprctl", "eval"] and "hl.unbind" in c[2] for c in brake.calls)
