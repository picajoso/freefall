"""Freefall's own console guard (Task L, item 4b): the terminal this
Freefall process runs in — its process is an ANCESTOR of ours — is protected
for ALL input, like the agent-console guard but for the session's own shell
(the live failure: the model clicked the terminal running `freefall listen`
and pressed ctrl+c in it).

No real desktop anywhere: the /proc tree is faked (test_protect_console.
_fake_proc) with THIS process inside the window's tree, so the real
is_own_console walks it; the loop tests replace the conftest stubs with the
real helpers captured at import time."""
from __future__ import annotations

import asyncio
import os
from types import SimpleNamespace

from freefall.capture import displays_linux

import freefall.brain.loop as loop
from test_protect_console import _fake_proc, make

# The real helpers, captured at import time (conftest replaces them with
# False-returning stubs for every other test).
_REAL_OWN_CONSOLE_FOCUSED = loop._own_console_focused
_REAL_OWN_CONSOLE_AT = loop._own_console_at

# The live tree: foot (the window's pid) -> zsh -> freefall-listen (this
# process, pid 102): the window is an ANCESTOR of the process — its console.
TREE = {100: ("foot", 1), 101: ("zsh", 100), 102: ("freefall-listen", 101)}


def _patch_own(monkeypatch, *, focus_pid=100, win_pid=100):
    """The desktop the guard reads: sys is linux, /proc is the fake tree with
    this process at pid 102, the focused window and the window under the
    point are the fake foot (pid 100; win_pid 0: the desktop)."""
    monkeypatch.setattr(loop, "sys", SimpleNamespace(platform="linux"))
    # a stand-in for the os module: _fake_proc serves the tree through it,
    # getpid answers a pid inside the tree (this process, freefall-listen)
    monkeypatch.setattr(displays_linux, "os",
                        SimpleNamespace(getpid=lambda: 102, listdir=os.listdir))
    _fake_proc(monkeypatch, TREE)
    monkeypatch.setattr(displays_linux, "focused_identity",
                        lambda: {"pid": focus_pid, "class": "foot"})

    def win_at(x, y):
        return {"pid": win_pid, "class": "foot"} if win_pid else None

    monkeypatch.setattr(displays_linux, "window_at", win_at)


# ------------------------------------------------------- the helpers' wiring

def test_own_console_focused_uses_the_focused_window_pid(monkeypatch):
    monkeypatch.setattr(loop, "sys", SimpleNamespace(platform="linux"))
    monkeypatch.setattr(displays_linux, "focused_identity", lambda: {"pid": 100})
    monkeypatch.setattr(displays_linux, "is_own_console", lambda pid: pid == 100)
    assert asyncio.run(_REAL_OWN_CONSOLE_FOCUSED()) is True


def test_own_console_focused_is_false_when_it_cannot_know(monkeypatch):
    # hyprctl failed, nothing focused, no pid: every one answers False — the
    # guard never holds on a guess.
    monkeypatch.setattr(loop, "sys", SimpleNamespace(platform="linux"))
    monkeypatch.setattr(displays_linux, "is_own_console", lambda pid: True)

    def fails():
        raise OSError("hyprctl failed")

    monkeypatch.setattr(displays_linux, "focused_identity", fails)
    assert asyncio.run(_REAL_OWN_CONSOLE_FOCUSED()) is False
    monkeypatch.setattr(displays_linux, "focused_identity", lambda: None)
    assert asyncio.run(_REAL_OWN_CONSOLE_FOCUSED()) is False
    monkeypatch.setattr(displays_linux, "focused_identity", lambda: {"pid": 0})
    assert asyncio.run(_REAL_OWN_CONSOLE_FOCUSED()) is False


def test_own_console_at_is_false_when_it_cannot_know(monkeypatch):
    monkeypatch.setattr(loop, "sys", SimpleNamespace(platform="linux"))
    monkeypatch.setattr(displays_linux, "is_own_console", lambda pid: True)

    def fails(x, y):
        raise OSError("hyprctl failed")

    monkeypatch.setattr(displays_linux, "window_at", fails)
    assert asyncio.run(_REAL_OWN_CONSOLE_AT(1, 2)) is False
    monkeypatch.setattr(displays_linux, "window_at", lambda x, y: None)
    assert asyncio.run(_REAL_OWN_CONSOLE_AT(1, 2)) is False


# ------------------------------------------------------------- the loop guard

def test_keys_in_the_own_console_are_held(monkeypatch):
    # The live failure at the guard level: the focused window IS Freefall's
    # own console. Typed text and ctrl+c are held — no mention exemption: no
    # task justifies killing Freefall.
    _patch_own(monkeypatch)
    monkeypatch.setattr(loop, "_own_console_focused", _REAL_OWN_CONSOLE_FOCUSED)
    brain, provider, backend, _ = make(['type "ls"\npress ctrl+c\n', 'done "x"\n'],
                                       max_turns=1, dry_run=False)
    events = []
    brain._log = lambda type_, **fields: events.append(type_)
    asyncio.run(brain.run("mata todo"))
    assert not backend.posted  # neither the text nor ctrl+c ever left
    assert len([c for c in brain.confirmed
                if "(held: Freefall's own console has the focus)" in c]) == 2
    assert any("NOT run" in f and "never type or press keys there" in f
               and "open a NEW terminal" in f
               for f in brain.feedback)
    assert events.count("own_console") == 2


def test_a_click_on_the_own_console_is_held(monkeypatch):
    # The point lands on Freefall's own console: the click (which would
    # focus it for the keys that follow) never leaves.
    _patch_own(monkeypatch)
    monkeypatch.setattr(loop, "_own_console_at", _REAL_OWN_CONSOLE_AT)
    brain, provider, backend, _ = make(['click 640 360\n', 'done "x"\n'],
                                       max_turns=1, dry_run=False)
    events = []
    brain._log = lambda type_, **fields: events.append(type_)
    asyncio.run(brain.run("t"))
    assert not backend.posted  # the click never left
    assert any("(held: Freefall's own console under the point)" in c
               for c in brain.confirmed)
    assert any("NOT run" in f and "never type or press keys there" in f
               and "open a NEW terminal" in f
               for f in brain.feedback)
    assert "own_console_click" in events


def test_a_click_elsewhere_runs(monkeypatch):
    # No window at the point (the desktop): the guard says nothing and the
    # click runs.
    _patch_own(monkeypatch, win_pid=0)
    monkeypatch.setattr(loop, "_own_console_at", _REAL_OWN_CONSOLE_AT)
    brain, provider, backend, _ = make(['click 640 360\n', 'done "x"\n'],
                                       max_turns=1, dry_run=False)
    asyncio.run(brain.run("t"))
    assert [e.kind for e in backend.posted] == ["mouse_move", "mouse_down", "mouse_up"]
    assert not any("held" in c for c in brain.confirmed)
