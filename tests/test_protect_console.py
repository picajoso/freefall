"""The agent-console guard: never type into the terminal where the user's
own AI agent runs (the live failure: the model typed mkdir into the foot
terminal where herdr and Claude Code run, and Claude got it as a chat
message), and never mistake a browser for it (the follow-up live failure:
Chromium spawns the Claude-in-Chrome native messaging host — a child named
claude — so the guard held every type and Enter while the browser was
focused, and the model could never type a URL).

No real desktop anywhere: the /proc tree is faked (listdir/open) for
is_agent_console, and the loop tests monkeypatch loop._focused_window /
loop._agent_console_focused / displays_linux.focused_identity like
test_brain.py does with the other focus helpers (tests/conftest.py already
neutralizes the helpers for every other test)."""
from __future__ import annotations

import asyncio
import builtins
import io
import re
from types import SimpleNamespace

from freefall.act.executor import Executor
from freefall.act.quartz import DryRunBackend
from freefall.brain import Brain, BrainConfig
from freefall.capture import displays_linux
from freefall.capture.ring import FrameRing
from freefall.clock import SessionClock
from freefall.decide.fake import FakeDecider
from freefall.providers.fake import FakeProvider
from freefall.safety.gate import SafetyGate
from freefall.safety.killswitch import KillSwitch
from freefall.types import DisplayGeometry, Frame

import freefall.brain.loop as loop

# The real helper, captured at import time: tests/conftest.py replaces the
# module attribute with a False-returning stub for every other test (the
# real one would ask the developer's compositor and scan its /proc), so the
# wiring tests below call this reference instead of loop._agent_console_
# focused. Collection imports this module before any fixture runs.
_REAL_AGENT_CONSOLE_FOCUSED = loop._agent_console_focused

DISPLAY = DisplayGeometry(1, 0, 0, 1512, 982, 2.0)

# The verifier note _focus_state adds when the focused window runs an agent.
AGENT_NOTE = "(this terminal runs an AI agent: commands typed there do not reach a shell)"


def make(script, decider=None, **cfg):
    clock = SessionClock()
    ring = FrameRing()
    ring.push(Frame(b"\xff\xd8jpeg", 1280, 831, clock.now(), display=DISPLAY))
    backend = DryRunBackend()
    ks = KillSwitch()
    provider = FakeProvider(script=script, chunk=5, delay_s=0.0)
    decider = decider or FakeDecider({"risk": 0, "step_done": 0.9})
    brain = Brain(
        provider=provider,
        decider=decider,
        ring=ring,
        executor=Executor(backend, clock, ks),
        gate=SafetyGate(decider),
        clock=clock,
        killswitch=ks,
        config=BrainConfig(**{"max_turns": 3, **cfg}),
        printer=lambda msg: None,
    )
    return brain, provider, backend, decider


# ------------------------------------------------------------- is_agent_console

_STAT_RE = re.compile(r"^/proc/(\d+)/stat$")
_CMDLINE_RE = re.compile(r"^/proc/(\d+)/cmdline$")


def _fake_proc(monkeypatch, tree):
    """Serve /proc from {pid: (comm, ppid[, argv])} to _process_tree and the
    native-messaging cmdline check: the listdir of /proc, the open of
    /proc/<pid>/stat and the open of /proc/<pid>/cmdline. An entry without
    argv serves a plain "[comm]" launch; argv None is an unreadable cmdline.
    Any other path raises OSError, so the code under test can only see the
    fake tree."""
    def fake_listdir(path):
        if path == "/proc":
            return sorted(str(pid) for pid in tree)
        raise OSError(2, "no such file or directory", path)

    def fake_open(file, mode="r", *args, **kwargs):
        m = _STAT_RE.match(file) if isinstance(file, str) else None
        if m:
            pid = int(m.group(1))
            if pid not in tree:
                raise OSError(2, "no such file or directory", file)
            name, ppid = tree[pid][0], tree[pid][1]
            # The real stat's comm is parenthesized and may hold spaces; ppid
            # is the field after the state, which is all _process_tree parses.
            return io.BytesIO(f"{pid} ({name}) S {ppid} 0\n".encode())
        m = _CMDLINE_RE.match(file) if isinstance(file, str) else None
        if m:
            pid = int(m.group(1))
            if pid not in tree:
                raise OSError(2, "no such file or directory", file)
            entry = tree[pid]
            argv = entry[2] if len(entry) > 2 else [entry[0]]
            if argv is None:
                raise OSError(13, "permission denied", file)
            # The real cmdline is the argv NUL-separated, with a trailing NUL.
            return io.BytesIO("\x00".join(argv).encode() + b"\x00")
        raise OSError(2, "no such file or directory", file)

    monkeypatch.setattr(displays_linux.os, "listdir", fake_listdir)
    monkeypatch.setattr(builtins, "open", fake_open)


def test_agent_console_detects_a_deep_descendant(monkeypatch):
    # The live failure's tree: foot (the window's pid) -> zsh -> herdr ->
    # claude. The agent runs three levels under the window process, and the
    # multiplexer herdr counts too (an agent console with or without it).
    _fake_proc(monkeypatch, {
        100: ("foot", 1),
        101: ("zsh", 100),
        102: ("herdr", 101),
        103: ("claude", 102),
    })
    assert displays_linux.is_agent_console(100) is True


def test_agent_console_protects_every_program_in_the_set(monkeypatch):
    for name in displays_linux.PROTECTED_PROGRAMS:
        _fake_proc(monkeypatch, {100: ("foot", 1), 101: (name, 100)})
        assert displays_linux.is_agent_console(100) is True, name


def test_agent_console_a_plain_shell_is_not_a_console(monkeypatch):
    _fake_proc(monkeypatch, {100: ("foot", 1), 101: ("zsh", 100), 102: ("ls", 101)})
    assert displays_linux.is_agent_console(100) is False


def test_agent_console_only_descendants_count(monkeypatch):
    # The window process itself being an agent program is not the case the
    # guard is for: it looks at descendants (the agent runs INSIDE the
    # terminal), and a window without descendants is never protected.
    _fake_proc(monkeypatch, {100: ("claude", 1)})
    assert displays_linux.is_agent_console(100) is False
    assert displays_linux.is_agent_console(0) is False  # no pid: unknown


def test_agent_console_unreadable_proc_never_blocks(monkeypatch):
    # /proc unreadable (or the walk failing): unknown is never "protected" —
    # typing must not be held because a read failed.
    def boom(path, *args, **kwargs):
        raise OSError(13, "permission denied", path)

    monkeypatch.setattr(displays_linux.os, "listdir", boom)
    assert displays_linux.is_agent_console(100) is False


def test_agent_console_stops_at_the_depth_cap(monkeypatch):
    # The walk is capped so a huge tree cannot stall the live loop, which
    # asks this on every type/return line: an agent at the cap is found, one
    # past it is not.
    def chain(agent_at: int) -> dict:
        tree = {100: ("foot", 1)}
        for level in range(1, agent_at + 1):
            tree[100 + level] = ("claude" if level == agent_at else "sleep", 99 + level)
        return tree

    _fake_proc(monkeypatch, chain(displays_linux._AGENT_CONSOLE_DEPTH))
    assert displays_linux.is_agent_console(100) is True
    _fake_proc(monkeypatch, chain(displays_linux._AGENT_CONSOLE_DEPTH + 1))
    assert displays_linux.is_agent_console(100) is False


def test_agent_console_stops_at_the_process_cap(monkeypatch):
    # A wide tree past the process cap stops looking instead of walking it
    # all: the guard stays cheap on a live turn.
    tree = {100: ("foot", 1)}
    for pid in range(101, 101 + displays_linux._AGENT_CONSOLE_PROCS + 10):
        tree[pid] = ("sleep", 100)
    tree[101 + displays_linux._AGENT_CONSOLE_PROCS + 5] = ("claude", 100)
    _fake_proc(monkeypatch, tree)
    assert displays_linux.is_agent_console(100) is False


def test_agent_console_ignores_a_browser_native_messaging_host(monkeypatch):
    # The live bug's tree: chromium (the window's pid) -> claude
    # --chrome-native-host. The protected name is the browser's
    # native-messaging host, not the user's agent console: keys typed into
    # the browser reach the page, never the agent. Any native-host /
    # native-messaging argument after argv[0] marks the host.
    _fake_proc(monkeypatch, {
        100: ("chromium", 1),
        101: ("claude", 100, ["/usr/lib/claude-code/claude", "--chrome-native-host"]),
    })
    assert displays_linux.is_agent_console(100) is False
    _fake_proc(monkeypatch, {
        100: ("chromium", 1),
        101: ("claude", 100, ["/usr/bin/claude", "--native-messaging-host"]),
    })
    assert displays_linux.is_agent_console(100) is False


def test_agent_console_native_host_is_an_argument_not_a_path(monkeypatch):
    # Only the arguments after argv[0] are read: a protected program merely
    # installed under a native-host path still is the user's console.
    _fake_proc(monkeypatch, {
        100: ("foot", 1),
        101: ("claude", 100, ["/usr/lib/native-host/bin/claude"]),
    })
    assert displays_linux.is_agent_console(100) is True


def test_agent_console_unreadable_cmdline_still_counts(monkeypatch):
    # A protected name whose cmdline cannot be read keeps the old behaviour
    # (counts): the window-class gate in brain/loop already protects browsers,
    # so this can never unhold one.
    _fake_proc(monkeypatch, {100: ("foot", 1), 101: ("claude", 100, None)})
    assert displays_linux.is_agent_console(100) is True


# ------------------------------------------------------------- the loop guard

def _patch_focus(monkeypatch, focus, agent):
    """The two focus sources the guard reads: the focused-window string and
    whether its process tree runs an agent."""
    import freefall.brain.loop as loop

    async def focused():
        return focus

    async def agent_console():
        return agent

    monkeypatch.setattr(loop, "_focused_window", focused)
    monkeypatch.setattr(loop, "_agent_console_focused", agent_console)


def test_typing_into_the_agent_console_is_held(monkeypatch):
    # The live failure, at the guard level: the task says "open a terminal"
    # (so _mentions_terminal lets the wrong_focus brake pass) but the focus
    # sits in the user's agent console. The type and the Enter are held.
    _patch_focus(monkeypatch, 'foot "zsh"', agent=True)
    brain, _, backend, _ = make('type "ls"\npress return\n', max_turns=1, dry_run=False)
    events = []
    brain._log = lambda type_, **fields: events.append(type_)
    asyncio.run(brain.run("Abre una terminal y ejecuta ls"))
    assert not any(e.kind == "unicode" for e in backend.posted)
    assert not any(e.kind == "key_down" and e.key == "return" for e in backend.posted)
    assert any("NOT run" in f and "never type into it" in f and "open a NEW terminal with super+return" in f
               for f in brain.feedback)
    assert any("(held: the focused window runs an AI agent)" in c for c in brain.confirmed)
    assert events.count("agent_console") == 2 and "wrong_focus" not in events
    # The hold marks trouble like the other brakes: the next turn would
    # think (fast mode consumes this flag; one turn leaves it set).
    assert brain._trouble is True


def test_the_agent_console_is_used_when_the_task_names_it(monkeypatch):
    # Same window, but the task names the agent program itself ("Claude
    # Code"): typing there is the task, the guard stays out of the way. The
    # helper is patched True on purpose — only the mention check can let
    # this through.
    _patch_focus(monkeypatch, 'foot "claude"', agent=True)
    brain, _, backend, _ = make('type "hola"\npress return\n', max_turns=1, dry_run=False)
    asyncio.run(brain.run("Manda un mensaje a Claude Code"))
    assert any(e.kind == "unicode" for e in backend.posted)
    assert not any("(held: the focused window runs an AI agent)" in c for c in brain.confirmed)


def test_a_plain_terminal_still_receives_terminal_tasks(monkeypatch):
    # No agent in the tree: the terminal is a normal terminal, the task is
    # about a terminal, typing runs.
    _patch_focus(monkeypatch, 'foot "zsh"', agent=False)
    brain, _, backend, _ = make('type "ls"\n', max_turns=1, dry_run=False)
    asyncio.run(brain.run("Abre una terminal y ejecuta ls"))
    assert any(e.kind == "unicode" for e in backend.posted)


def test_a_dry_run_never_holds_on_the_agent_console(monkeypatch):
    # The guard is live-only like the other focus brakes: a dry run records
    # the line without asking the compositor anything.
    _patch_focus(monkeypatch, 'foot "zsh"', agent=True)
    brain, _, backend, _ = make('type "ls"\n', max_turns=1)  # dry_run default
    asyncio.run(brain.run("Abre una terminal y ejecuta ls"))
    assert any(e.kind == "unicode" for e in backend.posted)


def _patch_identity(monkeypatch, cls, focus):
    """End-to-end focus sources for the REAL _agent_console_focused: the
    focused-window string, the focused identity (class + pid) it reads, and
    loop.sys as linux. The /proc tree the real is_agent_console walks is faked
    with _fake_proc; the conftest stub of loop._agent_console_focused is
    replaced with the real helper captured at import time."""
    monkeypatch.setattr(loop, "_agent_console_focused", _REAL_AGENT_CONSOLE_FOCUSED)
    monkeypatch.setattr(loop, "sys", SimpleNamespace(platform="linux"))

    async def focused():
        return focus

    monkeypatch.setattr(loop, "_focused_window", focused)
    monkeypatch.setattr(displays_linux, "focused_identity",
                        lambda: {"pid": 100, "class": cls})


def test_typing_in_a_browser_is_not_held_by_a_real_agent_in_its_tree(monkeypatch):
    # The live bug held every type and Enter while Chromium was focused: the
    # browser's tree can hold a protected name (Chromium spawns the
    # Claude-in-Chrome native messaging host as a child named claude), but a
    # browser is not a terminal — typed keys reach the page, never an agent.
    # Even a real claude descendant does not make a chromium window the
    # user's console: the class gate stops the false positive first.
    _patch_identity(monkeypatch, "chromium", 'chromium "Nueva pestaña"')
    _fake_proc(monkeypatch, {100: ("chromium", 1), 101: ("claude", 100)})
    brain, _, backend, _ = make('type "https://example.com"\npress return\n',
                                max_turns=1, dry_run=False)
    events = []
    brain._log = lambda type_, **fields: events.append(type_)
    asyncio.run(brain.run("Escribe una URL en el navegador"))
    assert any(e.kind == "unicode" for e in backend.posted)
    assert any(e.kind == "key_down" and e.key == "return" for e in backend.posted)
    assert "agent_console" not in events
    assert not any("(held: the focused window runs an AI agent)" in c for c in brain.confirmed)


def test_typing_in_a_browser_with_the_claude_host_is_not_held(monkeypatch):
    # The live bug, end to end: Chromium focused with the Claude-in-Chrome
    # native-messaging host in its tree (claude --chrome-native-host). The
    # browser is not a terminal and the host is not the user's console, so
    # the URL is typed.
    _patch_identity(monkeypatch, "chromium", 'chromium "Nueva pestaña"')
    _fake_proc(monkeypatch, {
        100: ("chromium", 1),
        101: ("claude", 100, ["/usr/lib/claude-code/claude", "--chrome-native-host"]),
    })
    brain, _, backend, _ = make('type "https://example.com"\npress return\n',
                                max_turns=1, dry_run=False)
    events = []
    brain._log = lambda type_, **fields: events.append(type_)
    asyncio.run(brain.run("Escribe una URL en el navegador"))
    assert any(e.kind == "unicode" for e in backend.posted)
    assert any(e.kind == "key_down" and e.key == "return" for e in backend.posted)
    assert "agent_console" not in events


def test_the_users_terminal_consoles_are_still_held(monkeypatch):
    # Regression for the live failure the guard exists for: foot -> zsh ->
    # herdr -> claude, and the herdr window itself (class org.omarchy.herdr)
    # running claude. Both are terminals running an agent: typing is held.
    for cls, tree in (
        ("foot", {100: ("foot", 1), 101: ("zsh", 100),
                  102: ("herdr", 101), 103: ("claude", 102)}),
        ("org.omarchy.herdr", {100: ("herdr", 1), 101: ("claude", 100)}),
    ):
        _patch_identity(monkeypatch, cls, f'{cls} "zsh"')
        _fake_proc(monkeypatch, tree)
        brain, _, backend, _ = make('type "mkdir /tmp/x"\n', max_turns=1, dry_run=False)
        events = []
        brain._log = lambda type_, **fields: events.append(type_)
        asyncio.run(brain.run("Abre una terminal y ejecuta ls"))
        assert not any(e.kind == "unicode" for e in backend.posted), cls
        assert any("NOT run" in f and "never type into it" in f
                   for f in brain.feedback), cls
        assert "agent_console" in events, cls


# ------------------------------------------------- the helper's own wiring

def test_agent_console_focused_uses_the_focused_window_pid(monkeypatch):
    # The pid comes from focused_identity (activewindow) and the check runs
    # on it; sys is faked so the test holds on any platform.
    monkeypatch.setattr(loop, "sys", SimpleNamespace(platform="linux"))
    seen = {}

    def fake_identity():
        return {"pid": 100, "class": "foot"}

    def fake_is_agent(pid):
        seen["pid"] = pid
        return True

    monkeypatch.setattr(displays_linux, "focused_identity", fake_identity)
    monkeypatch.setattr(displays_linux, "is_agent_console", fake_is_agent)
    assert asyncio.run(_REAL_AGENT_CONSOLE_FOCUSED()) is True
    assert seen["pid"] == 100


def test_agent_console_focused_is_false_when_it_cannot_know(monkeypatch):
    # hyprctl failed, nothing focused, no pid, /proc unreadable: every one
    # of these answers False — the guard never holds on a guess.
    monkeypatch.setattr(loop, "sys", SimpleNamespace(platform="linux"))
    monkeypatch.setattr(displays_linux, "is_agent_console", lambda pid: True)

    def fails():
        raise OSError("hyprctl failed")

    monkeypatch.setattr(displays_linux, "focused_identity", fails)
    assert asyncio.run(_REAL_AGENT_CONSOLE_FOCUSED()) is False
    monkeypatch.setattr(displays_linux, "focused_identity", lambda: None)
    assert asyncio.run(_REAL_AGENT_CONSOLE_FOCUSED()) is False
    monkeypatch.setattr(displays_linux, "focused_identity", lambda: {"pid": 0})
    assert asyncio.run(_REAL_AGENT_CONSOLE_FOCUSED()) is False


def test_agent_console_focused_needs_a_terminal_window(monkeypatch):
    # Only terminal windows can be the user's agent console: the class gate
    # answers False before the process tree is even consulted, so a browser
    # window (whose tree can hold a protected name — Chromium spawns the
    # Claude-in-Chrome native messaging host as a child named claude) is never
    # held. The herdr window (class org.omarchy.herdr) counts as a terminal —
    # it runs the agent — and a foot window counts like any terminal.
    monkeypatch.setattr(loop, "sys", SimpleNamespace(platform="linux"))
    monkeypatch.setattr(displays_linux, "is_agent_console", lambda pid: True)

    def ident(cls):
        return lambda: {"pid": 100, "class": cls}

    monkeypatch.setattr(displays_linux, "focused_identity", ident("chromium"))
    assert asyncio.run(_REAL_AGENT_CONSOLE_FOCUSED()) is False
    monkeypatch.setattr(displays_linux, "focused_identity", ident("foot"))
    assert asyncio.run(_REAL_AGENT_CONSOLE_FOCUSED()) is True
    monkeypatch.setattr(displays_linux, "focused_identity", ident("org.omarchy.herdr"))
    assert asyncio.run(_REAL_AGENT_CONSOLE_FOCUSED()) is True


def test_mentions_agent_console_whole_words_only():
    from freefall.brain.loop import _mentions_agent_console

    assert _mentions_agent_console("Manda un mensaje a Claude Code") is True
    assert _mentions_agent_console("escritura en cloud code") is True  # the user's spelling
    assert _mentions_agent_console("habla con herdr") is True
    assert _mentions_agent_console("usa OpenCode y Hermes") is True
    assert _mentions_agent_console("Abre una terminal y ejecuta ls") is False
    assert _mentions_agent_console("pregunta a claude") is False  # a bare "claude" is not the program
    assert _mentions_agent_console("") is False


# ------------------------------------------------------- the verifier's note

def test_the_verifier_is_told_when_the_focus_runs_an_agent(monkeypatch):
    # A done judged while the keys went into the user's agent console: the
    # verifier is told commands typed there do not reach a shell.
    _patch_focus(monkeypatch, 'foot "claude"', agent=True)
    brain, _, backend, decider = make(['done "ok"\n'], max_turns=1, dry_run=False)
    asyncio.run(brain.run("test"))
    assert any(AGENT_NOTE in call["text"] for call in decider.calls)


def test_no_agent_note_for_a_plain_terminal(monkeypatch):
    _patch_focus(monkeypatch, 'foot "zsh"', agent=False)
    brain, _, backend, decider = make(['done "ok"\n'], max_turns=1, dry_run=False)
    asyncio.run(brain.run("test"))
    assert any("Focused window now" in call["text"] for call in decider.calls)
    assert not any(AGENT_NOTE in call["text"] for call in decider.calls)


def test_the_verifier_note_needs_a_terminal_window(monkeypatch):
    # _focus_state feeds the same helper into the prompt: a chromium window
    # with a real claude child gets no "this terminal runs an AI agent" note
    # (its keys reach the page, not an agent); the focus is still reported.
    _patch_identity(monkeypatch, "chromium", 'chromium "Nueva pestaña"')
    _fake_proc(monkeypatch, {100: ("chromium", 1), 101: ("claude", 100)})
    brain, _, backend, decider = make(['done "ok"\n'], max_turns=1, dry_run=False)
    asyncio.run(brain.run("test"))
    assert any("Focused window now" in call["text"] for call in decider.calls)
    assert not any(AGENT_NOTE in call["text"] for call in decider.calls)


# ------------------------------------------------------------- the prompt line

def test_the_linux_prompt_says_to_open_a_new_terminal():
    from freefall.brain import prompt

    assert ("When the task says to open a terminal, open a NEW one with super+return; "
            "never type into a terminal that is already running another program "
            "(an AI agent, an editor).") in prompt._LINUX_SHORTCUTS
