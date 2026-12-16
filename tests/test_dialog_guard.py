"""The Freefall-dialog guard in the brain's dispatch, and the fairer risk judge.

The real failure this guards: while Freefall's own Yes/No confirmation was
open, the model saw it in the capture, wrote an expect claim that it would
be dismissed, and clicked the dialog's buttons — the model answering its
own question. Now:

- a pointer action (click/double/drag/scroll/move/hold mouse) whose point
  lands on a Freefall window (confirmation, ask or clarify) is held before
  the executor, with the feedback that the window is the user's question;
- type and a bare Enter are held while a dialog has the keyboard focus;
- the planner's context says to wait an open dialog out, and the prompt
  carries the rule in every turn;
- the risk judge scores the action's own immediate effect (opening a chat is
  not sending from it) and sees the questions the user already answered YES
  to through `ask` (information only: the confirmation is never skipped by
  code).

No real Hyprland, no real desktop: the window queries go through the brain's
own wrappers (_freefall_dialog_at, _freefall_dialog_open, _focused_window)
or through faked hyprctl replies; conftest neutralizes the compositor
helpers by default, so these tests decide what the desktop reports. The
executor runs on DryRunBackend: events are recorded, nothing is injected.
"""
import asyncio

import pytest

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

# The real wrappers, captured at import time (before conftest replaces them
# per test): the failure-path test restores them so the real "unknown on
# failure" path is what gets tested, not the conftest stub.
_REAL_DIALOG_AT = loop._freefall_dialog_at
_REAL_DIALOG_OPEN = loop._freefall_dialog_open

DISPLAY = DisplayGeometry(1, 0, 0, 1512, 982, 2.0)
FRAME = Frame(b"\xff\xd8jpeg", 1280, 831, 0.0, display=DISPLAY)

# click 632 279 (the real failure's coordinates) in the 1280x831 frame lands
# at global (747, 330): inside a dialog at (700, 300) sized (200, 100).
# click 100 100 lands at global (119, 119): outside it.
DIALOG = {"class": "org.freefall.confirm", "title": "Freefall",
          "at": (700.0, 300.0), "size": (200.0, 100.0)}


def make(script, backend=None, confirm=None, **cfg):
    clock = SessionClock()
    ring = FrameRing()
    ring.push(FRAME)
    backend = backend or DryRunBackend()
    ks = KillSwitch()
    provider = FakeProvider(script=script, chunk=5, delay_s=0.0)
    decider = FakeDecider({"risk": 0, "step_done": 0.9})
    live = not cfg.get("dry_run", True)
    # Keep turn 2 alive: these tests are about the dispatch guard, not about
    # the run ending early (step_done 0.9 would end it at the default 0.8).
    cfg.setdefault("early_done_threshold", None)
    brain = Brain(
        provider=provider,
        decider=decider,
        ring=ring,
        executor=Executor(backend, clock, ks, live=live),
        gate=SafetyGate(decider, confirm=confirm),
        clock=clock,
        killswitch=ks,
        config=BrainConfig(**{"max_turns": 3, **cfg}),
        printer=lambda msg: None,
    )
    return brain, provider, backend, decider


def dialog_inside_point_only():
    """The wrapper a desktop with one dialog open would answer: the row for
    points inside the dialog, None for the rest."""
    async def dialog_at(gx, gy):
        if 700 <= gx < 900 and 300 <= gy < 400:
            return DIALOG
        return None
    return dialog_at


# ------------------------------------------------- pointer actions on a dialog


def test_a_click_on_a_dialog_is_held_with_feedback(monkeypatch):
    # The point goes to global coordinates like _target_changed's; the real
    # failure's click (632, 279) lands inside the dialog and never leaves.
    # `move` over the dialog is held too.
    monkeypatch.setattr(loop, "_freefall_dialog_at", dialog_inside_point_only())

    brain, provider, backend, _ = make(['click 632 279\n', 'move 632 279\n', 'done "x"\n'],
                                       dry_run=False)
    events = []
    brain._log = lambda type_, **fields: events.append(type_)
    result = asyncio.run(brain.run("t"))

    assert result.status == "done"
    assert not backend.posted  # neither the click nor the move ever left
    assert len([c for c in brain.confirmed if "(held: Freefall's own dialog)" in c]) == 2
    ctx2 = provider.calls[1]["messages"][1].content
    assert ("click 632 279 NOT run: that window is Freefall's own question to the user: "
            "never click it; wait for the user's answer") in ctx2
    assert "freefall_dialog_click" in events
    assert brain._stuck_streak >= 1  # the held turn counts as stuck (plan B)


def test_a_dry_run_holds_a_click_on_a_dialog_too(monkeypatch):
    # The dialog floats over the real screen in a dry run too: when the query
    # works, the guard holds there as well.
    monkeypatch.setattr(loop, "_freefall_dialog_at", dialog_inside_point_only())

    brain, provider, backend, _ = make(['click 632 279\n', 'done "x"\n'])  # dry run
    result = asyncio.run(brain.run("t"))

    assert result.status == "done"
    assert not backend.posted
    assert any("(held: Freefall's own dialog)" in c for c in brain.confirmed)


def test_a_click_outside_a_dialog_runs(monkeypatch):
    monkeypatch.setattr(loop, "_freefall_dialog_at", dialog_inside_point_only())

    brain, provider, backend, _ = make(['click 100 100\n', 'done "x"\n'], dry_run=False)
    result = asyncio.run(brain.run("t"))

    assert result.status == "done"
    assert [e.kind for e in backend.posted] == ["mouse_move", "mouse_down", "mouse_up"]
    assert not any("held" in c for c in brain.confirmed)


def test_a_failed_dialog_query_never_blocks(monkeypatch):
    # hyprctl fails: the dialog is unknown, never "a dialog is there" and
    # never "no dialog" — the line goes through exactly as before.
    import freefall.capture.displays_linux as d

    def boom(*a):
        raise OSError("hyprctl failed")

    monkeypatch.setattr(d, "freefall_dialog_at", boom)
    monkeypatch.setattr(d, "freefall_dialogs", boom)
    # conftest replaced the wrappers with "unknown" stubs; restore the real
    # ones so the failure path itself is what is tested.
    monkeypatch.setattr(loop, "_freefall_dialog_at", _REAL_DIALOG_AT)
    monkeypatch.setattr(loop, "_freefall_dialog_open", _REAL_DIALOG_OPEN)

    brain, provider, backend, _ = make(['click 632 279\n', 'done "x"\n'], dry_run=False)
    result = asyncio.run(brain.run("t"))

    assert result.status == "done"
    assert [e.kind for e in backend.posted] == ["mouse_move", "mouse_down", "mouse_up"]
    assert not any("held" in c for c in brain.confirmed)


# ------------------------------------------------- keys with a dialog focused


def test_type_with_a_dialog_focused_is_held(monkeypatch):
    # The dialog holds the keyboard focus: typed text and a bare Enter would
    # answer it — the answer is the user's, never the model's.
    async def dialog_focus():
        return 'org.freefall.confirm "Freefall"'

    monkeypatch.setattr(loop, "_focused_window", dialog_focus)

    brain, provider, backend, _ = make(['type "hola"\n', 'done "x"\n'], dry_run=False)
    events = []
    brain._log = lambda type_, **fields: events.append(type_)
    result = asyncio.run(brain.run("t"))

    assert result.status == "done"
    assert not any(e.kind == "unicode" for e in backend.posted)  # the text never left
    assert any("(held: Freefall's dialog has the focus)" in c for c in brain.confirmed)
    ctx2 = provider.calls[1]["messages"][1].content
    assert "the focused window is Freefall's own question to the user" in ctx2
    assert "freefall_dialog_focus" in events


def test_press_return_with_a_dialog_focused_is_held(monkeypatch):
    async def dialog_focus():
        return 'zenity "Freefall"'

    monkeypatch.setattr(loop, "_focused_window", dialog_focus)

    brain, provider, backend, _ = make(['press return\n', 'done "x"\n'], dry_run=False)
    result = asyncio.run(brain.run("t"))

    assert result.status == "done"
    assert not any(e.kind == "key_down" for e in backend.posted)  # the Enter never left
    assert any("(held: Freefall's dialog has the focus)" in c for c in brain.confirmed)


# ------------------------------------------------------- the planner is told


def test_a_turn_context_mentions_an_open_dialog(monkeypatch):
    async def dialog_open():
        return True

    monkeypatch.setattr(loop, "_freefall_dialog_open", dialog_open)

    brain, provider, backend, _ = make(['done "x"\n'], dry_run=False)
    result = asyncio.run(brain.run("t"))

    assert result.status == "done"
    ctx = provider.calls[0]["messages"][1].content
    assert ("A Freefall dialog is waiting for the user's answer: wait 2000 and look again; "
            "do not act on it.") in ctx


def test_no_dialog_line_when_no_dialog_is_open(monkeypatch):
    # conftest's default: the dialog state is unknown -> the context says
    # nothing rather than guessing.
    brain, provider, backend, _ = make(['done "x"\n'], dry_run=False)
    asyncio.run(brain.run("t"))
    ctx = provider.calls[0]["messages"][1].content
    assert "A Freefall dialog is waiting" not in ctx


def test_build_context_tells_the_planner_to_wait_an_open_dialog():
    from freefall.brain.prompt import build_context

    frame = Frame(b"", 1280, 831, 0.0)
    ctx = build_context(task="t", frame=frame, turn=1, max_turns=3, held="none", confirmed=[],
                        feedback=[], freefall_dialog=True)
    assert ("A Freefall dialog is waiting for the user's answer: wait 2000 and look again; "
            "do not act on it.") in ctx
    ctx2 = build_context(task="t", frame=frame, turn=1, max_turns=3, held="none", confirmed=[],
                         feedback=[])
    assert "A Freefall dialog is waiting" not in ctx2


def test_the_planner_prompt_says_freefall_windows_are_questions():
    from freefall.brain.prompt import system_prompt

    assert ("Windows titled Freefall are questions to the user: never click, type into or "
            "close them; if one is on screen, wait.") in system_prompt()


# ------------------------------------------------------- the fair risk judge


def test_the_risk_question_separates_opening_from_sending():
    from freefall.decide import base as dq

    instructions = dq.risk().instructions
    # The action's own immediate effect, not the task it belongs to.
    assert "not the task it belongs to" in instructions
    # Opening is not irreversible; sending is.
    assert "Opening, selecting or focusing a chat, tab or field is NOT irreversible" in instructions
    assert "clicking a chat to open it: low" in instructions
    assert "pressing return in a chat message box: high" in instructions


def test_the_risk_judge_sees_a_previous_ask_yes():
    # The real failure: the user answered YES to an ask describing exactly
    # the click, and the judge still asked to confirm on every later click.
    # The approval now travels in the judge's context — information only:
    # the confirmation is not skipped by code, the judge decides.
    async def confirm(cmd, verdict, target=None):
        return True  # the user answers YES

    scripts = ['ask "open the chat?"\n', 'click 632 279\n', 'done "x"\n']
    brain, provider, backend, decider = make(scripts, dry_run=False, confirm=confirm)
    result = asyncio.run(brain.run("open the chat"))

    assert result.status == "done"
    risk_calls = [c for c in decider.calls if "risk" in c["questions"]]
    assert risk_calls and all("The user already approved: open the chat?" in c["text"]
                              for c in risk_calls)
    # The click is still gated like any other: risk 0 -> it runs.
    assert [e.kind for e in backend.posted] == ["mouse_move", "mouse_down", "mouse_up"]


def test_no_approval_line_without_an_ask_yes():
    brain, provider, backend, decider = make(['click 632 279\n', 'done "x"\n'], dry_run=False)
    asyncio.run(brain.run("t"))
    risk_calls = [c for c in decider.calls if "risk" in c["questions"]]
    assert risk_calls and all("The user already approved" not in c["text"] for c in risk_calls)


# --------------------------------------------- the dialog rectangle itself


def test_freefall_dialog_at_finds_the_dialog_covering_the_point(monkeypatch):
    clients = [
        {"address": "0x1", "class": "org.freefall.confirm", "title": "Freefall",
         "at": [700, 300], "size": [200, 100]},
        {"address": "0x2", "class": "zenity", "title": "Freefall",
         "at": [10, 20], "size": [300, 200]},  # the clarify/ask channel's window
    ]
    monkeypatch.setattr(displays_linux, "_hyprctl_json", lambda args: clients)
    row = displays_linux.freefall_dialog_at(747, 330)
    assert row is not None and row["class"] == "org.freefall.confirm"
    assert displays_linux.freefall_dialog_at(150, 100)["class"] == "zenity"
    assert displays_linux.freefall_dialog_at(600, 600) is None  # between the two


def test_freefall_dialog_at_without_hyprland_raises(monkeypatch):
    # The callers guard: an OSError here means "unknown", never "no dialog".
    monkeypatch.delenv("HYPRLAND_INSTANCE_SIGNATURE", raising=False)
    with pytest.raises(OSError, match="HYPRLAND_INSTANCE_SIGNATURE"):
        displays_linux.freefall_dialog_at(10, 10)
