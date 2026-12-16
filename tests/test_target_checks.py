"""The target re-check in the brain's live dispatch, and the cursor landing
error's trip back to the model.

No real Hyprland: the window queries the check makes go through the brain's
own wrappers (_visible_clients, _window_at, _focused_identity), patched per
test; conftest neutralizes them by default, so these tests decide what the
desktop reports. The executor runs on DryRunBackend: events are recorded,
nothing is injected into a real desktop."""
import asyncio

from freefall.act.executor import Executor
from freefall.act.quartz import DryRunBackend
from freefall.brain import Brain, BrainConfig
from freefall.capture.ring import FrameRing
from freefall.clock import SessionClock
from freefall.decide.fake import FakeDecider
from freefall.providers.fake import FakeProvider
from freefall.safety.gate import SafetyGate
from freefall.safety.killswitch import KillSwitch
from freefall.types import DisplayGeometry, Frame

DISPLAY = DisplayGeometry(1, 0, 0, 1512, 982, 2.0)

# click 10 10 in the 1280x831 frame lands at global (12, 12); the window at
# the origin covering 100x100 is the target the model saw.
TARGET = {"address": "0xaaa", "class": "foot", "pid": 100, "at": [0, 0], "size": [100, 100]}
TARGET_ID = {"address": "0xaaa", "class": "foot", "pid": 100, "at": (0, 0), "size": (100, 100)}
# What took the target's place between the screenshot and the send.
REPLACEMENT_ID = {"address": "0xddd", "class": "xdg-desktop-portal-gtk", "pid": 555,
                  "at": (0, 0), "size": (400, 300)}


def make(script, backend=None, **cfg):
    clock = SessionClock()
    ring = FrameRing()
    ring.push(Frame(b"\xff\xd8jpeg", 1280, 831, clock.now(), display=DISPLAY))
    backend = backend or DryRunBackend()
    ks = KillSwitch()
    provider = FakeProvider(script=script, chunk=5, delay_s=0.0)
    decider = FakeDecider({"risk": 0, "step_done": 0.9})
    live = not cfg.get("dry_run", True)
    # Keep turn 2 alive: these tests are about the dispatch check, not about
    # the run ending early (step_done 0.9 would end it at the default 0.8).
    cfg.setdefault("early_done_threshold", None)
    brain = Brain(
        provider=provider,
        decider=decider,
        ring=ring,
        executor=Executor(backend, clock, ks, live=live),
        gate=SafetyGate(decider),
        clock=clock,
        killswitch=ks,
        config=BrainConfig(**{"max_turns": 3, **cfg}),
        printer=lambda msg: None,
    )
    return brain, provider, backend, decider


def test_target_changed_holds_the_line_and_says_so(monkeypatch):
    import freefall.brain.loop as loop

    async def clients():
        return [TARGET]

    async def window_at(_gx, _gy):
        return REPLACEMENT_ID  # a dialog took the target's place while the model wrote

    monkeypatch.setattr(loop, "_visible_clients", clients)
    monkeypatch.setattr(loop, "_window_at", window_at)

    brain, provider, backend, _ = make(['click 10 10\n', 'done "x"\n'], dry_run=False)
    result = asyncio.run(brain.run("t"))

    assert result.status == "done"
    assert not backend.posted  # the click never left: held before the executor
    assert any("(held: target changed)" in c for c in brain.confirmed)
    ctx2 = provider.calls[1]["messages"][1].content
    assert "the window under the target changed since your screenshot; look again" in ctx2


def test_unchanged_target_is_sent(monkeypatch):
    import freefall.brain.loop as loop

    async def clients():
        return [TARGET]

    async def window_at(_gx, _gy):
        return TARGET_ID  # the same window is still under the point

    monkeypatch.setattr(loop, "_visible_clients", clients)
    monkeypatch.setattr(loop, "_window_at", window_at)

    brain, provider, backend, _ = make(['click 10 10\n', 'done "x"\n'], dry_run=False)
    result = asyncio.run(brain.run("t"))

    assert result.status == "done"
    assert [e.kind for e in backend.posted] == ["mouse_move", "mouse_down", "mouse_up"]
    assert not any("held" in c for c in brain.confirmed)


def test_typed_text_is_held_when_the_focus_changed(monkeypatch):
    # Keys and text land wherever the focus is: the identity at turn time vs
    # the identity at the send decide whether the line may run.
    import freefall.brain.loop as loop

    focused_id = {"address": "0xbbb", "class": "firefox", "pid": 200, "at": (0, 0), "size": (800, 600)}
    answers = [TARGET_ID, focused_id]  # turn-time focus, then the send-time focus
    calls = {"n": 0}

    async def focus():
        # Later turns (record again, no check) repeat the last answer.
        ident = answers[min(calls["n"], len(answers) - 1)]
        calls["n"] += 1
        return ident

    monkeypatch.setattr(loop, "_focused_identity", focus)

    brain, provider, backend, _ = make(['type "hola"\n', 'done "x"\n'], dry_run=False)
    result = asyncio.run(brain.run("t"))

    assert result.status == "done"
    assert not any(e.kind == "unicode" for e in backend.posted)  # the text never left
    assert any("(held: target changed)" in c for c in brain.confirmed)
    ctx2 = provider.calls[1]["messages"][1].content
    assert "the window under the target changed since your screenshot; look again" in ctx2


def test_a_launch_combo_is_not_held_by_the_focus_check(monkeypatch):
    # A global Hyprland bind fires whatever has the focus: the focus moving
    # is not the target changing, and the press must go through.
    import freefall.brain.loop as loop

    monkeypatch.setattr(loop, "_is_launch_combo", lambda keys: True)
    answers = [TARGET_ID, REPLACEMENT_ID]  # would differ, but the combo is exempt
    calls = {"n": 0}

    async def focus():
        ident = answers[min(calls["n"], len(answers) - 1)]  # later turns repeat the last answer
        calls["n"] += 1
        return ident

    monkeypatch.setattr(loop, "_focused_identity", focus)

    brain, provider, backend, _ = make(["press cmd+return\n", 'done "x"\n'], dry_run=False)
    result = asyncio.run(brain.run("t"))

    assert result.status == "done"
    assert any(e.kind == "key_down" for e in backend.posted)  # the press went out
    assert not any("held" in c for c in brain.confirmed)


def test_dry_run_never_holds_on_a_changed_target(monkeypatch):
    import freefall.brain.loop as loop

    async def window_at(_gx, _gy):
        return REPLACEMENT_ID

    monkeypatch.setattr(loop, "_window_at", window_at)

    # dry run (the default in make): the check is gated off and nothing is
    # recorded, so the simulated click runs.
    brain, provider, backend, _ = make(['click 10 10\n', 'done "x"\n'])
    result = asyncio.run(brain.run("t"))
    assert result.status == "done"
    assert [e.kind for e in backend.posted] == ["mouse_move", "mouse_down", "mouse_up"]
    assert not any("held" in c for c in brain.confirmed)


def test_without_hyprland_data_the_check_never_blocks(monkeypatch):
    # Live mode but the window queries answer nothing (the conftest default:
    # no Hyprland here). No "before" means no re-check: the click is sent.
    brain, provider, backend, _ = make(['click 10 10\n', 'done "x"\n'], dry_run=False)
    result = asyncio.run(brain.run("t"))
    assert result.status == "done"
    assert [e.kind for e in backend.posted] == ["mouse_move", "mouse_down", "mouse_up"]
    assert not any("held" in c for c in brain.confirmed)


def test_landing_error_reaches_the_model_as_feedback():
    # The backend refused the press because the pointer never arrived: the
    # command fails with the landing message, the press never goes out, and
    # the model sees the message as feedback on the next turn.
    from freefall.act.errors import CursorLandingError

    class Missing(DryRunBackend):
        def post(self, event):
            if event.kind == "mouse_down":
                raise CursorLandingError("cursor did not reach the target; observe before retrying (target 12, 12)")
            super().post(event)

    brain, provider, backend, _ = make(['click 10 10\n', 'done "x"\n'], backend=Missing(), dry_run=False)
    result = asyncio.run(brain.run("t"))

    assert result.status == "done"
    assert [e.kind for e in backend.posted] == ["mouse_move"]  # the press never went out
    assert any("cursor did not reach the target; observe before retrying" in c for c in brain.confirmed)
    ctx2 = provider.calls[1]["messages"][1].content
    assert "cursor did not reach the target; observe before retrying" in ctx2