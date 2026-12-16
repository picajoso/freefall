"""Tarea 2: hard cap on identical repeats + re-check of the scene before a
confirmed action runs.

Part A (RepeatGuard, ported from DeskDive src/control/gate.rs): the 4th
consecutive IDENTICAL mutating action is held whatever the screen did — the
same thing pressed again is not working. Any different mutating action
restarts the streak; non-mutating verbs (wait, say, inspect, ...) neither
count nor restart it. The cap is independent of the no-visible-effect guard:
these tests keep the screen changing after every action, so only the repeat
cap can hold.

Part B (re-check on confirm, ported from DeskDive src/control/owner/review.rs):
a confirmation dialog can stay open for up to 60 s and the screen may change
while the user decides. After a yes, the focused window and the region around
the action point are compared again; a drift holds the action. Both
comparisons wait for the dialog to be out of the way first: Hyprland may
return the focus a moment after the yes (the dialog itself is never counted
as "another window"), and the newest ring frame can still hold the dialog
floating over the point, so the region compare waits for a frame captured
after the dialog closed.

No real desktop, no real input: fake provider, dry-run backend, in-memory
frames (real JPEGs, so the Pillow comparison runs) and monkeypatched focus.
"""

import asyncio
from io import BytesIO

from freefall.act.executor import Executor
from freefall.act.quartz import DryRunBackend
from freefall.brain import Brain, BrainConfig
from freefall.brain.loop import REGION_DIFF_THRESHOLD, _region_mean_diff
from freefall.capture.ring import FrameRing
from freefall.clock import ActionTiming, SessionClock
from freefall.commands import parse_line
from freefall.decide.fake import FakeDecider
from freefall.providers.fake import FakeProvider
from freefall.safety.gate import SafetyGate
from freefall.safety.killswitch import KillSwitch
from freefall.types import DisplayGeometry, Frame

DISPLAY = DisplayGeometry(1, 0, 0, 1512, 982, 2.0)


def jpeg(color, w=640, h=480, quality=90):
    """A real decodable JPEG body in one solid color: the region comparison
    needs pixels Pillow can read (fake bytes would fail open, not compare)."""
    from PIL import Image

    img = Image.new("RGB", (w, h), color)
    buf = BytesIO()
    img.save(buf, "JPEG", quality=quality)
    return buf.getvalue()


def two_tone(top, bottom, split=240, w=640, h=480):
    """A frame with a horizontal split: only one half differs between two of
    these, to show the re-check reads the region around the point, not the
    whole frame."""
    from PIL import Image

    img = Image.new("RGB", (w, h), bottom)
    img.paste(Image.new("RGB", (w, split), top), (0, 0))
    buf = BytesIO()
    img.save(buf, "JPEG", quality=90)
    return buf.getvalue()


def make(script, **cfg):
    clock = SessionClock()
    ring = FrameRing()
    ring.push(Frame(jpeg("navy"), 640, 480, clock.now(), display=DISPLAY))
    backend = DryRunBackend()
    ks = KillSwitch()
    provider = FakeProvider(script=script, chunk=5)
    decider = FakeDecider({"risk": 0, "step_done": 0.9})
    brain = Brain(
        provider=provider,
        decider=decider,
        ring=ring,
        executor=Executor(backend, clock, ks),
        gate=SafetyGate(decider),
        clock=clock,
        killswitch=ks,
        config=BrainConfig(**{"max_turns": 3, "early_done_threshold": None, **cfg}),
        printer=lambda msg: None,
    )
    return brain, provider, backend, decider


def react_to_every_action(brain):
    """The screen reacts to every action: a changed frame lands in the ring
    right after each execute. The no-visible-effect detector never marks
    anything, so any hold in these tests can only come from the repeat cap."""
    real = brain.executor.execute

    async def execute(cmd, frame):
        res = await real(cmd, frame)
        brain.ring.push(Frame(jpeg("red"), 640, 480, brain.clock.now()))
        return res

    brain.executor.execute = execute


def mouse_downs(backend):
    return [e.kind for e in backend.posted].count("mouse_down")


# ------------------------------------------------------------------ parte A


def test_the_fourth_identical_action_is_held_even_though_the_screen_changed():
    # Live, the screen reacts to every click (a new frame after each): the
    # no-effect guard never fires, yet the 4th identical click is held — the
    # repeat cap does not depend on the screen staying still.
    scripts = ["click 100 100\n"] * 4 + ['done "x"\n']
    brain, provider, backend, _ = make(scripts, max_turns=5, dry_run=False,
                                       app_response_timeout_s=0.05)
    react_to_every_action(brain)
    held = []
    brain._log = lambda type_, **fields: held.append(type_)
    result = asyncio.run(brain.run("tap the button"))
    assert result.status == "done" and result.turns == 5
    # Clicks 1-3 ran; the 4th was held.
    assert mouse_downs(backend) == 3
    assert any("(held: same action 4 times in a row)" in c for c in brain.confirmed)
    # The feedback reaches the model on the next turn (the turn loop clears
    # the feedback list after building each context).
    assert "NOT run: the same action 4 times in a row; it is not working, " \
           "try another way" in provider.calls[4]["messages"][1].content
    # The no-effect guard never marked anything: the screen kept changing.
    assert not any("no visible effect" in c for c in brain.confirmed)
    assert "held_repeat" in held


def test_clicks_in_the_same_24px_cell_count_as_identical():
    # The signature rounds coordinates to a 24 px cell (the same spot pressed
    # a pixel apart is the same intent): four clicks in one cell are the
    # fourth identical action.
    scripts = ["click 96 96\n", "click 100 100\n", "click 104 104\n", "click 107 107\n",
               'done "x"\n']
    brain, provider, backend, _ = make(scripts, max_turns=5, dry_run=False,
                                       app_response_timeout_s=0.05)
    react_to_every_action(brain)
    asyncio.run(brain.run("tap the button"))
    assert mouse_downs(backend) == 3
    assert any("(held: same action 4 times in a row)" in c for c in brain.confirmed)


def test_a_different_action_restarts_the_streak():
    # Three identical clicks, then a different one, then the original again:
    # the different action restarted the streak, so the last click is the
    # first of a new streak — nothing is held. 641 and 639 round into the
    # same 24 px cell in the signature tests; here whole spots differ.
    scripts = ["click 100 100\n"] * 3 + ["click 500 300\n", "click 100 100\n", 'done "x"\n']
    brain, provider, backend, _ = make(scripts, max_turns=6, dry_run=False,
                                       app_response_timeout_s=0.05)
    react_to_every_action(brain)
    result = asyncio.run(brain.run("tap around"))
    assert result.status == "done" and result.turns == 6
    assert mouse_downs(backend) == 5  # all five clicks ran
    assert not any("same action" in c for c in brain.confirmed)
    assert brain._repeat_streak == 1  # the different action restarted it


def test_wait_does_not_restart_the_streak():
    # `wait` is not mutating: it neither counts nor restarts the streak. The
    # 4th identical click is still the 4th.
    scripts = ["click 100 100\n", "wait 10\n"] * 3 + ["click 100 100\n", 'done "x"\n']
    brain, provider, backend, _ = make(scripts, max_turns=8, dry_run=False,
                                       app_response_timeout_s=0.05)
    react_to_every_action(brain)
    result = asyncio.run(brain.run("tap the button"))
    assert mouse_downs(backend) == 3
    assert any("(held: same action 4 times in a row)" in c for c in brain.confirmed)


def test_the_repeat_limit_is_configurable():
    scripts = ["click 100 100\n"] * 3 + ['done "x"\n']
    brain, provider, backend, _ = make(scripts, max_turns=4, dry_run=False,
                                       app_response_timeout_s=0.05, repeat_limit=3)
    react_to_every_action(brain)
    asyncio.run(brain.run("tap the button"))
    assert mouse_downs(backend) == 2  # the 3rd identical click was held
    assert any("(held: same action 3 times in a row)" in c for c in brain.confirmed)


def test_dry_run_never_guards_repeats():
    scripts = ["click 100 100\n"] * 4 + ['done "x"\n']
    brain, provider, backend, _ = make(scripts, max_turns=5, early_done_threshold=None)
    asyncio.run(brain.run("tap the button"))
    assert mouse_downs(backend) == 4  # dry run simulates every click
    assert not any("same action" in c for c in brain.confirmed)
    assert not brain._repeat_streak


# ------------------------------------------------------------------ parte B


def fast_settle(monkeypatch):
    """Shorten the settle waits so a test that exercises the timeout path
    stays fast; the arrival paths find their frame on the first poll."""
    import freefall.brain.loop as loop

    monkeypatch.setattr(loop, "CONFIRM_SETTLE_TIMEOUT_S", 0.05)
    monkeypatch.setattr(loop, "CONFIRM_SETTLE_POLL_S", 0.005)


def sequenced_focus(monkeypatch, values):
    """_focused_window answering values in order, then the last one forever.
    A type line reads the focus twice before the polls (the no-focus brake,
    then the focus the question is asked against), so values[0:2] are that
    pair and the rest are the polls while the dialog lets the focus go."""
    import freefall.brain.loop as loop

    it = iter(values)
    last = values[-1]

    async def fake():
        try:
            return next(it)
        except StopIteration:
            return last

    monkeypatch.setattr(loop, "_focused_window", fake)


def dialog_over(jpeg_body, color="red", box=(200, 150, 440, 330)):
    """A capture with the confirmation dialog pasted in the middle: the dialog
    floats centered over the screen, so while it is open it covers the point
    a centered action acts on."""
    from PIL import Image

    img = Image.open(BytesIO(jpeg_body)).convert("RGB")
    img.paste(Image.new("RGB", (box[2] - box[0], box[3] - box[1]), color), (box[0], box[1]))
    buf = BytesIO()
    img.save(buf, "JPEG", quality=90)
    return buf.getvalue()


def build(risk=4, **cfg):
    """A live brain (gate asks, dry run off) for one direct _dispatch call."""
    clock = SessionClock()
    ring = FrameRing()
    ring.push(Frame(jpeg("navy"), 640, 480, clock.now(), display=DISPLAY))
    ks = KillSwitch()
    decider = FakeDecider({"risk": risk, "step_done": 0.9})
    backend = DryRunBackend()
    brain = Brain(
        provider=FakeProvider(script='done "x"\n'),
        decider=decider,
        ring=ring,
        executor=Executor(backend, clock, ks),
        gate=SafetyGate(decider, live=True),
        clock=clock,
        killswitch=ks,
        config=BrainConfig(**{"max_turns": 1, **cfg}),
        printer=lambda msg: None,
    )
    brain.task = "test task"  # _dispatch reads it for the gate context
    return brain, backend


def dispatch(brain, line):
    cmd = parse_line(line)
    frame = brain.ring.newest()
    t = ActionTiming(turn=1, index=1, command=cmd.raw, frame_t=frame.t)
    asyncio.run(brain._dispatch(cmd, t, frame))
    return t


def test_yes_with_a_changed_region_sends_nothing(monkeypatch):
    # The dialog crops the frame around the point and stays open up to 60 s:
    # the screen changes while the user decides, and the yes must not send.
    # The changed capture is the one taken after the dialog closed (a future
    # timestamp: the re-check must ignore dialog-era captures).
    fast_settle(monkeypatch)
    brain, backend = build(dry_run=False)
    events = []
    brain._log = lambda type_, **fields: events.append(type_)

    async def confirm(cmd, verdict, target=None):
        brain.ring.push(Frame(jpeg("red"), 640, 480, brain.clock.now() + 10))
        return True  # the user still answers yes

    brain.gate.confirm = confirm
    t = dispatch(brain, "click 320 240")
    assert backend.posted == []  # the click never reached the backend
    assert t.extra["verdict"] == "deny"
    assert any("the screen changed while you were asked; look again" in f for f in brain.feedback)
    assert any(c.endswith("(held: the screen changed while you were asked; look again)")
               for c in brain.confirmed)
    assert "confirm_recheck" in events


def test_yes_with_the_same_region_sends(monkeypatch):
    # A new capture of the very same scene (different JPEG bytes, the pixels
    # are the same): encoder noise must not read as a change.
    fast_settle(monkeypatch)
    brain, backend = build(dry_run=False)
    assert jpeg("navy", quality=70) != jpeg("navy")  # the bytes really differ

    async def confirm(cmd, verdict, target=None):
        brain.ring.push(Frame(jpeg("navy", quality=70), 640, 480, brain.clock.now() + 10))
        return True

    brain.gate.confirm = confirm
    t = dispatch(brain, "click 320 240")
    assert [e.kind for e in backend.posted][:3] == ["mouse_move", "mouse_down", "mouse_up"]
    assert t.extra["verdict"] == "allow"
    assert not any("look again" in f for f in brain.feedback)


def test_a_change_far_from_the_point_does_not_hold_the_action(monkeypatch):
    # The re-check reads the region around the point, not the whole frame:
    # the top half of the screen turned red, the region around the click did
    # not.
    fast_settle(monkeypatch)
    brain, backend = build(dry_run=False)

    async def confirm(cmd, verdict, target=None):
        brain.ring.push(Frame(two_tone("red", "navy"), 640, 480, brain.clock.now() + 10))
        return True

    brain.gate.confirm = confirm
    t = dispatch(brain, "click 320 400")  # region rows ~326-434: all navy
    assert [e.kind for e in backend.posted][:3] == ["mouse_move", "mouse_down", "mouse_up"]
    assert t.extra["verdict"] == "allow"


def test_the_dialog_itself_over_the_point_does_not_hold_the_action(monkeypatch):
    # The dialog floats centered with the focus while open: a capture taken
    # while it was open shows it on top of the click point. The re-check must
    # wait for a frame captured AFTER the dialog closed and compare that —
    # comparing the dialog-era capture would hold every confirmed centered
    # action for Freefall's own window.
    fast_settle(monkeypatch)
    brain, backend = build(dry_run=False)
    asked = brain.ring.newest()
    dialog_frame = Frame(dialog_over(asked.jpeg), 640, 480, brain.clock.now())
    # The dialog capture really would hold under a newest()-based compare:
    assert _region_mean_diff(asked, dialog_frame, 320, 240) > REGION_DIFF_THRESHOLD

    async def confirm(cmd, verdict, target=None):
        brain.ring.push(dialog_frame)  # a capture with the dialog on screen
        # The capture taken after the yes lands during the re-check's wait.
        async def push_after_close():
            brain.ring.push(Frame(asked.jpeg, 640, 480, brain.clock.now() + 10))

        asyncio.ensure_future(push_after_close())
        return True

    brain.gate.confirm = confirm
    t = dispatch(brain, "click 320 240")
    assert [e.kind for e in backend.posted][:3] == ["mouse_move", "mouse_down", "mouse_up"]
    assert t.extra["verdict"] == "allow"


def test_with_no_frame_after_the_dialog_the_newest_is_used(monkeypatch):
    # No capture arrives after the dialog closed within the wait: the
    # re-check falls back to newest() instead of skipping itself.
    fast_settle(monkeypatch)
    brain, backend = build(dry_run=False)

    async def confirm(cmd, verdict, target=None):
        brain.ring.push(Frame(jpeg("red"), 640, 480, brain.clock.now()))  # before the close
        return True

    brain.gate.confirm = confirm
    t = dispatch(brain, "click 320 240")
    assert backend.posted == []  # compared against newest(): the changed frame holds
    assert t.extra["verdict"] == "deny"


def test_yes_with_a_changed_focus_sends_nothing(monkeypatch):
    # Keys and typed text land wherever the focus is: a focus change while
    # the dialog is open holds the action even with no region to compare.
    # The first poll still sees the dialog (Hyprland returns the focus a
    # moment after the yes): the wait must look past it.
    fast_settle(monkeypatch)
    sequenced_focus(monkeypatch, [
        'firefox "Mozilla Firefox"',  # the no-focus brake: a window, not empty
        'firefox "Mozilla Firefox"',  # the focus when the question was asked
        'org.freefall.confirm "Freefall"',  # poll 1: the dialog still holds it
        'foot "omarchy: ~"',  # poll 2: the dialog closed, focus is elsewhere
    ])
    brain, backend = build(dry_run=False)
    events = []
    brain._log = lambda type_, **fields: events.append(type_)

    async def confirm(cmd, verdict, target=None):
        return True

    brain.gate.confirm = confirm
    t = dispatch(brain, 'type "hola"')
    assert not any(e.kind == "unicode" for e in backend.posted)
    assert t.extra["verdict"] == "deny"
    assert any("the focused window changed while you were asked; look again" in f
               for f in brain.feedback)
    assert "confirm_recheck" in events


def test_a_focus_that_never_leaves_the_dialog_never_holds(monkeypatch):
    # The dialog holds the focus while open and Hyprland may not return it
    # within the wait: our own dialog is never "another window". The action
    # sends — a false hold here would stop every confirmed action.
    fast_settle(monkeypatch)
    sequenced_focus(monkeypatch, [
        'firefox "Mozilla Firefox"',  # the no-focus brake: a window, not empty
        'firefox "Mozilla Firefox"',  # the focus when the question was asked
        'org.freefall.confirm "Freefall"',  # every poll: still the dialog
    ])
    brain, backend = build(dry_run=False)

    async def confirm(cmd, verdict, target=None):
        return True

    brain.gate.confirm = confirm
    t = dispatch(brain, 'type "hola"')
    assert any(e.kind == "unicode" for e in backend.posted)
    assert t.extra["verdict"] == "allow"
    assert not any("look again" in f for f in brain.feedback)


def test_yes_with_the_same_focus_sends(monkeypatch):
    sequenced_focus(monkeypatch, [
        'firefox "Mozilla Firefox"',  # the no-focus brake and the question's focus
    ])
    brain, backend = build(dry_run=False)

    async def confirm(cmd, verdict, target=None):
        return True

    brain.gate.confirm = confirm
    t = dispatch(brain, 'type "hola"')
    assert any(e.kind == "unicode" for e in backend.posted)
    assert t.extra["verdict"] == "allow"


def test_unknown_focus_never_holds_a_confirmed_action():
    # No Hyprland (focus unknown): the focus half of the re-check says
    # nothing, and the region of a click is unchanged, so the action runs.
    brain, backend = build(dry_run=False)

    async def confirm(cmd, verdict, target=None):
        brain.ring.push(Frame(jpeg("navy"), 640, 480, brain.clock.now() + 10))
        return True

    brain.gate.confirm = confirm
    t = dispatch(brain, 'type "hola"')
    assert any(e.kind == "unicode" for e in backend.posted)
    assert t.extra["verdict"] == "allow"


def test_the_confirm_dialog_is_recognized():
    from freefall.brain.loop import _is_confirm_dialog

    assert _is_confirm_dialog('org.freefall.confirm "Freefall"')  # the GTK script
    assert _is_confirm_dialog('zenity "Freefall"')  # the zenity fallback title
    assert not _is_confirm_dialog('foot "omarchy: ~"')
    assert not _is_confirm_dialog('firefox "Freefall is great"')  # not Freefall's dialog
    assert not _is_confirm_dialog("")  # nothing focused
    assert not _is_confirm_dialog(None)  # unknown


# ------------------------------------------------------- the region compare


def test_region_mean_diff_ignores_jpeg_noise_and_sees_real_changes():
    # One helper, two callers: the confirm re-check holds an action when the
    # mean exceeds REGION_DIFF_THRESHOLD, the OS evidence reports changed or
    # unchanged against the same threshold. None means "no evidence" (the
    # re-check fails open on it, the evidence says unknown).
    base = Frame(jpeg("navy"), 640, 480, 1.0)
    # A re-encode of the very same scene: encoder noise, not a change.
    noisy = Frame(jpeg("navy", quality=60), 640, 480, 2.0)
    assert _region_mean_diff(base, noisy, 320, 240) <= REGION_DIFF_THRESHOLD
    # The very same capture: nothing moved.
    assert _region_mean_diff(base, Frame(base.jpeg, 640, 480, 2.0), 320, 240) == 0.0
    # A real change under the point.
    assert _region_mean_diff(base, Frame(jpeg("red"), 640, 480, 3.0), 320, 240) > REGION_DIFF_THRESHOLD
    # A change far from the point is outside the region: no hold.
    far = Frame(two_tone("red", "navy"), 640, 480, 3.0)
    assert _region_mean_diff(Frame(two_tone("navy", "navy"), 640, 480, 1.0), far, 320, 400) <= REGION_DIFF_THRESHOLD
    assert _region_mean_diff(Frame(two_tone("navy", "navy"), 640, 480, 1.0), far, 320, 100) > REGION_DIFF_THRESHOLD
    # The captured area changed size: the helper refuses to compare it (the
    # confirm re-check holds on a size change itself — the screen moved).
    assert _region_mean_diff(base, Frame(jpeg("navy", 800, 600), 800, 600, 3.0), 320, 240) is None
    # A frame that cannot be decoded says nothing: no evidence, never a hold.
    broken = Frame(b"\xff\xd8not-a-jpeg", 640, 480, 2.0)
    assert _region_mean_diff(broken, base, 320, 240) is None
    assert _region_mean_diff(base, broken, 320, 240) is None
