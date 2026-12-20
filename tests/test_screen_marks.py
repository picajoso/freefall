"""Tarea B: screen marks (the red target on the planner's copy) and the
mask of the regions that always change.

Part A (the target, ported from MiniSkydive's runtime.py
_annotate_pointer_marker): after a click/double/drag in a live turn, the
planner's NEXT screenshot carries a thin red crosshair at the exact point
the action landed, and the context says what it is. The ring's frames stay
untouched (the detector and the verifier read them), a dry run never marks
(a click lands on no screen), and mark_last_click=False turns it off.

Part B (the mask, ported from MiniSkydive's _visual_diff_ratio): regions
that always change — the desktop bar (the monitor's reserved margins, the
"reserved" field of `hyprctl monitors -j`) and Freefall's own confirmation
dialogs — are excluded from the loop's pixel comparisons. A change inside
the bar is nullified; a change outside the bar still counts. No Hyprland
(or no display geometry on the frame): no mask, and the comparisons run
exactly as before.

No real desktop and no real input: fake provider, dry-run backend,
in-memory frames (real JPEGs, so Pillow compares pixels), and hyprctl
faked by monkeypatching subprocess.run — the pattern of
tests/test_capture_linux.py.
"""
from __future__ import annotations

import asyncio
import json
import subprocess
from io import BytesIO
from types import SimpleNamespace

import pytest
from PIL import Image

import freefall.brain.loop as loop
from freefall.act.executor import Executor
from freefall.act.quartz import DryRunBackend
from freefall.brain import Brain, BrainConfig
from freefall.brain.loop import REGION_DIFF_THRESHOLD, _region_mean_diff
from freefall.brain.marks import draw_click_mark, mask_rects
from freefall.capture import displays_linux
from freefall.capture.ring import FrameRing
from freefall.clock import ActionTiming, SessionClock
from freefall.commands import parse_line
from freefall.decide.fake import FakeDecider
from freefall.providers.fake import FakeProvider
from freefall.safety.gate import SafetyGate
from freefall.safety.killswitch import KillSwitch
from freefall.types import DisplayGeometry, Frame

# conftest's autouse fixture replaces loop._pixel_mask for EVERY test (no
# real Hyprland may be touched). The mask tests want the real one back, fed
# by fake hyprctl output, so it is captured here — at import time, before
# any fixture runs.
_REAL_PIXEL_MASK = loop._pixel_mask

DISPLAY = DisplayGeometry(1, 0, 0, 1512, 982, 2.0)


def jpeg(color, w=640, h=480, quality=90):
    """A real decodable JPEG body in one solid color: the region comparison
    needs pixels Pillow can read (fake bytes would fail open, not compare)."""
    img = Image.new("RGB", (w, h), color)
    buf = BytesIO()
    img.save(buf, "JPEG", quality=quality)
    return buf.getvalue()


def patched(color, box, w=640, h=480, base="black"):
    """A frame with a solid `color` rectangle pasted at box (x0, y0, x1, y1)."""
    img = Image.new("RGB", (w, h), base)
    img.paste(Image.new("RGB", (box[2] - box[0], box[3] - box[1]), color), (box[0], box[1]))
    buf = BytesIO()
    img.save(buf, "JPEG", quality=90)
    return buf.getvalue()


def has_red(jpeg_body, x, y, r=20):
    """True when a strongly red pixel sits within r pixels of (x, y): the
    crosshair's color. Teal and navy reaction frames can never trip it."""
    img = Image.open(BytesIO(jpeg_body)).convert("RGB")
    for py in range(max(0, y - r), min(img.height, y + r)):
        for px in range(max(0, x - r), min(img.width, x + r)):
            R, G, B = img.getpixel((px, py))
            if R > 150 and G < 100 and B < 100:
                return True
    return False


def make(script, decider=None, **cfg):
    clock = SessionClock()
    ring = FrameRing()
    ring.push(Frame(jpeg("navy"), 640, 480, clock.now(), display=DISPLAY))
    backend = DryRunBackend()
    ks = KillSwitch()
    provider = FakeProvider(script=script, chunk=5)
    decider = decider or FakeDecider({"risk": 0, "step_done": 0.9})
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


def react_with(brain, color="teal"):
    """The screen reacts to every action with a `color` frame (never red, so
    a red pixel near the click point can only be the crosshair). Returns the
    frames pushed, so a test can assert the ring stays clean."""
    pushed: list[Frame] = []
    real = brain.executor.execute

    async def execute(cmd, frame):
        res = await real(cmd, frame)
        f = Frame(jpeg(color), 640, 480, brain.clock.now())
        pushed.append(f)
        brain.ring.push(f)
        return res

    brain.executor.execute = execute
    return pushed


def capture_images(provider):
    """Wrap provider.stream to record the frames of every call (FakeProvider
    only records their count, and the mark lives in the bytes)."""
    seen: list[list[Frame]] = []
    real = provider.stream

    async def capture(messages, *, images=(), **kw):
        seen.append(list(images))
        async for text in real(messages, images=images, **kw):
            yield text

    provider.stream = capture
    return seen


def all_text(provider, call):
    """Every message the planner saw on call `call`, as one text."""
    return "\n".join(m.content for m in provider.calls[call]["messages"])


def build_live(**cfg):
    """A live brain (gate asks, dry run off) for one direct _dispatch call:
    the confirm path with risk 4, like test_repeat_guard's part B."""
    clock = SessionClock()
    ring = FrameRing()
    ring.push(Frame(jpeg("navy"), 640, 480, clock.now(), display=DISPLAY))
    ks = KillSwitch()
    decider = FakeDecider({"risk": 4, "step_done": 0.9})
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
    brain.task = "test task"
    return brain, backend


def dispatch(brain, line):
    cmd = parse_line(line)
    frame = brain.ring.newest()
    t = ActionTiming(turn=1, index=1, command=cmd.raw, frame_t=frame.t)
    asyncio.run(brain._dispatch(cmd, t, frame))
    return t


def fast_settle(monkeypatch):
    """Shorten the settle waits of the confirm re-check (the arrival paths
    find their frame on the first poll)."""
    monkeypatch.setattr(loop, "CONFIRM_SETTLE_TIMEOUT_S", 0.05)
    monkeypatch.setattr(loop, "CONFIRM_SETTLE_POLL_S", 0.005)


# ------------------------------------------------------------- part A: target


def test_draw_click_mark_marks_a_copy_and_never_the_original():
    original = Frame(jpeg("navy"), 640, 480, 1.0, display=DISPLAY)
    marked = draw_click_mark(original, 300, 200)
    # The ring's frame is untouched: the detector and the verifier read it.
    assert original.jpeg == jpeg("navy")
    assert not has_red(original.jpeg, 300, 200)
    # The planner's copy is a different frame with the crosshair at the point.
    assert marked is not original and marked.jpeg != original.jpeg
    assert has_red(marked.jpeg, 300, 200)
    assert (marked.width, marked.height) == (640, 480)
    assert marked.display is DISPLAY and marked.meta.get("click_mark") is True


def test_draw_click_mark_clamps_the_point_to_the_frame():
    frame = Frame(jpeg("navy", 320, 240), 320, 240, 1.0)
    # A point off the frame still shows its target at the nearest corner.
    for x, y in [(-40, -40), (999, 999), (0, 0), (319, 239)]:
        marked = draw_click_mark(frame, x, y)
        cx, cy = max(0, min(x, 319)), max(0, min(y, 239))
        assert has_red(marked.jpeg, cx, cy, r=12)


def test_draw_click_mark_raises_on_an_undecodable_frame():
    # The caller sends the frame untouched: the mark is an aid, never a
    # reason to fail a turn (loop.py _turn catches this).
    broken = Frame(b"\xff\xd8not-a-jpeg", 640, 480, 1.0)
    with pytest.raises(OSError):
        draw_click_mark(broken, 100, 100)


def test_the_planner_sees_the_crosshair_but_the_ring_stays_clean():
    # Live: turn 1 clicks, turn 2 the planner's screenshot carries the red
    # crosshair at the click point and the context explains it. The ring's
    # frames (what the detector and the verifier read) stay untouched.
    scripts = ["click 300 200\n", 'done "x"\n']
    brain, provider, backend, _ = make(scripts, max_turns=3, dry_run=False,
                                       app_response_timeout_s=0.05)
    pushed = react_with(brain)
    seen = capture_images(provider)
    result = asyncio.run(brain.run("tap the button"))
    assert result.status == "done" and result.turns == 2
    # Turn 1 (no click landed yet): no crosshair, no note.
    assert not has_red(seen[0][0].jpeg, 300, 200)
    assert "crosshair" not in all_text(provider, 0)
    # Turn 2: the planner's copy carries the crosshair at the exact point...
    assert has_red(seen[1][0].jpeg, 300, 200)
    assert seen[1][0].meta.get("click_mark") is True
    # ...and the context says what it is, so the model reads it as the
    # previous action's landing spot, not as a target.
    assert "The red crosshair marks where your last click landed." in all_text(provider, 1)
    # The ring's frames stay untouched: nothing red was ever pushed there,
    # and the marked frame is a copy, not the ring frame itself.
    assert not any(has_red(f.jpeg, 300, 200) for f in [Frame(jpeg("navy"), 640, 480, 0.0)] + pushed)
    assert seen[1][0].jpeg != pushed[0].jpeg


def test_no_crosshair_when_the_last_action_had_no_point():
    # Keys and typed text act wherever the focus is: no point to mark.
    scripts = ['type "hi"\n', 'done "x"\n']
    brain, provider, _, _ = make(scripts, max_turns=3, dry_run=False,
                                 app_response_timeout_s=0.05)
    react_with(brain)
    seen = capture_images(provider)
    asyncio.run(brain.run("type something"))
    assert not has_red(seen[1][0].jpeg, 300, 200)
    assert "crosshair" not in all_text(provider, 1)


def test_a_dry_run_never_marks():
    # A dry run changes no screen: there is nothing the click "landed" on.
    scripts = ["click 300 200\n", "click 301 201\n", 'done "x"\n']
    brain, provider, _, _ = make(scripts)  # dry run by default
    seen = capture_images(provider)
    result = asyncio.run(brain.run("tap"))
    assert result.status == "done"
    assert not any(has_red(imgs[0].jpeg, 300, 200) for imgs in seen)
    assert all("crosshair" not in all_text(provider, i) for i in range(len(seen)))


def test_mark_last_click_false_turns_the_mark_off():
    scripts = ["click 300 200\n", 'done "x"\n']
    brain, provider, _, _ = make(scripts, max_turns=3, dry_run=False,
                                 app_response_timeout_s=0.05, mark_last_click=False)
    react_with(brain)
    seen = capture_images(provider)
    asyncio.run(brain.run("tap the button"))
    assert not has_red(seen[1][0].jpeg, 300, 200)
    assert "crosshair" not in all_text(provider, 1)


# --------------------------------------------------------------- part B: mask


def test_mask_rects_scales_the_bar_and_the_dialogs_to_frame_pixels():
    display = DisplayGeometry(1, 0, 0, 2560, 1440, 1.0)  # 2560x1440, scale 1
    # The bar on top: 44 logical px of reserved top margin, scaled by 0.5.
    assert mask_rects(1280, 720, display, [0, 44, 0, 0], []) == [(0, 0, 1280, 22)]
    # A dialog floats over the screen: its at/size scaled the same way.
    dialog = [{"class": "org.freefall.confirm", "at": (1000, 500), "size": (520, 300)}]
    assert mask_rects(1280, 720, display, None, dialog) == [(500, 250, 760, 400)]
    # Both together: the bar first, then the dialogs.
    assert mask_rects(1280, 720, display, [0, 44, 0, 0], dialog) == \
        [(0, 0, 1280, 22), (500, 250, 760, 400)]


def test_mask_rects_scales_from_the_monitors_logical_space():
    # A scale-2 monitor: 2560x1440 physical = 1280x720 logical points. The
    # reserved margins are logical px, so a 44 px bar fills 44 frame px of a
    # 1280x720 capture of it.
    display = DisplayGeometry(1, 0, 0, 1280, 720, 2.0)
    assert mask_rects(1280, 720, display, [0, 44, 0, 0], []) == [(0, 0, 1280, 44)]
    # A reserved left edge too.
    assert mask_rects(1280, 720, display, [40, 0, 0, 0], []) == [(0, 0, 40, 720)]


def test_mask_rects_clip_and_skip_what_is_off_the_frame():
    display = DisplayGeometry(1, 0, 0, 2560, 1440, 1.0)
    # A dialog half off the frame: clipped to the frame edges, never padded.
    half = [{"at": (2400, 1300), "size": (400, 300)}]
    assert mask_rects(1280, 720, display, None, half) == [(1200, 650, 1280, 720)]
    # A dialog entirely off the frame: no rect at all.
    away = [{"at": (3000, 100), "size": (400, 300)}]
    assert mask_rects(1280, 720, display, None, away) == []
    # A malformed dialog row contributes nothing.
    assert mask_rects(1280, 720, display, None, [{"at": (1, 2)}]) == []


def test_mask_rects_without_geometry_or_hyprland_is_empty():
    display = DisplayGeometry(1, 0, 0, 2560, 1440, 1.0)
    dialog = [{"at": (1000, 500), "size": (520, 300)}]
    # No display geometry on the frame: nothing to scale from.
    assert mask_rects(1280, 720, None, [0, 44, 0, 0], dialog) == []
    # Unknown margins (None) and no dialogs: the mask masks nothing.
    assert mask_rects(1280, 720, display, None, None) == []
    assert mask_rects(1280, 720, display, None, []) == []


def test_region_diff_mask_nullifies_bar_changes_but_counts_everything_else():
    # The loop's comparisons run through _region_mean_diff: a change inside
    # the masked bar strip is nullified, a change outside the bar still
    # counts — MiniSkydive's masked diff ratio, over the kept pixels only.
    before = Frame(jpeg("black"), 640, 480, 1.0)
    bar = (0, 0, 640, 80)  # the desktop bar's reserved strip, frame pixels
    # The point (320, 40) crops rows 0..107 of the frame: the bar covers the
    # top 80 of them.
    in_bar = Frame(patched("white", (240, 10, 400, 70)), 640, 480, 2.0)  # change in the bar
    out_bar = Frame(patched("white", (240, 85, 400, 105)), 640, 480, 2.0)  # change below it

    # Without the mask both changes are real.
    assert _region_mean_diff(before, in_bar, 320, 40) > REGION_DIFF_THRESHOLD
    assert _region_mean_diff(before, out_bar, 320, 40) > REGION_DIFF_THRESHOLD
    # With the mask: the bar's clock tick is never the action's effect...
    assert _region_mean_diff(before, in_bar, 320, 40, mask=[bar]) <= REGION_DIFF_THRESHOLD
    # ...while a change outside the bar still counts.
    assert _region_mean_diff(before, out_bar, 320, 40, mask=[bar]) > REGION_DIFF_THRESHOLD
    # A region fully masked has nothing left to compare: no evidence.
    assert _region_mean_diff(before, in_bar, 320, 40, mask=[(0, 0, 640, 480)]) is None


class _Proc:
    def __init__(self, stdout=b"", stderr=b"", returncode=0):
        self.stdout = stdout
        self.stderr = stderr
        self.returncode = returncode


MONITORS = [
    {"id": 0, "name": "DP-1", "x": 0, "y": 0, "width": 2560, "height": 1440,
     "scale": 1.0, "focused": True, "disabled": False, "reserved": [0, 44, 0, 0]},
]


def fake_hyprctl(monkeypatch, monitors=None, clients=None):
    """subprocess.run answering hyprctl monitors/clients from fixtures: no
    real Hyprland session needed (the pattern of test_capture_linux.py)."""

    def run(cmd, **kwargs):
        assert cmd[0] == "hyprctl", f"unexpected command {cmd}"
        if cmd[1:] == ["monitors", "-j"]:
            return _Proc(json.dumps(monitors if monitors is not None else MONITORS).encode())
        if cmd[1:] == ["clients", "-j"]:
            return _Proc(json.dumps(clients or []).encode())
        raise AssertionError(f"unexpected hyprctl args {cmd[1:]}")

    monkeypatch.setenv("HYPRLAND_INSTANCE_SIGNATURE", "test-signature")
    monkeypatch.setattr(subprocess, "run", run)


def test_monitor_reserved_reads_the_monitors_reserved_field(monkeypatch):
    fake_hyprctl(monkeypatch)
    display = DisplayGeometry(1, 0, 0, 2560, 1440, 1.0)
    assert displays_linux.monitor_reserved(display) == (0, 44, 0, 0)
    # A monitor that is not listed: unknown margins, never "no bar".
    assert displays_linux.monitor_reserved(DisplayGeometry(99, 0, 0, 100, 100, 1.0)) is None


def test_monitor_reserved_is_none_on_a_malformed_field(monkeypatch):
    fake_hyprctl(monkeypatch, monitors=[{"id": 0, "reserved": [0, 44]}])
    display = DisplayGeometry(1, 0, 0, 2560, 1440, 1.0)
    assert displays_linux.monitor_reserved(display) is None


def test_monitor_reserved_without_hyprland_raises(monkeypatch):
    # The callers guard: an OSError here means "unknown margins", never an
    # empty bar.
    monkeypatch.delenv("HYPRLAND_INSTANCE_SIGNATURE", raising=False)
    with pytest.raises(OSError, match="HYPRLAND_INSTANCE_SIGNATURE"):
        displays_linux.monitor_reserved(DisplayGeometry(1, 0, 0, 2560, 1440, 1.0))


def test_freefall_dialogs_picks_only_the_dialogs_that_float_over_the_screen(monkeypatch):
    clients = [
        {"address": "0x1", "class": "org.freefall.confirm", "title": "Freefall",
         "at": [1000, 500], "size": [520, 300]},
        {"address": "0x2", "class": "zenity", "title": "Freefall",
         "at": [10, 20], "size": [300, 200]},
        {"address": "0x3", "class": "zenity", "title": "Something else",
         "at": [0, 0], "size": [100, 100]},  # zenity, not our title
        {"address": "0x4", "class": "foot", "title": "Freefall",
         "at": [0, 0], "size": [100, 100]},  # not our class
        {"address": "0x5", "class": "org.freefall.confirm", "title": "Freefall",
         "at": [0, 0], "size": [100, 100], "hidden": True},  # not on screen
        {"address": "0x6", "class": "org.freefall.confirm", "title": "Freefall",
         "at": [0, 0], "size": [100, 100], "mapped": False},  # not on screen
        {"address": "0x7", "class": "org.freefall.confirm", "title": "Freefall",
         "at": [0, 0]},  # malformed geometry
        {"class": "org.freefall.confirm", "title": "Freefall",
         "at": [0, 0], "size": [1, 1]},  # no address
    ]
    fake_hyprctl(monkeypatch, clients=clients)
    found = displays_linux.freefall_dialogs()
    assert [(d["class"], d["title"], d["at"], d["size"]) for d in found] == [
        ("org.freefall.confirm", "Freefall", (1000.0, 500.0), (520.0, 300.0)),
        ("zenity", "Freefall", (10.0, 20.0), (300.0, 200.0)),
    ]


def test_freefall_dialogs_without_hyprland_raises(monkeypatch):
    monkeypatch.delenv("HYPRLAND_INSTANCE_SIGNATURE", raising=False)
    with pytest.raises(OSError):
        displays_linux.freefall_dialogs()


def test_pixel_mask_masks_the_bar_and_the_dialogs_end_to_end(monkeypatch):
    # The loop's wrapper around the two hyprctl queries and mask_rects: fake
    # hyprctl output, real parsing, real scaling. conftest replaces
    # loop._pixel_mask for every test; this one wants the real one back.
    monkeypatch.setattr(loop, "_pixel_mask", _REAL_PIXEL_MASK)
    monkeypatch.setattr(loop, "sys", SimpleNamespace(platform="linux"))
    clients = [
        {"address": "0x1", "class": "org.freefall.confirm", "title": "Freefall",
         "at": [1000, 500], "size": [520, 300]},
        {"address": "0x2", "class": "foot", "title": "omarchy: ~", "at": [0, 0], "size": [10, 10]},
    ]
    fake_hyprctl(monkeypatch, clients=clients)
    display = DisplayGeometry(1, 0, 0, 2560, 1440, 1.0)
    frame = Frame(jpeg("navy", 1280, 720), 1280, 720, 1.0, display=display)
    rects = asyncio.run(_REAL_PIXEL_MASK(frame))
    # The bar's reserved top margin (44 logical px -> 22 frame px) and the
    # dialog's rectangle, both scaled to the frame.
    assert rects == [(0, 0, 1280, 22), (500, 250, 760, 400)]


def test_pixel_mask_without_hyprland_or_geometry_is_empty(monkeypatch):
    monkeypatch.setattr(loop, "_pixel_mask", _REAL_PIXEL_MASK)
    monkeypatch.setattr(loop, "sys", SimpleNamespace(platform="linux"))

    def no_hyprctl(cmd, **kwargs):
        raise AssertionError("hyprctl must not even be reached")

    monkeypatch.setattr(subprocess, "run", no_hyprctl)
    monkeypatch.delenv("HYPRLAND_INSTANCE_SIGNATURE", raising=False)
    display = DisplayGeometry(1, 0, 0, 2560, 1440, 1.0)
    # No Hyprland session: the queries fail, the mask masks nothing and the
    # comparisons run exactly as before.
    frame = Frame(jpeg("navy", 1280, 720), 1280, 720, 1.0, display=display)
    assert asyncio.run(_REAL_PIXEL_MASK(frame)) == []
    # No display geometry on the frame: nothing to scale from.
    assert asyncio.run(_REAL_PIXEL_MASK(Frame(jpeg("navy"), 640, 480, 1.0))) == []


def test_os_evidence_masks_the_bar_change_but_not_a_real_one(monkeypatch):
    # The second caller of the masked diff: the OS evidence compares the
    # acting turn's frame with the current one around the last point. A
    # change that only ever happens in the desktop bar is masked out (the
    # evidence says "unchanged", never a false effect), while a change
    # outside the bar still reads as "changed".
    before_frame = Frame(jpeg("black"), 640, 480, 1.0)
    brain, _, _, _ = make(['done "x"\n'], dry_run=False)
    brain._os_before = loop._OsBefore(focus=None, windows=None,
                                      frame=before_frame, point=(320, 40))

    async def known_focus():
        return ""  # known: nothing focused (None would mean "unknown")

    async def known_windows():
        return []  # known: no windows

    monkeypatch.setattr(loop, "_focused_window", known_focus)
    monkeypatch.setattr(loop, "_window_snapshot", known_windows)

    bar_change = Frame(patched("white", (240, 10, 400, 70)), 640, 480, 2.0)
    out_change = Frame(patched("white", (240, 85, 400, 105)), 640, 480, 2.0)

    async def bar_mask(frame):
        return [(0, 0, 640, 80)]

    monkeypatch.setattr(loop, "_pixel_mask", bar_mask)
    evidence, positive, _absent = asyncio.run(brain._os_evidence(bar_change, "something happened"))
    assert positive is None
    assert ": unchanged (" in evidence  # the bar's clock tick is masked out

    async def no_mask(frame):
        return []

    monkeypatch.setattr(loop, "_pixel_mask", no_mask)
    evidence, _, _absent = asyncio.run(brain._os_evidence(out_change, "something happened"))
    assert ": changed (" in evidence  # a real change outside the bar still counts
    evidence, _, _absent = asyncio.run(brain._os_evidence(bar_change, "something happened"))
    assert ": changed (" in evidence  # without the mask, the bar change reads as one too


def test_a_bar_change_alone_does_not_hold_a_confirmed_action(monkeypatch):
    # The first caller of the masked diff: the confirm re-check compares the
    # scene before and after the question. A change that only ever happens
    # in the desktop bar (its clock ticking) is not the screen moving under
    # the question, so the confirmed action runs.
    fast_settle(monkeypatch)
    brain, backend = build_live(dry_run=False)

    async def bar_mask(frame):
        return [(0, 0, 640, 80)]

    monkeypatch.setattr(loop, "_pixel_mask", bar_mask)

    async def confirm(cmd, verdict, target=None):
        # The capture after the dialog closed shows the bar's clock ticked
        # (the frame's base is the asked frame's navy: only the bar differs).
        brain.ring.push(Frame(patched("white", (240, 10, 400, 70), base="navy"),
                              640, 480, brain.clock.now() + 10))
        return True  # the user still answers yes

    brain.gate.confirm = confirm
    t = dispatch(brain, "click 320 40")  # region rows ~0-107: the bar covers the top 80
    assert [e.kind for e in backend.posted][:3] == ["mouse_move", "mouse_down", "mouse_up"]
    assert t.extra["verdict"] == "allow"
    assert not any("look again" in f for f in brain.feedback)


def test_the_same_bar_change_holds_the_action_without_the_mask(monkeypatch):
    # The counterpart: with no mask (no Hyprland, the default in tests) the
    # very same bar change reads as the screen moving, and the confirmed
    # action is held — the mask is what nullifies it, and only inside it.
    fast_settle(monkeypatch)
    brain, backend = build_live(dry_run=False)

    async def confirm(cmd, verdict, target=None):
        brain.ring.push(Frame(patched("white", (240, 10, 400, 70), base="navy"),
                              640, 480, brain.clock.now() + 10))
        return True

    brain.gate.confirm = confirm
    t = dispatch(brain, "click 320 40")
    assert backend.posted == []  # the click never reached the backend
    assert t.extra["verdict"] == "deny"
    assert any("the screen changed while you were asked; look again" in f for f in brain.feedback)