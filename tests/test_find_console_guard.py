"""find never OCRs the consoles it must not read: when the focused window
is Freefall's own console or the user's agent console, the region path is
skipped ENTIRELY and today's full-frame OCR decides. The 2026-12-18
session proved the failure: region find read the agent's own transcript
from the focused terminal and returned its words as candidates.
Offline like test_find_region.py: loop._focused_window_box, ocr.ocr_region,
ocr.ocr_frame and the console helpers are all monkeypatched; no hyprctl,
no tesseract, no screen."""

import asyncio

from freefall.act.executor import Executor
from freefall.act.quartz import DryRunBackend
from freefall.brain import Brain, BrainConfig
from freefall.brain import loop as loop_mod
from freefall.capture import ocr
from freefall.capture.ring import FrameRing
from freefall.clock import SessionClock
from freefall.decide.fake import FakeDecider
from freefall.providers.fake import FakeProvider
from freefall.safety.gate import SafetyGate
from freefall.safety.killswitch import KillSwitch
from freefall.types import Frame

# One "Descargar" line: centre (275, 61) in the test frame's pixels, the
# same box test_ocr.py and test_find_region.py use.
HIT_TSV = (
    "level\tpage_num\tblock_num\tpar_num\tline_num\tword_num\tleft\ttop\twidth\theight\tconf\ttext\n"
    "5\t1\t1\t1\t1\t1\t120\t40\t310\t42\t95.10\tDescargar\n"
)

BOX = (100, 60, 1180, 760)  # the focused window: well over 2 % of the frame
LABEL = 'chromium "HEY Calendar"'


def make(script, **cfg):
    clock = SessionClock()
    ring = FrameRing()
    ring.push(Frame(b"\xff\xd8jpeg", 1280, 831, clock.now()))
    ks = KillSwitch()
    brain = Brain(
        provider=FakeProvider(script=script, chunk=5),
        decider=FakeDecider({"risk": 0, "step_done": 0.9}),
        ring=ring,
        executor=Executor(DryRunBackend(), clock, ks),
        gate=SafetyGate(FakeDecider({"risk": 0, "step_done": 0.9})),
        clock=clock,
        killswitch=ks,
        config=BrainConfig(**{"max_turns": 3, "coordinate_space": "pixels",
                              "dry_run": False, **cfg}),
        printer=lambda msg: None,
    )
    return brain


def wire(monkeypatch, own=False, agent=False, own_exc=None):
    """The seams of test_find_region.py plus the console helpers: every
    call is recorded so a test can see which OCR path ran."""
    calls = {"box": [], "region": [], "frame": [], "own": [], "agent": []}

    async def fake_box(frame_w, frame_h):
        calls["box"].append((frame_w, frame_h))
        return BOX, LABEL

    async def own_console():
        calls["own"].append(True)
        if own_exc is not None:
            raise own_exc
        return own

    async def agent_console():
        calls["agent"].append(True)
        return agent

    def region(jpeg, box):
        calls["region"].append(box)
        return ocr.parse_tsv(HIT_TSV)

    def full(jpeg):
        calls["frame"].append(jpeg)
        return ocr.parse_tsv(HIT_TSV)

    monkeypatch.setattr(loop_mod, "_focused_window_box", fake_box)
    monkeypatch.setattr(loop_mod, "_own_console_focused", own_console)
    monkeypatch.setattr(loop_mod, "_agent_console_focused", agent_console)
    monkeypatch.setattr(ocr, "ocr_region", region)
    monkeypatch.setattr(ocr, "ocr_frame", full)
    return calls


def test_console_focused_never_queries_the_region(monkeypatch):
    # The regression of 2026-12-18: the region path read the conversation
    # the focused terminal was displaying. The consoles are never OCR'd:
    # the full frame decides, with no scope note.
    calls = wire(monkeypatch, own=True)
    brain = make(['find "Descargar"\n', 'done "ok"\n'])
    asyncio.run(brain.run("find Crit"))
    second = brain.provider.calls[1]["messages"][1].content
    assert 'center 275 61' in second
    assert "within window" not in second  # the region hit never existed
    assert calls["region"] == [] and len(calls["frame"]) == 1


def test_no_console_focused_keeps_the_window_scoped_find(monkeypatch):
    # Both helpers False: the window-scoped behavior stays exactly as it
    # was — the crop is tried first and its hit carries the window label.
    calls = wire(monkeypatch)
    brain = make(['find "Descargar"\n', 'done "ok"\n'])
    asyncio.run(brain.run("find Crit"))
    second = brain.provider.calls[1]["messages"][1].content
    assert f' (within window {LABEL})' in second
    assert calls["region"] == [BOX] and calls["frame"] == []


def test_a_broken_console_check_fails_open_to_the_region(monkeypatch):
    # The guard must never break find on a guess: an OSError from the
    # helper falls back to today's region-first behavior.
    calls = wire(monkeypatch, own_exc=OSError("hyprctl blew up"))
    brain = make(['find "Descargar"\n', 'done "ok"\n'])
    result = asyncio.run(brain.run("find Crit"))
    assert result.status == "done"
    assert calls["region"] == [BOX] and len(calls["frame"]) == 0


def test_dry_run_never_even_asks_about_the_console(monkeypatch):
    # Guard order: dry_run/Guide first, console check second. The speed
    # bench hard-wires dry_run: it must stay deterministic and pay no
    # hyprctl query — not even for the guard.
    calls = wire(monkeypatch, own=True)
    asked = []

    async def recorder():
        asked.append(True)
        return True

    monkeypatch.setattr(loop_mod, "_console_focused", recorder)
    brain = make(['find "Descargar"\n', 'done "ok"\n'], dry_run=True)
    asyncio.run(brain.run("find Crit"))
    assert asked == []  # _console_focused was never awaited
    assert calls["box"] == [] and calls["region"] == []
    assert len(calls["frame"]) == 1
