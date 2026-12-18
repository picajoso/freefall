"""The window-scoped `find` at the loop level: live brains try the focused
window's crop first (ocr_region) and fall back to today's full-frame OCR.
Offline like test_ocr.py: loop._focused_window_box, ocr.ocr_region and
ocr.ocr_frame are all monkeypatched; no hyprctl, no tesseract, no screen."""

import asyncio

from freefall.act.executor import Executor
from freefall.act.quartz import DryRunBackend
from freefall.brain import Brain, BrainConfig
from freefall.brain import loop as loop_mod
from freefall.capture import ocr
from freefall.capture.ring import FrameRing
from freefall.clock import SessionClock
from freefall.commands import NORM1000
from freefall.decide.fake import FakeDecider
from freefall.providers.fake import FakeProvider
from freefall.safety.gate import SafetyGate
from freefall.safety.killswitch import KillSwitch
from freefall.types import Frame

# Two "Descargar" lines (centres (275, 61) and (276, 200) in the test
# frame's pixels, like test_ocr.py) and a line that carries neither word.
HIT_TSV = (
    "level\tpage_num\tblock_num\tpar_num\tline_num\tword_num\tleft\ttop\twidth\theight\tconf\ttext\n"
    "5\t1\t1\t1\t1\t1\t120\t40\t310\t42\t95.10\tDescargar\n"
    "5\t1\t1\t1\t2\t1\t120\t180\t312\t40\t93.20\tDescargar\n"
)
MISS_TSV = (
    "level\tpage_num\tblock_num\tpar_num\tline_num\tword_num\tleft\ttop\twidth\theight\tconf\ttext\n"
    "5\t1\t1\t1\t1\t1\t300\t400\t60\t20\t90.0\ttodo\n"
)

BOX = (100, 60, 1180, 760)  # the focused window: well over 2 % of the frame
LABEL = 'chromium "HEY Calendar"'


def make(script, space="pixels", **cfg):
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
        config=BrainConfig(**{"max_turns": 3, "coordinate_space": space,
                              "dry_run": False, **cfg}),
        printer=lambda msg: None,
    )
    return brain


def wire(monkeypatch, region_words=None, region_exc=None):
    """The seams: record every call so a test can see which OCR path ran."""
    calls = {"box": [], "region": [], "frame": []}

    async def fake_box(frame_w, frame_h):
        calls["box"].append((frame_w, frame_h))
        return BOX, LABEL

    def region(jpeg, box):
        calls["region"].append(box)
        if region_exc is not None:
            raise region_exc
        return region_words if region_words is not None else ocr.parse_tsv(HIT_TSV)

    def full(jpeg):
        calls["frame"].append(jpeg)
        return ocr.parse_tsv(HIT_TSV)

    monkeypatch.setattr(loop_mod, "_focused_window_box", fake_box)
    monkeypatch.setattr(ocr, "ocr_region", region)
    monkeypatch.setattr(ocr, "ocr_frame", full)
    return calls


def test_region_hit_skips_the_full_frame_and_names_the_window(monkeypatch):
    calls = wire(monkeypatch)
    brain = make(['find "Descargar"\n', 'done "ok"\n'])
    asyncio.run(brain.run("find Crit"))
    second = brain.provider.calls[1]["messages"][1].content
    assert ('find "Descargar": 1) "Descargar" center 275 61; 2) "Descargar" center 276 200'
            f' (within window {LABEL})' in second)
    assert calls["region"] == [BOX]
    assert calls["frame"] == []  # the region hit made the full frame skip


def test_region_miss_falls_back_to_the_full_frame(monkeypatch):
    # The crop misses it: the full frame decides, with no scope note.
    calls = wire(monkeypatch, region_words=ocr.parse_tsv(MISS_TSV))
    brain = make(['find "Descargar"\n', 'done "ok"\n'])
    asyncio.run(brain.run("find Crit"))
    second = brain.provider.calls[1]["messages"][1].content
    assert 'center 275 61' in second and "within window" not in second
    assert calls["region"] == [BOX] and len(calls["frame"]) == 1


def test_dry_run_never_queries_the_window(monkeypatch):
    # The speed bench hard-wires dry_run: it must stay deterministic and
    # never pay for the hyprctl query.
    calls = wire(monkeypatch)
    brain = make(['find "Descargar"\n', 'done "ok"\n'], dry_run=True)
    asyncio.run(brain.run("find Crit"))
    assert calls["box"] == [] and calls["region"] == []
    assert len(calls["frame"]) == 1


def test_guide_mode_skips_the_window_query_too(monkeypatch):
    # Guide is read-only browsing: same determinism as dry-run.
    calls = wire(monkeypatch)
    brain = make(['find "Descargar"\n'], guide=True)
    asyncio.run(brain.run("where is the button"))
    assert calls["box"] == [] and calls["region"] == []
    assert len(calls["frame"]) == 1


def test_region_error_falls_back_without_a_crash(monkeypatch):
    calls = wire(monkeypatch, region_exc=RuntimeError("Pillow blew up"))
    brain = make(['find "Descargar"\n', 'done "ok"\n'])
    result = asyncio.run(brain.run("find Crit"))
    assert result.status == "done"
    assert len(calls["frame"]) == 1  # the full frame decides instead


def test_missing_tesseract_in_the_region_is_unavailable_no_fallback(monkeypatch):
    # The full frame would fail the same way: today's "find unavailable"
    # line, and the full-frame OCR is never reached.
    calls = wire(monkeypatch, region_exc=FileNotFoundError("tesseract is not installed"))
    brain = make(['find "Descargar"\n', 'done "ok"\n'])
    asyncio.run(brain.run("find Crit"))
    second = brain.provider.calls[1]["messages"][1].content
    assert 'find "Descargar": find unavailable: tesseract is not installed' in second
    assert calls["frame"] == []


def test_region_hits_follow_the_model_coordinate_space(monkeypatch):
    wire(monkeypatch)
    brain = make(['find "Descargar"\n', 'done "ok"\n'], space=NORM1000)
    asyncio.run(brain.run("find Crit"))
    second = brain.provider.calls[1]["messages"][1].content
    # 275x61 and 276x200 px of 1280x831 -> the same grid numbers as today.
    assert '1) "Descargar" center 215 73' in second
    assert '2) "Descargar" center 216 241' in second
    assert "within window" in second
