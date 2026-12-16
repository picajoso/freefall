"""The find-snap: a click the model aimed near a centre the last `find`
verified runs at that exact centre.

The real failure: the model sees the screen at half resolution, `find
"Downloads"` gives the exact centre of a sidebar row, and the click it
writes with its own coordinates lands 9-12 px off — between rows, where a
click does nothing. The correction happens in _dispatch before the safety
gate (dry-run included): a click inside a candidate's box grown by
SNAP_MARGIN_PX (16) per side is rewritten to the candidate's centre, the
closest one when several hold the point.

No real desktop, no real input, no tesseract: the stored find result is
filled directly, or ocr_frame is monkeypatched with a small canned TSV
(the same trick test_ocr.py uses)."""

import asyncio

from freefall.act.executor import Executor
from freefall.act.quartz import DryRunBackend
from freefall.brain import Brain, BrainConfig
from freefall.brain.loop import _FindResult
from freefall.capture import ocr
from freefall.capture.ring import FrameRing
from freefall.clock import ActionTiming, SessionClock
from freefall.commands import parse_line
from freefall.decide.fake import FakeDecider
from freefall.providers.fake import FakeProvider
from freefall.safety.gate import SafetyGate
from freefall.safety.killswitch import KillSwitch
from freefall.types import Frame

# One OCR-verified row, like the ones find returns: box (40, 400, 150, 420),
# centre (95, 410) in frame pixels.
ROW = ("Downloads", 95, 410, (40, 400, 150, 420))

# The same row as a tesseract TSV row (level 5 word): find_text merges the
# line into the box (left, top, left+width, top+height) = (40, 400, 150, 420).
DOWNLOADS_TSV = (
    "level\tpage_num\tblock_num\tpar_num\tline_num\tword_num\tleft\ttop\twidth\theight\tconf\ttext\n"
    "1\t1\t1\t0\t0\t0\t0\t0\t640\t480\t-1\t\n"
    "2\t1\t1\t1\t0\t0\t0\t0\t640\t480\t-1\t\n"
    "3\t1\t1\t1\t1\t0\t0\t0\t640\t480\t-1\t\n"
    "4\t1\t1\t1\t1\t1\t0\t0\t640\t480\t-1\t\n"
    "5\t1\t1\t1\t1\t2\t40\t400\t110\t20\t95.10\tDownloads\n"
)


def build(script='done "x"\n', **cfg):
    """A brain for one direct _dispatch call (or a whole run): dry-run by
    default, with the printed lines, the executed commands and the log events
    captured so a test can see exactly what left the brain."""
    clock = SessionClock()
    ring = FrameRing()
    frame = Frame(b"\xff\xd8jpeg", 640, 480, clock.now())
    ring.push(frame)
    backend = DryRunBackend()
    ks = KillSwitch()
    decider = FakeDecider({"risk": 0, "step_done": 0.9})
    printed: list[str] = []
    executed: list = []
    events: list = []
    brain = Brain(
        provider=FakeProvider(script=script, chunk=5),
        decider=decider,
        ring=ring,
        executor=Executor(backend, clock, ks),
        gate=SafetyGate(decider),
        clock=clock,
        killswitch=ks,
        config=BrainConfig(**{"max_turns": 4, **cfg}),
        printer=printed.append,
    )
    brain.task = "test task"  # _dispatch reads it for the gate context
    brain._log = lambda type_, **fields: events.append((type_, fields))
    real = brain.executor.execute

    async def execute(cmd, fr):
        executed.append(cmd)
        return await real(cmd, fr)

    brain.executor.execute = execute
    return brain, frame, printed, executed, events


def dispatch(brain, line, turn=2, frame=None):
    """One line through _dispatch at `turn` (the find's turn is 1 in these
    tests: the click the next turn is the case the snap exists for)."""
    cmd = parse_line(line, width=640, height=480)
    frame = frame or brain.ring.newest()
    t = ActionTiming(turn=turn, index=1, command=cmd.raw, frame_t=frame.t)
    asyncio.run(brain._dispatch(cmd, t, frame))


def stored(brain, frame, turn=1, candidates=(ROW,)):
    brain._find_result = _FindResult(query="Downloads", candidates=list(candidates),
                                     frame_seq=frame.seq, turn=turn, t=frame.t)


# ------------------------------------------------------------------ the snap


def test_a_click_near_a_find_centre_runs_at_the_exact_centre():
    # The real failure in miniature: the model clicks 10 px from the verified
    # centre of a sidebar row (between rows, where a click does nothing) and
    # the click leaves at the centre instead. A click outside the box but
    # within the 16 px margin also snaps — the margin is the drift the model's
    # half-resolution screen produces.
    brain, frame, printed, executed, events = build()
    stored(brain, frame)
    dispatch(brain, "click 105 415")  # 10 px from the centre (95, 410)
    cmd = executed[-1]
    assert (cmd.args["x"], cmd.args["y"]) == (95, 410)
    assert cmd.raw == "click 95 410 left"  # the canonical line, button included
    assert cmd.as_written == "click 105 415"  # the model sees its own line back
    assert any("snapped click 105 415 -> 95 410 (find 'Downloads')" in p for p in printed)
    assert any(t == "find_snap" and f["from_x"] == 105 and f["to_x"] == 95 for t, f in events)
    # Outside the box but inside the margin: still the centre.
    dispatch(brain, "click 160 410")  # box right edge is 150, margin reaches 166
    assert (executed[-1].args["x"], executed[-1].args["y"]) == (95, 410)


def test_a_double_near_a_find_centre_runs_at_the_exact_centre():
    brain, frame, printed, executed, _ = build()
    stored(brain, frame)
    dispatch(brain, "double 100 405")
    cmd = executed[-1]
    assert cmd.verb == "double"
    assert (cmd.args["x"], cmd.args["y"]) == (95, 410)
    assert cmd.raw == "double 95 410"
    assert cmd.as_written == "double 100 405"


def test_a_click_far_from_every_candidate_keeps_its_point():
    brain, frame, printed, executed, _ = build()
    stored(brain, frame)
    dispatch(brain, "click 500 100")
    cmd = executed[-1]
    assert (cmd.args["x"], cmd.args["y"]) == (500, 100)
    assert cmd.raw == "click 500 100"
    assert not any("snapped" in p for p in printed)


def test_a_click_without_a_find_result_keeps_its_point():
    # No find ran (or the last find found nothing: an empty candidate list):
    # there is nothing to correct with, the click leaves as written.
    brain, frame, printed, executed, _ = build()
    dispatch(brain, "click 105 415")
    assert (executed[-1].args["x"], executed[-1].args["y"]) == (105, 415)
    stored(brain, frame, candidates=())  # a find that found nothing
    dispatch(brain, "click 105 415")
    assert (executed[-1].args["x"], executed[-1].args["y"]) == (105, 415)
    assert not any("snapped" in p for p in printed)


def test_the_nearest_candidate_wins():
    # Two sidebar rows 28 px apart: the point sits between them, inside both
    # boxes grown by the margin; the closer centre wins.
    top = ("Downloads", 170, 110, (40, 100, 300, 120))
    bottom = ("Documents", 170, 138, (40, 128, 300, 148))
    brain, frame, printed, executed, _ = build()
    stored(brain, frame, candidates=(top, bottom))
    dispatch(brain, "click 170 120")  # 10 px from the top centre, 18 from the bottom
    cmd = executed[-1]
    assert (cmd.args["x"], cmd.args["y"]) == (170, 110)
    assert any("snapped click 170 120 -> 170 110 (find 'Downloads')" in p for p in printed)


# ------------------------------------------------------------- the expiry


def test_a_changed_screen_invalidates_the_find_result():
    # The ring keeps a changed frame captured after the one find OCR'd: the
    # screen moved, the centres are of another screen, and the click keeps
    # its own point even one px from where a centre was.
    brain, frame, printed, executed, _ = build()
    stored(brain, frame)
    brain.ring.push(Frame(b"\xff\xd8other", 640, 480, brain.clock.now() + 1))
    dispatch(brain, "click 105 415", frame=brain.ring.newest())
    cmd = executed[-1]
    assert (cmd.args["x"], cmd.args["y"]) == (105, 415)
    assert not any("snapped" in p for p in printed)


def test_the_find_result_expires_two_turns_after_it_ran():
    # The find's turn and the next one (the turn whose context carries the
    # centres) snap; two turns on the centres are stale.
    brain, frame, printed, executed, _ = build()
    stored(brain, frame, turn=1)
    dispatch(brain, "click 105 415", turn=2)
    assert (executed[-1].args["x"], executed[-1].args["y"]) == (95, 410)
    dispatch(brain, "click 105 415", turn=3)  # two turns passed: no correction
    cmd = executed[-1]
    assert (cmd.args["x"], cmd.args["y"]) == (105, 415)
    assert cmd.raw == "click 105 415"


# ------------------------------------------------------- live and whole run


def test_live_mode_snaps_too():
    # The correction is a coordinate fix before the safety gate: live and
    # dry-run behave the same.
    brain, frame, printed, executed, _ = build(dry_run=False)
    stored(brain, frame)
    dispatch(brain, "click 105 415")
    cmd = executed[-1]
    assert (cmd.args["x"], cmd.args["y"]) == (95, 410)
    assert cmd.raw == "click 95 410 left"


def test_a_full_run_snaps_the_next_turns_click(monkeypatch):
    # The whole path with no real OCR: turn 1 runs find (the monkeypatched
    # ocr_frame feeds the stored result), turn 2 clicks 10 px from the
    # verified centre, and the click leaves at the centre.
    monkeypatch.setattr(ocr, "ocr_frame", lambda jpeg: ocr.parse_tsv(DOWNLOADS_TSV))
    brain, frame, printed, executed, events = build(
        script=['find "Downloads"\n', "click 105 415\n", 'done "ok"\n'])
    result = asyncio.run(brain.run("click Downloads"))
    assert result.status == "done"
    clicks = [cmd for cmd in executed if cmd.verb == "click"]
    assert len(clicks) == 1
    assert (clicks[0].args["x"], clicks[0].args["y"]) == (95, 410)
    assert clicks[0].as_written == "click 105 415"
    assert any("snapped click 105 415 -> 95 410 (find 'Downloads')" in p for p in printed)
    assert any(t == "find_snap" for t, _ in events)
