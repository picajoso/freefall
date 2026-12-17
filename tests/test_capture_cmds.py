"""`snap` and `record`: the planner's look-at-the-screen-as-a-file commands.

Every test is offline: the parser is pure, the coordinate mapping is pure
math, and the subprocess side runs through the injectable runner/popen of
act/capture_tools.py faked here — no real grim, wl-copy, hyprctl or screen
recorder is ever spawned, and no test writes outside its tmp_path (HOME is
re-pointed there). The brain-level tests reuse the build() pattern of
test_find_snap.py: a dry-run brain with the printed lines and feedback
captured, one line through _dispatch.
"""
from __future__ import annotations

import asyncio
import json
import signal
import subprocess
import sys
from pathlib import Path

import pytest

from freefall.act import capture_tools
from freefall.act.executor import Executor
from freefall.act.mapping import Mapping
from freefall.act.quartz import DryRunBackend
from freefall.brain import Brain, BrainConfig
from freefall.brain.prompt import system_prompt
from freefall.capture.ring import FrameRing
from freefall.clock import ActionTiming, SessionClock
from freefall.commands import Command, Rejected, format_command, parse_all, parse_line
from freefall.decide.fake import FakeDecider
from freefall.providers.fake import FakeProvider
from freefall.safety.gate import SafetyGate
from freefall.safety.killswitch import KillSwitch
from freefall.types import DisplayGeometry, Frame

# The same monitor fixtures test_capture_linux.py uses: DP-1 focused at
# (0, 0), HDMI-A-1 offset to the right at 1.5 scale, DP-2 disabled.
MONITORS = [
    {"id": 0, "name": "DP-1", "x": 0, "y": 0, "width": 1920, "height": 1080,
     "scale": 1.0, "focused": True, "disabled": False},
    {"id": 1, "name": "HDMI-A-1", "x": 1920, "y": 0, "width": 2560, "height": 1440,
     "scale": 1.5, "focused": False, "disabled": False},
    {"id": 2, "name": "DP-2", "x": 0, "y": 1080, "width": 1280, "height": 720,
     "scale": 1.0, "focused": False, "disabled": True},
]

PNG = b"\x89PNG\r\n\x1a\n fake png bytes"


class _Proc:
    def __init__(self, stdout=b"", stderr=b"", returncode=0):
        self.stdout = stdout
        self.stderr = stderr
        self.returncode = returncode


def _frame(width=640, height=480, display=None) -> Frame:
    return Frame(b"\xff\xd8jpeg", width, height, 1.0, display=display)


def _monitors_runner(monkeypatch, monitors=MONITORS):
    """A capture_tools runner that answers only `hyprctl monitors -j`."""

    def run(argv, *, input=None, timeout=None):
        assert argv == ["hyprctl", "monitors", "-j"], f"unexpected command {argv}"
        return _Proc(stdout=json.dumps(monitors).encode())

    monkeypatch.setattr(capture_tools, "_default_run", run)


def _fake_popen(monkeypatch, holder):
    """subprocess.Popen that records the argv and signals of one recorder.

    The fake finalizes like the real tools: wait() (after the SIGINT) leaves
    the MP4 file behind, which is what record() checks before reporting."""

    class FakeProc:
        def __init__(self, argv, **kwargs):
            self.argv = argv
            self.kwargs = kwargs
            self.signals = []
            holder.append(self)

        def poll(self):
            return None

        def send_signal(self, sig):
            self.signals.append(sig)

        def wait(self, timeout=None):
            Path(self.argv[-1]).write_bytes(b"fake mp4")
            return 0

    monkeypatch.setattr(subprocess, "Popen", FakeProc)
    return FakeProc


def _snap_runner(monkeypatch, calls, *, grim_rc=0, wl_rc=0, grim_missing=False):
    """A runner answering grim and wl-copy: grim writes the PNG file the real
    tool would write, wl-copy receives the same bytes on stdin. Each call is
    recorded as (argv, input, capture) so the tests can check the pipes."""

    def run(argv, *, input=None, timeout=None, capture=True):
        calls.append((argv, input, capture))
        if argv[0] == "grim":
            if grim_missing:
                raise FileNotFoundError(2, "No such file or directory")
            if grim_rc != 0:
                return _Proc(stderr=b"unable to capture", returncode=grim_rc)
            Path(argv[-1]).write_bytes(PNG)
            return _Proc()
        assert argv[0] == "wl-copy", f"unexpected command {argv}"
        return _Proc(returncode=wl_rc)

    monkeypatch.setattr(capture_tools, "_default_run", run)


# ------------------------------------------------------------------ grammar


def test_snap_parses_a_region_a_bare_line_and_its_aliases():
    cmd = parse_line("snap 10 20 100 200", width=640, height=480)
    assert isinstance(cmd, Command) and cmd.verb == "snap"
    assert cmd.args == {"x1": 10, "y1": 20, "x2": 100, "y2": 200}
    assert format_command(cmd) == "snap 10 20 100 200"
    bare = parse_line("snap", width=640, height=480)
    assert bare.args == {"region": None} and format_command(bare) == "snap"
    for alias in ("screenshot", "screengrab"):
        aliased = parse_line(f"{alias} 1 2 3 4", width=640, height=480)
        assert isinstance(aliased, Command) and aliased.verb == "snap"
        assert aliased.args == {"x1": 1, "y1": 2, "x2": 3, "y2": 4}


def test_snap_rejects_bad_regions():
    for line in ("snap 10 20", "snap 10 20 100 200 300", "snap a b c d",
                 "snap -5 0 10 10", "snap 0 0 700 480", "snap 0 0 640 480"):
        parsed = parse_line(line, width=640, height=480)
        assert isinstance(parsed, Rejected), line
    # A region whose corners are reversed is fine: the capture normalises it.
    assert parse_line("snap 100 200 10 20", width=640, height=480).args["x1"] == 100


def test_record_parses_seconds_within_the_bounds():
    for n in (1, 5, 30):
        cmd = parse_line(f"record {n}", width=640, height=480)
        assert isinstance(cmd, Command) and cmd.args == {"seconds": n}
        assert format_command(cmd) == f"record {n}"
    for line in ("record 0", "record 31", "record -3", "record abc", "record 5 6", "record"):
        assert isinstance(parse_line(line, width=640, height=480), Rejected), line
    aliased = parse_line("screenrecord 10", width=640, height=480)
    assert isinstance(aliased, Command) and aliased.verb == "record"


def test_snap_region_converts_from_the_grid_exactly_like_drag():
    # The region is written in the same space as click/drag: on the 0-1000
    # grid the corners become frame pixels with the same numbers a drag gets.
    snap = parse_all("snap 100 200 300 400", width=1280, height=720, space="norm1000")[0]
    drag = parse_all("drag 100 200 300 400", width=1280, height=720, space="norm1000")[0]
    assert snap.args == drag.args == {"x1": 128, "y1": 144, "x2": 384, "y2": 288}
    assert snap.raw == "snap 128 144 384 288" and snap.source == "snap 100 200 300 400"
    # Bare snap carries no coordinates: the grid leaves it alone.
    bare = parse_all("snap", width=1280, height=720, space="norm1000")[0]
    assert bare.args == {"region": None} and bare.raw == "snap"


# ------------------------------------------------------- coordinate mapping


def test_snap_geometry_is_clicks_mapping_on_an_offset_monitor():
    # The display sits at x=1920 in global space (a second monitor) and the
    # shot is half the display's logical size: click maps a pixel with
    # origin + (pixel + 0.5) * (logical / shot). The region takes the same
    # map to its edges, so it covers every aimed pixel on that monitor.
    frame = _frame(640, 360, DisplayGeometry(display_id=2, x=1920.0, y=540.0,
                                             width_pt=1280.0, height_pt=720.0, scale=1.0))
    mapping = Mapping.for_frame(frame)
    x1, y1, x2, y2 = 100, 50, 199, 149
    gx, gy, gw, gh = capture_tools.region_geometry(mapping, x1, y1, x2, y2)
    assert (gx, gy, gw, gh) == (2120, 640, 200, 200)  # origin + edge * 2.0
    for x, y in ((x1, y1), (x2, y2), (150, 100)):
        px, py = mapping.to_global(x, y)  # click's exact mapping
        assert gx <= px < gx + gw and gy <= py < gy + gh
    # The region's global centre is click's mapping of its centre pixel.
    cx, cy = mapping.to_global((x1 + x2) / 2, (y1 + y2) / 2)
    assert (gx + gw / 2, gy + gh / 2) == (cx, cy)


def test_snap_geometry_is_clicks_mapping_on_a_scaled_monitor_with_negative_origin():
    # A scaled display (1.5) whose global origin is negative: the same rule
    # must hold, offsets included.
    frame = _frame(640, 360, DisplayGeometry(display_id=3, x=-320.0, y=0.0,
                                             width_pt=1600.0, height_pt=900.0, scale=1.5))
    mapping = Mapping.for_frame(frame)
    gx, gy, gw, gh = capture_tools.region_geometry(mapping, 0, 0, 639, 359)
    assert (gx, gy, gw, gh) == (-320, 0, 1600, 900)  # the whole display
    cx, cy = mapping.to_global(319.5, 179.5)
    assert (gx + gw / 2, gy + gh / 2) == (cx, cy)


# ------------------------------------------------------------ the subprocess


def test_snap_runs_grim_on_the_geometry_then_wl_copy_the_bytes(tmp_path, monkeypatch):
    monkeypatch.setenv("HOME", str(tmp_path))
    calls = []
    _snap_runner(monkeypatch, calls)
    frame = _frame()  # no display: the shot is 1:1 with logical pixels
    res = capture_tools.snap(frame, (10, 20, 100, 200), runner=capture_tools._default_run)
    grim_argv, _, grim_capture = calls[0]
    assert grim_argv[:2] == ["grim", "-g"]
    assert grim_argv[2] == "10,20 91x181"  # both edges inclusive: 91 x 181 px
    assert grim_argv[3] == res.path
    assert grim_capture  # grim's stderr is the failure detail: captured
    assert res.path.startswith(str(tmp_path / "Pictures" / "Freefall" / "snap-"))
    assert res.path.endswith(".png") and Path(res.path).read_bytes() == PNG
    wl_argv, wl_input, wl_capture = calls[1]
    assert wl_argv == ["wl-copy", "--type", "image/png"]
    assert wl_input == PNG  # the clipboard gets the very bytes on disk
    assert not wl_capture  # wl-copy's daemon would hang captured pipes
    assert res.clipboard


def test_bare_snap_captures_the_whole_display(tmp_path, monkeypatch):
    monkeypatch.setenv("HOME", str(tmp_path))
    calls = []
    _snap_runner(monkeypatch, calls)
    frame = _frame(640, 360, DisplayGeometry(display_id=2, x=1920.0, y=540.0,
                                             width_pt=1280.0, height_pt=720.0, scale=1.0))
    res = capture_tools.snap(frame, None, runner=capture_tools._default_run)
    assert calls[0][0][2] == "1920,540 1280x720"  # the monitor's logical box
    assert res.clipboard and Path(res.path).exists()


def test_snap_survives_a_missing_clipboard_and_reports_a_missing_grim(tmp_path, monkeypatch):
    monkeypatch.setenv("HOME", str(tmp_path))
    calls = []
    _snap_runner(monkeypatch, calls, wl_rc=1)
    res = capture_tools.snap(_frame(), (0, 0, 9, 9), runner=capture_tools._default_run)
    assert not res.clipboard and Path(res.path).exists()  # the file is the result
    calls2 = []
    _snap_runner(monkeypatch, calls2, grim_missing=True)
    with pytest.raises(capture_tools.CaptureError, match="grim not found"):
        capture_tools.snap(_frame(), None, runner=capture_tools._default_run)
    calls3 = []
    _snap_runner(monkeypatch, calls3, grim_rc=1)
    with pytest.raises(capture_tools.CaptureError, match="grim failed: unable to capture"):
        capture_tools.snap(_frame(), None, runner=capture_tools._default_run)


def test_the_default_runner_gives_wl_copy_no_pipes_to_wait_on(monkeypatch):
    # The bug a real run found: wl-copy forks a daemon that keeps serving the
    # clipboard and inherits the pipes, so capture_output=True never sees EOF
    # and the call hangs until the timeout. The default runner must give it
    # DEVNULL pipes (only stdin stays a pipe) and capture for everyone else.
    seen: list[tuple[list, dict]] = []

    def fake_run(argv, **kwargs):
        seen.append((argv, kwargs))
        return _Proc()

    monkeypatch.setattr(subprocess, "run", fake_run)
    capture_tools._default_run(["grim", "-g", "0,0 1x1"], timeout=10)
    capture_tools._default_run(["wl-copy", "--type", "image/png"], input=PNG,
                               timeout=10, capture=False)
    grim_argv, grim_kwargs = seen[0]
    wl_argv, wl_kwargs = seen[1]
    assert grim_argv == ["grim", "-g", "0,0 1x1"]
    assert grim_kwargs == {"input": None, "capture_output": True, "timeout": 10}
    assert wl_argv == ["wl-copy", "--type", "image/png"]
    assert wl_kwargs == {"input": PNG, "stdout": subprocess.DEVNULL,
                         "stderr": subprocess.DEVNULL, "timeout": 10}
    assert "capture_output" not in wl_kwargs  # the pipes that hung the run are gone


def test_record_runs_gpu_screen_recorder_with_the_omarchy_flags(tmp_path, monkeypatch):
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setattr(capture_tools.shutil, "which",
                        lambda name: "/usr/bin/gpu-screen-recorder" if name == "gpu-screen-recorder" else None)
    _monitors_runner(monkeypatch)
    procs: list = []
    _fake_popen(monkeypatch, procs)
    frame = _frame(display=DisplayGeometry(display_id=1, x=0.0, y=0.0,
                                           width_pt=1920.0, height_pt=1080.0, scale=1.0))
    slept: list = []
    res = capture_tools.record(frame, 3, sleep=slept.append)
    argv = procs[0].argv
    assert argv == ["/usr/bin/gpu-screen-recorder", "-w", "DP-1", "-s", "1920x1080",
                    "-k", "auto", "-f", "60", "-fm", "cfr", "-fallback-cpu-encoding", "yes",
                    "-o", res.path]  # monitor capture, no audio: the omarchy flags
    # The recorder is chatty: its pipes go to DEVNULL instead of flooding
    # Freefall's log.
    assert procs[0].kwargs == {"stdout": subprocess.DEVNULL, "stderr": subprocess.DEVNULL}
    assert len(slept) == 36  # 3 s + RECORD_WARMUP_S in 0.1 s ticks before the SIGINT
    assert procs[0].signals == [signal.SIGINT]  # the signal the recorder saves on
    assert res.path.startswith(str(tmp_path / "Videos" / "Freefall" / "rec-"))
    assert res.path.endswith(".mp4") and not res.stopped_early


def test_record_falls_back_to_wf_recorder_when_that_is_the_one_installed(tmp_path, monkeypatch):
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setattr(capture_tools.shutil, "which",
                        lambda name: "/usr/bin/wf-recorder" if name == "wf-recorder" else None)
    _monitors_runner(monkeypatch)
    procs: list = []
    _fake_popen(monkeypatch, procs)
    res = capture_tools.record(_frame(), 1, sleep=lambda s: None)
    assert procs[0].argv == ["/usr/bin/wf-recorder", "-o", "DP-1", "-D", "-r", "60",
                             "-R", "48000", "-f", res.path]
    assert procs[0].signals == [signal.SIGINT]


def test_the_countdown_starts_after_the_recorder_warms_up(tmp_path, monkeypatch):
    # A real `record 2` produced a 1.55 s video: gpu-screen-recorder needs
    # ~0.5 s to start capturing, so the wait before the SIGINT adds
    # RECORD_WARMUP_S on top of the requested seconds. The kill switch is
    # polled on every tick, warm-up ticks included.
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setattr(capture_tools.shutil, "which",
                        lambda name: "/usr/bin/gpu-screen-recorder" if name == "gpu-screen-recorder" else None)
    _monitors_runner(monkeypatch)
    procs: list = []
    _fake_popen(monkeypatch, procs)
    slept: list = []
    polls = 0

    def stopping():
        nonlocal polls
        polls += 1
        return False

    res = capture_tools.record(_frame(), 1, sleep=slept.append, stopping=stopping)
    assert len(slept) == 16  # 1 s + RECORD_WARMUP_S in 0.1 s ticks
    assert polls == 16  # every tick checks the kill switch, warm-up included
    assert procs[0].signals == [signal.SIGINT]
    assert not res.stopped_early


def test_record_without_any_recorder_or_valid_seconds_fails_cleanly(tmp_path, monkeypatch):
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setattr(capture_tools.shutil, "which", lambda name: None)
    _monitors_runner(monkeypatch)
    with pytest.raises(capture_tools.CaptureError, match="no screen recorder"):
        capture_tools.record(_frame(), 1, sleep=lambda s: None)
    with pytest.raises(ValueError):
        capture_tools.record(_frame(), 0)
    with pytest.raises(ValueError):
        capture_tools.record(_frame(), 31)


def test_monitor_target_picks_the_frames_monitor_rotation_and_4k_cap():
    _monitors_json = json.dumps(MONITORS).encode()

    def run(argv, *, input=None, timeout=None):
        assert argv == ["hyprctl", "monitors", "-j"]
        return _Proc(stdout=_monitors_json)

    # display_id 2 is hyprctl id 1: the offset 1.5-scale monitor, physical px.
    frame = _frame(display=DisplayGeometry(display_id=2, x=1920.0, y=0.0,
                                           width_pt=1706.67, height_pt=960.0, scale=1.5))
    assert capture_tools.monitor_target(frame, runner=run) == ("HDMI-A-1", 2560, 1440)
    # An unknown display falls back to the focused one; a disabled monitor
    # is never chosen.
    ghost = _frame(display=DisplayGeometry(display_id=99, x=0.0, y=0.0,
                                           width_pt=1920.0, height_pt=1080.0, scale=1.0))
    assert capture_tools.monitor_target(ghost, runner=run) == ("DP-1", 1920, 1080)
    # A rotated monitor reports swapped sizes; above 4K the omarchy cap holds
    # the hardware H.264 encoder on a playable codec.
    rotated = json.dumps([dict(MONITORS[0], width=5120, height=2880, transform=1)]).encode()

    def run_rotated(argv, *, input=None, timeout=None):
        return _Proc(stdout=rotated)

    assert capture_tools.monitor_target(_frame(), runner=run_rotated) == ("DP-1", 2160, 3840)


def test_monitor_target_raises_when_hyprctl_cannot_answer():
    def run(argv, *, input=None, timeout=None):
        raise FileNotFoundError(2, "No such file or directory")

    with pytest.raises(capture_tools.CaptureError, match="hyprctl not found"):
        capture_tools.monitor_target(_frame(), runner=run)

    def run_bad(argv, *, input=None, timeout=None):
        return _Proc(stderr=b"bad request", returncode=1)

    with pytest.raises(capture_tools.CaptureError, match="hyprctl failed: bad request"):
        capture_tools.monitor_target(_frame(), runner=run_bad)


def test_a_hung_tool_becomes_capture_error_never_a_crash(tmp_path, monkeypatch):
    monkeypatch.setenv("HOME", str(tmp_path))

    def hung(argv, *, input=None, timeout=None, capture=True):
        raise subprocess.TimeoutExpired(argv, timeout or 0)

    # A hung grim is a failed snap ...
    with pytest.raises(capture_tools.CaptureError, match="grim hung"):
        capture_tools.snap(_frame(), None, runner=hung)
    # ... and so is a hung hyprctl inside record's monitor lookup: the brain
    # turns CaptureError into feedback, so a hung tool can never crash the run.
    with pytest.raises(capture_tools.CaptureError, match="hyprctl hung"):
        capture_tools.monitor_target(_frame(), runner=hung)
    # wl-copy is best-effort by design (the saved file is the result): a hang
    # there degrades to "no clipboard" instead of failing the whole snap.
    def hung_after_grim(argv, *, input=None, timeout=None, capture=True):
        if argv[0] == "grim":
            Path(argv[-1]).write_bytes(PNG)
            return _Proc()
        assert argv[0] == "wl-copy", f"unexpected command {argv}"
        raise subprocess.TimeoutExpired(argv, timeout or 0)

    res = capture_tools.snap(_frame(), None, runner=hung_after_grim)
    assert not res.clipboard and Path(res.path).exists()


def test_a_tool_that_cannot_even_start_is_capture_error(tmp_path, monkeypatch):
    monkeypatch.setenv("HOME", str(tmp_path))

    def os_error(argv, **kwargs):
        # A plain OSError (no errno: the constructor would map it to a
        # subclass like FileNotFoundError and take the "not found" branch).
        raise OSError("the tool could not be spawned")

    with pytest.raises(capture_tools.CaptureError, match="grim could not run"):
        capture_tools.snap(_frame(), None, runner=os_error)
    with pytest.raises(capture_tools.CaptureError, match="hyprctl could not run"):
        capture_tools.monitor_target(_frame(), runner=os_error)
    # The recorder itself: a start that fails (it vanished between `which`
    # and the spawn) is feedback, not a crash of the run.
    monkeypatch.setattr(capture_tools.shutil, "which",
                        lambda name: "/usr/bin/gpu-screen-recorder" if name == "gpu-screen-recorder" else None)
    _monitors_runner(monkeypatch)

    def dead_popen(argv, **kwargs):
        raise FileNotFoundError(2, "No such file or directory")

    with pytest.raises(capture_tools.CaptureError, match="recorder could not start"):
        capture_tools.record(_frame(), 1, popen=dead_popen, sleep=lambda s: None)


# ------------------------------------------------------------ brain dispatch


def build(script='done "x"\n', **cfg):
    """A brain for one direct _dispatch call (the test_find_snap.py pattern):
    dry-run by default, printed lines, feedback and log events captured."""
    clock = SessionClock()
    ring = FrameRing()
    frame = Frame(b"\xff\xd8jpeg", 640, 480, clock.now())
    ring.push(frame)
    ks = KillSwitch()
    decider = FakeDecider({"risk": 0, "step_done": 0.9})
    printed: list[str] = []
    events: list = []
    brain = Brain(
        provider=FakeProvider(script=script, chunk=5),
        decider=decider,
        ring=ring,
        executor=Executor(DryRunBackend(), clock, ks),
        gate=SafetyGate(decider),
        clock=clock,
        killswitch=ks,
        config=BrainConfig(**{"max_turns": 4, **cfg}),
        printer=printed.append,
    )
    brain.task = "test task"
    brain._log = lambda type_, **fields: events.append((type_, fields))
    return brain, frame, printed, events, ks


def dispatch(brain, line, frame=None, turn=1):
    cmd = parse_line(line, width=640, height=480)
    assert isinstance(cmd, Command), f"test line did not parse: {line}"
    frame = frame or brain.ring.newest()
    t = ActionTiming(turn=turn, index=1, command=cmd.raw, frame_t=frame.t)
    asyncio.run(brain._dispatch(cmd, t, frame))
    return cmd


def _never(monkeypatch, name):
    """A capture tool that would fail the test if the brain ran it."""

    def boom(*args, **kwargs):
        raise AssertionError(f"{name} must not run here")

    monkeypatch.setattr(capture_tools, name, boom)


def test_dry_run_names_what_would_run_and_touches_no_tool(monkeypatch):
    brain, frame, printed, events, _ = build()  # dry_run is the default
    _never(monkeypatch, "snap")
    _never(monkeypatch, "record")
    dispatch(brain, "snap 10 20 100 200")
    dispatch(brain, "record 3")
    assert any("dry-run snap" in p for p in printed)
    assert any("dry-run record" in p and "3 s" in p for p in printed)
    line = brain.feedback[-2]
    assert line.startswith("snap (dry-run): would save ") and "snap-" in line and ".png" in line
    assert brain.feedback[-1].startswith("record (dry-run): would record 3 s to ")
    assert "rec-" in brain.feedback[-1] and ".mp4" in brain.feedback[-1]
    assert brain.confirmed[-2].endswith("(dry-run)") and brain.confirmed[-1].endswith("(dry-run)")
    assert brain.timings[-2].extra["verdict"] == "allow" and brain.timings[-1].extra["verdict"] == "allow"
    assert [t for t, _ in events] == ["capture_dry_run", "capture_dry_run"]


def test_other_platforms_are_refused_without_a_crash(monkeypatch):
    monkeypatch.setattr(sys, "platform", "darwin")
    _never(monkeypatch, "snap")
    _never(monkeypatch, "record")
    brain, frame, printed, events, _ = build(dry_run=False)
    dispatch(brain, "snap 10 20 100 200")
    dispatch(brain, "record 3")
    for line in brain.feedback:
        assert "not available on this platform" in line
    assert brain.feedback[-2].startswith("snap is not available")
    assert brain.feedback[-1].startswith("record is not available")
    assert "Linux" in brain.confirmed[-1]
    assert [t for t, _ in events] == ["capture_unavailable", "capture_unavailable"]


def test_live_snap_feedback_names_the_saved_file_and_the_clipboard(tmp_path, monkeypatch):
    monkeypatch.setenv("HOME", str(tmp_path))
    calls = []
    _snap_runner(monkeypatch, calls)
    brain, frame, printed, events, _ = build(dry_run=False)
    dispatch(brain, "snap 10 20 100 200")
    saved = brain.feedback[-1]
    path = str(tmp_path / "Pictures" / "Freefall")
    assert saved.startswith(f"snap saved {path}") and ".png" in saved
    assert "copied to the clipboard: paste with ctrl+v" in saved
    assert "typing its full path in a file dialog" in saved  # the attach tip
    assert brain.confirmed[-1].endswith("(saved)")
    assert [t for t, _ in events] == ["capture"]
    # The region reached grim in click's mapping space (no display: 1:1).
    assert calls[0][0][2] == "10,20 91x181"


def test_live_record_feedback_names_the_file(tmp_path, monkeypatch):
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setattr(capture_tools.shutil, "which",
                        lambda name: "/usr/bin/gpu-screen-recorder" if name == "gpu-screen-recorder" else None)
    _monitors_runner(monkeypatch)
    procs: list = []
    _fake_popen(monkeypatch, procs)
    brain, frame, printed, events, _ = build(dry_run=False)
    dispatch(brain, "record 1")
    assert brain.feedback[-1].startswith(f"record saved {tmp_path / 'Videos' / 'Freefall'}")
    assert brain.feedback[-1].endswith("(1 s)")
    assert procs[0].signals == [signal.SIGINT]
    assert brain.confirmed[-1].endswith("(saved)")


def test_the_kill_switch_ends_a_recording_early_with_sigint(tmp_path, monkeypatch):
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setattr(capture_tools.shutil, "which",
                        lambda name: "/usr/bin/gpu-screen-recorder" if name == "gpu-screen-recorder" else None)
    _monitors_runner(monkeypatch)
    procs: list = []
    _fake_popen(monkeypatch, procs)
    brain, frame, printed, events, ks = build(dry_run=False)
    # The stop lands a couple of ticks into the recording: the brain's own
    # check ends the wait and the recorder still gets the SIGINT that makes
    # it save what it has.
    calls = 0

    def stopping():
        nonlocal calls
        calls += 1
        if calls >= 4:
            ks.trigger("test stop")
            return True
        return False

    brain._stopping = stopping
    dispatch(brain, "record 5")
    assert len(procs) == 1
    assert procs[0].signals == [signal.SIGINT]  # stopped early, saved properly
    assert brain.feedback[-1].startswith(f"record saved {tmp_path / 'Videos' / 'Freefall'}")
    assert brain.feedback[-1].endswith("(stopped early)")
    assert brain.confirmed[-1].endswith("(stopped early)")


def test_a_failed_capture_is_feedback_never_a_kill(tmp_path, monkeypatch):
    monkeypatch.setenv("HOME", str(tmp_path))
    calls = []
    _snap_runner(monkeypatch, calls, grim_rc=1)
    brain, frame, printed, events, _ = build(dry_run=False)
    dispatch(brain, "snap 10 20 100 200")
    assert brain.feedback[-1] == "snap 10 20 100 200 failed: grim failed: unable to capture"
    assert brain.confirmed[-1].endswith("(capture failed)")
    # No error in the timing: the server path must not kill the run over a
    # missing tool (the same split find uses for "find unavailable").
    timing = brain.timings[-1]
    assert timing.extra["verdict"] == "allow" and "error" not in timing.extra
    assert [t for t, _ in events] == ["capture_failed"]


# ------------------------------------------------------------------ prompts


def test_the_linux_prompt_documents_snap_and_record_with_the_attach_tip(monkeypatch):
    monkeypatch.setattr(sys, "platform", "linux")
    monkeypatch.delenv("HYPRLAND_INSTANCE_SIGNATURE", raising=False)
    prompt = system_prompt()
    assert "snap X1 Y1 X2 Y2" in prompt
    assert "record N" in prompt
    assert "ctrl+L, type the path, press return" in prompt  # the file-dialog tip
    monkeypatch.setattr(sys, "platform", "darwin")
    mac = system_prompt()
    assert "snap X1" not in mac and "record N" not in mac
