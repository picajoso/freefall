"""The subprocess side of `snap` and `record`: stills and screen recordings.

Linux (Wayland) only; brain/loop.py gates the platform before calling in.
A region written in frame pixels is mapped to the compositor's logical space
with the SAME linear map click uses (act.mapping.Mapping: origin plus pixel
times logical-per-shot-pixel), taken to the region's edges instead of a
pixel's centre, so a saved PNG covers exactly what the model aimed at on
any monitor at any scale. Every subprocess call goes through an injectable
runner/popen, so the offline tests never spawn a real tool.

- `snap`: grim writes the PNG to ~/Pictures/Freefall, wl-copy puts the same
  bytes on the Wayland clipboard. wl-copy's output is not captured: its
  clipboard daemon inherits the pipes and would hang the call (see
  _default_run's `capture` flag).
- `record`: gpu-screen-recorder with the flags omarchy's own
  omarchy-capture-screenrecording uses (monitor capture, no audio);
  wf-recorder (CPU encoded) only when that is the one installed. The
  recorder is SIGINT'd when the time is up — SIGINT is what makes it save
  the video properly (the omarchy script says so in its own comment) — and
  a stop that lands mid-recording ends it the same way.
"""
from __future__ import annotations

import json
import shutil
import signal
import subprocess
import time
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

from ..commands import MAX_RECORD_SECONDS
from ..types import Frame
from .mapping import Mapping

# How long a still may take, and how much extra a recording may take to
# finalize after the SIGINT (the omarchy script allows ~5 s before KILL;
# a bigger margin covers a slow disk without hanging the run forever).
SNAP_TIMEOUT_S = 10
FINALIZE_TIMEOUT_S = 10

# gpu-screen-recorder needs ~0.5 s to start capturing — a real `record 2`
# produced a 1.55 s video when the countdown started at the Popen — so the
# wait before the SIGINT adds this warm-up on top of the requested seconds.
RECORD_WARMUP_S = 0.6

# The recorder records the monitor the frame came from. gpu-screen-recorder
# wants the output size in physical pixels; above 4K the hardware H.264
# encoder would switch to a codec many players cannot read, so the omarchy
# script caps it there and this does the same.
_MAX_RECORD_W, _MAX_RECORD_H = 3840, 2160

# One recording waits in small steps: each step re-checks the kill switch,
# so a stop ends the recording within a tick instead of after the full time.
_TICK_S = 0.1


class CaptureError(RuntimeError):
    """A capture tool is missing or failed: the caller turns it into feedback."""


@dataclass
class SnapResult:
    path: str
    clipboard: bool = False  # the PNG also reached the Wayland clipboard


@dataclass
class RecordResult:
    path: str
    stopped_early: bool = False  # the kill switch ended it before the time


def _stamp() -> str:
    return datetime.now().strftime("%Y%m%d-%H%M%S")


def snap_path(now: datetime | None = None) -> str:
    """Where a snap would be saved (dry-run names it before anything runs)."""
    return str(Path.home() / "Pictures" / "Freefall" / f"snap-{(now or datetime.now()).strftime('%Y%m%d-%H%M%S')}.png")


def record_path(now: datetime | None = None) -> str:
    """Where a recording would be saved (dry-run names it before it runs)."""
    return str(Path.home() / "Videos" / "Freefall" / f"rec-{(now or datetime.now()).strftime('%Y%m%d-%H%M%S')}.mp4")


def _default_run(argv: list[str], *, input: bytes | None = None, timeout: float | None = None,
                 capture: bool = True):
    """Run one capture tool and wait for it to finish.

    `capture` reads the tool's stdout/stderr into pipes: grim's stderr is
    the failure detail the brain feeds back. wl-copy is the one exception —
    it forks a background daemon that keeps serving the clipboard and
    inherits the pipes, so captured output never sees EOF and the call hangs
    until the timeout (a real run proved it). For wl-copy the pipes go to
    DEVNULL and only stdin stays a pipe: the daemon keeps the clipboard
    alive, nobody here needs its output."""
    if capture:
        return subprocess.run(argv, input=input, capture_output=True, timeout=timeout)
    return subprocess.run(argv, input=input, stdout=subprocess.DEVNULL,
                          stderr=subprocess.DEVNULL, timeout=timeout)


def region_geometry(mapping: Mapping, x1: int, y1: int, x2: int, y2: int) -> tuple[int, int, int, int]:
    """grim -g geometry (x, y, w, h in the compositor's logical pixels) for a
    region in frame pixels.

    Mapping.to_global maps a pixel to the centre of its logical rectangle:
    origin + (pixel + 0.5) * (logical size / shot size). This takes the same
    map to the region's EDGES — origin + edge * the same ratio — so every
    aimed pixel's centre lands inside the capture, on any monitor (the
    origin carries a negative offset too) at any scale."""
    sx = mapping.width_pt / mapping.shot_w
    sy = mapping.height_pt / mapping.shot_h
    lo_x, hi_x = min(x1, x2), max(x1, x2)
    lo_y, hi_y = min(y1, y2), max(y1, y2)
    gx = mapping.origin_x + lo_x * sx
    gy = mapping.origin_y + lo_y * sy
    gw = (hi_x - lo_x + 1) * sx
    gh = (hi_y - lo_y + 1) * sy
    return int(round(gx)), int(round(gy)), max(1, int(round(gw))), max(1, int(round(gh)))


def snap(frame: Frame, region: tuple[int, int, int, int] | None = None, *, runner=None) -> SnapResult:
    """Save a PNG of `region` (frame pixels; None = the whole display) with
    grim and copy it to the clipboard with wl-copy. Raises CaptureError when
    a tool is missing or fails; a wl-copy failure still leaves the file."""
    run = runner or _default_run
    mapping = Mapping.for_frame(frame)
    if region is None:
        geo = region_geometry(mapping, 0, 0, frame.width - 1, frame.height - 1)
    else:
        geo = region_geometry(mapping, *region)
    geom = f"{geo[0]},{geo[1]} {geo[2]}x{geo[3]}"
    directory = Path.home() / "Pictures" / "Freefall"
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / f"snap-{_stamp()}.png"
    try:
        proc = run(["grim", "-g", geom, str(path)], timeout=SNAP_TIMEOUT_S)
    except FileNotFoundError as exc:
        raise CaptureError("grim not found: install grim (the Wayland screenshot tool)") from exc
    except subprocess.TimeoutExpired as exc:
        raise CaptureError(f"grim hung: no screenshot within {SNAP_TIMEOUT_S} s") from exc
    except OSError as exc:
        raise CaptureError(f"grim could not run: {exc}") from exc
    if proc.returncode != 0:
        detail = _detail(proc)
        raise CaptureError(f"grim failed: {detail}")
    clipboard = False
    try:
        # capture=False: wl-copy's clipboard daemon would inherit captured
        # pipes and hang the call (see _default_run). Its output is not read.
        cp = run(["wl-copy", "--type", "image/png"], input=path.read_bytes(),
                 timeout=SNAP_TIMEOUT_S, capture=False)
    except (OSError, subprocess.TimeoutExpired):
        # Missing, broken, or hung clipboard tool: best-effort by design, so
        # the saved file is still the result and the brain reports the copy
        # failed. (FileNotFoundError is an OSError; wl-copy hanging would
        # otherwise crash the run instead of feeding back.)
        cp = None
    if cp is not None and cp.returncode == 0:
        clipboard = True
    return SnapResult(path=str(path), clipboard=clipboard)


def _detail(proc) -> str:
    """The tool's own words when it failed, else its exit code."""
    stderr = getattr(proc, "stderr", None) or b""
    if isinstance(stderr, bytes):
        stderr = stderr.decode(errors="replace")
    return stderr.strip() or f"exit {proc.returncode}"


def monitor_target(frame: Frame, *, runner=None) -> tuple[str, int, int]:
    """(output name, width, height in physical pixels) of the monitor the
    frame comes from, from `hyprctl monitors -j`: the monitor whose id is
    frame.display - 1, else the focused one. Raises CaptureError when
    hyprctl cannot answer (a recording needs a running Hyprland session)."""
    run = runner or _default_run
    try:
        proc = run(["hyprctl", "monitors", "-j"], timeout=5)
    except FileNotFoundError as exc:
        raise CaptureError("hyprctl not found: record needs a running Hyprland session") from exc
    except subprocess.TimeoutExpired as exc:
        raise CaptureError("hyprctl hung: no monitor list within 5 s") from exc
    except OSError as exc:
        raise CaptureError(f"hyprctl could not run: {exc}") from exc
    if proc.returncode != 0:
        raise CaptureError(f"hyprctl failed: {_detail(proc)}")
    monitors = json.loads(proc.stdout)
    wanted = frame.display.display_id - 1 if frame.display is not None else None
    chosen = None
    for m in monitors:
        if m.get("disabled"):
            continue
        if wanted is not None and int(m.get("id", -2)) == wanted:
            chosen = m
            break
    if chosen is None:
        chosen = next((m for m in monitors if m.get("focused") and not m.get("disabled")), None)
    if chosen is None or not chosen.get("name"):
        raise CaptureError("hyprctl lists no monitor to record")
    width, height = int(chosen["width"]), int(chosen["height"])
    if int(chosen.get("transform") or 0) % 2 == 1:
        width, height = height, width  # a rotated monitor reports swapped sizes
    if height > width:
        if width > 2160 or height > 3840:
            width, height = 2160, 3840
    elif width > _MAX_RECORD_W or height > _MAX_RECORD_H:
        width, height = _MAX_RECORD_W, _MAX_RECORD_H
    return str(chosen["name"]), width, height


def record(frame: Frame, seconds: int, *, runner=None, popen=None, stopping=None,
           sleep=time.sleep) -> RecordResult:
    """Record the frame's monitor for `seconds` (1-30) to
    ~/Videos/Freefall and block until the recorder has finalized the file.

    gpu-screen-recorder when installed (the omarchy flags: monitor capture,
    no audio), wf-recorder otherwise. The wait before the SIGINT adds
    RECORD_WARMUP_S on top of `seconds`: the recorder needs ~0.5 s to start
    capturing. The recorder is SIGINT'd when the time is up — that is the
    signal it saves the video on — and `stopping` (the brain's kill-switch
    check) is polled every tick, so a stop ends the recording early the same
    way. Raises CaptureError when no recorder is installed, the monitor
    cannot be found, or the file never appears."""
    if not 1 <= seconds <= MAX_RECORD_SECONDS:
        raise ValueError(f"record must be 1-{MAX_RECORD_SECONDS} seconds, got {seconds}")
    run = runner or _default_run
    directory = Path.home() / "Videos" / "Freefall"
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / f"rec-{_stamp()}.mp4"
    name, width, height = monitor_target(frame, runner=run)
    if shutil.which("gpu-screen-recorder"):
        argv = [shutil.which("gpu-screen-recorder"), "-w", name, "-s", f"{width}x{height}",
                "-k", "auto", "-f", "60", "-fm", "cfr", "-fallback-cpu-encoding", "yes",
                "-o", str(path)]
    elif shutil.which("wf-recorder"):
        # CPU encoded, every frame captured (-D: wf-recorder reads a stop
        # signal only when a frame arrives, so a still screen would never
        # exit without it). No audio flags: a recording has no sound here.
        argv = [shutil.which("wf-recorder"), "-o", name, "-D", "-r", "60", "-R", "48000",
                "-f", str(path)]
    else:
        raise CaptureError("no screen recorder installed: need gpu-screen-recorder (or wf-recorder)")
    start = popen or subprocess.Popen
    try:
        # The recorder is chatty (frame counts, encoder stats) and would
        # flood Freefall's log, so both pipes go to DEVNULL: the video file
        # it writes is all anyone needs from it. A start that fails (the
        # recorder vanished between `which` and the spawn) is feedback, not
        # a crash of the run.
        proc = start(argv, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    except OSError as exc:
        raise CaptureError(f"the recorder could not start: {exc}") from exc
    stopped_early = False
    waited = 0.0
    # The countdown starts only once the recorder has had time to start
    # capturing (RECORD_WARMUP_S), and the kill switch is polled throughout.
    target = seconds + RECORD_WARMUP_S
    while waited < target:
        if stopping is not None and stopping():
            stopped_early = True
            break
        if proc.poll() is not None:
            break  # the recorder ended on its own (a crash or an early exit)
        sleep(_TICK_S)
        waited += _TICK_S
    if proc.poll() is None:
        try:
            proc.send_signal(signal.SIGINT)
        except (ProcessLookupError, OSError):
            pass  # already gone: the wait below reports what happened
    try:
        rc = proc.wait(timeout=seconds + FINALIZE_TIMEOUT_S)
    except subprocess.TimeoutExpired:
        proc.kill()
        try:
            proc.wait(timeout=5)
        except subprocess.TimeoutExpired:
            pass
        raise CaptureError("the recorder did not finalize the recording in time")
    if not path.exists():
        raise CaptureError(f"the recorder produced no file (exit {rc})")
    return RecordResult(path=str(path), stopped_early=stopped_early)
