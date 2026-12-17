"""Finger-snap / clap detector for `freefall listen` (task D), pure Python.

A finger snap is a short, loud, BROADBAND transient: its energy jumps out of
the noise floor and falls back within a few tens of milliseconds, and its
spectrum crosses zero very often (a 220 Hz tone does not). The detector runs
in 5 ms frames on the SAME gated chunks the VAD sees (half-duplex already
dropped Freefall's own voice, so the agent never triggers it), and is only
ACTIVE while at least one sound rule exists (`sound_rules`): no rule means
zero cost and zero false triggers.

Every threshold is a documented dataclass field so the user can tune live
(tools/listen/README.md explains how). Detection, per frame:

  onset      frame RMS jumps >= jump_db above the median of the previous
             history_s AND reaches >= min_dbfs, with zero-crossing rate
             > min_zcr (snaps are broadband; voiced speech is not).
  short      the energy must fall >= decay_db within decay_window_s of the
             onset (a sustained tone, voice or music never decays that fast).
  speech     frames inside voiced speech are skipped (the wiring calls
             set_speech() while the VAD is active).
  refractory at most one event per refractory_s (a double snap is one event).

Every detection is returned as a TransientEvent carrying its MEASURED
jump / decay / ZCR, so the session can log and print it for tuning.
"""
from __future__ import annotations

import array
import math
from collections import deque
from dataclasses import dataclass, field
from statistics import median
from typing import Callable, Optional

# The one internal sound event kind (a clap maps onto it).
SOUND_EVENT = "snap"


@dataclass(frozen=True)
class TransientEvent:
    """One detected snap/clap. `t` is seconds since the stream started (the
    first sample fed); jump_db / decay_db / zcr are the MEASURED values of
    the detection, for telemetry and live tuning."""
    kind: str = SOUND_EVENT
    t: float = 0.0
    jump_db: float = 0.0
    decay_db: float = 0.0
    zcr: float = 0.0


@dataclass
class TransientSnapDetector:
    """Feed it the gated mic chunks; it returns TransientEvent("snap")s.

    `sound_rules` is a callable returning True while at least one sound rule
    exists: when it returns False the detector does nothing at all (the
    buffers are reset, so re-arming starts clean). None = always active
    (the unit tests). `set_speech(True)` while the VAD reports voiced speech
    makes the detector skip those frames (a snap is never inside speech)."""
    rate: int = 16000            # samples per second (the chunk's rate wins)
    jump_db: float = 20.0        # onset: frame RMS above the median of the
                                 # previous history_s
    min_dbfs: float = -30.0      # onset: and at this absolute level or above
                                 # (keyboard clicks stay below it)
    decay_db: float = 12.0       # short: energy falls at least this much...
    decay_window_s: float = 0.080  # ...within this long of the onset
    min_zcr: float = 0.25        # broadband: onset zero-crossing rate above
                                 # this (a tone is ~0.03, noise ~0.5)
    refractory_s: float = 1.0    # one event per this long at most
    frame_ms: int = 5            # the analysis frame length
    history_s: float = 0.200     # the median window of the onset jump
    sound_rules: Optional[Callable[[], bool]] = None
    # Internal state (not thresholds).
    _buf: bytearray = field(default_factory=bytearray)
    _hist: deque = field(default_factory=deque)   # (t_end, db) of recent frames
    _pending: Optional[dict] = None              # onset awaiting its decay
    _last_t: Optional[float] = None              # last event (refractory)
    _total: int = 0                              # samples fed so far
    _speech: bool = False                        # VAD active: skip frames

    def set_speech(self, active: bool) -> None:
        """The VAD says voiced speech is happening: skip frames until it
        says otherwise (a snap inside speech is never a snap)."""
        self._speech = bool(active)

    def feed(self, pcm: bytes, rate: int | None = None) -> list[TransientEvent]:
        """One gated chunk: returns the events it completed (usually none).
        Zero cost while no sound rule exists."""
        if self.sound_rules is not None and not self.sound_rules():
            # Inactive: reset so re-arming the detector starts clean, and
            # keep the stream clock moving so event times stay honest.
            self._buf.clear()
            self._hist.clear()
            self._pending = None
            self._last_t = None
            self._total += len(pcm) // 2
            return []
        rate = rate or self.rate
        frame = max(1, self.frame_ms * rate // 1000)  # samples per frame
        self._buf.extend(pcm)
        events: list[TransientEvent] = []
        while len(self._buf) >= frame * 2:
            chunk = bytes(self._buf[: frame * 2])
            del self._buf[: frame * 2]
            ev = self._frame(chunk, rate)
            if ev is not None:
                events.append(ev)
        return events

    # ------------------------------------------------------------------ frames
    def _frame(self, pcm: bytes, rate: int) -> TransientEvent | None:
        s = array.array("h")
        s.frombytes(pcm)
        n = len(s)
        if n == 0:
            return None
        acc = sum(x * x for x in s) / n
        db = 20 * math.log10(math.sqrt(acc) / 32768.0) if acc > 0 else -120.0
        crossings = sum(1 for a, b in zip(s, s[1:]) if (a < 0) != (b < 0))
        zcr = crossings / (n - 1) if n > 1 else 0.0
        self._total += n
        t = self._total / rate  # the frame's end, in stream seconds

        # The onset jump compares the frame against the median of the PREVIOUS
        # history_s (the current frame is not in the window yet).
        prev = [db for (_, db) in self._hist]
        med = median(prev) if prev else -120.0
        self._hist.append((t, db))
        cutoff = t - self.history_s
        while self._hist and self._hist[0][0] < cutoff:
            self._hist.popleft()

        if self._speech:
            # Inside voiced speech: never a snap (the history still moves on).
            self._pending = None
            return None

        if self._pending is not None:
            return self._check_decay(t, db)
        jump = db - med
        if jump >= self.jump_db and db >= self.min_dbfs and zcr > self.min_zcr:
            if self._last_t is not None and t - self._last_t < self.refractory_s:
                return None  # refractory: a second snap too soon is one event
            self._pending = {"t0": t, "db0": db, "zcr": zcr, "jump": jump, "age": 0}
        return None

    def _check_decay(self, t: float, db: float) -> TransientEvent | None:
        """Track the onset candidate through its decay window: the energy must
        fall decay_db below the onset within decay_window_s, or the candidate
        fails (a sustained tone, voice or music never does). The window is
        counted in FRAMES (exact integer math): decay_window_s / frame_ms."""
        p = self._pending
        p["age"] += 1
        window = max(1, int(self.decay_window_s * 1000 / self.frame_ms))
        if db <= p["db0"] - self.decay_db:
            self._pending = None
            if self._last_t is not None and t - self._last_t < self.refractory_s:
                return None  # refractory swallows the whole event
            self._last_t = t
            return TransientEvent(SOUND_EVENT, t=p["t0"], jump_db=p["jump"],
                                  decay_db=p["db0"] - db, zcr=p["zcr"])
        if p["age"] > window:
            self._pending = None  # the window elapsed without the decay
        return None