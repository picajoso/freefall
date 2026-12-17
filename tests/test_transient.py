"""The snap detector (src/freefall/audio/transient.py) on synthetic PCM:
fully offline, no mic. A synthetic snap is a 5 ms broadband noise burst at
-10 dBFS with a fast decay over a -60 dBFS noise floor (the task's recipe);
every threshold is a documented dataclass field, so the tests also check the
defaults the README tells the user to tune."""
from __future__ import annotations

import array
import math
import random

from freefall.audio.transient import SOUND_EVENT, TransientSnapDetector

RATE = 16000
FRAME = RATE * 5 // 1000  # the detector's analysis frame: 80 samples


def _amp(dbfs: float) -> float:
    """Peak amplitude of a signal at a dBFS level."""
    return 32768.0 * (10 ** (dbfs / 20.0))


def _floor(seconds: float, dbfs: float = -60.0, rng=random.Random(1)) -> list[float]:
    """A noise floor at `dbfs` (the room tone a snap must jump out of)."""
    a = _amp(dbfs)
    return [rng.uniform(-a, a) for _ in range(int(RATE * seconds))]


def _tone(seconds: float, dbfs: float = -10.0, freq: float = 220.0) -> list[float]:
    """A sustained voice-like tone: low ZCR and no decay."""
    a = _amp(dbfs)
    return [a * math.sin(2 * math.pi * freq * i / RATE) for i in range(int(RATE * seconds))]


def _snap(dbfs: float = -10.0, rng=random.Random(7)) -> list[float]:
    """A synthetic finger snap: a 5 ms broadband noise burst at `dbfs` with a
    fast exponential decay over 10 ms down to the -60 dBFS floor."""
    a = _amp(dbfs)
    burst = [rng.uniform(-a, a) for _ in range(FRAME)]  # 5 ms
    tail_n = int(RATE * 0.010)  # 10 ms decay tail
    a0, a1 = a, _amp(-60.0)
    tail = [rng.uniform(-a0 * (a1 / a0) ** (i / tail_n), a0 * (a1 / a0) ** (i / tail_n))
            for i in range(tail_n)]
    return burst + tail


def _pcm(*parts: list[float]) -> bytes:
    return array.array("h", (max(-32768, min(32767, int(s))) for part in parts for s in part)).tobytes()


def _collect(det: TransientSnapDetector, pcm: bytes, chunk_samples: int = 400) -> list:
    """Feed the whole stream in chunks (like a real mic) and gather events."""
    events = []
    for i in range(0, len(pcm), chunk_samples * 2):
        events.extend(det.feed(pcm[i:i + chunk_samples * 2], RATE))
    return events


def _snap_stream() -> bytes:
    return _pcm(_floor(0.3), _snap(), _floor(0.3))


def test_defaults_match_the_documented_thresholds():
    det = TransientSnapDetector()
    assert det.jump_db == 20.0        # frame RMS above the previous 200 ms median
    assert det.min_dbfs == -30.0      # and at this absolute level or above
    assert det.decay_db == 12.0       # energy falls at least this much...
    assert det.decay_window_s == 0.080  # ...within this long of the onset
    assert det.min_zcr == 0.25        # broadband onset
    assert det.refractory_s == 1.0    # one event per second at most
    assert det.frame_ms == 5 and det.history_s == 0.200


def test_a_synthetic_snap_fires_once():
    det = TransientSnapDetector(sound_rules=lambda: True)
    events = _collect(det, _snap_stream())
    assert len(events) == 1
    ev = events[0]
    assert ev.kind == SOUND_EVENT == "snap"
    assert ev.jump_db >= 20.0    # the measured jump out of the floor
    assert ev.decay_db >= 12.0   # the measured short decay
    assert ev.zcr > 0.25         # the measured broadband onset
    assert 0.25 < ev.t < 0.45    # the snap sits at ~0.3 s of the stream


def test_a_sustained_tone_does_not_fire():
    # Voice-like: low ZCR and no decay within 80 ms.
    det = TransientSnapDetector(sound_rules=lambda: True)
    pcm = _pcm(_floor(0.2), _tone(0.5), _floor(0.2))
    assert _collect(det, pcm) == []


def test_a_sustained_broadband_noise_does_not_fire():
    # High ZCR like a snap, but the energy never falls: not short.
    det = TransientSnapDetector(sound_rules=lambda: True)
    pcm = _pcm(_floor(0.2), _floor(0.5, dbfs=-10.0), _floor(0.2))
    assert _collect(det, pcm) == []


def test_keyboard_like_clicks_below_the_floor_do_not_fire():
    # Clicks that jump and decay like snaps but stay below -30 dBFS.
    det = TransientSnapDetector(sound_rules=lambda: True)
    rng = random.Random(3)
    parts: list[float] = []
    for _ in range(5):
        parts.extend(_floor(0.08, rng=rng))
        parts.extend(_snap(dbfs=-35.0, rng=rng))
    assert _collect(det, _pcm(*[parts])) == []


def test_two_snaps_half_a_second_apart_fire_once():
    # The refractory period (1.0 s): a double snap is one event.
    det = TransientSnapDetector(sound_rules=lambda: True)
    pcm = _pcm(_floor(0.2), _snap(), _floor(0.3), _snap(), _floor(0.2))
    events = _collect(det, pcm)
    assert len(events) == 1


def test_the_detector_is_inactive_without_sound_rules():
    # No sound rule: zero cost, zero false triggers — the same snap stream
    # fires only once the detector is active.
    pcm = _snap_stream()
    inactive = TransientSnapDetector(sound_rules=lambda: False)
    assert _collect(inactive, pcm) == []
    active = TransientSnapDetector(sound_rules=lambda: True)
    assert len(_collect(active, pcm)) == 1


def test_a_snap_inside_voiced_speech_is_skipped():
    # The wiring calls set_speech() while the VAD is active: frames inside
    # speech never fire (the agent's own clap-back is not a snap).
    pcm = _snap_stream()
    speaking = TransientSnapDetector(sound_rules=lambda: True)
    speaking.set_speech(True)
    assert _collect(speaking, pcm) == []
    silent = TransientSnapDetector(sound_rules=lambda: True)
    silent.set_speech(False)
    assert len(_collect(silent, pcm)) == 1


def test_chunk_boundaries_do_not_change_the_detection():
    # The detector buffers partial frames: any chunking sees the same snap.
    pcm = _snap_stream()
    for chunk in (400, 160, 83, 80):
        det = TransientSnapDetector(sound_rules=lambda: True)
        assert len(_collect(det, pcm, chunk_samples=chunk)) == 1, chunk


def test_thresholds_are_tunable():
    # The README tells the user to tune these live: a stricter jump rejects
    # the same snap a default detector accepts.
    pcm = _snap_stream()
    strict = TransientSnapDetector(sound_rules=lambda: True, jump_db=80.0)
    assert _collect(strict, pcm) == []
    default = TransientSnapDetector(sound_rules=lambda: True)
    assert len(_collect(default, pcm)) == 1