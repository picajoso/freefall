"""Every mic drop window is on the record (Task K, item 1).

`half_duplex` drops the microphone while Freefall speaks (and for the tail
after). With `tele` given, each window logs `mic_drop` start/end with the
dropped duration: a confirmation answer that was never heard because the
mic was still dropped shows up as a drop window that swallowed it."""
from __future__ import annotations

import asyncio

from freefall.listen import half_duplex


class FakeTele:
    def __init__(self):
        self.events = []

    def event(self, type_, **fields):
        self.events.append((type_, fields))


def run(speaking_script, tail_s=0.3, step=0.1):
    """Feed 6 chunks through half_duplex; `speaking_script[i]` says whether
    Freefall spoke while chunk i arrived. The clock advances `step` per
    chunk. Returns (chunks that passed, tele events)."""
    passed = []
    tele = FakeTele()
    t = 0.0
    idx = 0

    def clock():
        nonlocal t
        now = t
        t += step
        return now

    async def source():
        nonlocal idx
        for i in range(6):
            idx = i  # gated() polls speaking() after the source yields
            yield (b"pcm" + bytes([i]), 16000)

    async def main():
        gated = half_duplex(source(), lambda: speaking_script[idx],
                            tail_s=tail_s, clock=clock, tele=tele)
        async for pcm, _rate in gated:
            passed.append(pcm)

    asyncio.run(main())
    return passed, tele.events


def test_every_drop_window_logs_start_and_end():
    # chunk 0 passes; chunks 1-2 dropped (speaking); chunk 3 in the tail
    # (still dropped); chunks 4-5 pass (tail over).
    script = [False, True, True, False, False, False]
    passed, events = run(script, tail_s=0.15)
    assert passed == [b"pcm\x00", b"pcm\x04", b"pcm\x05"]
    drops = [f for t, f in events if t == "mic_drop"]
    assert [f["phase"] for f in drops] == ["start", "end"]
    assert drops[1]["t"] > drops[0]["t"]
    assert drops[1]["dropped_ms"] > 0  # the whole window is measured


def test_a_silent_session_logs_no_mic_drop():
    passed, events = run([False] * 6)
    assert len(passed) == 6
    assert not [f for t, f in events if t == "mic_drop"]


def test_two_speech_bursts_log_two_windows():
    script = [False, True, False, True, False, False]
    passed, events = run(script, tail_s=0.0)
    assert passed == [b"pcm\x00", b"pcm\x02", b"pcm\x04", b"pcm\x05"]
    phases = [f["phase"] for t, f in events if t == "mic_drop"]
    assert phases == ["start", "end", "start", "end"]