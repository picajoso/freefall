"""The late confirmation question, reproduced and measured (Task K, item 1).

The real cause (.session-3.jsonl): the voice confirmer queued its question
behind whatever say_command was already running (Brain._speak awaits the
previous line), so a confirmation was heard seconds late while the answer
window burned. This offline repro shows the queue delay on the record, and
that every run lands in the telemetry as `speech`."""
from __future__ import annotations

import asyncio

from speech_harness import (ANN, Q, FakeClock, FakeTele, SayFake, make_brain,
                            speech_events, spoken, until)


def test_a_queued_question_waits_for_the_queue(monkeypatch):
    """The old shape, reproduced: the question queued behind the
    announcement (prev = the running line) starts only when the queue
    ends — 5 s of the answer window burned before it is even heard."""
    async def main():
        clock, tele = FakeClock(), FakeTele()
        s = SayFake(monkeypatch, clock)
        brain = make_brain(clock, tele)
        announce = asyncio.create_task(brain._speak(ANN, None))
        await until(lambda: spoken(s, ANN), "the announcement never started")
        clock.t = 10.0
        question = asyncio.create_task(brain._speak(Q, announce))  # queued: prev = the announcement
        await asyncio.sleep(0)  # the question task runs: reads the clock (10.0), waits on the queue
        clock.t = 15.0  # 5 s pass while the question waits for the queue
        s.procs[0]._release.set()  # the announcement finally ends
        await until(lambda: len(s.procs) == 2, "the question never started")
        clock.t = 15.05
        s.procs[1]._release.set()  # the question plays its short line
        await asyncio.gather(announce, question)
        return clock, tele, s
    clock, tele, s = asyncio.run(main())
    q_start = spoken(s, Q)[0]["t"]
    assert q_start >= 15.0  # the question starts only AFTER the queue ended
    assert speech_events(tele, Q)[0]["wait_prev_ms"] == 5000  # the delay, on the record


def test_speech_telemetry_fields_and_truncation(monkeypatch):
    """Every spoken line is on the record: text capped at 80 chars, the
    queued/started/ended marks and the two durations."""
    long_q = "x" * 120

    async def main():
        clock, tele = FakeClock(), FakeTele()
        s = SayFake(monkeypatch, clock)
        brain = make_brain(clock, tele)
        task = asyncio.create_task(brain._speak(long_q, None))
        await until(lambda: len(s.procs) == 1, "the line never started")
        clock.t = 3.0
        s.procs[0]._release.set()
        await asyncio.wait_for(task, 2)
        return tele
    tele = asyncio.run(main())
    f = speech_events(tele, long_q[:80])[0]  # the event stores the truncated text
    assert f["text"] == "x" * 80  # never more than 80 chars
    assert {"queued_t", "start_t", "end_t", "wait_prev_ms", "proc_ms"} <= set(f)
    assert f["queued_t"] <= f["start_t"] <= f["end_t"]
    assert f["wait_prev_ms"] == 0  # no prev: nothing to wait for