"""The fix: a confirmation question speaks IMMEDIATELY (Task K, item 1).

The voice confirmer asks its question URGENTLY — it pre-empts whatever
say_command is running or queued (the running process is killed, the queued
task cancelled), so the question is never heard seconds late behind a brief
announcement. An order heard late is an order lost."""
from __future__ import annotations

import asyncio

from freefall.listen_confirm import VoiceConfirmer
from speech_harness import (ANN, Q, FakeClock, FakeTele, SayFake, make_brain,
                            speech_events, spoken, until)


def test_an_urgent_question_preempts_the_queue(monkeypatch):
    """The voice confirmer's urgent question kills the running
    announcement, cancels its task, and starts at once (wait_prev_ms 0)."""
    async def main():
        clock, tele = FakeClock(), FakeTele()
        s = SayFake(monkeypatch, clock)
        brain = make_brain(clock, tele)
        announce = asyncio.create_task(brain._speak(ANN, None))
        brain._speech = announce  # the real wiring: the brain tracks the queue
        await until(lambda: spoken(s, ANN), "the announcement never started")
        clock.t = 10.0
        confirmer = VoiceConfirmer(brain=brain, lang="es")
        task = asyncio.create_task(confirmer._speak(Q, urgent=True))
        await until(lambda: spoken(s, Q), "the question never started")
        assert s.procs[0].returncode == -9  # the announcement's process was killed
        assert announce.cancelled()  # and its task cancelled (the queue is dead)
        clock.t += 0.05
        s.procs[1]._release.set()  # the question plays its short line
        await asyncio.wait_for(task, 2)
        await asyncio.gather(announce, return_exceptions=True)
        return tele, s
    tele, s = asyncio.run(main())
    assert spoken(s, Q)[0]["t"] == 10.0  # the question started IMMEDIATELY
    f = speech_events(tele, Q)[0]
    assert f["wait_prev_ms"] == 0  # it never waited for the queue
    assert f["proc_ms"] == 50


def test_preempt_kills_the_running_say_command(monkeypatch):
    """preempt_speech() kills the running say_command and is on the record."""
    async def main():
        clock, tele = FakeClock(), FakeTele()
        s = SayFake(monkeypatch, clock)
        brain = make_brain(clock, tele)
        announce = asyncio.create_task(brain._speak(ANN, None))
        await until(lambda: spoken(s, ANN), "the announcement never started")
        brain.preempt_speech()
        await asyncio.gather(announce, return_exceptions=True)
        return s, tele
    s, tele = asyncio.run(main())
    assert s.procs[0].returncode == -9
    assert any(t == "speech_preempted" for t, _ in tele.events)