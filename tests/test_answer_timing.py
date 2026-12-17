"""The answer timing of a voice confirmation (Task M).

The 5th real session (.session-5.jsonl): the user hears the spoken question
~20 s after it appeared as text (HFP latency on the Bluetooth headset), and
the answer window — counted from when the question finished PLAYING — closed
before the user even heard it. Now: the answer SLOT opens IMMEDIATELY at
confirm_asked (an answer heard while the question is still being spoken
counts — the user reads it in the bar), the window is 30 s (config
listen_answer_timeout_s) after the question finished playing, hard-capped at
60 s from confirm_asked. Offline: the question "plays" in real time
(asyncio.sleep), measured against the wall clock."""
from __future__ import annotations

import asyncio
import time
from types import SimpleNamespace

import pytest

from freefall.commands import parse_line
from freefall.listen_confirm import (AnswerSlot, CONFIRM_MAX_TOTAL_S,
                                     CONFIRM_TIMEOUT_S, VoiceConfirmer,
                                     install_voice_confirm)
from freefall.safety.gate import Verdict
from test_listen import wait_until

CMD = parse_line("press cmd+q")
VERDICT = Verdict("confirm", "quits or closes: cmd+q")


@pytest.fixture(autouse=True)
def _no_window_target(monkeypatch):
    """Offline and deterministic: the question never names a window (hyprctl
    is not part of an offline test), so the timing is purely the window."""
    from freefall.capture import displays_linux

    monkeypatch.setattr(displays_linux, "window_target", lambda point=None: None)


class PlayingBrain:
    """A brain whose FIRST spoken line (the question) takes play_s of real
    time to "play"; records whether the answer slot was already open when
    the question started. The later lines are short."""

    def __init__(self, play_s, slot):
        self.play_s = play_s
        self.slot = slot
        self.spoken: list[str] = []
        self.started = asyncio.Event()
        self.slot_open_when_spoke = None
        self._speech = None
        self._calls = 0
        self.cfg = SimpleNamespace(say_command="piper", dry_run=False)

    async def _speak(self, text, prev):
        if self._calls == 0:
            self.started.set()
            self.slot_open_when_spoke = self.slot.pending
        delay = self.play_s if self._calls == 0 else 0.01
        self._calls += 1
        await asyncio.sleep(delay)
        self.spoken.append(text)


def make(play_s, slot, *, timeout_s=1.0, tail_s=0.0, max_total_s=10.0):
    brain = PlayingBrain(play_s, slot)
    confirmer = VoiceConfirmer(brain=brain, lang="es", slot=slot, timeout_s=timeout_s,
                               tail_s=tail_s, max_total_s=max_total_s)
    return confirmer, brain


def ask(confirmer, brain):
    async def main():
        t0 = time.monotonic()
        task = asyncio.create_task(confirmer(CMD, VERDICT))
        ok = await asyncio.wait_for(task, 10)
        return ok, time.monotonic() - t0

    return asyncio.run(main())


def test_the_defaults_are_30s_after_the_question_and_60s_total():
    # The window is counted from when the question finished playing
    # (listen_answer_timeout_s, 30 s by default); the TOTAL from
    # confirm_asked is capped at 60 s however long the question took.
    assert CONFIRM_TIMEOUT_S == 30.0
    assert CONFIRM_MAX_TOTAL_S == 60.0


def test_the_slot_is_open_while_the_question_plays_and_an_answer_counts():
    # The slot opens at confirm_asked — BEFORE the question starts playing:
    # the user reads the question in the bar and answers mid-question (the
    # mic stays open on headphones). The answer is consumed right away: the
    # confirmer says yes without waiting for the playback to finish and
    # never times out.
    slot = AnswerSlot()
    confirmer, brain = make(1.0, slot)

    async def main():
        t0 = time.monotonic()
        task = asyncio.create_task(confirmer(CMD, VERDICT))
        await wait_until(lambda: brain.started.is_set(), "the question never started playing")
        # the question (1 s of "playback") is mid-speech: answer now
        assert slot.feed("final", "sí"), "the mid-question answer was not consumed"
        ok = await asyncio.wait_for(task, 2)
        return ok, time.monotonic() - t0

    ok, elapsed = asyncio.run(main())
    assert ok is True
    assert elapsed < 0.9  # answered MID-question: never waited for the 1 s playback
    assert brain.slot_open_when_spoke is True  # the slot was open at confirm_asked
    assert not any("Vale" in s for s in brain.spoken)  # no timeout No


def test_the_window_is_counted_from_the_question_end_and_capped():
    # The question takes 0.4 s to play; the uncapped window would be
    # 0.4 + 0.1 (tail) + 0.3 = 0.8 s from confirm_asked. The cap
    # (max_total_s=0.5) wins: No at ~0.5 s, below the uncapped window.
    slot = AnswerSlot()
    confirmer, brain = make(0.4, slot, timeout_s=0.3, tail_s=0.1, max_total_s=0.5)
    ok, elapsed = ask(confirmer, brain)
    assert ok is False
    assert elapsed < 0.75  # capped below the uncapped 0.8 s window
    assert any("Vale, no lo hago." in s for s in brain.spoken)


def test_a_late_question_still_gets_its_full_window():
    # 0.5 s of playback + 0.1 s tail + the full 0.3 s window: the window is
    # counted from when the question ENDED, never shortened by a big cap.
    slot = AnswerSlot()
    confirmer, brain = make(0.5, slot, timeout_s=0.3, tail_s=0.1, max_total_s=10.0)
    ok, elapsed = ask(confirmer, brain)
    assert ok is False
    assert elapsed >= 0.5 + 0.1 + 0.3 - 0.1
    assert any("Vale, no lo hago." in s for s in brain.spoken)


def test_install_voice_confirm_uses_the_answer_timeout():
    # The session's listen_answer_timeout_s reaches the confirmer (the
    # window after the question); without it the 30 s default stands.
    def session():
        return SimpleNamespace(gate=SimpleNamespace(confirm=None), brain=SimpleNamespace(),
                               killswitch=None, tele=None)

    s = session()
    install_voice_confirm(s, None, None, "es", timeout_s=7.5)
    assert s.gate.confirm.timeout_s == 7.5
    s = session()
    install_voice_confirm(s, None, None, "es")
    assert s.gate.confirm.timeout_s == CONFIRM_TIMEOUT_S == 30.0