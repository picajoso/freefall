"""The answer window opens when the question FINISHED playing (Task K, item 2).

The real session (.session-3.jsonl): the 20 s window was counted from
confirm_asked, so a question queued behind an announcement burned its own
window before it was even heard (confirm_asked 72.1 -> timeout 92.1, and the
same window was asked twice). The window now opens when the question ends
(+ the half-duplex tail, the mic stays dropped then), and the TOTAL from
confirm_asked is capped. Offline: a brain whose question takes REAL time to
"play" (asyncio.sleep), measured against the wall clock."""
from __future__ import annotations

import asyncio
import time
from types import SimpleNamespace

import pytest

from freefall.commands import parse_line
from freefall.listen_confirm import AnswerSlot, VoiceConfirmer
from freefall.safety.gate import Verdict


@pytest.fixture(autouse=True)
def _no_window_target(monkeypatch):
    """Offline and deterministic: the question never names a window (hyprctl
    is not part of an offline test), so the closing path resolves no window
    and the timing is purely the answer window."""
    from freefall.capture import displays_linux

    monkeypatch.setattr(displays_linux, "window_target", lambda point=None: None)


class SlowBrain:
    """A brain whose FIRST spoken line (the question) takes `play_s` of real
    time to "play"; the timeout No that follows is short (like a real
    "Vale, no lo hago."), so elapsed time measures the window, not the No."""

    def __init__(self, play_s):
        self.play_s = play_s
        self.spoken: list[str] = []
        self._speech = None
        self._calls = 0
        self.cfg = SimpleNamespace(say_command="piper", dry_run=False)

    async def _speak(self, text, prev):
        delay = self.play_s if self._calls == 0 else 0.01
        self._calls += 1
        await asyncio.sleep(delay)
        self.spoken.append(text)


def make(play_s, *, timeout_s, tail_s, max_total_s):
    brain = SlowBrain(play_s)
    slot = AnswerSlot()
    confirmer = VoiceConfirmer(brain=brain, lang="es", slot=slot, timeout_s=timeout_s,
                               tail_s=tail_s, max_total_s=max_total_s)
    return confirmer, brain


def ask(confirmer, brain):
    cmd = parse_line("press cmd+q")
    verdict = Verdict("confirm", "quits or closes: cmd+q")

    async def main():
        t0 = time.monotonic()
        task = asyncio.create_task(confirmer(cmd, verdict))
        ok = await asyncio.wait_for(task, 10)
        return ok, time.monotonic() - t0

    return asyncio.run(main())


def test_the_window_opens_when_the_question_ends():
    # The question takes 0.5 s to play; timeout_s=0.3, tail_s=0.2. The window
    # opens at question_end+tail and lasts 0.3 s -> No at ~1.0 s. The OLD
    # behaviour (window from confirm_asked) would time out at ~0.3 s, before
    # the question was even heard.
    confirmer, brain = make(0.5, timeout_s=0.3, tail_s=0.2, max_total_s=5.0)
    ok, elapsed = ask(confirmer, brain)
    assert ok is False
    # The window survived the whole question + tail: it did NOT expire at the
    # 0.3 s the old confirm_asked-based deadline would have given.
    assert elapsed >= 0.5 + 0.2 - 0.05  # question played + tail, at least
    assert any("Vale, no lo hago." in s for s in brain.spoken)


def test_the_total_is_capped():
    # The question takes 0.5 s; timeout_s is huge (5.0) so the uncapped window
    # would be ~5.7 s. max_total_s=0.9 caps the TOTAL from confirm_asked: No
    # at ~0.9 s, far below the uncapped window.
    confirmer, brain = make(0.5, timeout_s=5.0, tail_s=0.2, max_total_s=0.9)
    ok, elapsed = ask(confirmer, brain)
    assert ok is False
    assert elapsed < 1.6  # capped well below the uncapped 5.7 s window
    assert any("Vale, no lo hago." in s for s in brain.spoken)


def test_a_late_question_still_gets_its_full_window():
    # A question that took 0.6 s to play still gets the FULL timeout window
    # from when it ended (not a shortened one): 0.6 (play) + 0.2 (tail) +
    # 0.4 (window) = ~1.2 s before No.
    confirmer, brain = make(0.6, timeout_s=0.4, tail_s=0.2, max_total_s=5.0)
    ok, elapsed = ask(confirmer, brain)
    assert ok is False
    assert elapsed >= 0.6 + 0.2 + 0.4 - 0.1  # the full window after the question
    assert any("Vale, no lo hago." in s for s in brain.spoken)