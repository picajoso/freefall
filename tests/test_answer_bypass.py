"""The answer bypass (the 4th real session, .session-4.jsonl): the user
answered the confirmation questions with a bare "Sí." / "Vale." and four
confirmations timed out with heard "" — VoicePipeline._final judged the bare
answer NOT addressed (p < 0.5), it became kind "ignored", never reached
order_loop's answer slot, and ignored finals were logged nowhere.

Now: while a question is open (bypass_addressed() True) every final bypasses
the addressed decision, an answer never needs the wake word (order_loop feeds
the answer slot before the wake-word filter), and every ignored final lands
on the record. Offline: FakeSTT + a decider that rejects "sí", a WAV file as
the microphone."""
from __future__ import annotations

import array
import asyncio
import math

from freefall.audio import FakeSTT, VoicePipeline, write_wav
from freefall.audio.sources import wav_chunks
from freefall.decide.fake import FakeDecider
from freefall.listen import order_loop
from freefall.listen_confirm import AnswerSlot
from test_listen import NullFeed, make_session, wait_until

RATE = 16000


def tone(seconds, amp=8000, freq=220):
    n = int(RATE * seconds)
    return array.array("h", (int(amp * math.sin(2 * math.pi * freq * i / RATE)) for i in range(n))).tobytes()


def silence(seconds):
    return b"\x00\x00" * int(RATE * seconds)


def utterance(tmp_path):
    path = tmp_path / "answer.wav"
    write_wav(path, silence(0.3) + tone(0.8) + silence(0.8), RATE)
    return path


def rejects_si():
    """A decider that judges a bare "Sí." NOT addressed (the live failure)."""
    return FakeDecider({"addressed_to_agent": 0.1})


def test_a_bare_si_is_ignored_and_now_logged(tmp_path):
    path = utterance(tmp_path)
    finals: list[str] = []
    ignored: list[str] = []
    pipe = VoicePipeline(FakeSTT("Sí."), rejects_si(), on_final=finals.append,
                         on_ignored=ignored.append)
    events = asyncio.run(pipe.run(wav_chunks(path, realtime=False)))
    assert finals == [] and ignored == ["Sí."]
    assert [e.kind for e in events][-1] == "ignored"


def test_the_bypass_makes_the_answer_a_final_without_asking(tmp_path):
    path = utterance(tmp_path)
    finals: list[str] = []
    ignored: list[str] = []
    decider = rejects_si()
    pipe = VoicePipeline(FakeSTT("Sí."), decider, on_final=finals.append,
                         on_ignored=ignored.append, bypass_addressed=lambda: True)
    events = asyncio.run(pipe.run(wav_chunks(path, realtime=False)))
    assert finals == ["Sí."] and ignored == []
    assert [e.kind for e in events][-1] == "final"
    assert decider.calls == []  # the addressed question is not even asked


def test_the_bypass_is_per_utterance_not_a_one_way_switch(tmp_path):
    # The slot closes once the answer is consumed: with bypass off again the
    # normal filter rules (a second bare "Sí." would be ignored).
    path = utterance(tmp_path)
    open_now = {"v": False}
    finals: list[str] = []
    pipe = VoicePipeline(FakeSTT("Sí."), rejects_si(), on_final=finals.append,
                         bypass_addressed=lambda: open_now["v"])
    asyncio.run(pipe.run(wav_chunks(path, realtime=False)))
    assert finals == []  # bypass off: the bare answer is ignored, as before
    open_now["v"] = True
    asyncio.run(pipe.run(wav_chunks(path, realtime=False)))
    assert finals == ["Sí."]


def test_an_answer_never_needs_the_wake_word(tmp_path):
    # order_loop feeds the answer slot BEFORE the wake-word filter: with a
    # wake word configured, a bare "Sí." (no "Freefall, ...") is consumed as
    # the answer and never runs as an order.
    session = make_session(tmp_path, 'done "ok"\n')
    slot = AnswerSlot()
    orders: asyncio.Queue = asyncio.Queue()
    orders.put_nowait(("final", "Sí."))
    orders.put_nowait(("stop", ""))
    feed = NullFeed()

    async def main():
        slot.open()  # the question is open when the loop starts consuming
        return await order_loop(session, orders, wake="freefall", feed=feed,
                                out=lambda m: None, answers=slot)

    assert asyncio.run(main()) == 0
    assert len(session.provider.calls) == 0  # no order ever started
    assert slot.future is None  # the answer was consumed, not left pending
