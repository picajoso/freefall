"""Wordless noise must never run as an order.

The 2026-12-20 session (20261220-143000-0bc8c7) carried Gemini transcripts
like "00:00" / "0:00" (room noise, VAD tails); several were RUN as orders —
wasted turns, and some ended in watchdog evictions. An order needs at least
one letter; digits-with-punctuation ("00:00", "12.30") is microphone noise:
on the record as heard kind "ignored", never a task.
Offline like tests/test_listen.py: its fakes (make_session, NullFeed,
RecordingTele, wait_until), no real audio, no model.
"""
from __future__ import annotations

import asyncio

from freefall.listen import order_loop, transcription_noise
from test_listen import NullFeed, RecordingTele, make_session, wait_until


def test_wordless_digit_strings_are_noise_and_worded_utterances_are_not():
    # What the real session ran as orders:
    assert transcription_noise("00:00")
    assert transcription_noise("0:00")
    assert transcription_noise("00:01")
    assert transcription_noise(" 00:00. ")
    # Real orders, even with digits in them:
    assert not transcription_noise("abre Firefox")
    assert not transcription_noise("escribe 3.14159 en el cuerpo")
    assert not transcription_noise("pon el volumen al 50")
    # Not noise either: no digit at all (punctuation-only is rarer and
    # carries no timestamp shape) and empty text.
    assert not transcription_noise("---")
    assert not transcription_noise("")
    assert not transcription_noise("Uh.")


def test_a_noise_final_is_logged_as_ignored_and_never_runs(tmp_path):
    session = make_session(tmp_path, ['done "uno"\n'])
    tele = RecordingTele()
    session.tele = tele
    runs = {"n": 0}
    real_run = session.brain.run

    async def counting_run(text):
        runs["n"] += 1
        return await real_run(text)

    session.brain.run = counting_run
    orders: asyncio.Queue = asyncio.Queue()
    orders.put_nowait(("final", "00:00"))  # the noise the real session ran
    feed = NullFeed()
    lines: list[str] = []

    async def main():
        loop_task = asyncio.create_task(order_loop(
            session, orders, wake="", feed=feed, out=lines.append))
        await wait_until(lambda: any(
            e["type"] == "heard" and e.get("kind") == "ignored"
            for e in tele.events),
            "the noise utterance was never put on the record")
        assert runs["n"] == 0  # it never reached the brain
        # A worded order still runs right after: the filter ate nothing.
        orders.put_nowait(("final", "abre Firefox"))
        await wait_until(lambda: any(f.get("result") for f in feed.updates),
                         "the real order never ran")
        orders.put_nowait(("stop", ""))
        return await loop_task

    assert asyncio.run(main()) == 0
    assert "heard ignored: 00:00" in lines  # visible on the terminal too
    assert runs["n"] == 1
    titles = {t.title: t.status for t in session.tasks.list()}
    assert titles["abre Firefox"] == "done"
