"""Sentence continuation (Task O item 1; 7th session, evidence item 1).

The user said one order with a short pause mid-sentence: "Quiero que
cierres la pestaña ... de YouTube que no tiene Sam Altman". The VAD ended
the utterance at the pause, the order started with the first half and the
second half was consumed as the ANSWER to a confirmation. Now a final is
not dispatched immediately: it waits `listen_merge_s` (default 1.2 s) for
another final, and consecutive finals closer than that are ONE utterance
(joined with a space) before any handling. The VAD hangover in listen is
raised to 800 ms (wired end to end in test_listen.py's WAV test).
Offline: the merger is a pure asyncio component, no mic, no audio."""
from __future__ import annotations

import asyncio

from freefall.config import Config
from freefall.listen import DEFAULT_MERGE_S, FinalMerger

FAST = 0.05  # the tests run the merge window at this size, not the default


def run_merger(finals: list[str], merge_s: float = FAST, flush: bool = False):
    """Feed `finals` to a FinalMerger; return (emitted, logged parts)."""
    emitted: list[str] = []
    logged: list[list[str]] = []

    async def main():
        merger = FinalMerger(merge_s, emitted.append, log=logged.append)
        for text in finals:
            merger.feed(text)
            await asyncio.sleep(0.01)  # let each feed schedule its window
        if flush:
            await merger.flush()
        else:
            await asyncio.sleep(merge_s + 0.1)  # the window closes
        merger.close()

    asyncio.run(main())
    return emitted, logged


def test_the_default_merge_window_is_the_configured_one():
    # The session's own record: a 1.2 s wait for another final.
    assert DEFAULT_MERGE_S == 1.2
    assert Config().listen_merge_s == 1.2


def test_two_finals_within_the_window_are_one_utterance():
    # The live failure, verbatim: the order split at a short pause and the
    # second half was consumed as the answer to a confirmation.
    first = "Quiero que cierres la pestaña."
    second = "De YouTube, que no tiene Sam Alt."
    emitted, logged = run_merger([first, second])
    assert emitted == [f"{first} {second}"]  # ONE utterance, joined with a space
    assert logged == [[first, second]]  # the parts are on the record ("merged")


def test_a_lone_final_is_emitted_after_the_window_not_lost():
    emitted, logged = run_merger(["cierra firefox"])
    assert emitted == ["cierra firefox"]
    assert logged == []  # a single final is not a merge


def test_a_third_final_extends_the_window():
    # Each final restarts the window: the burst ends merge_s after its LAST.
    emitted, _ = run_merger(["a", "b", "c"])
    assert emitted == ["a b c"]


def test_flush_emits_a_held_burst_when_the_source_ends():
    # A WAV file running out: the final waiting for a continuation that will
    # never come is emitted BEFORE the end of the session, not dropped.
    emitted, _ = run_merger(["busca gatitos en internet"], flush=True)
    assert emitted == ["busca gatitos en internet"]


def test_zero_merge_window_disables_the_merger():
    emitted, logged = run_merger(["uno", "dos"], merge_s=0.0)
    # Every final is dispatched as it arrives: no waiting, no merging.
    assert emitted == ["uno", "dos"]
    assert logged == []
