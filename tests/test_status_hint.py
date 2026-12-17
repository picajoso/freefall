"""The wake hint in the status file (Task N, build item 1).

A FINAL that misses the wake word puts the heard words in `partial` plus an
optional `hint` ("empieza con «Freefall»") — the bar shows it after the
text, like the answer prompt. The writer clears both ~hint_s seconds later
(the words only while they are still the miss's own). Offline: a real
StatusFeed under tmp_path with a short hint_s."""
from __future__ import annotations

import asyncio
import json

from freefall.status import HINT_MAX, StatusFeed, clean_hint


def test_clean_hint_fixes_the_contract_shape():
    assert clean_hint("empieza con «Freefall»") == "empieza con «Freefall»"
    assert clean_hint(None) is None
    assert clean_hint("") is None  # empty drops the key
    assert clean_hint("  hola  ") == "hola"  # trimmed
    long = clean_hint("x" * 100)
    assert len(long) == HINT_MAX == 40  # the untrusted string is truncated


def test_the_status_feed_writes_and_drops_the_hint_key(tmp_path):
    path = tmp_path / "status.json"
    feed = StatusFeed(path)
    feed.update(partial="y sube el volumen", hint="empieza con «Freefall»")
    doc = json.loads(path.read_text())
    assert doc["hint"] == "empieza con «Freefall»"
    assert doc["partial"] == "y sube el volumen"
    feed.update(hint=None)
    assert "hint" not in json.loads(path.read_text())  # absent, not null


def test_the_hint_and_its_words_expire_together(tmp_path):
    # The miss lives ~hint_s: a task rewrites the file without the hint AND
    # without the partial the miss arrived with.
    path = tmp_path / "status.json"

    async def main():
        feed = StatusFeed(path, hint_s=0.3)
        feed.update(phase="listening", partial="y sube el volumen",
                    hint="empieza con «Freefall»")
        await asyncio.sleep(0.05)
        assert json.loads(path.read_text())["hint"] == "empieza con «Freefall»"
        await asyncio.sleep(0.8)
        doc = json.loads(path.read_text())
        assert "hint" not in doc  # the hint expired
        assert doc["partial"] == ""  # and the miss's words with it
        feed.close()

    asyncio.run(main())


def test_a_newer_partial_owns_itself(tmp_path):
    # The microphone started a new utterance while the hint was still up:
    # the clear task removes the hint but never the newer partial.
    path = tmp_path / "status.json"

    async def main():
        feed = StatusFeed(path, hint_s=0.3)
        feed.update(partial="palabras viejas", hint="empieza con «Freefall»")
        feed.update(partial="palabras nuevas")  # the mic already moved on
        await asyncio.sleep(0.8)
        doc = json.loads(path.read_text())
        assert "hint" not in doc
        assert doc["partial"] == "palabras nuevas"
        feed.close()

    asyncio.run(main())


def test_a_hint_outside_a_loop_waits_for_the_next_write(tmp_path):
    # The honest degradation: without a running loop the hint cannot schedule
    # its removal, so it waits for the writer's next update or the close.
    path = tmp_path / "status.json"
    feed = StatusFeed(path)
    feed.update(partial="hola", hint="empieza con «Freefall»")
    assert json.loads(path.read_text())["hint"] == "empieza con «Freefall»"
    feed.close()  # close does not resurrect a hint task: the file keeps it
    assert "hint" in json.loads(path.read_text())