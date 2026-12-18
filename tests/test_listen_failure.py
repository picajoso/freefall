"""A dead order speaks its failure (`freefall listen`). Offline like
tests/test_listen.py: its fakes plus a brain stand-in recording _speak."""
from __future__ import annotations

import asyncio
from types import SimpleNamespace

import pytest

from freefall.listen import FAILURE_WORDS, announce_failure, failure_announcement, order_loop
from test_listen import NullFeed, RecordingTele, make_session, wait_until


class RecordingBrain:
    """The brain stand-in announce_failure speaks through: the real _speak
    runs say_command as a subprocess; this records the text. cfg mirrors the
    BrainConfig fields the say guard reads."""

    def __init__(self, *, say_command="piper", dry_run=False):
        self.cfg = SimpleNamespace(say_command=say_command, dry_run=dry_run)
        self._speech = None
        self.spoken: list[str] = []

    async def _speak(self, text, prev):
        self.spoken.append(text)


def _announce(brain, status="max_turns", lang="es"):
    """announce_failure against fakes; returns (feed, lines, tele, brain).
    The queued speech task is awaited HERE (the test observes it) — the
    production caller deliberately never awaits it."""
    feed, lines, tele = NullFeed(), [], RecordingTele()

    async def main():
        await announce_failure(status, lang, brain, feed, lines.append, tele=tele)
        if brain._speech is not None:
            await brain._speech

    asyncio.run(main())
    return feed, lines, tele, brain


def test_failure_announcement_is_localized_and_failure_only():
    for status in ("max_turns", "timeout", "error"):
        es, en = FAILURE_WORDS[status]
        assert failure_announcement(status, "es") == es
        # Anything that is not "es" reads as EN (the session default is es).
        assert failure_announcement(status, "en") == en
        assert failure_announcement(status, "") == en
    # done, a deliberate Esc x2 stop ("stopped"), unverified and anything
    # unknown are NOT failures: no announcement, ever.
    for status in ("done", "stopped", "unverified", "unknown", ""):
        assert failure_announcement(status, "es") is None
        assert failure_announcement(status, "en") is None


@pytest.mark.parametrize("lang,idx", [("es", 0), ("en", 1)])
def test_a_failed_order_is_announced_everywhere(lang, idx):
    txt = FAILURE_WORDS["max_turns"][idx]
    feed, lines, tele, brain = _announce(RecordingBrain(), lang=lang)
    # phase "speaking" rides along: the bar shows `say` only while speaking.
    assert feed.updates == [{"phase": "speaking", "say": txt}] and lines == [txt]
    assert brain.spoken == [txt]
    assert tele.events == [{"type": "order_failed", "status": "max_turns", "say": txt}]


def test_done_stopped_unverified_orders_are_never_announced():
    for status in ("done", "stopped", "unverified"):
        feed, lines, tele, brain = _announce(RecordingBrain(), status=status)
        assert feed.updates == [] and lines == [] and tele.events == []
        assert brain.spoken == [] and brain._speech is None


@pytest.mark.parametrize("cfg_kwargs", [{"say_command": ""}, {"dry_run": True}],
                         ids=["no-say-command", "dry-run"])
def test_no_speech_without_say_command_but_bar_and_record_stand(cfg_kwargs):
    txt = FAILURE_WORDS["error"][0]
    feed, lines, tele, brain = _announce(RecordingBrain(**cfg_kwargs), status="error")
    assert feed.updates == [{"phase": "speaking", "say": txt}] and lines == [txt]
    assert tele.events == [{"type": "order_failed", "status": "error", "say": txt}]
    assert brain.spoken == [] and brain._speech is None  # the guard held


def test_a_broken_say_command_never_raises_into_the_session():
    # The guard covers the attribute access and the synchronous call: a
    # broken say_command must never raise into order_loop.
    class BrokenSpeak:
        cfg = SimpleNamespace(say_command="piper", dry_run=False)
        _speech = None

        def _speak(self, text, prev):
            raise RuntimeError("broken say_command")

    feed, lines, tele, _ = _announce(BrokenSpeak())
    txt = FAILURE_WORDS["max_turns"][0]
    assert feed.updates == [{"phase": "speaking", "say": txt}] and lines == [txt]
    assert tele.events == [{"type": "order_failed", "status": "max_turns", "say": txt}]


def _drive_order(tmp_path, status):
    """order_loop with a run whose status is `status` (the run is the
    stand-in itself). Returns (feed, lines, tele) after a clean stop."""
    session = make_session(tmp_path, 'done "ok"\n')
    tele = RecordingTele()
    session.tele = tele

    async def fixed_run(text):
        return SimpleNamespace(status=status)

    session.brain.run = fixed_run
    orders: asyncio.Queue = asyncio.Queue()
    orders.put_nowait(("final", "busca gatitos"))
    feed = NullFeed()
    lines: list[str] = []

    async def main():
        loop_task = asyncio.create_task(
            order_loop(session, orders, wake="", feed=feed, out=lines.append))
        # A failed order ends on `say`; a done one on the result word.
        await wait_until(lambda: any(f.get("say") or f.get("result") for f in feed.updates),
                         "the order never reached its end")
        orders.put_nowait(("stop", ""))
        code = await loop_task
        assert code == 0
        return feed, lines, tele

    return asyncio.run(main())


def test_order_loop_announces_a_max_turns_order(tmp_path):
    feed, lines, tele = _drive_order(tmp_path, "max_turns")
    txt = FAILURE_WORDS["max_turns"][0]
    assert txt in lines
    # The bar write carries the phase: the bar shows `say` only while speaking.
    assert {"phase": "speaking", "say": txt} in feed.updates
    assert {"type": "order_failed", "status": "max_turns", "say": txt} in tele.events


def test_order_loop_says_nothing_for_a_done_order(tmp_path):
    feed, lines, tele = _drive_order(tmp_path, "done")
    assert not any(f.get("say") for f in feed.updates)
    assert not any(e["type"] == "order_failed" for e in tele.events)