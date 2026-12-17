"""A stop word while IDLE is a no-op (the 4th real session, .session-4.jsonl,
evidence item 4a): "Para." heard idle became a planner order and the model
clicked the terminal running `freefall-listen` and pressed ctrl+c in it.
Now: nothing is running, there is nothing to stop — Freefall says "No estoy
haciendo nada" ("Nothing to stop") and NEVER starts an order. While busy the
stop word still interrupts the task (covered by test_listen.py). Offline:
the scripted provider fails the test if it is ever called for the stop word.
"""
from __future__ import annotations

import asyncio

from freefall.listen import order_loop
from test_listen import NullFeed, make_session, wait_until


def test_a_stop_word_while_idle_is_a_noop(tmp_path):
    session = make_session(tmp_path, 'done "ok"\n')
    orders: asyncio.Queue = asyncio.Queue()
    feed = NullFeed()
    lines: list[str] = []

    async def main():
        for word in ("para", "¡Para!", "stop", "cancela"):
            orders.put_nowait(("final", word))
        orders.put_nowait(("stop", ""))
        return await order_loop(session, orders, wake="", feed=feed, out=lines.append)

    assert asyncio.run(main()) == 0
    # No order ever started: the planner was never called, no task exists.
    assert len(session.provider.calls) == 0
    assert session.tasks.list() == []
    # Every stop word was heard, on the record and on the terminal, with the
    # spoken reply in the status file too.
    assert lines.count("heard stop_word: para") == 1
    assert lines.count("No estoy haciendo nada.") == 4
    says = [u["say"] for u in feed.updates if u.get("say")]
    assert says.count("No estoy haciendo nada.") == 4
    assert not session.killswitch.stopped  # a no-op is not a stop


def test_a_stop_word_while_idle_in_english(tmp_path):
    session = make_session(tmp_path, 'done "ok"\n')
    orders: asyncio.Queue = asyncio.Queue()
    lines: list[str] = []

    async def main():
        orders.put_nowait(("final", "stop"))
        orders.put_nowait(("stop", ""))
        return await order_loop(session, orders, wake="", feed=NullFeed(),
                                out=lines.append, lang="en")

    assert asyncio.run(main()) == 0
    assert "Nothing to stop." in lines
    assert len(session.provider.calls) == 0


def test_an_order_after_a_noop_stop_still_runs(tmp_path):
    # The no-op must not wedge the session: the next real order runs.
    session = make_session(tmp_path, 'done "ok"\n')
    orders: asyncio.Queue = asyncio.Queue()
    feed = NullFeed()

    async def main():
        loop_task = asyncio.create_task(
            order_loop(session, orders, wake="", feed=feed, out=lambda m: None))
        orders.put_nowait(("final", "para"))
        orders.put_nowait(("final", "cuenta un chiste"))
        await wait_until(lambda: len(session.provider.calls) >= 1,
                         "the real order never reached the planner")
        await wait_until(lambda: any(f.get("result") for f in feed.updates),
                         "the order never finished")
        orders.put_nowait(("stop", ""))
        return await loop_task

    assert asyncio.run(main()) == 0
    assert len(session.provider.calls) == 1  # only the real order ran
    assert {t.title: t.status for t in session.tasks.list()} == {"cuenta un chiste": "done"}
