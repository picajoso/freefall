"""A new order that interrupts a running one is HEARD on the record.

The 2026-12-18 session log carried 5 interrupts and ZERO heard events: the
session looked deaf precisely when it was not. Offline like tests/test_listen
.py: its fakes (blocking_session, NullFeed, RecordingTele), no real audio."""
from __future__ import annotations

import asyncio

from freefall.decide.fake import FakeDecider
from freefall.listen import order_loop
from test_listen import NullFeed, RecordingTele, blocking_session, wait_until


def test_a_new_request_is_on_the_record(tmp_path):
    # With a run active and the decider answering "new", the words are a
    # heard event (kind "new_request" + the utterance), the interrupt fires
    # and the words run as the next order.
    session, started, release = blocking_session(
        tmp_path, ['click 10 10\ndone "uno"\n', 'done "dos"\n'])
    session.decider = FakeDecider({"new_request": 0.9})
    tele = RecordingTele()
    session.tele = tele
    orders: asyncio.Queue = asyncio.Queue()
    orders.put_nowait(("final", "busca gatitos"))
    feed = NullFeed()
    lines: list[str] = []

    async def main():
        loop_task = asyncio.create_task(
            order_loop(session, orders, wake="", feed=feed, out=lines.append))
        await started.wait()
        orders.put_nowait(("final", "ahora en español"))  # a new request while busy
        await wait_until(lambda: session.killswitch.stopped,
                         "the new request never interrupted the task")
        assert session.brain.interrupted.is_set()
        release.set()
        await wait_until(lambda: sum(1 for f in feed.updates if f.get("result")) >= 2,
                         "the new request never ran as the next order")
        orders.put_nowait(("stop", ""))
        return await loop_task

    assert asyncio.run(main()) == 0
    # On the record (telemetry) and on the terminal, before the interrupt.
    assert {"type": "heard", "kind": "new_request", "text": "ahora en español"} \
        in tele.heard_events()
    assert "heard new_request: ahora en español" in lines
    # The words ran as the next order, never a correction of the old task.
    assert "ahora en español" not in session.brain.transcript
    assert len(session.decider.calls) == 1  # asked once, about the busy utterance
    titles = {t.title: t.status for t in session.tasks.list()}
    assert titles == {"busca gatitos": "done", "ahora en español": "done"}
