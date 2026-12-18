"""The session watchdog: a hung order must never freeze `freefall listen`.

The 2026-12-18 session (20261218-195745-c25862) hung on a turn whose await
never returned: the server answered in 744 ms, the client logged nothing
more, and every await on the dispatch path is bounded — the hang was
unreachable statically. What WAS clear: the session heard twelve orders and
ran none of them, because the queue only drains when the current run ENDS.
The watchdog times each run from OUTSIDE the brain and cancels it:
  - the interrupt grace: a stop word / new request / Esc x2 already asked
    the task to stop; a run still alive after the grace is hung;
  - the hard backstop: a run past its own budget (max_seconds +
    turn_timeout_s + margin) is hung by definition, interrupt or not.
Offline like tests/test_listen.py: its fakes (make_session, blocking_session,
NullFeed, RecordingTele, wait_until), no real audio, no model."""
from __future__ import annotations

import asyncio

from freefall.decide.fake import FakeDecider
from freefall.listen import announce_eviction, eviction_announcement, order_loop
from test_listen import NullFeed, RecordingTele, blocking_session, make_session, wait_until


def hanging_session(tmp_path, scripts):
    """A session whose FIRST brain.run hangs forever (only a cancel ends it)
    and every later run works: the watchdog's prey, with a live next order
    to prove the session heals."""
    session = make_session(tmp_path, scripts)
    real_run = session.brain.run
    started = asyncio.Event()
    calls = {"n": 0}

    async def flaky_run(text):
        calls["n"] += 1
        if calls["n"] == 1:
            started.set()
            await asyncio.sleep(3600)  # the hang of 2026-12-18: never returns
        return await real_run(text)

    session.brain.run = flaky_run
    return session, started


def test_a_hung_run_is_evicted_when_a_new_request_interrupts_it(tmp_path):
    # The exact failure of the real session, compressed: order 1 hangs, the
    # user repeats "Cierra esa pestaña" (a new request: interrupt + queue),
    # the watchdog cancels the hung run within the grace, the ANNOUNCEMENT
    # reaches the bar, the terminal and the record, and the queued order
    # runs — the session no longer looks deaf.
    session, started = hanging_session(tmp_path, ['done "uno"\n', 'done "dos"\n'])
    session.decider = FakeDecider({"new_request": 0.9})
    tele = RecordingTele()
    session.tele = tele
    orders: asyncio.Queue = asyncio.Queue()
    orders.put_nowait(("final", "busca gatitos"))
    feed = NullFeed()
    lines: list[str] = []

    async def main():
        loop_task = asyncio.create_task(order_loop(
            session, orders, wake="", feed=feed, out=lines.append,
            evict_grace_s=0.05, evict_poll_s=0.02, evict_hard_s=60))
        await started.wait()
        orders.put_nowait(("final", "Cierra esa pestaña"))  # a new request while busy
        await wait_until(lambda: any(e["type"] == "order_evicted" for e in tele.events),
                         "the hung run was never evicted")
        ev = next(e for e in tele.events if e["type"] == "order_evicted")
        assert ev["reason"] == "interrupt_grace"
        assert ev["order"] == "busca gatitos"
        # The queued order runs and finishes: the session healed itself.
        await wait_until(lambda: any(f.get("result") for f in feed.updates),
                         "the queued order never ran")
        orders.put_nowait(("stop", ""))
        return await loop_task

    assert asyncio.run(main()) == 0
    txt = eviction_announcement("es")
    assert txt in lines  # spoken through the terminal
    assert any(f.get("phase") == "speaking" and f.get("say") == txt
               for f in feed.updates)  # the bar shows it (phase speaking)
    assert not session.killswitch.stopped  # re-armed: the next order runs fine
    titles = {t.title: t.status for t in session.tasks.list()}
    assert titles["Cierra esa pestaña"] == "done"  # the queued order really ran


def test_a_silent_hang_is_evicted_by_the_hard_backstop(tmp_path):
    # No interrupt at all (the user says nothing): a run past its own budget
    # is hung by definition and is evicted anyway — the session heals
    # without the user having to kill it.
    session, started = hanging_session(tmp_path, ['done "dos"\n'])
    tele = RecordingTele()
    session.tele = tele
    orders: asyncio.Queue = asyncio.Queue()
    orders.put_nowait(("final", "busca gatitos"))
    feed = NullFeed()
    lines: list[str] = []

    async def main():
        loop_task = asyncio.create_task(order_loop(
            session, orders, wake="", feed=feed, out=lines.append,
            evict_grace_s=60, evict_poll_s=0.02, evict_hard_s=0.2))
        await started.wait()
        await wait_until(lambda: any(e["type"] == "order_evicted" for e in tele.events),
                         "the silent hang was never evicted")
        ev = next(e for e in tele.events if e["type"] == "order_evicted")
        assert ev["reason"] == "hard_timeout"
        assert not session.killswitch.stopped  # no stop was ever asked
        orders.put_nowait(("final", "cuenta un chiste"))
        await wait_until(lambda: any(f.get("result") for f in feed.updates),
                         "the next order never ran")
        orders.put_nowait(("stop", ""))
        return await loop_task

    assert asyncio.run(main()) == 0
    titles = {t.title: t.status for t in session.tasks.list()}
    assert titles["cuenta un chiste"] == "done"


def test_a_cooperative_stop_is_never_evicted(tmp_path):
    # Regression guard for the grace: a run that stops cooperatively (the
    # ff/provider-timeout machinery ends it in ~100 ms) finishes WELL within
    # the grace and is never cancelled — no eviction, no false announcement.
    session, started, release = blocking_session(tmp_path, 'done "uno"\n')
    tele = RecordingTele()
    session.tele = tele
    orders: asyncio.Queue = asyncio.Queue()
    orders.put_nowait(("final", "busca gatitos"))
    feed = NullFeed()
    lines: list[str] = []

    async def main():
        loop_task = asyncio.create_task(order_loop(
            session, orders, wake="", feed=feed, out=lines.append,
            evict_grace_s=1.0, evict_poll_s=0.02, evict_hard_s=60))
        await started.wait()
        orders.put_nowait(("final", "para"))  # a stop word: interrupt fires
        await wait_until(lambda: session.killswitch.stopped, "the stop word never fired")
        release.set()  # the run cooperates: it ends long before any grace
        await wait_until(lambda: any(f.get("result") for f in feed.updates),
                         "order 1 never finished")
        orders.put_nowait(("final", "cuenta un chiste"))
        await wait_until(lambda: sum(1 for f in feed.updates if f.get("result")) >= 2,
                         "order 2 never ran")
        orders.put_nowait(("stop", ""))
        return await loop_task

    assert asyncio.run(main()) == 0
    assert not any(e["type"] == "order_evicted" for e in tele.events)
    assert eviction_announcement("es") not in lines


# ------------------------------------------------- announce_eviction itself

class RecordingBrain:
    """The brain stand-in announce_eviction speaks through: the real _speak
    runs say_command as a subprocess; this records the text."""

    def __init__(self, *, say_command="piper", dry_run=False):
        from types import SimpleNamespace
        self.cfg = SimpleNamespace(say_command=say_command, dry_run=dry_run)
        self._speech = None
        self.spoken: list[str] = []

    async def _speak(self, text, prev):
        self.spoken.append(text)


def test_announce_eviction_reaches_bar_terminal_and_record(tmp_path):
    brain, feed, lines, tele = RecordingBrain(), NullFeed(), [], RecordingTele()

    async def main():
        await announce_eviction("Fiora esa pestaña", "es", brain, feed,
                                lines.append, tele=tele, reason="interrupt_grace",
                                waited_s=103.45)
        if brain._speech is not None:
            await brain._speech  # the test observes the queued speech

    asyncio.run(main())
    assert lines == [eviction_announcement("es")]
    assert any(f.get("phase") == "speaking" and f.get("say") == eviction_announcement("es")
               for f in feed.updates)
    assert brain.spoken == [eviction_announcement("es")]
    ev = next(e for e in tele.events if e["type"] == "order_evicted")
    assert ev["order"] == "Fiora esa pestaña"
    assert ev["reason"] == "interrupt_grace"
    assert ev["waited_s"] == 103.5  # rounded to the tenth of a second


def test_eviction_announcement_is_localized():
    assert eviction_announcement("es").startswith("He cancelado")
    assert eviction_announcement("en").startswith("I cancelled")
    assert eviction_announcement("fr") == eviction_announcement("en")  # unknown lang: EN
