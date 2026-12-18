"""Hands-free mode (`freefall listen`): one session, every order in sequence.

Everything offline: scripted provider (providers/fake.py), scripted decider
(decide/fake.py), synthetic frames, a WAV file as the microphone, the
dry-run backend (nothing is injected), the status file under tmp_path. No
real mic, no network, no desktop."""
from __future__ import annotations

import array
import asyncio
import math
import os
import time
from types import SimpleNamespace

import pytest
from PIL import Image

from freefall import cli
from freefall.act.executor import Executor
from freefall.act.quartz import DryRunBackend
from freefall.audio import write_wav
from freefall.brain import Brain, BrainConfig
from freefall.capture import backends, displays
from freefall.capture.ring import FrameRing
from freefall.clock import SessionClock
from freefall.config import Config
from freefall.decide.fake import FakeDecider
from freefall.listen import half_duplex, is_stop_word, order_loop, strip_wake
from freefall.providers.fake import FakeProvider
from freefall.rules import Rule, RuleBook, SOUND_EVENT
from freefall.safety.gate import SafetyGate
from freefall.safety.killswitch import KillSwitch
from freefall.status import StatusFeed, default_path, is_stale, read_status, result_word
from freefall.tasks import TaskStore
from freefall.types import DisplayGeometry, Frame

DISPLAY = DisplayGeometry(1, 0, 0, 1512, 982, 2.0)
RATE = 16000


def tone(seconds, amp=8000, freq=220):
    n = int(RATE * seconds)
    return array.array("h", (int(amp * math.sin(2 * math.pi * freq * i / RATE)) for i in range(n))).tobytes()


def silence(seconds):
    return b"\x00\x00" * int(RATE * seconds)


class NullFeed:
    """order_loop only needs the status file's write interface; this records
    every update so a test can watch the session's phases."""

    def __init__(self):
        self.updates: list[dict] = []

    def update(self, **fields):
        self.updates.append(fields)


class NoModel:
    """A provider that fails the test if it is ever called."""

    name = "fake:no-model"

    def __init__(self):
        self.calls = 0

    async def stream(self, *args, **kwargs):
        self.calls += 1
        raise AssertionError("an instant command must not call the provider")


def make_session(tmp_path, script, *, provider=None):
    """The pieces order_loop drives, all offline: a real Brain with a scripted
    provider (like tests/test_protect_console.py's make()), a real TaskStore,
    a real KillSwitch, a dry-run backend that records instead of injecting."""
    clock = SessionClock()
    ring = FrameRing()
    ring.push(Frame(b"\xff\xd8jpeg", 1280, 831, clock.now(), display=DISPLAY))
    backend = DryRunBackend()
    ks = KillSwitch()
    provider = provider if provider is not None else FakeProvider(script=script, chunk=5)
    decider = FakeDecider({"risk": 0, "step_done": 0.9})
    store = TaskStore(tmp_path / "tasks.sqlite")
    brain = Brain(
        provider=provider,
        decider=decider,
        ring=ring,
        executor=Executor(backend, clock, ks),
        gate=SafetyGate(decider),
        clock=clock,
        killswitch=ks,
        tasks=store,
        config=BrainConfig(max_turns=3),
        printer=lambda msg: None,
    )
    return SimpleNamespace(brain=brain, tasks=store, clock=clock, killswitch=ks,
                           backend=backend, provider=provider, decider=decider)


def blocking_session(tmp_path, script='done "ok"\n'):
    """A session whose brain.run blocks on a release event: the test controls
    exactly when the order runs, so busy dispatch is deterministic."""
    session = make_session(tmp_path, script)
    started = asyncio.Event()
    release = asyncio.Event()
    real_run = session.brain.run

    async def blocking_run(text):
        started.set()
        await release.wait()
        return await real_run(text)

    session.brain.run = blocking_run
    return session, started, release


async def wait_until(predicate, what):
    for _ in range(300):
        if predicate():
            return
        await asyncio.sleep(0.01)
    pytest.fail(what)


# ------------------------------------------------------------ heard while busy

def test_an_utterance_while_busy_is_a_correction(tmp_path):
    # The spec: while the agent works, anything that is not a stop word is
    # added to the running task (brain.add_utterance), never a new order.
    session, started, release = blocking_session(tmp_path)
    orders: asyncio.Queue = asyncio.Queue()
    orders.put_nowait(("final", "busca gatitos"))
    feed = NullFeed()

    async def main():
        loop_task = asyncio.create_task(order_loop(session, orders, wake="", feed=feed, out=lambda m: None))
        await started.wait()
        orders.put_nowait(("final", "y toma una captura de pantalla"))
        await wait_until(lambda: "y toma una captura de pantalla" in session.brain.transcript,
                         "the correction never reached the brain")
        release.set()
        await wait_until(lambda: any(f.get("result") for f in feed.updates), "the order never finished")
        orders.put_nowait(("stop", ""))
        return await loop_task

    code = asyncio.run(main())
    assert code == 0
    assert "y toma una captura de pantalla" in session.brain.transcript
    assert not session.killswitch.stopped  # a correction is not a stop
    assert len(session.provider.calls) == 1  # the order ran once, not twice


def test_a_stop_word_interrupts_and_the_session_rearms(tmp_path):
    # The spec: a stop word while busy calls brain.interrupt and stops the
    # task; the session then re-arms the killswitch and keeps listening, so
    # the NEXT order still runs.
    session, started, release = blocking_session(tmp_path, 'click 10 10\ndone "uno"\n')
    orders: asyncio.Queue = asyncio.Queue()
    orders.put_nowait(("final", "busca gatitos"))
    feed = NullFeed()
    lines: list[str] = []

    async def main():
        loop_task = asyncio.create_task(order_loop(session, orders, wake="", feed=feed, out=lines.append))
        await started.wait()
        orders.put_nowait(("final", "para"))
        await wait_until(lambda: session.killswitch.stopped, "the stop word never interrupted")
        assert session.brain.interrupted.is_set()
        release.set()
        await wait_until(lambda: any(f.get("result") for f in feed.updates), "order 1 never finished")
        orders.put_nowait(("final", "cuenta un chiste"))
        await wait_until(lambda: sum(1 for f in feed.updates if f.get("result")) >= 2, "order 2 never finished")
        orders.put_nowait(("stop", ""))
        return await loop_task

    code = asyncio.run(main())
    assert code == 0
    # The next order ran anyway: the switch was re-armed before it started.
    assert lines == ["heard order: busca gatitos", "order: busca gatitos",
                     "heard stop_word: para",
                     "heard order: cuenta un chiste", "order: cuenta un chiste"]
    assert not session.killswitch.stopped
    titles = {t.title: t.status for t in session.tasks.list()}
    assert titles == {"busca gatitos": "done", "cuenta un chiste": "done"}


def test_a_late_final_never_reruns_the_order(tmp_path):
    # VoicePipeline pairs every final with the intent that preceded it for
    # the same utterance. A fast order (an instant command) can finish
    # before its final is heard: the final must be consumed, never re-run
    # as a second order with the same words.
    session = make_session(tmp_path, 'done "ok"\n')
    feed = NullFeed()
    orders: asyncio.Queue = asyncio.Queue()
    orders.put_nowait(("intent", "busca gatitos"))

    async def main():
        loop_task = asyncio.create_task(order_loop(session, orders, wake="", feed=feed, out=lines.append))
        await wait_until(lambda: any(f.get("result") for f in feed.updates), "the order never finished")
        orders.put_nowait(("final", "busca gatitos"))  # the utterance's final, late
        orders.put_nowait(("stop", ""))
        return await loop_task

    lines: list[str] = []
    code = asyncio.run(main())
    assert code == 0
    assert len(session.provider.calls) == 1  # ran once, not twice
    assert lines == ["heard order: busca gatitos", "order: busca gatitos"]
    assert [t.title for t in session.tasks.list()] == ["busca gatitos"]


# ---------------------------------------------------------- heard on the record

class RecordingTele:
    """Stands in for session.tele: order_loop's heard() records every event
    here (telemetry.event), so a test can check the session's record."""

    def __init__(self):
        self.events: list[dict] = []

    def event(self, type_, **fields):
        self.events.append({"type": type_, **fields})

    def heard_events(self):
        return [e for e in self.events if e["type"] == "heard"]


def test_every_heard_event_is_on_the_record_and_the_terminal(tmp_path):
    # The spec: an order that started, a correction and a stop word are
    # logged as `heard` (kind + text) in the telemetry AND printed, so the
    # session can be reconstructed after the fact.
    session, started, release = blocking_session(tmp_path)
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
        orders.put_nowait(("final", "y toma una captura"))  # a correction
        await wait_until(lambda: "y toma una captura" in session.brain.transcript,
                         "the correction never reached the brain")
        orders.put_nowait(("final", "para"))                # a stop word
        await wait_until(lambda: session.killswitch.stopped,
                         "the stop word never interrupted")
        release.set()
        await wait_until(lambda: any(f.get("result") for f in feed.updates),
                         "the order never finished")
        orders.put_nowait(("stop", ""))
        return await loop_task

    assert asyncio.run(main()) == 0
    assert "heard order: busca gatitos" in lines
    assert "heard correction: y toma una captura" in lines
    assert "heard stop_word: para" in lines
    assert tele.heard_events() == [
        {"type": "heard", "kind": "order", "text": "busca gatitos"},
        {"type": "heard", "kind": "correction", "text": "y toma una captura"},
        {"type": "heard", "kind": "stop_word", "text": "para"},
    ]


def test_a_rule_fired_while_busy_is_on_the_record(tmp_path):
    # A trigger that fires while the agent works: the rule is heard
    # (rule_fired + the trigger text) and its action queued after the order.
    session, started, release = blocking_session(tmp_path, ['done "uno"\n', 'done "dos"\n'])
    tele = RecordingTele()
    session.tele = tele
    book = RuleBook()
    book.add(Rule(kind="phrase", trigger="fuego", action="cuenta un chiste", label="fuego"))
    orders: asyncio.Queue = asyncio.Queue()
    orders.put_nowait(("final", "busca gatitos"))
    feed = NullFeed()
    lines: list[str] = []

    async def main():
        loop_task = asyncio.create_task(
            order_loop(session, orders, wake="", feed=feed, out=lines.append, rules=book))
        await started.wait()
        orders.put_nowait(("final", "fuego"))  # the trigger while busy
        await asyncio.sleep(0.05)              # let the inner loop hear it
        release.set()
        await wait_until(lambda: sum(1 for f in feed.updates if f.get("result")) >= 2,
                         "the queued rule order never ran after the current one")
        orders.put_nowait(("stop", ""))
        return await loop_task

    assert asyncio.run(main()) == 0
    assert "heard rule_fired: fuego" in lines
    assert "heard order: cuenta un chiste" in lines
    assert {"type": "heard", "kind": "rule_fired", "text": "fuego"} in tele.heard_events()


def test_a_rule_fired_while_idle_is_on_the_record(tmp_path):
    # The trigger fired while idle: rule_fired (with the trigger text) and
    # then the action as an order (order).
    session = make_session(tmp_path, None, provider=NoModel())
    tele = RecordingTele()
    session.tele = tele
    book = RuleBook()
    book.add(Rule(kind="phrase", trigger="fuego", action="nueva pestaña", label="fuego"))
    orders: asyncio.Queue = asyncio.Queue()
    orders.put_nowait(("final", "fuego"))
    feed = NullFeed()
    lines: list[str] = []

    async def main():
        loop_task = asyncio.create_task(
            order_loop(session, orders, wake="", feed=feed, out=lines.append, rules=book))
        await wait_until(lambda: any(f.get("result") for f in feed.updates),
                         "the fired order never finished")
        orders.put_nowait(("stop", ""))
        return await loop_task

    assert asyncio.run(main()) == 0
    assert lines == ["heard rule_fired: fuego", "heard order: nueva pestaña",
                     "order: nueva pestaña", "instant: press control+t"]
    assert tele.heard_events() == [
        {"type": "heard", "kind": "rule_fired", "text": "fuego"},
        {"type": "heard", "kind": "order", "text": "nueva pestaña"},
    ]


def test_a_snap_firing_the_sound_rule_is_on_the_record(tmp_path):
    # A snap has no text: rule_fired is logged with an empty text, then the
    # sound rule's action runs as an order.
    session = make_session(tmp_path, None, provider=NoModel())
    tele = RecordingTele()
    session.tele = tele
    book = RuleBook()
    book.add(Rule(kind="snap", trigger=SOUND_EVENT, action="nueva pestaña",
                  label="chasquee los dedos", family="snap"))
    orders: asyncio.Queue = asyncio.Queue()
    orders.put_nowait(("snap", ""))
    feed = NullFeed()
    lines: list[str] = []

    async def main():
        loop_task = asyncio.create_task(
            order_loop(session, orders, wake="", feed=feed, out=lines.append, rules=book))
        await wait_until(lambda: any(f.get("result") for f in feed.updates),
                         "the snap never fired the sound rule")
        orders.put_nowait(("stop", ""))
        return await loop_task

    assert asyncio.run(main()) == 0
    assert lines == ["heard rule_fired", "heard order: nueva pestaña",
                     "order: nueva pestaña", "instant: press control+t"]
    assert tele.heard_events() == [
        {"type": "heard", "kind": "rule_fired", "text": ""},
        {"type": "heard", "kind": "order", "text": "nueva pestaña"},
    ]


def test_a_final_heard_as_the_order_ends_is_a_correction(tmp_path):
    # The order started from an intent and the utterance's final arrives in
    # the instant the order ends: it is held and added as a correction —
    # logged as heard, never a second order with the same words.
    session = make_session(tmp_path, 'done "ok"\n')
    tele = RecordingTele()
    session.tele = tele

    async def instant_run(text):
        return SimpleNamespace(status="done")

    session.brain.run = instant_run  # the order ends in a single loop step
    orders: asyncio.Queue = asyncio.Queue()
    orders.put_nowait(("intent", "busca gatitos"))
    orders.put_nowait(("final", "busca gatitos, con más detalle"))
    feed = NullFeed()
    lines: list[str] = []

    async def main():
        loop_task = asyncio.create_task(
            order_loop(session, orders, wake="", feed=feed, out=lines.append))
        await wait_until(lambda: any(f.get("result") for f in feed.updates),
                         "the order never finished")
        orders.put_nowait(("stop", ""))
        return await loop_task

    assert asyncio.run(main()) == 0
    assert "heard correction: busca gatitos, con más detalle" in lines
    assert {"type": "heard", "kind": "correction",
            "text": "busca gatitos, con más detalle"} in tele.heard_events()
    assert len(session.provider.calls) == 0  # one order ran (the fake one)


# ------------------------------------------- busy utterance: new request?

def test_a_new_request_while_busy_interrupts_and_runs_next(tmp_path):
    # The spec: while busy, the decider's new_request question decides —
    # p >= 0.6 is a NEW, different request: the task is interrupted (like a
    # stop word) and the words run as the NEXT order, never a correction.
    session, started, release = blocking_session(
        tmp_path, ['click 10 10\ndone "uno"\n', 'done "dos"\n'])
    session.decider = FakeDecider({"new_request": 0.9})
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

    code = asyncio.run(main())
    assert code == 0
    assert "ahora en español" not in session.brain.transcript  # not a correction
    assert lines == ["heard order: busca gatitos", "order: busca gatitos",
                     "heard new_request: ahora en español",
                     "heard order: ahora en español", "order: ahora en español"]
    assert not session.killswitch.stopped  # re-armed before the next order
    titles = {t.title: t.status for t in session.tasks.list()}
    assert titles == {"busca gatitos": "done", "ahora en español": "done"}
    # The decider was asked about the busy utterance — with the running task.
    assert session.decider.calls == [
        {"questions": ["new_request"], "text": "ahora en español", "images": 0}]


def test_a_correction_while_busy_stays_a_correction(tmp_path):
    # p < 0.6: the words correct the running task — added to it (the task is
    # NOT interrupted) and never a new order.
    session, started, release = blocking_session(tmp_path)
    session.decider = FakeDecider({"new_request": 0.2})
    orders: asyncio.Queue = asyncio.Queue()
    orders.put_nowait(("final", "busca gatitos"))
    feed = NullFeed()

    async def main():
        loop_task = asyncio.create_task(
            order_loop(session, orders, wake="", feed=feed, out=lambda m: None))
        await started.wait()
        orders.put_nowait(("final", "y toma una captura"))
        await wait_until(lambda: "y toma una captura" in session.brain.transcript,
                         "the correction never reached the brain")
        release.set()
        await wait_until(lambda: any(f.get("result") for f in feed.updates),
                         "the order never finished")
        orders.put_nowait(("stop", ""))
        return await loop_task

    code = asyncio.run(main())
    assert code == 0
    assert not session.killswitch.stopped  # a correction is not a stop
    assert len(session.provider.calls) == 1  # the order ran once, not twice
    assert len(session.decider.calls) == 1  # the decider was asked once


def test_a_decider_failure_leaves_the_utterance_a_correction(tmp_path):
    # The decider unavailable (error): the safe default — the words are a
    # correction added to the task, the task is not interrupted.
    class Broken:
        name = "broken"

        async def decide(self, questions, **kw):
            raise RuntimeError("offline")

    session, started, release = blocking_session(tmp_path)
    session.decider = Broken()  # only the listen question sees the failure
    orders: asyncio.Queue = asyncio.Queue()
    orders.put_nowait(("final", "busca gatitos"))
    feed = NullFeed()

    async def main():
        loop_task = asyncio.create_task(
            order_loop(session, orders, wake="", feed=feed, out=lambda m: None))
        await started.wait()
        orders.put_nowait(("final", "y una captura"))
        await wait_until(lambda: "y una captura" in session.brain.transcript,
                         "the correction never reached the brain")
        release.set()
        await wait_until(lambda: any(f.get("result") for f in feed.updates),
                         "the order never finished")
        orders.put_nowait(("stop", ""))
        return await loop_task

    code = asyncio.run(main())
    assert code == 0
    assert not session.killswitch.stopped
    assert "y una captura" in session.brain.transcript


def test_the_final_of_a_partial_started_order_is_never_a_new_request(tmp_path):
    # The order started from an intent: its final is the SAME utterance
    # finishing — it upgrades the task and the decider is NOT asked, even
    # when it would rate the words a new request.
    session, started, release = blocking_session(tmp_path, ['done "uno"\n'])
    session.decider = FakeDecider({"new_request": 0.95})
    orders: asyncio.Queue = asyncio.Queue()
    orders.put_nowait(("intent", "busca gatitos"))
    feed = NullFeed()

    async def main():
        loop_task = asyncio.create_task(
            order_loop(session, orders, wake="", feed=feed, out=lambda m: None))
        await started.wait()
        orders.put_nowait(("final", "busca gatitos, más largo"))  # the utterance's final
        await wait_until(lambda: "busca gatitos, más largo" in session.brain.transcript,
                         "the final never reached the brain")
        release.set()
        await wait_until(lambda: any(f.get("result") for f in feed.updates),
                         "the order never finished")
        orders.put_nowait(("stop", ""))
        return await loop_task

    code = asyncio.run(main())
    assert code == 0
    assert not session.killswitch.stopped  # never interrupted
    assert session.decider.calls == []  # the decider was never asked
    assert "busca gatitos, más largo" in session.brain.transcript


def test_a_task_that_ends_while_the_decider_is_asked_keeps_the_words(tmp_path):
    # The order ends in the instant the decider is asked about a busy
    # utterance: the words cannot correct a finished task — they run as the
    # next order, nothing is lost.
    from freefall.decide.base import Answer

    class SlowDecider:
        name = "slow"

        def __init__(self):
            self.calls: list[list[str]] = []
            self.go = asyncio.Event()

        async def decide(self, questions, **kw):
            self.calls.append([q.name for q in questions])
            await self.go.wait()
            return [Answer("new_request", "predicate", probability=0.2, backend=self.name)]

    session = make_session(tmp_path, ['done "uno"\n', 'done "dos"\n'])
    started = asyncio.Event()
    release = asyncio.Event()
    finished = asyncio.Event()
    real_run = session.brain.run

    async def gated_run(text):
        started.set()
        await release.wait()
        result = await real_run(text)
        finished.set()
        return result

    session.brain.run = gated_run
    decider = SlowDecider()
    session.decider = decider
    orders: asyncio.Queue = asyncio.Queue()
    orders.put_nowait(("final", "busca gatitos"))
    feed = NullFeed()
    lines: list[str] = []

    async def main():
        loop_task = asyncio.create_task(
            order_loop(session, orders, wake="", feed=feed, out=lines.append))
        await started.wait()
        orders.put_nowait(("final", "ahora en español"))  # busy: the decider is asked
        await wait_until(lambda: decider.calls, "the decider was never asked")
        # The task ends while the decider is still asked; only then does it
        # answer (not a new request: 0.2) — but the task is already gone.
        release.set()
        await wait_until(lambda: finished.is_set(), "order 1 never finished")
        await asyncio.sleep(0.05)  # let the run task be done: dispatch checks it
        decider.go.set()
        await wait_until(lambda: sum(1 for f in feed.updates if f.get("result")) >= 2,
                         "the words never ran as the next order")
        orders.put_nowait(("stop", ""))
        return await loop_task

    code = asyncio.run(main())
    assert code == 0
    assert lines == ["heard order: busca gatitos", "order: busca gatitos",
                     "heard order: ahora en español", "order: ahora en español"]
    assert len(session.provider.calls) == 2  # both orders reached the model


# ------------------------------------------------------------------- instant

def test_an_instant_phrase_runs_without_the_model(tmp_path):
    # Like `run --text`: instant.match comes first, no model call; the lines
    # go through the same safe path (dry-run backend records them).
    session = make_session(tmp_path, None, provider=NoModel())
    orders: asyncio.Queue = asyncio.Queue()
    orders.put_nowait(("final", "nueva pestaña"))
    feed = NullFeed()
    lines: list[str] = []

    async def main():
        loop_task = asyncio.create_task(order_loop(session, orders, wake="", feed=feed, out=lines.append))
        await wait_until(lambda: any(f.get("result") for f in feed.updates), "the instant order never finished")
        orders.put_nowait(("stop", ""))
        return await loop_task

    code = asyncio.run(main())
    assert code == 0
    assert lines == ["heard order: nueva pestaña", "order: nueva pestaña",
                     "instant: press control+t"]
    assert session.provider.calls == 0
    assert any(e.kind == "key_down" and e.key == "t" for e in session.backend.posted)


# ------------------------------------------------------- wake word / stop word

def test_wake_word_filters_and_strips(tmp_path):
    # With --wake freefall: only utterances starting with the word are
    # orders, and the word is stripped from the order text. A final that
    # misses the word is NEVER dropped in silence (Task N): heard kind
    # "no_wake" on the terminal, the words as partial + a hint in the feed.
    # The wake word alone is not a miss (the user said the word): silent.
    session = make_session(tmp_path, 'done "ok"\n')
    orders: asyncio.Queue = asyncio.Queue()
    orders.put_nowait(("final", "hola"))                               # no wake word: a visible miss
    orders.put_nowait(("final", "freefall"))                           # the wake word alone: not an order
    orders.put_nowait(("final", "FREEFALL, busca gatitos en internet"))  # the order
    feed = NullFeed()
    lines: list[str] = []

    async def main():
        loop_task = asyncio.create_task(order_loop(session, orders, wake="freefall", feed=feed, out=lines.append))
        await wait_until(lambda: any(f.get("result") for f in feed.updates), "the order never finished")
        orders.put_nowait(("stop", ""))
        return await loop_task

    code = asyncio.run(main())
    assert code == 0
    assert lines == ["heard no_wake: hola",
                     "(sin «freefall», ignorado): hola",
                     "heard order: busca gatitos en internet",
                     "order: busca gatitos en internet"]
    miss = next(f for f in feed.updates if f.get("hint"))
    assert miss["partial"] == "hola"
    assert miss["hint"] == "empieza con «Freefall»"
    assert miss["phase"] == "listening"
    assert [t.title for t in session.tasks.list()] == ["busca gatitos en internet"]
    assert len(session.provider.calls) == 1  # the stripped text reached the model once


def test_a_wake_miss_while_busy_is_on_the_record_not_an_order(tmp_path):
    # A final that misses the wake word while the agent works: on the record
    # and the terminal (it used to vanish), NEVER an order and never a
    # correction of the running task; the status carries the words + hint
    # without touching the phase (the brain owns it while busy).
    session, started, release = blocking_session(tmp_path)
    orders: asyncio.Queue = asyncio.Queue()
    orders.put_nowait(("final", "freefall busca gatitos"))
    feed = NullFeed()
    lines: list[str] = []

    async def main():
        loop_task = asyncio.create_task(order_loop(session, orders, wake="freefall",
                                                   feed=feed, out=lines.append))
        await started.wait()
        orders.put_nowait(("final", "hola"))
        await wait_until(lambda: any(f.get("hint") for f in feed.updates),
                         "the wake miss never reached the status file")
        release.set()
        await wait_until(lambda: any(f.get("result") for f in feed.updates),
                         "the order never finished")
        orders.put_nowait(("stop", ""))
        return await loop_task

    code = asyncio.run(main())
    assert code == 0
    assert lines == ["heard order: busca gatitos", "order: busca gatitos",
                     "heard no_wake: hola", "(sin «freefall», ignorado): hola"]
    miss = next(f for f in feed.updates if f.get("hint"))
    assert miss == {"partial": "hola", "hint": "empieza con «Freefall»"}
    assert not session.killswitch.stopped  # a miss is not a stop
    assert "hola" not in session.brain.transcript  # never a correction
    assert len(session.provider.calls) == 1  # the order ran once, not twice


def test_stop_words_tolerate_case_accents_and_punctuation():
    for word in ("para", "stop", "detente", "cancela", "basta", "cancel"):
        assert is_stop_word(word)
        assert is_stop_word(word.upper())
        assert is_stop_word(f"¡{word}!")
        assert is_stop_word(f"{word}.")
    assert not is_stop_word("para, abre firefox")
    assert not is_stop_word("no para")
    assert not is_stop_word("hola")
    assert not is_stop_word("")


def test_strip_wake_word():
    assert strip_wake("abre firefox", None) == "abre firefox"  # no wake word: pass-through
    assert strip_wake("Freefall, abre Firefox", "freefall") == "abre Firefox"
    assert strip_wake("freefall abre firefox", "freefall") == "abre firefox"  # comma optional
    assert strip_wake("FREEFALL, SUBE LA PÁGINA", "freefall") == "SUBE LA PÁGINA"
    assert strip_wake("hola", "freefall") is None  # does not start with the wake word
    assert strip_wake("Freefall", "freefall") is None  # the wake word alone is not an order


# ---------------------------------------------------------------- serial orders

def test_two_orders_run_one_after_another(tmp_path):
    # The session runs every order heard, serially: the second order waits
    # for the first to finish, each gets its own TaskStore task, done after.
    session = make_session(tmp_path, ['click 10 10\ndone "uno"\n', 'done "dos"\n'])
    active: list[str] = []
    max_active = [0]
    real_run = session.brain.run

    async def counting_run(text):
        active.append(text)
        max_active[0] = max(max_active[0], len(active))
        try:
            return await real_run(text)
        finally:
            active.pop()

    session.brain.run = counting_run
    orders: asyncio.Queue = asyncio.Queue()
    orders.put_nowait(("final", "busca gatitos en internet"))
    feed = NullFeed()
    lines: list[str] = []

    async def wait_results(count: int) -> None:
        for _ in range(300):
            if sum(1 for f in feed.updates if f.get("result")) >= count:
                return
            await asyncio.sleep(0.01)
        pytest.fail(f"only {sum(1 for f in feed.updates if f.get('result'))} of {count} orders finished")

    async def main():
        loop_task = asyncio.create_task(order_loop(session, orders, wake="", feed=feed, out=lines.append))
        # The second order is heard once the first finished (the spec: while
        # busy, words are corrections; a new order starts when idle).
        await wait_results(1)
        orders.put_nowait(("final", "cuenta un chiste"))
        await wait_results(2)
        orders.put_nowait(("stop", ""))
        return await loop_task

    code = asyncio.run(main())
    assert code == 0
    assert max_active[0] == 1  # never two brain.run at once
    assert lines == ["heard order: busca gatitos en internet", "order: busca gatitos en internet",
                     "heard order: cuenta un chiste", "order: cuenta un chiste"]
    tasks = session.tasks.list()
    assert [t.title for t in tasks] == ["busca gatitos en internet", "cuenta un chiste"]
    assert all(t.status == "done" for t in tasks)
    assert len(session.provider.calls) == 2  # each order reached the model once


# ---------------------------------------------------------------- half-duplex

def test_half_duplex_drops_mic_chunks_while_the_agent_speaks():
    # While Freefall speaks (and for the tail after), mic chunks are dropped:
    # the VAD never sees them, so Piper's own voice is never an order.
    async def source():
        for pcm in (b"a", b"b", b"c", b"d", b"e", b"f"):
            yield pcm, RATE

    async def main():
        times = iter([0.0, 0.1, 0.2, 0.25, 0.4, 0.6])
        flags = iter([True, True, False, False, False, False])
        got = [pcm async for pcm, _ in
               half_duplex(source(), lambda: next(flags), tail_s=0.3, clock=lambda: next(times))]
        return got

    # a, b dropped (speaking); c, d dropped (tail: last spoke at 0.1, the
    # tail runs to 0.4); e passes at 0.4 (0.4 - 0.1 is no longer < 0.3), f too.
    assert asyncio.run(main()) == [b"e", b"f"]


def test_half_duplex_passes_everything_when_the_agent_is_silent():
    async def source():
        for pcm in (b"a", b"b", b"c"):
            yield pcm, RATE

    async def main():
        got = [pcm async for pcm, _ in half_duplex(source(), lambda: False)]
        return got

    assert asyncio.run(main()) == [b"a", b"b", b"c"]


# ------------------------------------------------------ Esc x2 stops one order

def test_killswitch_reset_rearms_the_switch():
    # The session re-arms the switch after Esc x2 (or a stop word) so the
    # next order still runs: reset clears the stop and the Esc memory.
    ks = KillSwitch()
    assert ks.on_escape(0.0) is False
    assert ks.on_escape(0.5) is True  # Esc x2 within the window
    assert ks.stopped and ks.reason == "Esc pressed twice"
    ks.reset()
    assert not ks.stopped and ks.reason is None
    assert ks.on_escape(10.0) is False  # the Esc memory was cleared too
    assert not ks.stopped
    ks.trigger("stop word heard")
    assert ks.stopped  # and it can be triggered again


def test_escalation_stops_the_current_order_only(tmp_path):
    # Esc x2 (the killswitch) ends the CURRENT task; the session re-arms the
    # switch and keeps listening, so the next order still runs.
    session, started, release = blocking_session(tmp_path, 'click 10 10\ndone "uno"\n')
    orders: asyncio.Queue = asyncio.Queue()
    orders.put_nowait(("final", "busca gatitos"))
    feed = NullFeed()
    lines: list[str] = []

    async def main():
        loop_task = asyncio.create_task(order_loop(session, orders, wake="", feed=feed, out=lines.append))
        await started.wait()
        session.killswitch.trigger("Esc x2")  # the user stops the current task
        release.set()
        await wait_until(lambda: sum(1 for f in feed.updates if f.get("result")) >= 1,
                         "order 1 never finished")
        orders.put_nowait(("final", "cuenta un chiste"))
        await wait_until(lambda: sum(1 for f in feed.updates if f.get("result")) >= 2,
                         "order 2 never finished")
        orders.put_nowait(("stop", ""))
        return await loop_task

    code = asyncio.run(main())
    assert code == 0
    results = [f["result"] for f in feed.updates if f.get("result")]
    assert results == ["stopped", "done"]  # the stopped order, then the next one ran
    assert lines == ["heard order: busca gatitos", "order: busca gatitos",
                     "heard order: cuenta un chiste", "order: cuenta un chiste"]
    # Both tasks reach the store's only terminal state (the store has no
    # "stopped" status): the run's outcome lives in the status file's result.
    titles = {t.title: t.status for t in session.tasks.list()}
    assert titles == {"busca gatitos": "done", "cuenta un chiste": "done"}
    assert not session.killswitch.stopped  # re-armed: the session lives on


# ---------------------------------------------------------------- status file

def test_status_file_path_follows_xdg_runtime_dir(tmp_path, monkeypatch):
    runtime = tmp_path / "runtime"
    monkeypatch.setenv("XDG_RUNTIME_DIR", str(runtime))
    assert default_path() == runtime / "freefall" / "status.json"


def test_status_file_atomic_write_and_stopped_on_close(tmp_path, monkeypatch):
    runtime = tmp_path / "runtime"
    monkeypatch.setenv("XDG_RUNTIME_DIR", str(runtime))
    feed = StatusFeed(lang="es")
    feed.update(phase="thinking", task="busca gatitos", partial="busca ga")
    doc = read_status()
    assert doc is not None
    assert doc["v"] == 1 and doc["pid"] == os.getpid()
    assert doc["phase"] == "thinking" and doc["task"] == "busca gatitos"
    assert doc["partial"] == "busca ga" and doc["lang"] == "es"
    assert doc["result"] == ""
    # Atomic: the tmp file is gone (os.replace), and the directory is 0700.
    assert not (runtime / "freefall" / "status.json.tmp").exists()
    assert oct((runtime / "freefall").stat().st_mode)[-3:] == "700"
    feed.close()
    assert read_status()["phase"] == "stopped"
    feed.update(phase="acting")  # after close: dropped, the session ended
    assert read_status()["phase"] == "stopped"


def test_status_file_truncates_untrusted_text_and_fits_2kb(tmp_path):
    path = tmp_path / "status.json"
    feed = StatusFeed(path)
    feed.update(partial="x" * 5000, task="ñ" * 5000, action="click 1 1", say="z" * 5000)
    doc = read_status(path)
    assert len(doc["partial"]) <= 200 and len(doc["task"]) <= 200 and len(doc["say"]) <= 200
    assert len(path.read_bytes()) <= 2048


def test_status_file_heartbeat_refreshes_ts(tmp_path):
    path = tmp_path / "status.json"

    async def main():
        feed = StatusFeed(path, heartbeat_s=0.05)
        feed.start()
        first = read_status(path)
        await asyncio.sleep(0.15)
        second = read_status(path)
        feed.close()
        return first, second

    first, second = asyncio.run(main())
    assert second["ts"] > first["ts"]  # the heartbeat keeps the file fresh
    assert read_status(path)["phase"] == "stopped"


def test_status_file_freshness_rules():
    now = time.time()
    assert is_stale(None)  # missing
    assert is_stale({"ts": "nope", "phase": "idle"})  # unparseable ts
    assert not is_stale({"ts": now, "phase": "acting"}, now=now)
    assert is_stale({"ts": now - 31, "phase": "acting"}, now=now)  # active: 30 s
    assert not is_stale({"ts": now - 31, "phase": "listening"}, now=now)  # idle: 120 s
    assert is_stale({"ts": now - 121, "phase": "idle"}, now=now)


def test_result_word_maps_brain_statuses_to_the_contract():
    assert result_word("done") == "done"
    assert result_word("error") == "failed"
    assert result_word("stopped") == "stopped"
    assert result_word("unverified") == "unverified"
    assert result_word("max_turns") == ""  # anything else: the contract has no word
    assert result_word("") == ""


# ------------------------------------------------------------- the CLI itself

class FakeBackend:
    name = "fake"

    def grab(self, display, max_edge):
        return Image.new("RGB", (128, 96), "white")


def _patch_cli(monkeypatch, tmp_path, provider, decider):
    """Everything `cli.main` touches outside the process: displays, capture,
    provider, decider and the config. The input backend stays the real
    dry-run one (nothing is injected); the mic is a WAV file."""
    monkeypatch.setattr(displays, "list_displays", lambda: [DISPLAY])
    monkeypatch.setattr(displays, "cursor_position", lambda: (10, 10))
    monkeypatch.setattr(backends, "make_backend", lambda *a, **kw: FakeBackend())
    monkeypatch.setattr("freefall.providers.get_provider", lambda spec, cfg=None: provider)
    monkeypatch.setattr("freefall.decide.get_decider", lambda spec, cfg=None: decider)

    def _load_config(*a, **kw):
        # The real load_config applies CLI overrides on top of the defaults;
        # honour them so a flag like --early-intent reaches the config.
        cfg = Config(provider="fake:s", decider="local", data_dir=str(tmp_path),
                     runs_dir=str(tmp_path), stt="fake:busca gatitos en internet")
        overrides = a[1] if len(a) > 1 else kw.get("overrides") or {}
        for key, value in overrides.items():
            if value is not None and hasattr(cfg, key):
                setattr(cfg, key, value)
        return cfg

    monkeypatch.setattr(cli, "load_config", _load_config)


def test_cli_listen_runs_every_heard_order_from_a_wav(tmp_path, monkeypatch, capsys):
    # End to end, offline: a WAV file stands in for the microphone (VAD ->
    # FakeSTT -> decider -> order_loop -> brain), the dry-run backend records
    # every injected key, and the status file tells the story.
    runtime = tmp_path / "runtime"
    monkeypatch.setenv("XDG_RUNTIME_DIR", str(runtime))
    monkeypatch.setenv("FREEFALL_UI_LANG", "")  # run_listen exports it; keep the test env clean
    wav = tmp_path / "speech.wav"
    write_wav(wav, silence(0.3) + tone(2.5) + silence(0.8), RATE)
    provider = FakeProvider(script='done "uno"\n')
    decider = FakeDecider({"addressed_to_agent": 0.95, "intent_complete": 0.9, "risk": 0, "step_done": 0.9})
    _patch_cli(monkeypatch, tmp_path, provider, decider)

    assert cli.main(["listen", "--voice-file", str(wav), "--no-tap", "--lang", "es"]) == 0
    out = capsys.readouterr().out
    assert "order: busca gatitos en internet" in out
    assert len(provider.calls) == 1  # the heard order reached the model once
    tasks = TaskStore(tmp_path / "tasks.sqlite").list()
    assert [t.title for t in tasks] == ["busca gatitos en internet"]
    assert all(t.status == "done" for t in tasks)
    doc = read_status(runtime / "freefall" / "status.json")
    assert doc["phase"] == "stopped"  # clean exit (the WAV ran out)
    assert doc["result"] == "done"
    assert doc["lang"] == "es"


@pytest.mark.parametrize("flag,wired", [([], False), (["--early-intent"], True)])
def test_cli_listen_early_intent(tmp_path, monkeypatch, flag, wired):
    # The robustness spec: listen waits for the FINAL utterance — the voice
    # pipeline gets NO on_intent, so a partial can never start an order.
    # --early-intent wires the partial intent back (act while speaking).
    import freefall.audio as audio

    runtime = tmp_path / "runtime"
    monkeypatch.setenv("XDG_RUNTIME_DIR", str(runtime))
    monkeypatch.setenv("FREEFALL_UI_LANG", "")
    wav = tmp_path / "speech.wav"
    write_wav(wav, silence(0.3) + tone(2.5) + silence(0.8), RATE)
    provider = FakeProvider(script='done "uno"\n')
    decider = FakeDecider({"addressed_to_agent": 0.95, "intent_complete": 0.9, "risk": 0, "step_done": 0.9})
    _patch_cli(monkeypatch, tmp_path, provider, decider)
    captured: dict = {}
    real_pipeline = audio.VoicePipeline

    def capture(*a, **kw):
        captured.update(kw)
        return real_pipeline(*a, **kw)

    monkeypatch.setattr(audio, "VoicePipeline", capture)
    assert cli.main(["listen", "--voice-file", str(wav), "--no-tap", "--lang", "es", *flag]) == 0
    assert callable(captured["on_final"])  # the final always starts orders
    assert (captured["on_intent"] is not None) is wired


def test_cli_listen_and_run_share_the_session_setup(monkeypatch, tmp_path):
    # The refactor: both commands build the session through the same
    # _open_session (run's behaviour is unchanged; listen reuses it). The
    # replan watch rides along: on in `run`, off in `listen` — there the user
    # never touches mouse or keyboard, so the screen moves on the agent's own
    # account far more often than the plan goes stale (config key
    # listen_replan_watch, default False).
    calls = []

    async def fake_open(args, cfg, *, replan_watch=True):
        calls.append((args, replan_watch))
        return None  # _open_session already printed why and cleaned up

    monkeypatch.setattr(cli, "_open_session", fake_open)
    monkeypatch.setattr(cli, "load_config", lambda *a, **kw: Config(
        provider="fake:s", decider="local", data_dir=str(tmp_path), runs_dir=str(tmp_path)))
    assert cli.main(["run", "--text", "hola", "--no-tap"]) == 2
    assert cli.main(["listen", "--no-tap"]) == 2
    assert len(calls) == 2  # one session setup per command
    assert calls[0][1] is True  # run: the watch on
    assert calls[1][1] is False  # listen: the watch off