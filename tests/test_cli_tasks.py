"""CLI task lifecycle: `freefall run --text X` treats X as a NEW task.

These mirror the sequence cli.py _run_async performs around brain.run with a
shared TaskStore: activate the task before the run and mark it done when the
run ends done. Without that, Brain._run (which only adds a task when none is
active) lets a stale task hijack the next run's context.
"""
import asyncio

from freefall.act.executor import Executor
from freefall.act.quartz import DryRunBackend
from freefall.brain import Brain, BrainConfig
from freefall.capture.ring import FrameRing
from freefall.clock import SessionClock
from freefall.decide.fake import FakeDecider
from freefall.providers.fake import FakeProvider
from freefall.safety.gate import SafetyGate
from freefall.safety.killswitch import KillSwitch
from freefall.tasks import TaskStore
from freefall.types import DisplayGeometry, Frame

DISPLAY = DisplayGeometry(1, 0, 0, 1512, 982, 2.0)


def cli_run(store: TaskStore, script: str, task_text: str, max_turns: int = 3):
    """One `freefall run --text ...` in test form (dry-run), against `store`."""
    clock = SessionClock()
    ring = FrameRing()
    ring.push(Frame(b"\xff\xd8jpeg", 1280, 831, clock.now(), display=DISPLAY))
    backend = DryRunBackend()
    ks = KillSwitch()
    provider = FakeProvider(script=script, chunk=5)
    decider = FakeDecider({"risk": 0, "step_done": 0.9})
    brain = Brain(
        provider=provider,
        decider=decider,
        ring=ring,
        executor=Executor(backend, clock, ks),
        gate=SafetyGate(decider),
        clock=clock,
        killswitch=ks,
        tasks=store,
        config=BrainConfig(max_turns=max_turns),
        printer=lambda msg: None,
    )
    store_task = store.add(task_text, activate=True)  # the CLI fix
    result = asyncio.run(brain.run(task_text))
    if result.status == "done":
        store.done(store_task.id)
    return provider, result


def test_a_second_run_gets_its_own_active_task():
    store = TaskStore()
    _provider1, result1 = cli_run(store, 'click 10 10\ndone "ok"\n', "first task")
    assert result1.status == "done"

    provider2, result2 = cli_run(store, 'click 20 20\n', "second task", max_turns=1)
    assert result2.status == "max_turns"
    ctx2 = provider2.calls[0]["messages"][1].content
    assert "[active] second task" in ctx2
    assert "first task" not in ctx2  # done tasks leave the summary
    assert {t.title: t.status for t in store.list()} == {"first task": "done", "second task": "active"}


def test_a_task_left_active_by_an_unfinished_run_cannot_hijack_the_next():
    store = TaskStore()
    _provider1, result1 = cli_run(store, 'click 10 10\n', "first task", max_turns=1)
    assert result1.status == "max_turns"
    assert store.active().title == "first task"  # not done: it stays, but queued

    provider2, result2 = cli_run(store, 'click 20 20\ndone "ok"\n', "second task")
    assert result2.status == "done"
    ctx2 = provider2.calls[0]["messages"][1].content
    assert "[active] second task" in ctx2
    assert "[active] first task" not in ctx2
    assert store.get(store.list()[0].id).status == "queued"  # deactivated, not done
