"""Tarea A: the plan-B hint, the A-B-A-B cycle guard and the strict verifier.

Part 1 (plan B, ported from icode-dive sidecar/internal/agent/prompt.go and
loop.go): when three consecutive turns end with actions that drew no visible
effect (or with a guard hold), the brain adds one prescriptive feedback —
re-observe, scroll, find "text", a keyboard shortcut, or done with the reason
— and restarts the counter. The guards keep holding; the planner gets a
concrete plan B instead of holds alone.

Part 2 (cycle guard, ported from MiniSkydive runtime.py _detect_cycle): on the
sequence of mutating-action signatures (_effect_signature), a period-2 or
period-3 pattern repeated twice in a row holds the action that would complete
the third round, with the loop shown in the feedback and a held_cycle event.

Part 3 (strict verifier, MiniSkydive agent/prompts.py): dq.step_done checks
EVERY part of the task in the latest capture, and a run in which a loop was
detected passes "Loop detected in this run: be strict" to the verifier.

No real desktop, no real input: fake provider, live mode with a dry-run
backend, in-memory frames.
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
from freefall.types import DisplayGeometry, Frame

DISPLAY = DisplayGeometry(1, 0, 0, 1512, 982, 2.0)

A = "click 100 100"  # signature: click 96 96
B = "click 312 312"  # signature: click 312 312 (312 is on the 24 px grid)
C = "click 528 528"  # signature: click 528 528


def make(script, **cfg):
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
        config=BrainConfig(**{"max_turns": 3, "early_done_threshold": None, **cfg}),
        printer=lambda msg: None,
    )
    return brain, provider, backend, decider


def react_to_every_action(brain):
    """The screen reacts to every action: a changed frame lands in the ring
    right after each execute. The no-visible-effect detector never marks
    anything, so any hold in these tests can only come from the cycle guard."""
    real = brain.executor.execute

    async def execute(cmd, frame):
        res = await real(cmd, frame)
        brain.ring.push(Frame(b"\xff\xd8changed", 1280, 831, brain.clock.now()))
        return res

    brain.executor.execute = execute


def mouse_downs(backend):
    return [e.kind for e in backend.posted].count("mouse_down")


# ------------------------------------------------------------------ plan B hint


def test_three_consecutive_stuck_turns_add_the_plan_b_hint_once():
    # Turn 1: the click runs and draws nothing (marked no-effect at the start
    # of turn 2 -> stuck turn 1). Turn 2 repeats it and is held (stuck turn 2).
    # Turn 3 clicks a new spot, again nothing (stuck turn 3): the hint fires
    # and reaches turn 4's context, the turn that says done.
    scripts = [f"{A}\n", f"{A}\n", f"{B}\n", 'done "x"\n']
    brain, provider, backend, decider = make(scripts, max_turns=4, dry_run=False,
                                             app_response_timeout_s=0.01)
    events = []
    brain._log = lambda type_, **fields: events.append(type_)
    result = asyncio.run(brain.run("tap the buttons"))
    assert result.status == "done" and result.turns == 4
    assert mouse_downs(backend) == 2  # turn 2's repeat was held
    assert any("(held: no visible effect last time)" in c for c in brain.confirmed)
    ctx4 = provider.calls[3]["messages"][1].content
    assert "Several actions in a row had no visible effect. Do not repeat them." in ctx4
    assert 'scroll to reveal hidden targets, use find "text" to locate the target' in ctx4
    assert 'finish with done "could not ...: <reason>"' in ctx4
    assert "plan_b_hint" in events
    # The hint fires once and the counter restarts; the run is flagged as a
    # loop for the strict verifier.
    assert brain._stuck_streak == 0 and brain._loop_seen
    assert any("Loop detected in this run: be strict" in c["text"]
               for c in decider.calls if "step_done" in c["questions"])


def test_a_turn_without_a_stuck_event_breaks_the_streak():
    # Stuck turn 1, then a turn that acts on nothing (no pending effect, no
    # hold), then stuck turn 3: not consecutive, so no hint ever fires.
    scripts = [f"{A}\n", 'say "looking"\n', f"{B}\n", 'done "x"\n']
    brain, provider, backend, _ = make(scripts, max_turns=4, dry_run=False,
                                       app_response_timeout_s=0.01)
    events = []
    brain._log = lambda type_, **fields: events.append(type_)
    result = asyncio.run(brain.run("tap the buttons"))
    assert result.status == "done" and result.turns == 4
    assert "plan_b_hint" not in events
    assert not brain._loop_seen
    assert brain._stuck_streak == 1  # turn 3 restarted it, it did not reach 3
    # The hint never reached any context.
    assert not any("Several actions in a row" in c["messages"][1].content for c in provider.calls)


def test_dry_run_never_adds_the_plan_b_hint():
    # The no-effect guard and the hints are live-only: a dry run that changes
    # no screen says nothing.
    scripts = [f"{A}\n", f"{A}\n", f"{B}\n", 'done "x"\n']
    brain, provider, backend, _ = make(scripts, max_turns=4, app_response_timeout_s=0.01)
    asyncio.run(brain.run("tap the buttons"))
    assert mouse_downs(backend) == 3  # dry run simulates every click
    assert not any("Several actions in a row" in c["messages"][1].content for c in provider.calls)
    assert not brain._loop_seen


# -------------------------------------------------------------- cycle guard


def test_a_b_a_b_then_a_is_held_as_a_cycle():
    # The screen reacts to every action (the no-effect guard never marks),
    # yet A, B, A, B is a period-2 pattern repeated twice: the fifth action,
    # which would complete the third round, is held. Trying it again is held
    # again (the held action never enters the window).
    scripts = [f"{A}\n", f"{B}\n", f"{A}\n", f"{B}\n", f"{A}\n", f"{A}\n", 'done "x"\n']
    brain, provider, backend, _ = make(scripts, max_turns=7, dry_run=False,
                                       app_response_timeout_s=0.01)
    react_to_every_action(brain)
    events = []
    brain._log = lambda type_, **fields: events.append(type_)
    result = asyncio.run(brain.run("toggle the two buttons"))
    assert result.status == "done" and result.turns == 7
    assert mouse_downs(backend) == 4  # the fifth and sixth clicks were held
    holds = [c for c in brain.confirmed if "(held: going round in a loop)" in c]
    assert len(holds) == 2
    # The feedback reaches the next turn's context with the loop spelled out.
    ctx = provider.calls[6]["messages"][1].content
    assert f"NOT run: you are going round in a loop (click 96 96, click 312 312, " \
           f"click 96 96, click 312 312); change strategy" in ctx
    assert events.count("held_cycle") == 2
    assert brain._loop_seen


def test_a_b_c_a_b_c_then_a_is_held_as_a_cycle():
    scripts = [f"{A}\n", f"{B}\n", f"{C}\n"] * 2 + [f"{A}\n", 'done "x"\n']
    brain, provider, backend, _ = make(scripts, max_turns=8, dry_run=False,
                                       app_response_timeout_s=0.01)
    react_to_every_action(brain)
    events = []
    brain._log = lambda type_, **fields: events.append(type_)
    result = asyncio.run(brain.run("cycle through three buttons"))
    assert result.status == "done" and result.turns == 8
    assert mouse_downs(backend) == 6  # the seventh click was held
    assert "held_cycle" in events
    # The loop spelled out reaches the last turn's context.
    ctx = provider.calls[7]["messages"][1].content
    assert "NOT run: you are going round in a loop (click 96 96, click 312 312, " \
           "click 528 528, click 96 96, click 312 312, click 528 528); change strategy" in ctx


def test_a_pattern_not_repeated_twice_is_not_held():
    # A, B, A: the period is not repeated twice yet, nothing is held.
    scripts = [f"{A}\n", f"{B}\n", f"{A}\n", 'done "x"\n']
    brain, provider, backend, _ = make(scripts, max_turns=4, dry_run=False,
                                       app_response_timeout_s=0.01)
    react_to_every_action(brain)
    events = []
    brain._log = lambda type_, **fields: events.append(type_)
    result = asyncio.run(brain.run("tap around"))
    assert result.status == "done" and result.turns == 4
    assert mouse_downs(backend) == 3
    assert "held_cycle" not in events
    assert not brain._loop_seen


def test_dry_run_never_guards_cycles():
    scripts = [f"{A}\n", f"{B}\n", f"{A}\n", f"{B}\n", f"{A}\n", 'done "x"\n']
    brain, provider, backend, _ = make(scripts, max_turns=6, app_response_timeout_s=0.01)
    asyncio.run(brain.run("toggle the two buttons"))
    assert mouse_downs(backend) == 5  # dry run simulates every click
    assert not any("going round in a loop" in c for c in brain.confirmed)
    assert not brain._cycle_sigs  # the guard is live-only


def test_cycle_period_detection():
    from freefall.brain.loop import _cycle_period

    assert _cycle_period([]) == 0
    assert _cycle_period(["A"]) == 0
    assert _cycle_period(["A", "B", "A"]) == 0  # period 2 needs both halves
    assert _cycle_period(["A", "B", "A", "B"]) == 2
    assert _cycle_period(["A", "B", "C", "A", "B", "C"]) == 3
    assert _cycle_period(["A", "B", "C", "A", "B"]) == 0  # period 3 incomplete


# ------------------------------------------------------- the strict verifier


def test_step_done_checks_every_part_and_never_rubber_stamps():
    from freefall.decide import base as dq

    q = dq.step_done()
    assert "EVERY part of the task text" in q.instructions
    assert "Never say the task is done when a requested change is not visible" in q.instructions
    # The old single-sentence wording is gone.
    assert "WHOLE task complete" not in q.instructions


def test_the_verifier_is_told_to_be_strict_after_a_loop():
    # A run with a cycle hold then a done: every step_done question of the
    # run carries the note (the done verification and, when enabled, the
    # overlapped early check).
    scripts = [f"{A}\n", f"{B}\n", f"{A}\n", f"{B}\n", f"{A}\n", 'done "x"\n']
    brain, provider, backend, decider = make(scripts, max_turns=6, dry_run=False,
                                             app_response_timeout_s=0.01)
    react_to_every_action(brain)
    result = asyncio.run(brain.run("toggle the two buttons"))
    assert result.status == "done"
    assert mouse_downs(backend) == 4
    done_calls = [c for c in decider.calls if "step_done" in c["questions"]]
    assert done_calls and all("Loop detected in this run: be strict" in c["text"] for c in done_calls)


def test_no_loop_note_when_no_loop_was_detected():
    scripts = [f"{A}\n", 'done "x"\n']
    brain, provider, backend, decider = make(scripts, max_turns=2, dry_run=False,
                                             app_response_timeout_s=0.01)
    react_to_every_action(brain)
    result = asyncio.run(brain.run("tap the button"))
    assert result.status == "done"
    done_calls = [c for c in decider.calls if "step_done" in c["questions"]]
    assert done_calls and all("be strict" not in c["text"] for c in done_calls)