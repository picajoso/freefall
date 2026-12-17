"""Respect a NO (Task K, item 4).

The live bypass (.session-3.jsonl): the close bind was confirmed NO, and the
model kept the same order and typed a hyprctl kill pipeline instead — the
same effect by another route. Now a NO (or a timeout) on a destructive
effect is remembered for the REST OF THE ORDER: the planner gets feedback
that the effect is dead, and a later line of the same effect is DENIED
WITHOUT asking. Close and kill are one effect family.

Offline: fake provider/decider, dry-run backend, no real input, no model.
"""
from __future__ import annotations

import asyncio

from freefall.act.executor import Executor
from freefall.act.quartz import DryRunBackend
from freefall.brain import Brain, BrainConfig
from freefall.brain.loop import NO_RETRY_FEEDBACK
from freefall.capture.ring import FrameRing
from freefall.clock import ActionTiming, SessionClock
from freefall.commands import parse_line
from freefall.decide.fake import FakeDecider
from freefall.providers.fake import FakeProvider
from freefall.safety.gate import SafetyGate
from freefall.safety.killswitch import KillSwitch
from freefall.types import DisplayGeometry, Frame

DISPLAY = DisplayGeometry(1, 0, 0, 1512, 982, 2.0)


def build():
    """A brain whose gate asks for real (live) and whose user says NO."""
    clock = SessionClock()
    ring = FrameRing()
    ring.push(Frame(b"\xff\xd8jpeg", 1280, 831, clock.now(), display=DISPLAY))
    ks = KillSwitch()
    decider = FakeDecider({"risk": 0, "step_done": 0.9})
    asked: list[str] = []

    async def no(cmd, verdict, target=None):
        asked.append(cmd.raw)
        return False  # the user said NO

    brain = Brain(
        provider=FakeProvider(script='done "x"\n'),
        decider=decider,
        ring=ring,
        executor=Executor(DryRunBackend(), clock, ks),
        gate=SafetyGate(decider, live=True, confirm=no),
        clock=clock,
        killswitch=ks,
        config=BrainConfig(max_turns=1),
        printer=lambda msg: None,
    )
    brain.task = "test task"
    return brain, asked


def dispatch(brain, line):
    cmd = parse_line(line)
    frame = brain.ring.newest()
    t = ActionTiming(turn=1, index=1, command=cmd.raw, frame_t=frame.t)
    asyncio.run(brain._dispatch(cmd, t, frame))
    return t


def test_a_no_on_a_close_bind_is_remembered_for_the_order():
    brain, asked = build()
    dispatch(brain, "press cmd+q")
    assert asked == ["press cmd+q"]  # it asked once
    assert brain._denied_effects == {"close"}
    assert any("did NOT approve" in f for f in brain.feedback)  # planner told


def test_the_same_effect_is_denied_without_asking():
    brain, asked = build()
    dispatch(brain, "press cmd+q")
    brain.feedback.clear()
    t = dispatch(brain, "press cmd+w")  # another close bind, same effect
    assert asked == ["press cmd+q"]  # the second one never asked
    assert t.extra["verdict"] == "deny"
    assert any("user did not approve this effect" in c for c in brain.confirmed)
    assert any(NO_RETRY_FEEDBACK.format(action="press cmd+w") == f for f in brain.feedback)


def test_close_and_kill_are_one_family():
    # The real bypass: a denied close bind, then a typed kill command.
    brain, asked = build()
    dispatch(brain, "press cmd+q")
    brain.feedback.clear()
    t = dispatch(brain, 'type "killall firefox"')
    assert asked == ["press cmd+q"]  # the kill route never asked
    assert t.extra["verdict"] == "deny"
    assert brain._denied_effects == {"close"}  # the family stays closed


def test_a_different_action_still_runs():
    brain, asked = build()
    dispatch(brain, "press cmd+q")
    t = dispatch(brain, "press cmd+t")  # opens a tab: not the denied effect
    assert t.extra["verdict"] == "allow"
    assert asked == ["press cmd+q"]


def test_a_policy_deny_does_not_poison_the_effect():
    # A denial the user never saw (a deny rule) is not a NO: the effect is
    # not remembered, a later close bind still asks.
    brain, asked = build()
    brain.gate.typed = "sudo rm"  # makes the next type line a policy deny
    dispatch(brain, 'type " -rf /"')
    assert asked == []
    assert brain._denied_effects == set()
    dispatch(brain, "press cmd+q")
    assert asked == ["press cmd+q"]  # still asks: no NO was given
