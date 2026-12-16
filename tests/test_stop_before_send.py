"""The brake is honoured right before every send (Tarea G).

The brain checked the kill switch and ``interrupted`` only on entry to
``_dispatch``. A stop that landed while the line was waiting for the gate — a
confirmation dialog the user answered yes to, the next line of the same turn,
the rest of an instant batch — still sent it. Now a stopped run sends nothing
more and the line is recorded as skipped (not as failed or denied, so an
interrupt stays an interrupt). The server sink re-checks too, right before the
line leaves the process.

No model calls beyond the fake provider, no real OS input, no real desktop.
"""

import asyncio

import pytest

from freefall.act.executor import Executor
from freefall.act.quartz import DryRunBackend
from freefall.brain import Brain, BrainConfig
from freefall.brain.loop import STOPPED_BEFORE_SEND
from freefall.capture.ring import FrameRing
from freefall.clock import ActionTiming, SessionClock
from freefall.commands import parse_line
from freefall.decide.fake import FakeDecider
from freefall.providers.fake import FakeProvider
from freefall.safety.gate import SafetyGate
from freefall.safety.killswitch import KillSwitch
from freefall.server.dispatch import WireSink
from freefall.types import DisplayGeometry, Frame

DISPLAY = DisplayGeometry(1, 0, 0, 1512, 982, 2.0)


class Gate(SafetyGate):
    """Runs ``hook(cmd)`` inside every assess, so a test can stop the run at a
    precise moment: while the gate is deciding or asking, before the send."""

    def __init__(self, *a, hook=None, **kw):
        super().__init__(*a, **kw)
        self.hook = hook

    async def assess(self, cmd, frame=None, context=""):
        if self.hook is not None:
            self.hook(cmd)
        return await super().assess(cmd, frame, context)


def build(hook=None, risk=0, **cfg):
    clock = SessionClock()
    ring = FrameRing()
    ring.push(Frame(b"\xff\xd8jpeg", 1280, 831, clock.now(), display=DISPLAY))
    ks = KillSwitch()
    decider = FakeDecider({"risk": risk, "step_done": 0.9})
    backend = DryRunBackend()
    brain = Brain(
        provider=FakeProvider(script='done "x"\n'),
        decider=decider,
        ring=ring,
        executor=Executor(backend, clock, ks),
        gate=Gate(decider, hook=hook),
        clock=clock,
        killswitch=ks,
        config=BrainConfig(**{"max_turns": 1, **cfg}),
        printer=lambda msg: None,
    )
    brain.task = "test task"  # _dispatch reads it for the gate context; run/raw set it
    return brain, backend, ks


def dispatch(brain, line):
    cmd = parse_line(line)
    frame = brain.ring.newest()
    t = ActionTiming(turn=1, index=1, command=cmd.raw, frame_t=frame.t)
    asyncio.run(brain._dispatch(cmd, t, frame))
    return t


def stop_on(brain, how):
    if how == "stop":
        brain.killswitch.trigger("Stop")  # Esc x2 / the kill switch
    else:
        brain.interrupt("test interrupt")  # the input monitor saw a takeover


def mouse_downs(backend):
    return [e.kind for e in backend.posted].count("mouse_down")


# ------------------------------------------------ the confirmation dialog
@pytest.mark.parametrize("how", ["stop", "interrupt"])
def test_a_yes_given_after_stop_sends_nothing(how):
    # The confirmation was open when the user hit the brake, then said yes. The
    # action must not be sent: the brain re-checks right before sending, after
    # the gate returns. Recorded as skipped, and the verdict stays "allow" so
    # nothing reads it as a refused line.
    holder = {}
    brain, backend, ks = build(risk=4, dry_run=False)
    holder["brain"] = brain

    async def confirm(cmd, verdict, target):
        stop_on(holder["brain"], how)  # the brake lands while the dialog is open
        return True  # the user still answers yes

    brain.gate.live = True
    brain.gate.confirm = confirm
    t = dispatch(brain, "click 10 10")
    assert backend.posted == []  # nothing was sent
    assert t.extra["skipped"] == "interrupted"
    assert t.extra["verdict"] == "allow"  # not a denial
    assert brain.confirmed[-1].endswith("(skipped: interrupted)")
    if how == "stop":
        assert ks.stopped
    else:
        assert brain.interrupted.is_set() and not ks.stopped  # an interrupt stays one


# ------------------------------------------------ two lines of the same turn
@pytest.mark.parametrize("how", ["stop", "interrupt"])
def test_a_stop_between_two_lines_of_the_same_turn_sends_no_more(how):
    brain, backend, ks = build()
    frame = brain.ring.newest()
    # The first line runs: the gate allows it and nothing has stopped the run.
    cmd1 = parse_line("click 10 10")
    t1 = ActionTiming(turn=1, index=1, command=cmd1.raw, frame_t=frame.t)
    asyncio.run(brain._dispatch(cmd1, t1, frame))
    assert mouse_downs(backend) == 1
    # The user hits the brake between the two lines.
    stop_on(brain, how)
    # The second line of the same turn must not be sent.
    cmd2 = parse_line("click 20 20")
    t2 = ActionTiming(turn=1, index=2, command=cmd2.raw, frame_t=frame.t)
    asyncio.run(brain._dispatch(cmd2, t2, frame))
    assert mouse_downs(backend) == 1  # still only the first click
    assert t2.extra["skipped"] == "interrupted"
    assert brain.confirmed[-1].endswith("(skipped: interrupted)")


# ------------------------------------------------ an instant command batch
def test_a_stop_during_an_instant_command_sends_no_more():
    # Brain.raw runs a batch of the user's own lines. The brake lands while the
    # second line is at the gate: the first goes out, the rest never do.
    holder = {}
    calls = {"n": 0}

    def hook(cmd):
        calls["n"] += 1
        if calls["n"] == 2:  # the second line is at the gate
            stop_on(holder["brain"], "stop")

    brain, backend, ks = build(hook=hook)
    holder["brain"] = brain
    result = asyncio.run(brain.raw(["click 10 10", "click 20 20", "click 30 30"]))
    assert result.status == "stopped"
    assert mouse_downs(backend) == 1  # the first line only


# ------------------------------------------------ the server sink's last await
class FakeSession:
    """The parts of server.session.Session that WireSink.execute touches. The
    label round-trip is the sink's last await before the line leaves."""

    def __init__(self, brain):
        self.brain = brain
        self.mode = "background"
        self.local = False
        self.cmd_id = "c_000000000001"
        self.serial = 0
        self.clock = brain.clock
        self.ring = brain.ring
        self.state = {"held": []}
        self.posted = []
        self.acted = []

    def scripted_ok(self, mode):
        return False

    def validate_mode(self, mode):
        pass

    async def label(self, value):
        pass

    async def request(self, key, kind, timeout, **data):
        self.posted.append(data)
        return {"ok": True}


def test_a_stop_while_the_sink_sends_posts_nothing():
    brain, backend, ks = build()
    frame = brain.ring.newest()
    s = FakeSession(brain)
    sink = WireSink(s)
    sink.stopping = brain._stopping
    # Without a stop the line goes out to the client.
    res = asyncio.run(sink.execute(parse_line("click 10 10"), frame))
    assert res.error is None
    assert [c["line"] for p in s.posted for c in p["cmds"]] == ["click 10 10"]
    # A stop right before the sink sends: nothing leaves, marked stopped-before-
    # send (not a failure) so the brain records a skip.
    s.posted.clear()
    ks.trigger("Stop")
    res = asyncio.run(sink.execute(parse_line("click 20 20"), frame))
    assert res.error == STOPPED_BEFORE_SEND
    assert s.posted == []
