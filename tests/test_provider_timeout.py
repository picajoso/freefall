"""A hung provider call must never freeze the session.

The 2026-12-18 16:34 session: one turn's provider.stream never returned —
not a single byte — and the turn loop checks the stop flag only BETWEEN
lines, so a hung first byte was never checked again: the run never died and
the orders queued behind it never ran. _next_chunk bounds every stream read
by a whole-turn deadline (BrainConfig.turn_timeout_s) and watches the stop
flag concurrently. Offline: a hanging fake provider only — no network, no
real subprocesses, no real input."""

import asyncio

from freefall.act.executor import Executor
from freefall.act.quartz import DryRunBackend
from freefall.brain import Brain, BrainConfig
from freefall.capture.ring import FrameRing
from freefall.clock import SessionClock
from freefall.decide.fake import FakeDecider
from freefall.providers.base import StreamTiming
from freefall.safety.gate import SafetyGate
from freefall.safety.killswitch import KillSwitch
from freefall.types import DisplayGeometry, Frame

DISPLAY = DisplayGeometry(1, 0, 0, 1512, 982, 2.0)


class HangingProvider:
    """The exact failure of the session: a stream call that never yields.

    Records every call (the retry's extra_body is one of the assertions) and
    counts the times its read task was cancelled."""

    name = "fake:hanging"
    supports_images = True
    supports_audio_in = False

    def __init__(self):
        self.model = "hanging"
        self.timing = StreamTiming()
        self.calls: list[dict] = []
        self.cancelled = 0
        self.started = asyncio.Event()

    async def stream(self, messages, *, images=(), tools=(), max_tokens=800, extra_body=None):
        self.calls.append({"extra_body": extra_body})
        self.timing.mark_headers()
        self.started.set()
        try:
            while True:
                await asyncio.sleep(3600)  # hangs forever: not one byte
                yield ""  # never reached
        except asyncio.CancelledError:
            self.cancelled += 1
            raise


class RecordingTelemetry:
    """Captures the brain's events without writing a run file."""

    def __init__(self):
        self.events = []

    def event(self, type_, **fields):
        self.events.append((type_, fields))


def make(provider, tele=None, **cfg):
    clock = SessionClock()
    ring = FrameRing()
    ring.push(Frame(b"\xff\xd8jpeg", 1280, 831, clock.now(), display=DISPLAY))
    ks = KillSwitch()
    decider = FakeDecider({"risk": 0, "step_done": 0.9})
    brain = Brain(
        provider=provider,
        decider=decider,
        ring=ring,
        executor=Executor(DryRunBackend(), clock, ks),
        gate=SafetyGate(decider),
        clock=clock,
        killswitch=ks,
        telemetry=tele,
        config=BrainConfig(**{"max_turns": 3, **cfg}),
        printer=lambda msg: None,
    )
    return brain


def test_a_hung_stream_times_out_retries_once_and_ends_the_run():
    provider = HangingProvider()
    tele = RecordingTelemetry()
    brain = make(provider, tele=tele, turn_timeout_s=0.2)
    result = asyncio.run(brain.run("t"))
    # Two timeouts in a row: the first retries without reasoning, the second ends the run.
    assert result.status == "error"
    assert "timed out" in result.summary and "timeout" in result.summary
    hangs = [f for type_, f in tele.events if type_ == "provider_timeout"]
    assert len(hangs) == 2
    assert all("turn" in f and f["elapsed_ms"] >= 150 for f in hangs)  # the 0.2 s cap honoured
    # The retry reuses the budget-retry mechanism: reasoning forced to none.
    assert provider.calls[0]["extra_body"] == {}
    assert provider.calls[1]["extra_body"] == {"reasoning_effort": "none"}
    # Each hung read was cancelled, never awaited forever.
    assert provider.cancelled == 2


def test_an_interrupt_during_a_hung_stream_cancels_the_read():
    provider = HangingProvider()
    brain = make(provider, turn_timeout_s=90.0)  # the timeout must NOT be what ends it

    async def go():
        task = asyncio.create_task(brain.run("t"))
        await asyncio.wait_for(provider.started.wait(), 5)
        # The stop path a hands-free session uses for a stop word (listen.py):
        # the interrupt makes the brain release and check the brake, the
        # killswitch is what ends the run as "stopped". The turn must die on
        # the hung read itself — that is the bug this fix closes.
        brain.interrupt("user took over")
        brain.killswitch.trigger("user took over")
        result = await asyncio.wait_for(task, 1.0)  # the spec: within ~1 s
        # The cancelled read task lands at the next loop step: give it a beat.
        for _ in range(50):
            if provider.cancelled:
                break
            await asyncio.sleep(0.02)
        return result

    result = asyncio.run(go())
    assert result.status == "stopped"
    assert provider.cancelled == 1  # the stream task was cancelled, not left hanging
