"""Shared offline harness for the speech-queue tests (Task K, item 1).

A real Brain, a fake say_command process that records timestamps on a fake
clock the test moves by hand, and a fake telemetry sink — enough to show
exactly when each spoken line started, waited and ended, with no audio and
no real subprocess."""
from __future__ import annotations

import asyncio

from freefall.brain import Brain, BrainConfig
from freefall.safety.gate import SafetyGate
from freefall.safety.killswitch import KillSwitch

ANN = "Cierro la ventana de Firefox «DuckDuckGo»"
Q = "¿Cierro la ventana de Firefox? Di sí, no, o sí a todas."


class FakeClock:
    """The session clock of the repro: the test moves it by hand."""

    def __init__(self):
        self.t = 0.0

    def now(self) -> float:
        return self.t


class FakeSay:
    """A say_command stand-in: `communicate` plays until the test releases
    it (or pre-emption kills it), recording timestamps on the fake clock."""

    def __init__(self, clock, log):
        self.clock, self.log = clock, log
        self.text = None
        self.returncode = None
        self._release = asyncio.Event()
        self._killed = False

    def kill(self):
        self.returncode = -9
        self._killed = True
        self._release.set()

    async def communicate(self, data):
        self.text = data.decode()
        self.log.append({"event": "say_start", "text": self.text, "t": self.clock.now()})
        await self._release.wait()
        self.log.append({"event": "say_end", "text": self.text, "t": self.clock.now(),
                         "killed": self._killed})
        return b"", b""


class SayFake:
    """create_subprocess_exec stand-in: every spawn is a FakeSay."""

    def __init__(self, monkeypatch, clock):
        self.clock, self.log, self.procs = clock, [], []
        monkeypatch.setattr(asyncio, "create_subprocess_exec", self._exec)

    async def _exec(self, *argv, **kwargs):
        proc = FakeSay(self.clock, self.log)
        self.procs.append(proc)
        return proc


class FakeTele:
    def __init__(self):
        self.events = []

    def event(self, type_, **fields):
        self.events.append((type_, fields))


def make_brain(clock, tele):
    return Brain(provider=object(), decider=None, ring=object(), executor=object(),
                 gate=SafetyGate(), clock=clock, killswitch=KillSwitch(),
                 config=BrainConfig(say_command="freesay", dry_run=False),
                 printer=lambda msg: None, telemetry=tele)


async def until(cond, what):
    for _ in range(200):
        if cond():
            return
        await asyncio.sleep(0)
    raise AssertionError(what)


def spoken(say, text):
    return [e for e in say.log if e["event"] == "say_start" and e["text"] == text]


def speech_events(tele, text):
    return [f for t, f in tele.events if t == "speech" and f["text"] == text]