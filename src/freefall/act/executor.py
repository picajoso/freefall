"""Executor: runs validated commands as OS input (live) or prints them (dry-run)."""
from __future__ import annotations

import asyncio
import time
from copy import deepcopy
from dataclasses import dataclass, field

from ..clock import SessionClock
from ..commands import ELEMENT_VERBS, Command
from ..safety.killswitch import KillSwitch
from ..types import Frame
from .errors import CursorLandingError
from .events import HeldState, OSEvent, plan_events, release_all
from .mapping import Mapping

INPUT_VERBS = {"move", "click", "double", "drag", "scroll", "type", "press", "hold", "release", "wait"}

# A blind sleep would run `wait 5000` to the end after an Esc x2; waits end
# within this of the kill switch triggering.
_SLEEP_CHUNK_S = 0.05


@dataclass
class ExecResult:
    command: Command
    events: list[OSEvent] = field(default_factory=list)
    posted_t: float | None = None  # session time the last OS event was posted
    injected: bool = False
    error: str | None = None


class Executor:
    def __init__(self, backend, clock: SessionClock, killswitch: KillSwitch | None = None, live: bool = False):
        self.backend = backend
        self.clock = clock
        self.killswitch = killswitch or KillSwitch()
        self.live = live
        self.held = HeldState()

    async def execute(self, cmd: Command, frame: Frame | None) -> ExecResult:
        res = ExecResult(cmd)
        if cmd.verb in ELEMENT_VERBS:
            # Only a client that sent the element table can act on its ids.
            res.error = "element commands need a client with an element table"
            return res
        if cmd.verb == "open" and self.live:
            # Opening apps and folders is done by the Freefall app client.
            res.error = "open needs the Freefall app client"
            return res
        if cmd.verb not in INPUT_VERBS:
            res.posted_t = self.clock.now()
            return res
        try:
            mapping = Mapping.for_frame(frame) if frame is not None else None
            res.events = plan_events(cmd, mapping, deepcopy(self.held))
        except Exception as exc:
            res.error = str(exc)
            return res
        try:
            await self._post_events(res)
        except BaseException:
            self.release_all()
            raise
        if res.error:
            self.release_all()
        res.posted_t = self.clock.now()
        res.injected = self.live and res.error is None
        return res

    async def _post_events(self, res: ExecResult) -> None:
        prev: OSEvent | None = None
        for ev in res.events:
            if self.killswitch.stopped:
                res.error = "stopped by kill switch"
                break
            if ev.kind == "sleep":
                await self._sleep_until_stopped(ev.ms / 1000.0)
                if self.killswitch.stopped:
                    res.error = "stopped by kill switch"
                continue
            if self.live and prev is not None and prev.kind == "mouse_move" and ev.kind == "mouse_down":
                await asyncio.sleep(0.015)  # let the target see hover before the press
            if self.killswitch.stopped:
                res.error = "stopped by kill switch"
                break
            try:
                self.backend.post(ev)
            except CursorLandingError as exc:
                # The pointer never reached the target, so the press (and
                # everything after it in this command) must not run. The rest
                # of the events — the release included — are skipped; held
                # state was never touched because the press itself failed.
                res.error = str(exc)
                break
            if ev.kind == "key_down" and ev.key not in self.held.keys:
                self.held.keys.append(ev.key)
            elif ev.kind == "key_up" and ev.key in self.held.keys:
                self.held.keys.remove(ev.key)
            elif ev.kind == "mouse_down":
                self.held.button = ev.button
            elif ev.kind == "mouse_up":
                self.held.button = None
            prev = ev

    async def _sleep_until_stopped(self, seconds: float) -> None:
        """Sleep in short chunks so a kill switch trigger ends the wait at
        once instead of after it."""
        end = time.monotonic() + seconds
        while not self.killswitch.stopped:
            remaining = end - time.monotonic()
            if remaining <= 0:
                return
            await asyncio.sleep(min(remaining, _SLEEP_CHUNK_S))

    def release_all(self) -> list[OSEvent]:
        evs = release_all(self.held)
        for ev in evs:
            try:
                self.backend.post(ev)
            except Exception:
                pass
        return evs
