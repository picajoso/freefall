"""Voice pipeline: audio chunks -> VAD -> partial + final STT ->
`addressed_to_agent` decision -> utterance callbacks.

Acting before the utterance ends: while speech is ongoing we transcribe the
audio so far every `partial_every_s`. As soon as a partial is judged
addressed to the agent with p >= `act_threshold`, `on_intent(partial)` fires
and the brain can start. The final transcript is delivered later through
`on_final` so the brain can correct course.
"""
from __future__ import annotations

import asyncio
import time
from dataclasses import dataclass, field
from typing import AsyncIterator, Awaitable, Callable

from ..decide import base as dq
from ..decide.base import Decider
from .stt import STT
from .vad import EnergyVAD

INTENT_COMPLETE = dq.Question(
    name="intent_complete",
    kind="predicate",
    instructions=(
        "This is a partial live transcript; the speaker may still be talking. Does it "
        "already contain a complete, actionable request (what to do and on what), so an "
        "assistant could start acting now without waiting for the rest?"
    ),
)


@dataclass
class VoiceEvent:
    kind: str  # partial | intent | final | ignored
    text: str
    t: float  # seconds since pipeline start
    probability: float | None = None
    stt_ms: float = 0.0
    decide_ms: float = 0.0


@dataclass
class VoicePipeline:
    stt: STT
    decider: Decider | None
    partial_every_s: float = 1.0
    act_threshold: float = 0.7
    min_words_for_intent: int = 4
    events: list[VoiceEvent] = field(default_factory=list)
    on_intent: Callable[[str], Awaitable[None] | None] | None = None
    on_final: Callable[[str], Awaitable[None] | None] | None = None
    # Optional hooks for hands-free mode (freefall listen): on_start fires
    # when the VAD opens an utterance, on_partial with every partial
    # transcript, on_vad(True/False) while the VAD is active (the snap
    # detector skips those frames: a snap inside voiced speech is never a
    # snap), on_chunk with every gated chunk BEFORE the VAD sees it (the snap
    # detector is fed the same gated stream). All are fire-and-forget: an
    # exception in one never stops the pipeline.
    on_start: Callable[[], None] | None = None
    on_partial: Callable[[str], None] | None = None
    on_vad: Callable[[bool], None] | None = None
    on_chunk: Callable[[bytes, int], None] | None = None
    # The answer bypass (the 4th real session): while a confirmation/ask
    # question is open, the user's bare "Sí." / "Vale." was judged NOT
    # addressed (p < 0.5) and became kind "ignored" — it never reached the
    # answer slot and timed out. `bypass_addressed()` True makes every final
    # bypass the addressed decision (listen wires it to the pending answer
    # slot being open). `on_ignored` receives the finals the decider judged
    # NOT addressed, so listen can log them (they used to vanish).
    bypass_addressed: Callable[[], bool] | None = None
    on_ignored: Callable[[str], None] | None = None
    # The VAD hangover (silence needed to close an utterance). The default
    # is EnergyVAD's (500 ms): `run` is unchanged. A listen session raises
    # it to 800 ms (Task O item 1): a short pause mid-sentence does not end
    # the utterance, so one order is not split in two at a breath.
    hangover_ms: int = 500

    def _hook(self, cb, *args) -> None:
        if cb is None:
            return
        try:
            cb(*args)
        except Exception:
            pass

    async def _addressed(self, text: str, partial: bool = False) -> tuple[float | None, float]:
        """P(addressed to agent). For partials, batch `intent_complete` in the
        same call and return the smaller of the two probabilities, so we only
        act early once the request itself is already clear."""
        if self.decider is None:
            return 1.0, 0.0
        questions = [dq.addressed_to_agent()]
        if partial:
            questions.append(INTENT_COMPLETE)
        t0 = time.perf_counter()
        try:
            answers = await asyncio.wait_for(self.decider.decide(questions, text=text), 5.0)
            probs = [a.probability for a in answers if a.probability is not None]
            return (min(probs) if probs else None), (time.perf_counter() - t0) * 1000
        except Exception:
            return None, (time.perf_counter() - t0) * 1000

    async def _emit(self, cb, text: str) -> None:
        if cb is None:
            return
        r = cb(text)
        if asyncio.iscoroutine(r):
            await r

    async def run(self, chunks: AsyncIterator[tuple[bytes, int]]) -> list[VoiceEvent]:
        start = time.monotonic()
        vad: EnergyVAD | None = None
        last_partial = 0.0
        self._fired = False
        pending: asyncio.Task | None = None
        pending_fired = False

        async def partial(pcm: bytes, rate: int) -> None:
            nonlocal pending_fired
            t0 = time.perf_counter()
            try:
                text = await self.stt.transcribe(pcm, rate)
            except Exception:
                return
            stt_ms = (time.perf_counter() - t0) * 1000
            ev = VoiceEvent("partial", text, time.monotonic() - start, stt_ms=stt_ms)
            self.events.append(ev)
            self._hook(self.on_partial, text)
            # No intent consumer (early intent off in listen): the partial is
            # status-only — no decider call, no intent; the final decides.
            if self.on_intent is None or self._fired or len(text.split()) < self.min_words_for_intent:
                return
            p, dms = await self._addressed(text, partial=True)
            if p is not None and p >= self.act_threshold and not self._fired:
                self._fired = True
                pending_fired = True
                self.events.append(VoiceEvent("intent", text, time.monotonic() - start, p, stt_ms, dms))
                await self._emit(self.on_intent, text)

        async def finish_utterance(pcm: bytes, rate: int) -> None:
            nonlocal pending
            # Stop unpublished partials. An intent callback that already
            # started may need the final transcript before it can return.
            if pending is not None and not pending_fired:
                if pending.done():
                    await pending
                else:
                    pending.cancel()
                    await asyncio.gather(pending, return_exceptions=True)
                pending = None
            await self._final(pcm, rate, start)
            self._fired = False

        try:
            async for pcm, rate in chunks:
                if vad is None:
                    vad = EnergyVAD(rate=rate, hangover_ms=self.hangover_ms)
                self._hook(self.on_chunk, pcm, rate)
                for ev in vad.feed(pcm):
                    if ev.kind == "start":
                        last_partial = time.monotonic()
                        self._fired = False
                        self._hook(self.on_start)
                        self._hook(self.on_vad, True)
                    elif ev.kind == "speech":
                        if time.monotonic() - last_partial >= self.partial_every_s and (pending is None or pending.done()):
                            last_partial = time.monotonic()
                            pending_fired = False
                            pending = asyncio.create_task(partial(ev.pcm, rate))
                    elif ev.kind == "end":
                        self._hook(self.on_vad, False)
                        await finish_utterance(ev.pcm, rate)
            if vad is not None:
                for ev in vad.flush():
                    self._hook(self.on_vad, False)
                    await finish_utterance(ev.pcm, rate)
            if pending is not None:
                await pending
            return self.events
        finally:
            if pending is not None:
                pending.cancel()
                await asyncio.gather(pending, return_exceptions=True)

    async def _final(self, pcm: bytes, rate: int, start: float) -> None:
        t0 = time.perf_counter()
        try:
            text = await self.stt.transcribe(pcm, rate)
        except Exception as exc:
            self.events.append(VoiceEvent("ignored", f"stt failed: {exc}", time.monotonic() - start))
            return
        stt_ms = (time.perf_counter() - t0) * 1000
        if not text:
            return
        fired = self._fired
        bypass = False
        try:
            bypass = bool(self.bypass_addressed()) if self.bypass_addressed is not None else False
        except Exception:
            bypass = False
        if bypass:
            # A question is open: the next final IS the answer, addressed or
            # not — the decider is not even asked (a bare "Sí." used to be
            # judged NOT addressed and never reached the answer slot).
            p, dms = 1.0, 0.0
        else:
            p, dms = (1.0, 0.0) if fired else await self._addressed(text)
        # p is None only when a configured decider failed or gave no answer:
        # fail closed, so speech nobody judged as addressed never starts a task.
        kind = "final" if (p is not None and p >= 0.5) else "ignored"
        self.events.append(VoiceEvent(kind, text, time.monotonic() - start, p, stt_ms, dms))
        if kind == "ignored":
            # On the record: an ignored final used to vanish without a trace.
            self._hook(self.on_ignored, text)
            return
        if not self._fired:
            self._fired = True
            await self._emit(self.on_intent, text)
        await self._emit(self.on_final, text)
