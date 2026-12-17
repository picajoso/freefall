"""Hands-free mode (`freefall listen`): one session, every order in sequence.

The microphone stays open for the whole session, like OpenAI Skydive: every
final utterance addressed to the agent is an order, and orders run one after
another until Ctrl+C or SIGTERM ends the session.

  - idle  -> a new task: instant.match first, else brain.run; the order is a
             TaskStore task, activated before the run and done after it.
  - busy  -> a stop word ("para", "stop", "detente", "cancela", "basta",
             "cancel") interrupts and stops the running task; anything else
             is a correction added to it (brain.add_utterance).
  - Esc x2 (the killswitch) stops the CURRENT task only: the session
    re-arms the switch and keeps listening.
  - half-duplex: while Freefall speaks (a say_command process is alive) mic
    chunks are dropped, plus a short tail, so Piper's voice is never
    transcribed as an order.

The status file (src/freefall/status.py) is written for the whole session:
VAD start -> hearing, partial -> partial text, idle -> listening, and the
Brain.on_status hook covers thinking/acting/speaking/confirming/result.
"""
from __future__ import annotations

import asyncio
import os
import signal
import time
import unicodedata
from contextlib import aclosing
from typing import AsyncIterator, Callable

from .status import result_word

STOP_WORDS = frozenset({"para", "stop", "detente", "cancela", "basta", "cancel"})
HALF_DUPLEX_TAIL_S = 0.3  # keep dropping this long after speech ends


def _fold(text: str) -> str:
    """Case- and accent-insensitive form for matching wake and stop words."""
    text = unicodedata.normalize("NFD", text.lower())
    return "".join(c for c in text if unicodedata.category(c) != "Mn").strip()


def is_stop_word(text: str) -> bool:
    """True for a lone stop word (case, accents and punctuation tolerated):
    the user telling the agent to stop the current order."""
    words = _fold(text).strip(".,;:!?¡¿").split()
    return len(words) == 1 and words[0] in STOP_WORDS


def strip_wake(text: str, wake: str | None) -> str | None:
    """The order text after the wake word, or None when the utterance does
    not start with it. Case- and accent-insensitive; a trailing comma after
    the wake word is tolerated ("Freefall, abre Firefox" and "freefall abre
    firefox" both match wake "freefall"). The wake word alone is not an
    order (None)."""
    if not wake:
        return text
    folded_wake = _fold(wake)
    tokens = text.split()
    if not tokens or _fold(tokens[0]).rstrip(",") != folded_wake:
        return None
    rest = " ".join(tokens[1:]).strip()
    return rest or None


def half_duplex(chunks: AsyncIterator[tuple[bytes, int]], speaking: Callable[[], bool],
                tail_s: float = HALF_DUPLEX_TAIL_S, clock: Callable[[], float] = time.monotonic
                ) -> AsyncIterator[tuple[bytes, int]]:
    """Wrap the microphone source: while Freefall speaks and for `tail_s`
    after it ends, chunks are dropped — the VAD never sees them, so the
    agent's own voice is never transcribed as an order."""

    async def gated():
        last_spoke: float | None = None
        async for pcm, rate in chunks:
            now = clock()
            if speaking():
                last_spoke = now
                continue
            if last_spoke is not None and now - last_spoke < tail_s:
                continue
            yield pcm, rate

    return gated()


async def _process_order(session, text: str, from_partial: bool, feed, out) -> str:
    """Run one order to the end: instant commands first (no model call),
    else the planner. Returns the run status ("done", "stopped", ...)."""
    from . import instant
    from .cli import _run_instant

    brain, tasks, clock = session.brain, session.tasks, session.clock
    brain.reset()  # one brain for the whole session: no order leaks into the next
    if from_partial:
        # The order started from a partial transcript: the final that is
        # coming upgrades the task (Brain.add_utterance).
        brain.task_from_partial = True
    feed.update(task=text, partial="", result="")
    store_task = tasks.add(text, activate=True)
    try:
        intent = instant.match(text, now=clock.now())
        if intent is not None:
            result = await _run_instant(brain, intent, text, out)
        else:
            result = await brain.run(text)
    finally:
        # Like `run`: the order is done, never left queued, or the next
        # order's context would carry the whole backlog.
        tasks.done(store_task.id)
    return result.status


async def order_loop(session, orders: asyncio.Queue, *, wake: str, feed, out) -> int:
    """Consume orders one at a time, serially: never two brain.run at once.

    `orders` carries (kind, text) pairs — "intent" (a partial judged
    addressed, may start a task only when idle), "final" (a full
    utterance), plus the control pairs "stop" (Ctrl+C/SIGTERM) and "dead"
    (the microphone stopped). Returns the exit code."""
    brain = session.brain
    killswitch = session.killswitch
    awaiting_final = False  # the running order started from a partial: its final is coming
    expect_final = False  # an order started from an intent owes a final; a late
                          # one must not start a second order with the same words
    run: asyncio.Task | None = None
    held: tuple[str, str] | None = None  # an order heard in the instant the previous one ended
    exit_code = 0

    def order_text(text: str) -> str | None:
        """The order text (stripped, wake word removed), or None when it is
        empty or does not carry the wake word."""
        text = text.strip()
        if not text:
            return None
        if wake:
            stripped = strip_wake(text, wake)
            if stripped is None:
                return None  # no wake word: not addressed to the agent
            text = stripped
        return text or None

    def dispatch_busy(kind: str, text: str) -> None:
        """An utterance heard while the agent works: a stop word interrupts
        the task, a correction is added to it, an intent is noise (the final
        that follows carries the same words)."""
        nonlocal awaiting_final, expect_final
        text = order_text(text)
        if text is None:
            return
        if kind != "final":
            # An intent heard while busy: its order never started. Invalidate
            # any pending final of the current order, so the final that
            # follows starts a new order instead of being consumed.
            expect_final = False
            return
        # A final consumed here closes its utterance: the intent that
        # preceded it is fully answered, one way or another.
        expect_final = False
        if is_stop_word(text):
            # Stop the task, not just pause it: interrupt makes the brain
            # release and check the brake, the killswitch ends the run (the
            # session re-arms it before the next order).
            brain.interrupt("stop word heard")
            killswitch.trigger("stop word heard")
        elif awaiting_final:
            brain.add_utterance(text)  # the final of the partial-started order
            awaiting_final = False
        else:
            brain.add_utterance(text)

    while True:
        if held is not None:
            kind, text = held
            held = None
        else:
            kind, text = await orders.get()
        if kind in ("stop", "dead", "eof"):
            if kind == "dead":
                exit_code = 2
            break
        text = order_text(text)
        if text is None:
            continue
        if run is not None and not run.done():
            dispatch_busy(kind, text)
            continue
        if kind == "final" and expect_final:
            # The final of the order that just finished, heard after it
            # ended (a fast instant command): the order already ran with
            # this utterance's intent. Consume the final — never re-run the
            # same words as a new order. (VoicePipeline pairs every final
            # with the intent that preceded it for the same utterance.)
            expect_final = False
            continue
        # Idle: this order starts a new task.
        from_partial = kind == "intent"
        awaiting_final = from_partial
        expect_final = from_partial
        # Esc x2 stops the CURRENT task only: re-arm before the next order so
        # a stop that landed while idle (or ended the previous one) never
        # breaks the next one.
        killswitch.reset()
        out(f"order: {text}")
        run = asyncio.create_task(_process_order(session, text, from_partial, feed, out))
        # While the order runs, keep hearing: corrections and stop words are
        # dispatched as they arrive; a stop/dead sentinel ends the session.
        end = False
        while run is not None and not run.done():
            getter = asyncio.ensure_future(orders.get())
            done, _ = await asyncio.wait({run, getter}, return_when=asyncio.FIRST_COMPLETED)
            if getter in done and not getter.cancelled():
                kind2, text2 = getter.result()
                if kind2 in ("stop", "dead", "eof"):
                    end = True
                    if kind2 == "dead":
                        exit_code = 2
                    break
                if run.done():
                    # Heard in the instant the order ended: a new order.
                    held = (kind2, text2)
                    break
                dispatch_busy(kind2, text2)
            else:
                # The order ended first: cancel the pending get (an order
                # that landed in the same instant is kept, never lost).
                getter.cancel()
                await asyncio.gather(getter, return_exceptions=True)
                if getter.done() and not getter.cancelled():
                    kind2, text2 = getter.result()
                    if kind2 in ("stop", "dead", "eof"):
                        end = True
                        if kind2 == "dead":
                            exit_code = 2
                    else:
                        held = (kind2, text2)
                break
        if end:
            # Ctrl+C/SIGTERM (or the microphone died) while an order ran:
            # end now. request_stop already triggered the killswitch, so the
            # brain stops by itself; cancel whatever is left so held keys
            # are released.
            if run is not None and not run.done():
                run.cancel()
                await asyncio.gather(run, return_exceptions=True)
            run = None
            break
        if held is not None and held[0] == "final" and awaiting_final:
            # The final of this partial-started order, heard in the instant
            # it ended: a correction, not a new order (the next order's
            # brain.reset clears what add_utterance records here).
            text = order_text(held[1])
            held = None
            awaiting_final = False
            expect_final = False  # this utterance's final is consumed
            if text is not None:
                brain.add_utterance(text)
        try:
            status = run.result()
        except Exception as exc:
            out(f"order failed: {type(exc).__name__}: {str(exc)[:200]}")
            status = "error"
        killswitch.reset()
        feed.update(phase="listening", partial="", task="", result=result_word(status))
        run = None
    return exit_code


async def run_listen(args, cfg) -> int:
    """The `freefall listen` session: capture + brain + microphone alive for
    the whole session, every order heard run in sequence."""
    from .audio import VoicePipeline, make_stt, mic_chunks, wav_chunks
    from .cli import _close_session, _open_session
    from .status import StatusFeed

    lang = (getattr(args, "lang", "") or "").strip().lower()
    if lang not in ("es", "en"):
        lang = "es"
    wake = (getattr(args, "wake", "") or "").strip()
    # Piper picks its voice from FREEFALL_UI_LANG (tools/local-tts): export
    # it so every say subprocess speaks in the session's language.
    os.environ["FREEFALL_UI_LANG"] = lang

    session = await _open_session(args, cfg)
    if session is None:
        return 2
    out = session.out
    feed = StatusFeed(lang=lang)
    feed.start()
    session.brain.on_status = feed.apply
    stt = make_stt(cfg.stt, cfg, language=lang)
    out(f"listen: mic open, lang={lang}" + (f", wake={wake!r}" if wake else "") + f" | status: {feed.path}")
    out("Esc x2 stops the current order; Ctrl+C ends the session")

    orders: asyncio.Queue = asyncio.Queue()

    def on_intent(text: str) -> None:
        orders.put_nowait(("intent", text))

    def on_final(text: str) -> None:
        orders.put_nowait(("final", text))

    def on_start() -> None:
        feed.update(phase="hearing", partial="")

    def on_partial(text: str) -> None:
        feed.update(phase="hearing", partial=text)

    pipe = VoicePipeline(stt, session.decider, partial_every_s=cfg.partial_every_s,
                         on_intent=on_intent, on_final=on_final, on_start=on_start, on_partial=on_partial)
    source = wav_chunks(args.voice_file, realtime=True) if getattr(args, "voice_file", None) else mic_chunks()
    gated = half_duplex(source, lambda: session.brain.speaking)

    async def run_pipe() -> None:
        try:
            async with aclosing(gated):
                await pipe.run(gated)
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            out(f"voice input stopped: {exc}")
            orders.put_nowait(("dead", ""))
        else:
            # The source ran out (a WAV file): no more audio can arrive, the
            # session ends cleanly.
            orders.put_nowait(("eof", ""))

    pipe_task = asyncio.create_task(run_pipe())

    loop = asyncio.get_running_loop()
    stopping = False

    def request_stop() -> None:
        nonlocal stopping
        if stopping:
            return
        stopping = True
        session.killswitch.trigger("Ctrl+C / SIGTERM")
        orders.put_nowait(("stop", ""))

    installed = []
    for sig in (signal.SIGINT, signal.SIGTERM):
        try:
            loop.add_signal_handler(sig, request_stop)
            installed.append(sig)
        except (NotImplementedError, RuntimeError, ValueError):
            pass  # Windows, or not the main thread: KeyboardInterrupt covers it

    exit_code = 0
    try:
        exit_code = await order_loop(session, orders, wake=wake, feed=feed, out=out)
    finally:
        pipe_task.cancel()
        await asyncio.gather(pipe_task, return_exceptions=True)
        feed.close()  # phase "stopped": readers know the session ended
        await _close_session(session)
        session.tele.close()
        session.tasks.close()
        for sig in installed:
            loop.remove_signal_handler(sig)
    return exit_code