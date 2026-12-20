"""Hands-free mode (`freefall listen`): one session, every order in sequence.

The microphone stays open for the whole session, like OpenAI Skydive: every
final utterance addressed to the agent is an order, and orders run one after
another until Ctrl+C or SIGTERM ends the session.

  - idle  -> a new task: instant.match first, else brain.run; the order is a
             TaskStore task, activated before the run and done after it. A
             stop word while idle is a NO-OP ("No estoy haciendo nada"):
             nothing is running, and a lone "Para." must never become an
             order (the live failure: the model then clicked the terminal
             running freefall-listen and pressed ctrl+c in it).
  - busy  -> a stop word ("para", "stop", "detente", "cancela", "basta",
             "cancel") interrupts and stops the running task; anything else
             goes to the decider's `new_request` question: a NEW, different
             request (p >= 0.6) interrupts like a stop word and the words run
             as the next order, else it is a correction added to the task
             (brain.add_utterance). No decider or a slow one: correction.
  - Esc x2 (the killswitch) stops the CURRENT task only: the session
    re-arms the switch and keeps listening.
  - half-duplex: while Freefall speaks (a say_command process is alive) mic
    chunks are dropped, plus a short tail, so Piper's voice is never
    transcribed as an order — UNLESS the policy says the mic stays open:
    "auto" (the default) keeps it open when the default PipeWire sink is a
    headset (the user wears headphones: no echo, and an answer heard while
    the question is still being spoken counts), "on"/"off" force it
    (resolve_half_duplex, config listen_half_duplex, CLI --half-duplex).
  - confirmations (closing a window, the gate's always-ask, the model's
    `ask "...?"`) are asked BY VOICE (src/freefall/listen_confirm.py): the
    next final utterance is consumed as the answer, never run as an order or
    taken as a correction. The desktop dialog is OFF by default (hands-free
    is the voice question only; --confirm-dialog turns it back on). A close
    action NAMES the window it acts on, highlights it in the status file,
    and "sí a todas" approves the later confirmations of the same kind.

A dead order is announced: a run that ends in a failure status (max_turns,
timeout, error) speaks a short localized announcement (FAILURE_WORDS), shows
it on the bar (`say`) and the terminal, and records it as `order_failed` —
the user hears WHY the order died instead of silence. A deliberate stop
(Esc x2, "stopped") is never announced: it is not a failure.

The status file (src/freefall/status.py) is written for the whole session:
VAD start -> hearing, partial -> partial text, idle -> listening, and the
Brain.on_status hook covers thinking/acting/speaking/confirming/result.

Every heard event lands on the record: an order that started, a correction,
a stop word or a fired rule is logged as `heard` (kind + text) in the
telemetry JSONL AND printed, so a session can be reconstructed after the
fact (the telemetry alone had no record of what the microphone gave us).
A FINAL that misses the wake word is no exception (the 6th real session:
the user kept talking after the first order and the log had NO trace of it
— order_text dropped the words without a word said): it is logged as
`heard` kind "no_wake", printed with the reason, and shown in the status
file (the words as partial + a hint for ~4 s) — never run as an order.
The session's audio decisions (the half-duplex sink inspection included)
are recorded as a `listen_setup` event at startup.

Standing voice rules (src/freefall/rules.py): a FINAL utterance is matched
against the rule grammar while idle or busy — setting, clearing or listing
rules is acknowledged and never run as an order; a trigger that matches a
rule becomes the rule's action as an order (idle -> run, busy -> queued
after the current order, never a correction). A finger-snap/clap detection
(kind "snap" in the orders queue) fires the sound rule the same way. Rules
live for the session only.
"""
from __future__ import annotations

import asyncio
import json
import os
import re
import signal
import subprocess
import time
import unicodedata
from collections import deque
from contextlib import aclosing
from dataclasses import dataclass
from typing import AsyncIterator, Callable

from .decide import base as dq
from .rules import RuleBook, ack_text, list_text, might_be_rule, parse_utterance
from .status import result_word

STOP_WORDS = frozenset({"para", "stop", "detente", "cancela", "basta", "cancel"})
HALF_DUPLEX_TAIL_S = 0.3  # keep dropping this long after speech ends
# The half-duplex policy of a listen session (config listen_half_duplex, CLI
# --half-duplex): "auto" decides from the default audio sink, "on"/"off"
# force the policy. See resolve_half_duplex below.
HALF_DUPLEX_MODES = ("auto", "on", "off")
# An utterance heard while the agent works and the decider's `new_request`
# question rates a NEW, different request with p >= NEW_REQUEST_P: the task
# is interrupted (like a stop word) and the words run as the next order.
# Below that — or with no decider, an error or a decider slower than
# NEW_REQUEST_TIMEOUT_S — the words are a correction added to the task.
NEW_REQUEST_P = 0.6
NEW_REQUEST_TIMEOUT_S = 2.5


def _fold(text: str) -> str:
    """Case- and accent-insensitive form for matching wake and stop words."""
    text = unicodedata.normalize("NFD", text.lower())
    return "".join(c for c in text if unicodedata.category(c) != "Mn").strip()


def is_stop_word(text: str) -> bool:
    """True for a lone stop word (case, accents and punctuation tolerated):
    the user telling the agent to stop the current order."""
    words = _fold(text).strip(".,;:!?¡¿").split()
    return len(words) == 1 and words[0] in STOP_WORDS


_NOISE_TEXT = re.compile(r"^[\d\s:.,;+\-\"']+$")


def transcription_noise(text: str) -> bool:
    """True for a "transcription" that carries no word at all: digits,
    punctuation and whitespace only ("00:00", "0:00", "12.30"). The
    2026-12-20 session heard Gemini tag room noise / silence with stray
    timestamps and RUN them as orders — wasted runs, watchdog evictions.
    An order needs at least one letter; anything else with a digit in it
    is microphone noise, never a task."""
    return bool(_NOISE_TEXT.match(text)) and re.search(r"\d", text) is not None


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


# (Task O item 1) sentence continuation: a final is NOT dispatched the
# instant it arrives. The 7th real session split one order at a short pause
# ("Quiero que cierres la pestaña." + "De YouTube, que no tiene Sam Alt.")
# and the second half was consumed as the ANSWER to a confirmation. A final
# therefore waits `merge_s` for another final; consecutive finals separated
# by less than that are ONE utterance (joined with a space) before any
# handling (order, answer, rule).
DEFAULT_MERGE_S = 1.2


class FinalMerger:
    """Merge consecutive finals separated by less than `merge_s` into ONE
    utterance before any handling (Task O item 1).

    `emit(text)` receives each merged utterance (one per "burst" of finals;
    it may be sync or async). `log(parts)` is called with the original finals
    when MORE than one merged, so the session record carries `heard` kind
    "merged" with the parts. Each final (re)starts the merge window: a burst
    is emitted `merge_s` after its LAST final. `flush()` emits a burst being
    held right now (the source ended — a WAV file running out — so the last
    utterance is not lost waiting for a continuation that will never come).
    Fed by the pipeline's on_final (a sync callback); `close()` when the
    session ends."""

    def __init__(self, merge_s: float, emit, log=None):
        self.merge_s = float(merge_s or 0.0)
        self.emit = emit
        self.log = log
        self._parts: list[str] = []  # the burst being collected
        self._timer: asyncio.Task | None = None  # the merge window

    def feed(self, text: str) -> None:
        """A final from the pipeline (a sync callback): add it to the burst
        and (re)start the merge window."""
        self._parts.append(text)
        if self._timer is not None:
            self._timer.cancel()
        self._timer = asyncio.ensure_future(self._window())

    async def _window(self) -> None:
        # The merge window: emit the burst merge_s after its last final.
        await asyncio.sleep(self.merge_s)
        await self._emit()

    async def _emit(self) -> None:
        self._timer = None
        parts, self._parts = self._parts, []
        if not parts:
            return
        merged = " ".join(parts)
        if len(parts) > 1 and self.log is not None:
            self.log(parts)
        result = self.emit(merged)
        if asyncio.iscoroutine(result):
            await result

    async def flush(self) -> None:
        """The source ended: emit a burst being held now instead of waiting
        the full merge window for a continuation that will never come."""
        if self._timer is not None:
            self._timer.cancel()
            self._timer = None
        await self._emit()

    def close(self) -> None:
        """Stop the merge window (the session ended)."""
        if self._timer is not None:
            self._timer.cancel()
            self._timer = None


def half_duplex(chunks: AsyncIterator[tuple[bytes, int]], speaking: Callable[[], bool],
                tail_s: float = HALF_DUPLEX_TAIL_S, clock: Callable[[], float] = time.monotonic,
                tele=None) -> AsyncIterator[tuple[bytes, int]]:
    """Wrap the microphone source: while Freefall speaks and for `tail_s`
    after it ends, chunks are dropped — the VAD never sees them, so the
    agent's own voice is never transcribed as an order. Every drop window
    is on the record when `tele` is given (`mic_drop` start/end with the
    dropped duration): a question that was never heard because the mic was
    dropped mid-answer shows up here."""

    async def gated():
        last_spoke: float | None = None
        drop_start: float | None = None
        async for pcm, rate in chunks:
            now = clock()
            is_speaking = speaking()
            if is_speaking or (last_spoke is not None and now - last_spoke < tail_s):
                if drop_start is None:
                    drop_start = now
                    if tele is not None:
                        tele.event("mic_drop", phase="start", t=round(now, 3))
                if is_speaking:
                    last_spoke = now
                continue
            if drop_start is not None:
                if tele is not None:
                    tele.event("mic_drop", phase="end", t=round(now, 3),
                               dropped_ms=int((now - drop_start) * 1000))
                drop_start = None
            yield pcm, rate

    return gated()


# ------------------------------------------------------- the half-duplex policy
# The 5th real session (.session-5.jsonl): the user wears Bluetooth
# headphones (Sony WH-1000XM4). Opening the mic (pw-record) switches the
# headset to the HFP profile and grows the playback latency (~3 s measured
# with the mic open vs ~0.5 s closed), and half-duplex DROPS the mic while
# Freefall speaks — so the answer window closed before the user even heard
# the question. With HEADPHONES there is no echo, so dropping the mic is
# pointless: the policy keeps it OPEN on a headset sink and an answer heard
# while the question is still being spoken counts (the user reads it in the
# bar). On speakers the echo is real and the gate stays.

# PipeWire device.form-factor values that mean the user wears the device.
_HEADSET_FORM_FACTORS = frozenset({"headset", "headphone", "hands-free"})
# A Bluetooth sink whose node.name starts with this IS the headset itself
# (the WH-1000XM4's sink: bluez_output.94_DB_56_F7_68_B0.1).
_BLUEZ_SINK_PREFIX = "bluez_output"
# PipeWire profiles that make a Bluetooth sink the worn headset: A2DP
# (playback only) and HFP (the bidirectional "headset-head-unit"). Either
# one IS the headset whatever the microphone did to it — the 6th session
# read the sink while it sat in a profile the check did not expect.
_BLUEZ_PROFILES = frozenset({"a2dp-sink", "headset-head-unit"})
# The commands the startup inspection runs: wpctl resolves the DEFAULT sink
# authoritatively; pw-dump is the second source (its nodes are parsed, but
# the default is not marked there — a best-effort fallback).
_SINK_INSPECT_CMD = ["wpctl", "inspect", "@DEFAULT_AUDIO_SINK@"]
_SINK_DUMP_CMD = ["pw-dump"]
# Retry the inspection once after this long when it fails: the sink may
# still be settling when the session starts (the 6th session's decision
# failed and nothing on the record said why).
SINK_RETRY_S = 1.0
# The reason recorded when a source answered but nothing sink-shaped could
# be read from it.
UNPARSABLE_OUTPUT = "unparsable output"


@dataclass(frozen=True)
class SinkReading:
    """What the startup sink inspection found: the sink's node.name and
    form-factor, whether it is a headset the user wears, and — when the
    inspection itself failed — the reason (exception text, a runner timeout,
    or UNPARSABLE_OUTPUT). The reason is what the session record needs: the
    6th real session dropped the mic on a Bluetooth sink and nothing on the
    record said why."""

    node_name: str = ""
    form_factor: str = ""
    headset: bool = False
    reason: str | None = None


def _default_runner(cmd: list[str], timeout: float = 5.0) -> str:
    """The command's stdout — the default `runner` of the sink inspection.
    Tests inject their own runner; nothing here is ever run against a live
    microphone (the inspection only reads node properties)."""
    proc = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)
    if proc.returncode != 0:
        raise RuntimeError(f"{' '.join(cmd)} exited {proc.returncode}")
    return proc.stdout


def _sink_props(text: str) -> dict[str, str]:
    """The properties of a `wpctl inspect` document: the human-readable
    `key = "value"` lines wireplumber prints today, or the JSON form (a props
    table or a list of {key, value} objects) other versions emit."""
    props: dict[str, str] = {}
    if text.lstrip().startswith("{"):
        try:
            doc = json.loads(text)
        except ValueError:
            return props
        raw = doc.get("props", doc) if isinstance(doc, dict) else {}
        if isinstance(raw, dict):
            items = list(raw.items())
        elif isinstance(raw, list):
            items = [(str(i.get("key")), i.get("value")) for i in raw if isinstance(i, dict)]
        else:
            items = []
        for key, value in items:
            if isinstance(key, str):
                props[key] = "" if value is None else str(value)
        return props
    for match in re.finditer(r'^\s*\*?\s*([\w.\-]+)\s*=\s*"(.*)"\s*$', text, re.MULTILINE):
        props[match.group(1)] = match.group(2)
    return props


def _props_from_dump(text: str) -> dict[str, str] | None:
    """The props of the sink a `pw-dump` document describes: pw-dump is the
    whole graph as a JSON array of objects and a node carries its props in
    info.props (a plain dict). The default sink is NOT marked there, so this
    is the policy's best-effort second source: the Bluetooth sink when there
    is one (the headset case the policy exists for), the first Audio/Sink
    otherwise. None when the document holds no node at all."""
    try:
        doc = json.loads(text)
    except ValueError:
        return None
    if not isinstance(doc, list):
        return None
    sinks: list[dict[str, str]] = []
    for obj in doc:
        if not isinstance(obj, dict):
            continue
        info = obj.get("info")
        props = info.get("props") if isinstance(info, dict) else None
        if not isinstance(props, dict):
            continue
        node = str(props.get("node.name", ""))
        if node.startswith(_BLUEZ_SINK_PREFIX) or props.get("media.class") == "Audio/Sink":
            sinks.append({key: str(value) for key, value in props.items()})
    if not sinks:
        return None
    for props in sinks:
        if props.get("node.name", "").startswith(_BLUEZ_SINK_PREFIX):
            return props
    return sinks[0]


def _reading_from_props(props: dict[str, str]) -> SinkReading:
    """The reading of one sink description: a bluez sink in ANY profile (or
    a worn form-factor) IS the headset."""
    node = props.get("node.name", "")
    form = props.get("device.form-factor", "")
    headset = (node.startswith(_BLUEZ_SINK_PREFIX)
               or form in _HEADSET_FORM_FACTORS
               or props.get("api.bluez5.profile") in _BLUEZ_PROFILES)
    return SinkReading(node_name=node, form_factor=form, headset=headset)


def _failure_reason(exc: Exception) -> str:
    """Why an inspection source failed, for the session record: the
    exception text (a runner timeout reads as its own text)."""
    text = str(exc).strip()
    return f"{type(exc).__name__}: {text}" if text else type(exc).__name__


def _inspect_wpctl(runner, sleep) -> tuple[str | None, str | None]:
    """The wpctl inspect output — the authoritative default-sink resolution
    — retried ONCE after SINK_RETRY_S when it fails. (text, reason): reason
    is None when a source answered."""
    reason = None
    for attempt in (1, 2):
        try:
            return runner(_SINK_INSPECT_CMD), None
        except Exception as exc:
            reason = _failure_reason(exc)
            if attempt == 1:
                sleep(SINK_RETRY_S)
    return None, reason


def read_default_sink(runner=_default_runner, sleep=time.sleep) -> SinkReading:
    """Read the default sink ONCE, robustly (Task N): wpctl inspect (the
    authoritative default resolution), retried once after SINK_RETRY_S when
    it fails, then pw-dump as the second source. A bluez sink in ANY profile
    (a2dp-sink or headset-head-unit) is a headset; a worn form-factor too.
    The reason when every source failed (exception text, a runner timeout,
    or UNPARSABLE_OUTPUT) goes on the record — the decision's safe default
    is half-duplex ON. Re-evaluating when the default sink changes is NOT
    needed: a session reads the sink once at startup, by design."""
    text, err = _inspect_wpctl(runner, sleep)
    if text is not None:
        props = _sink_props(text)
        if props:
            return _reading_from_props(props)
        err = UNPARSABLE_OUTPUT  # answered, but nothing sink-shaped to read
    try:
        dumped = _props_from_dump(runner(_SINK_DUMP_CMD))
        if dumped is not None:
            return _reading_from_props(dumped)
        err = err or UNPARSABLE_OUTPUT
    except Exception as exc:
        err = err or _failure_reason(exc)  # the primary source's reason stands
    return SinkReading(reason=err or UNPARSABLE_OUTPUT)


def default_sink_is_headset(runner=_default_runner, sleep=time.sleep) -> bool:
    """Whether the default PipeWire sink is a headset/headphones the user
    wears (Task M): a Bluetooth sink (node.name starts with "bluez_output",
    any profile) or a device whose form-factor is headset/headphone/
    hands-free. False when the sink cannot be read — the caller then keeps
    the microphone dropped (half-duplex ON), the safe default against echo."""
    return read_default_sink(runner, sleep=sleep).headset


def resolve_half_duplex(mode: str = "auto", runner=_default_runner,
                        sleep=time.sleep) -> bool:
    """The session's half-duplex decision: True = the microphone is dropped
    while Freefall speaks (its own voice is never an order), False = it stays
    open. "on"/"off" force the policy; "auto" (the default, anything unknown
    reads as it) keeps it OPEN on a headset sink and ON everywhere else — and
    ON on any inspection failure."""
    return resolve_half_duplex_detail(mode, runner, sleep)[0]


def resolve_half_duplex_detail(mode: str = "auto", runner=_default_runner,
                               sleep=time.sleep) -> tuple[bool, SinkReading]:
    """(decision, reading): the same decision as resolve_half_duplex plus
    the sink reading behind it — the session record wants the sink facts and
    the fallback reason even when a mode forced the policy. reading.reason
    is set only when the inspection failed; it is the reason "auto" FELL
    BACK to the safe default (half-duplex ON)."""
    mode = (mode or "auto").strip().lower()
    reading = read_default_sink(runner, sleep=sleep)
    if mode == "on":
        return True, reading
    if mode == "off":
        return False, reading
    if reading.reason is not None:
        return True, reading  # the inspection failed: the safe default, ON
    return not reading.headset, reading


def mic_gate(source, speaking: Callable[[], bool], mic_open: bool, tele=None):
    """The microphone source the pipeline sees: half-duplex ON drops the
    chunks while Freefall speaks (and for the tail, so the agent's own voice
    is never transcribed); OFF — headphones, no echo — every chunk passes,
    including the ones that arrive while the question is being spoken."""
    if not mic_open:
        return source
    return half_duplex(source, speaking, tele=tele)


async def _process_order(session, text: str, from_partial: bool, feed, out,
                         lang: str = "es") -> str:
    """Run one order to the end: instant commands first (no model call),
    else the planner. Returns the run status ("done", "stopped", ...)."""
    from . import instant
    from .cli import _run_instant

    brain, tasks, clock = session.brain, session.tasks, session.clock
    brain.reset()  # one brain for the whole session: no order leaks into the next
    _watch_console_holds(brain, session, feed, out, lang)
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
        # Undo this order's hold watcher (a shared brain must not stack
        # wrappers order over order), even when the watchdog cancelled us.
        brain._log = getattr(brain._log, "__wrapped__", brain._log)
        # Like `run`: the order is done, never left queued, or the next
        # order's context would carry the whole backlog.
        tasks.done(store_task.id)
    return result.status


# A run that ends in a failure status used to end in TOTAL silence: a real
# session died at max_turns on "¿Puedes cambiar la cita de Crit al día
# siguiente?" and the user could not tell a finished order from a dead one
# without looking at a screen. The status file's result contract lists four
# words only (status.py RESULT_WORDS); the announcement is a `say`, never a
# fifth result word.
FAILURE_WORDS = {
    "max_turns": ("No he conseguido terminarlo: se agotaron los intentos.",
                  "I couldn't finish it: I ran out of attempts."),
    "timeout": ("No he conseguido terminarlo: he esperado demasiado.",
                "I waited too long."),
    "error": ("Ha fallado algo al ejecutar la orden.",
              "Something went wrong running the order."),
}

# The 2026-12-20 16:00 session was silent paralysis: the listen terminal
# kept the focus, the guards HELD every keypress (rightly — they must never
# land on Freefall's own shell), and the user watched "nada" happen without
# ever being told why. After this many guard-held lines in ONE order, say
# it out loud, once per order.
CONSOLE_HOLD_WARN_AFTER = 3

CONSOLE_HOLD_WARN = ("No puedo actuar: mi propia terminal tiene el foco y retiene todas "
                     "las teclas. Pásame el foco a otra ventana.",
                     "I can't act: my own terminal has the focus and holds every keypress. "
                     "Move the focus to another window.")


def _watch_console_holds(brain, session, feed, out, lang: str = "es") -> dict:
    """Count the guard-held lines of one order and warn the USER (voice +
    bar + terminal + record) when the session is paralyzed by its own
    console holding the focus. Returns the per-order state the wrapper
    reads; the wrapping itself is undone by _process_order's finally."""
    lang = "es" if str(lang).startswith("es") else "en"
    txt = CONSOLE_HOLD_WARN[0 if lang == "es" else 1]
    tele = getattr(session, "tele", None)
    state = {"n": 0, "warned": False}
    real_log = brain._log

    def log_and_watch(type_: str, **fields) -> None:
        real_log(type_, **fields)
        if state["warned"] or type_ not in ("own_console", "own_console_click"):
            return
        state["n"] += 1
        if state["n"] < CONSOLE_HOLD_WARN_AFTER:
            return
        state["warned"] = True
        # Exactly the announcement machinery of announce_failure: the bar
        # write carries phase "speaking" (BarWidget shows `say` only then),
        # the terminal gets it, the record gets it, and the speech is the
        # brain's own say queue — never awaited (a stuck say_command must
        # never hold the order), half-duplex covers the echo.
        feed.update(phase="speaking", say=txt)
        out(txt)
        try:
            if getattr(brain.cfg, "say_command", "") and not getattr(brain.cfg, "dry_run", False):
                prev = getattr(brain, "_speech", None)
                brain._speech = asyncio.create_task(brain._speak(txt, prev))
        except Exception:
            pass
        if tele is not None:
            tele.event("own_console_warn", held_lines=state["n"], say=txt)

    brain._log = log_and_watch
    log_and_watch.__wrapped__ = real_log  # _process_order unwraps in its finally
    return state


def failure_announcement(status: str, lang: str) -> str | None:
    """The localized announcement for a FAILED run status, None otherwise.

    WHY it exists: a hands-free session that dies at max_turns or timeout
    used to end without a word — the user cannot tell a finished order from
    a dead one without looking at a screen. `stopped` is NEVER a failure
    (the user pressed Esc x2 on purpose — announcing it as a failure is
    noise); neither are done/unverified/anything unknown."""
    pair = FAILURE_WORDS.get(status)
    if pair is None:
        return None
    return pair[0] if lang == "es" else pair[1]


async def announce_failure(status: str, lang: str, brain, feed, out, tele=None) -> None:
    """Show and speak that an order died: the bar (`say`), the terminal and
    the telemetry record all carry the announcement.

    The bar write carries phase "speaking" TOO: BarWidget.qml shows `say`
    only while the phase is speaking, so a bare `say` here was spoken and
    printed but never seen on the bar. The announcement stays the bar's
    last word until the next phase change — the pipeline's on_start
    overwrites it on the next utterance, a new order overwrites it with
    thinking — exactly like the brain's say verb (brain/loop.py).

    Speech is queued EXACTLY like the brain's say verb (brain/loop.py): a
    real say_command and a real run only, chained after the previous line —
    and never awaited here: a stuck say_command must never hold the next
    order hostage (the lesson listen_confirm.py's answer window learned).
    Half-duplex covers the echo: while _speak runs, brain.speaking is True
    and the mic gate drops the mic, so the announcement is never
    transcribed as a new order."""
    txt = failure_announcement(status, lang)
    if txt is None:
        return
    feed.update(phase="speaking", say=txt)  # the bar shows it (StatusFeed.update merges)
    out(txt)
    try:
        # The guard is for the attribute access and the synchronous call:
        # the brain's own _speak already logs say_failed, but a broken
        # say_command must never raise into order_loop.
        if getattr(brain.cfg, "say_command", "") and not getattr(brain.cfg, "dry_run", False):
            prev = brain._speech
            brain._speech = asyncio.create_task(brain._speak(txt, prev))
    except Exception:
        pass
    if tele is not None:
        tele.event("order_failed", status=status, say=txt)


# Watchdog (2026-12-18 session 19:57): a turn hung on an await that never
# returned — the server answered in 744 ms, the client logged nothing more,
# and EVERY await on the dispatch path is bounded, so no per-await fix was
# reachable. The hang froze the session for good: twelve orders were heard
# and queued but none ran, because the queue only drains when the current
# run ENDS. Two thresholds free a session on its own:
#   - the interrupt grace: a stop word, a new request or Esc x2 already
#     asked the task to stop; a cooperative brain does so in ~100 ms
#     (ff/provider-timeout), so a run still alive this long after the stop
#     is hung and is CANCELLED (CancelledError unwinds any await).
#   - the hard backstop: a run past its own budget (brain.run caps itself at
#     max_seconds between turns and turn_timeout_s inside a stream read, so
#     a healthy run cannot exceed the sum) with no interrupt at all — a
#     silent hang still heals without the user saying anything.
WATCHDOG_POLL_S = 0.5
EVICT_GRACE_S = 15.0
EVICT_HARD_MARGIN_S = 60.0

EVICT_WORDS = {
    "es": "He cancelado la orden anterior porque se había colgado.",
    "en": "I cancelled the previous order because it had hung.",
}


def eviction_announcement(lang: str) -> str:
    """The localized announcement for a watchdog-evicted run."""
    return EVICT_WORDS.get(lang, EVICT_WORDS["en"])


async def announce_eviction(order: str, lang: str, brain, feed, out,
                            tele=None, reason: str = "hang", waited_s: float = 0.0) -> None:
    """Show and speak that the watchdog cancelled a hung run, and put the
    eviction on the record. Mirrors announce_failure: the bar write carries
    phase "speaking" (the bar shows `say` only then), speech is queued like
    the brain's say verb and never awaited here (a stuck say_command must
    never hold the session hostage), and half-duplex covers the echo."""
    txt = eviction_announcement(lang)
    feed.update(phase="speaking", say=txt, task="")
    out(txt)
    try:
        if getattr(brain.cfg, "say_command", "") and not getattr(brain.cfg, "dry_run", False):
            prev = brain._speech
            brain._speech = asyncio.create_task(brain._speak(txt, prev))
    except Exception:
        pass
    if tele is not None:
        tele.event("order_evicted", order=order, reason=reason,
                   waited_s=round(waited_s, 1), say=txt)


async def order_loop(session, orders: asyncio.Queue, *, wake: str, feed, out,
                     rules: RuleBook | None = None, lang: str = "es",
                     answers=None,
                     evict_grace_s: float = EVICT_GRACE_S,
                     evict_poll_s: float = WATCHDOG_POLL_S,
                     evict_hard_s: float | None = None) -> int:
    """Consume orders one at a time, serially: never two brain.run at once.

    `orders` carries (kind, text) pairs — "intent" (a partial judged
    addressed, may start a task only when idle), "final" (a full
    utterance), "snap" (a finger-snap/clap detection), plus the control
    pairs "stop" (Ctrl+C/SIGTERM) and "dead" (the microphone stopped).

    `answers` (an `AnswerSlot`, the pending-question slot of a voice
    confirmation): while a question is open, EVERY final fed to the slot is
    the answer and is consumed before any other handling — it is never an
    order, never a correction, never a rule.

    With `rules` (the session's voice rules) every FINAL utterance is also
    matched against the rule grammar, idle or busy: setting, clearing or
    listing rules is acknowledged and NEVER run as an order; a trigger that
    matches a rule becomes the rule's action as an order — idle -> run,
    busy -> queued after the current order (never a correction). A "snap"
    detection fires the sound rule's action the same way. An INTENT a rule
    may claim (rules.might_be_rule: it parses as a rule utterance, fires a
    trigger, or merely starts like one) never starts an order — it is held
    back and the FINAL decides. Returns the exit code.

     The watchdog (evict_grace_s / evict_poll_s / evict_hard_s) times each
     run from OUTSIDE the brain: a run that ignores the stop for the whole
     grace, or that outlives its own budget, is cancelled and announced, so
     one hung order can never freeze the session or stack the queue behind
     it (the 2026-12-18 failure: the session heard twelve orders and ran
     none of them)."""
    brain = session.brain
    killswitch = session.killswitch
    clock = session.clock
    # The hard backstop defaults to the run's OWN budget: brain.run caps a
    # healthy run at max_seconds between turns and turn_timeout_s inside a
    # stream read, plus a generous margin for confirmations and the last
    # turn. A run past it is hung by definition, interrupt or no interrupt.
    if evict_hard_s is None:
        evict_hard_s = (getattr(brain.cfg, "max_seconds", 300.0)
                        + getattr(brain.cfg, "turn_timeout_s", 90.0)
                        + EVICT_HARD_MARGIN_S)
    awaiting_final = False  # the running order started from a partial: its final is coming
    expect_final = False  # an order started from an intent owes a final; a late
                          # one must not start a second order with the same words
    running = ""  # the text of the order being run: the new_request question's TASK
    run: asyncio.Task | None = None
    held: tuple[str, str] | None = None  # an order heard in the instant the previous one ended
    queued: deque = deque()  # orders queued while busy (a fired rule's
                             # action, a new request): they run after the
                             # current order, in order (older first)
    exit_code = 0

    def order_text(text: str) -> str | None:
        """The order text (stripped, wake word removed), or None when it is
        empty, wordless noise, or does not carry the wake word."""
        text = text.strip()
        if not text:
            return None
        if transcription_noise(text):
            # Wordless noise that used to run as an order: on the record,
            # never a task (heard kind "ignored", like the other non-orders).
            heard("ignored", text)
            return None
        if wake:
            stripped = strip_wake(text, wake)
            if stripped is None:
                return None  # no wake word: not addressed to the agent
            text = stripped
        return text or None

    def heard(kind: str, text: str) -> None:
        """Every heard event on the record and on the terminal: an order that
        started ("order"), a correction added to the running task
        ("correction"), a stop word ("stop_word"), a new order that
        interrupted a running one ("new_request"), a rule that fired
        ("rule_fired") or a wake-word miss ("no_wake"). The telemetry gets
        kind + text; `tele` is optional (a bare order_loop in a test may
        carry none)."""
        tele = getattr(session, "tele", None)
        if tele is not None:
            tele.event("heard", kind=kind, text=text)
        out(f"heard {kind}: {text}" if text else f"heard {kind}")

    # (Task O item 5) a new order over an open question: VoiceConfirmer calls
    # this when an utterance that is not a yes/no/all answer has >= 3 words —
    # it is NO for the question (the question is cancelled) and the words are
    # queued as the next order, on the record as `heard` kind
    # "order_over_question" (the 7th session's new orders were consumed as
    # unclear answers and never ran).
    if answers is not None:
        def _order_over_question(text: str) -> None:
            heard("order_over_question", text)
            queued.append(("final", text))

        answers.new_order_hook = _order_over_question

    def carries_wake(text: str) -> bool:
        """True when the utterance STARTS with the wake word — the same
        tolerance strip_wake applies (case, accents, a trailing comma). With
        no wake word every utterance is addressed."""
        if not wake:
            return True
        tokens = text.split()
        return bool(tokens) and _fold(tokens[0]).rstrip(",") == _fold(wake)

    def wake_missed(text: str) -> bool:
        """True for a non-empty utterance that does not START with the wake
        word: the words were heard, they simply were not addressed (the
        wake word alone is NOT a miss — it is the user saying the word)."""
        return bool(text.strip()) and not carries_wake(text)

    def note_no_wake(text: str, idle: bool) -> None:
        """A FINAL that misses the wake word (the 6th real session: the user
        kept talking after the first order and the record had NO trace of
        it — order_text dropped the words without a word said, and the user
        could not tell they were heard). On the record as heard kind
        "no_wake", on the terminal with the reason, and in the status file:
        the words as partial plus a hint for ~4 s (the bar shows it after
        the text, like the answer prompt). NEVER run as an order."""
        text = text.strip()
        hint = (f"empieza con «{wake.capitalize()}»" if lang == "es"
                else f"start with «{wake.capitalize()}»")
        heard("no_wake", text)
        out((f"(sin «{wake}», ignorado): {text}" if lang == "es"
             else f"(no «{wake}», ignored): {text}"))
        fields = {"partial": text, "hint": hint}
        if idle:
            # The session hears nothing else right now: the bar may show the
            # moment. (While an order runs the brain owns the phase; the
            # record and the terminal still carry the miss.)
            fields["phase"] = "listening"
        try:
            feed.update(**fields)
        except Exception:
            pass

    async def _is_new_request(text: str) -> bool:
        """While the agent works and an utterance arrives: does the decider
        rate it a NEW, different request rather than a correction of the
        running task? No decider, a decider error or a slow decider: False —
        the words are a correction (the safe default: they still reach the
        task)."""
        decider = getattr(session, "decider", None)
        if decider is None or not running:
            return False
        question = dq.new_request(running, text)
        try:
            answers = await asyncio.wait_for(decider.decide([question], text=text),
                                             NEW_REQUEST_TIMEOUT_S)
        except Exception:
            return False
        for a in answers:
            if a.name == question.name and a.probability is not None:
                return a.probability >= NEW_REQUEST_P
        return False

    async def dispatch_busy(kind: str, text: str) -> None:
        """An utterance heard while the agent works: a stop word interrupts
        the task; anything else goes to the decider's new_request question —
        a NEW, different request interrupts like a stop word and the words
        run as the next order, else it is a correction added to the task. An
        intent is noise (the final that follows carries the same words)."""
        nonlocal awaiting_final, expect_final
        raw = text
        text = order_text(text)
        if text is None:
            # A final that misses the wake word while the agent works: on
            # the record and the terminal (it used to vanish), never an
            # order, never a correction of the running task.
            if kind == "final" and wake_missed(raw):
                note_no_wake(raw, idle=False)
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
            heard("stop_word", text)
            brain.interrupt("stop word heard")
            killswitch.trigger("stop word heard")
        elif awaiting_final:
            # The final of the partial-started order: the SAME utterance
            # finishing — it upgrades the task and is never a new request
            # (the decider is not even asked).
            heard("correction", text)
            brain.add_utterance(text)
            awaiting_final = False
        elif await _is_new_request(text):
            # A NEW, different request: stop the task like a stop word and
            # run the words as the next order — never a correction of the
            # task being replaced. Queued raw: the top of the loop strips
            # the wake word and runs it like any heard final. Heard first
            # (kind "new_request"): the 2026-12-18 session log carried 5
            # interrupts and ZERO heard events — the session looked deaf
            # precisely when it was not.
            heard("new_request", text)
            brain.interrupt("new request heard")
            killswitch.trigger("new request heard")
            queued.append(("final", raw))
        elif run is not None and not run.done():
            heard("correction", text)
            brain.add_utterance(text)
        else:
            # The task ended while the decider was asked: the words cannot
            # correct a finished task — they run as the next order, nothing
            # is lost.
            queued.append(("final", raw))

    def handle_rule_utterance(text: str) -> bool:
        """A FINAL utterance matched the rule grammar: acknowledge it and
        report True — a rule utterance is NEVER run as an order. Setting
        prints `rule: when "X" -> Y` and writes the status `say` (ES or EN
        by lang); clearing and listing print (listing also writes `say`).
        Rules are acknowledged through the status file, not the brain's say
        path: the brain speaks only inside a planner run, and acknowledging
        a rule must not spend a model call."""
        parsed = parse_utterance(text)
        if parsed is None:
            return False
        if parsed.kind == "clear":
            n = rules.clear()
            out(f"rules: cleared {n}" if n else "rules: nothing to clear")
            return True
        if parsed.kind == "list":
            txt = list_text(rules.rules, lang)
            out(f"rules: {txt}")
            feed.update(say=txt)
            return True
        rule = rules.add(parsed.rule)
        out(f'rule: when "{rule.label}" -> {rule.action}')
        feed.update(say=ack_text(rule, lang))
        return True

    def rule_heard(kind: str, raw: str) -> bool:
        """An utterance heard WHILE THE AGENT WORKS (the inner wait loop):
        match it against the rule grammar first — rules match on FINAL
        utterances while idle OR busy. Returns True when the rules consumed
        it (acknowledged set/clear/list, or a fired trigger / snap queued
        after the current order — never a correction); False for ordinary
        utterances, which dispatch_busy handles. `raw` is the utterance as
        heard (wake word included if any)."""
        if rules is None:
            return False
        if kind == "snap":
            sound = rules.sound()
            if sound is not None:
                heard("rule_fired", "")
                queued.append(("rule", sound.action))
            return True
        if kind != "final":
            return False
        text = order_text(raw)
        if text is None:
            return False
        if handle_rule_utterance(text):
            return True
        rule = rules.match(text)
        if rule is not None:
            heard("rule_fired", text)
            queued.append(("rule", rule.action))
            return True
        return False

    while True:
        if queued:
            # A rule order heard while the agent was busy: it runs after the
            # current order, in order (older first; `held` is newer).
            kind, text = queued.popleft()
        elif held is not None:
            kind, text = held
            held = None
        else:
            kind, text = await orders.get()
        if kind in ("stop", "dead", "eof"):
            if kind == "dead":
                exit_code = 2
            break
        if answers is not None and answers.feed(kind, text):
            # The answer to an open voice confirmation: consumed here, before
            # any other handling — never an order, a correction or a rule.
            continue
        if kind == "snap":
            # A finger-snap/clap detection: fire the sound rule's action (no
            # model call recognized it). At the top of the loop the agent is
            # idle, so the action starts a new order. No sound rule (cleared
            # in between): the event is dropped.
            if rules is None:
                continue
            sound = rules.sound()
            if sound is None:
                continue
            heard("rule_fired", "")
            kind, text = "rule", sound.action
        if kind != "rule":
            # An ordinary order: wake word stripped; a FINAL is also matched
            # against the rule grammar (idle or busy — while a run is active
            # the inner wait loop does the same matching through rule_heard,
            # so a fired trigger there is queued after the current order).
            raw = text
            text = order_text(text)
            if text is None:
                # A final that misses the wake word: never dropped in
                # silence — on the record, the terminal and the status file
                # (the 6th real session's user could not tell the words were
                # heard at all). Never an order.
                if kind == "final" and wake_missed(raw):
                    note_no_wake(raw, idle=True)
                continue
            if kind == "intent" and rules is not None and might_be_rule(text, rules):
                # A partial a voice rule may claim: NEVER start an order from
                # it. A rule utterance is acknowledged, never run, and a
                # trigger must fire its action exactly once — the FINAL does
                # it. Reset any pending final-state so this utterance's final
                # is processed as a fresh idle final, not as the confirmation
                # of an order that never started.
                awaiting_final = False
                expect_final = False
                continue
            if kind == "final" and rules is not None:
                if handle_rule_utterance(text):
                    continue  # acknowledged: never run as an order
                rule = rules.match(text)
                if rule is not None:
                    heard("rule_fired", text)
                    text = rule.action  # the trigger fired: its action is
                                        # the order, exactly as if the user
                                        # had said it
        if run is not None and not run.done():
            await dispatch_busy(kind, text)
            continue
        if kind == "final" and expect_final:
            # The final of the order that just finished, heard after it
            # ended (a fast instant command): the order already ran with
            # this utterance's intent. Consume the final — never re-run the
            # same words as a new order. (VoicePipeline pairs every final
            # with the intent that preceded it for the same utterance.)
            expect_final = False
            continue
        if kind == "final" and is_stop_word(text):
            # A stop word while IDLE is a no-op (the live failure: "Para."
            # heard idle became a planner order and the model clicked the
            # terminal running `freefall-listen` and pressed ctrl+c in
            # it): nothing is running, there is nothing to stop — say so
            # and never start an order. (While busy, dispatch_busy stops
            # the task instead; this only guards the idle path.)
            say = "No estoy haciendo nada." if lang == "es" else "Nothing to stop."
            heard("stop_word", text)
            out(say)
            try:
                feed.update(say=say)
            except Exception:
                pass
            continue
        # Idle: this order starts a new task.
        from_partial = kind == "intent"
        awaiting_final = from_partial
        expect_final = from_partial
        # A new order spends the previous one's "sí a todas" approvals: the
        # bulk answer covers the rest of the CURRENT order only.
        confirmer = getattr(getattr(session, "gate", None), "confirm", None)
        reset = getattr(confirmer, "reset_order", None)
        if callable(reset):
            reset()
        # Esc x2 stops the CURRENT task only: re-arm before the next order so
        # a stop that landed while idle (or ended the previous one) never
        # breaks the next one.
        killswitch.reset()
        heard("order", text)
        out(f"order: {text}")
        running = text
        run_started = clock.now()
        run = asyncio.create_task(_process_order(session, text, from_partial, feed, out, lang))
        # While the order runs, keep hearing: corrections and stop words are
        # dispatched as they arrive; a stop/dead sentinel ends the session.
        end = False
        evicted = False  # the watchdog cancelled a hung run
        trig_t: float | None = None  # when the killswitch first fired during this order
        while run is not None and not run.done():
            getter = asyncio.ensure_future(orders.get())
            done, _ = await asyncio.wait({run, getter}, return_when=asyncio.FIRST_COMPLETED,
                                         timeout=evict_poll_s)
            if not done:
                # A watchdog tick: neither the order nor an utterance arrived
                # this interval. A hang is invisible to every await inside the
                # run (they are all bounded, yet the turn never ended — the
                # 2026-12-18 session froze for over 100 s), so the SESSION
                # times the run from outside and cancels it: CancelledError
                # unwinds any await, the one that hung included.
                now = clock.now()
                if trig_t is None and killswitch.stopped:
                    # The stop arrived DURING the order (stop word, new
                    # request or Esc x2): start the grace from now. The run's
                    # own stop machinery gets the grace first; only a run it
                    # cannot stop is evicted.
                    trig_t = now
                hung = (trig_t is not None and now - trig_t >= evict_grace_s) \
                    or now - run_started >= evict_hard_s
                getter.cancel()
                await asyncio.gather(getter, return_exceptions=True)
                if hung:
                    evicted = True
                    break
                continue
            if getter in done and not getter.cancelled():
                kind2, text2 = getter.result()
                if kind2 in ("stop", "dead"):
                    end = True
                    if kind2 == "dead":
                        exit_code = 2
                    break
                if kind2 == "eof":
                    # (Task O) the source ran out (a WAV file) WHILE the last
                    # order was still running: let IT finish — the heard order
                    # reaches the model and the task is recorded done — then
                    # end the session cleanly (a stop/dead still cancels).
                    try:
                        await run
                    except Exception:
                        pass
                    end = True
                    break
                if run.done():
                    # Heard in the instant the order ended: a new order.
                    held = (kind2, text2)
                    break
                if answers is not None and answers.feed(kind2, text2):
                    # The voice confirmation's answer arrived while the order
                    # runs (it always does: a confirmation lives inside the
                    # run): consumed, never a rule match or a correction.
                    continue
                # Rules match while busy too: a rule utterance is
                # acknowledged, a fired trigger or a snap is queued after
                # the current order; only ordinary words reach dispatch_busy
                # (stop word / correction).
                if not rule_heard(kind2, text2):
                    await dispatch_busy(kind2, text2)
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
        if evicted:
            # The watchdog cancelled a hung run. CancelledError unwinds every
            # await inside it (the hanging one included), but a cancelled
            # brain cannot run its OWN interrupted cleanup (the release of
            # held keys waits for a check it will never reach), so the input
            # is released here. A triggered killswitch is re-armed by the
            # idle path before the next order (the top of the loop pops the
            # queue), so the next run is never born stopped.
            if run is not None and not run.done():
                run.cancel()
                await asyncio.gather(run, return_exceptions=True)
            try:
                released = brain.executor.release_all()
            except Exception:
                released = []
            if released:
                out(f"released held input: {' '.join(e.describe() for e in released)}")
            waited = clock.now() - run_started
            reason = "interrupt_grace" if trig_t is not None else "hard_timeout"
            feed.update(phase="listening", partial="", task="", result="")
            await announce_eviction(text, lang, brain, feed, out,
                                    tele=getattr(session, "tele", None),
                                    reason=reason, waited_s=waited)
            run = None
            continue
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
            raw = held[1]
            text = order_text(raw)
            held = None
            awaiting_final = False
            expect_final = False  # this utterance's final is consumed
            if text is not None:
                heard("correction", text)
                brain.add_utterance(text)
            elif wake_missed(raw):
                note_no_wake(raw, idle=False)
        try:
            status = run.result()
        except Exception as exc:
            out(f"order failed: {type(exc).__name__}: {str(exc)[:200]}")
            status = "error"
        killswitch.reset()
        feed.update(phase="listening", partial="", task="", result=result_word(status))
        # A dead order speaks its failure. StatusFeed.update merges fields,
        # so the announcement's `say` survives the update above; placing it
        # after keeps it the bar's last word whatever update() does.
        await announce_failure(status, lang, session.brain, feed, out,
                               tele=getattr(session, "tele", None))
        run = None
    return exit_code


def log_listen_setup(lang: str, wake: str, half_mode: str, out, tele,
                     runner=_default_runner, sleep=time.sleep) -> tuple[bool, SinkReading]:
    """The session's audio decisions on the record AND the terminal (Task
    N): a `listen_setup` telemetry event — lang, wake, the mic source
    (FREEFALL_MIC_SOURCE or "default"), the default sink's node.name +
    form-factor, the half-duplex mode and the decision, and the reason when
    "auto" FELL BACK to the safe default (half-duplex ON) — plus the
    decision line, which carries that reason when it fell back. The 6th
    real session dropped the mic on a Bluetooth sink and nothing on the
    record said why. Returns (mic_open, reading): mic_open is what the mic
    gate wires."""
    mode = (half_mode or "auto").strip().lower()
    if mode not in HALF_DUPLEX_MODES:
        mode = "auto"  # anything unknown reads as the default policy
    dropped, reading = resolve_half_duplex_detail(mode, runner, sleep)
    mic_open = not dropped
    fell_back = mode == "auto" and reading.reason is not None
    if tele is not None:
        fields = {"lang": lang, "wake": wake,
                  "mic": os.environ.get("FREEFALL_MIC_SOURCE") or "default",
                  "sink_node": reading.node_name, "sink_form_factor": reading.form_factor,
                  "half_duplex": mode, "mic_open": mic_open}
        if fell_back:
            fields["fallback_reason"] = reading.reason
        tele.event("listen_setup", **fields)
    if lang == "es":
        line = (f"micro silenciado mientras hablo (no pude leer el sink: {reading.reason})"
                if fell_back else
                ("micro siempre abierto (auriculares)" if mic_open
                 else "micro silenciado mientras hablo (altavoces)"))
    else:
        line = (f"mic muted while I speak (could not read the sink: {reading.reason})"
                if fell_back else
                ("mic always open (headphones)" if mic_open
                 else "mic muted while I speak (speakers)"))
    out(line)
    return mic_open, reading


async def run_listen(args, cfg) -> int:
    """The `freefall listen` session: capture + brain + microphone alive for
    the whole session, every order heard run in sequence."""
    from .audio import TransientSnapDetector, VoicePipeline, make_stt, mic_chunks, wav_chunks
    from .cli import _close_session, _open_session
    from .status import StatusFeed

    lang = (getattr(args, "lang", "") or "").strip().lower()
    if lang not in ("es", "en"):
        lang = "es"
    wake = (getattr(args, "wake", "") or "").strip()
    # Piper picks its voice from FREEFALL_UI_LANG (tools/local-tts): export
    # it so every say subprocess speaks in the session's language.
    os.environ["FREEFALL_UI_LANG"] = lang

    session = await _open_session(args, cfg, replan_watch=cfg.listen_replan_watch)
    if session is None:
        return 2
    out = session.out
    feed = StatusFeed(lang=lang)
    feed.start()
    session.brain.on_status = feed.apply
    # Confirmations BY VOICE: the gate's confirmer (and the ask path, which
    # goes through the same gate.confirm) never falls back to the terminal
    # [y/N] prompt in a listen session — the user is across the room. The
    # desktop dialog is OFF by default here: hands-free means the voice
    # question only (--confirm-dialog or listen_confirm_dialog = true turn
    # the dialog back on, racing the voice answer).
    from .listen_confirm import CONFIRM_TIMEOUT_S, install_voice_confirm
    confirm_dialog = (bool(getattr(cfg, "listen_confirm_dialog", False))
                      or bool(getattr(args, "confirm_dialog", False)))
    # The answer window AFTER the question finished playing (config
    # listen_answer_timeout_s); a non-positive config reads as the default.
    answer_timeout = float(getattr(cfg, "listen_answer_timeout_s", 0.0) or 0.0)
    if answer_timeout <= 0:
        answer_timeout = CONFIRM_TIMEOUT_S
    slot = install_voice_confirm(session, feed, out, lang, dialog=confirm_dialog,
                                 timeout_s=answer_timeout)
    stt = make_stt(cfg.stt, cfg, language=lang)
    out(f"listen: mic open, lang={lang}" + (f", wake={wake!r}" if wake else "") + f" | status: {feed.path}")
    out("Esc x2 stops the current order; Ctrl+C ends the session")
    if lang == "es":
        out("Confirmaciones por voz: Freefall pregunta «¿...? Di sí, no, o sí a todas.» y responde "
            "tu por voz; 30 s sin respuesta tras la pregunta es un NO"
            + (" (también hay diálogo del escritorio)" if confirm_dialog else ""))
    else:
        out("Voice confirmations: Freefall asks «...? Say yes, no, or yes to all.» and you answer "
            "by voice; no answer 30 s after the question is a NO"
            + (" (the desktop dialog is shown too)" if confirm_dialog else ""))
    out('Voice rules (session-only): "a partir de ahora, cuando diga X, Y" / '
        '"from now on, when I say X, Y"; "qué reglas hay" lists, "olvida las reglas" clears')

    # Half-duplex policy (Task M): read the default sink ONCE at startup.
    # "auto" keeps the mic OPEN when the default sink is a headset (the user
    # wears headphones: no echo, and an answer heard while the question is
    # still being spoken counts); ON elsewhere and on any inspection failure.
    # --half-duplex / listen_half_duplex force the policy for the session.
    # Task N: the decision and the sink facts go on the record (listen_setup)
    # and the decision line carries the reason when it fell back.
    half_mode = str(getattr(args, "half_duplex", "")
                    or getattr(cfg, "listen_half_duplex", "") or "auto")
    mic_open, _sink = log_listen_setup(lang, wake, half_mode, out, session.tele)

    orders: asyncio.Queue = asyncio.Queue()
    # Standing voice rules: session-only (nothing is persisted). The snap
    # detector is fed the SAME gated chunks as the VAD and is only active
    # while a sound rule exists (no rule: zero cost, zero false triggers).
    book = RuleBook()
    snap = TransientSnapDetector(sound_rules=book.has_sound)

    def on_chunk(pcm: bytes, rate: int) -> None:
        for ev in snap.feed(pcm, rate):
            # Every detection is logged with its measured jump / decay / ZCR
            # (telemetry + print) so the user can tune the detector live.
            msg = (f"snap: jump {ev.jump_db:.1f} dB, decay {ev.decay_db:.1f} dB, "
                   f"zcr {ev.zcr:.2f}")
            out(msg)
            session.tele.event("snap", t=round(ev.t, 3), jump_db=round(ev.jump_db, 1),
                               decay_db=round(ev.decay_db, 1), zcr=round(ev.zcr, 3))
            orders.put_nowait(("snap", ""))

    def on_intent(text: str) -> None:
        orders.put_nowait(("intent", text))

    # (Task O item 1) sentence continuation: a final waits listen_merge_s for
    # another final; consecutive finals closer than that are ONE utterance
    # before any handling (order, answer, rule). 0 disables the merge.
    merge_s = float(getattr(cfg, "listen_merge_s", DEFAULT_MERGE_S) or 0.0)

    def emit_merged(text: str) -> None:
        orders.put_nowait(("final", text))

    def log_merged(parts: list[str]) -> None:
        merged = " ".join(parts)
        session.tele.event("heard", kind="merged", text=merged, parts=parts)
        out(f"heard merged: {merged}")

    merger: FinalMerger | None = None
    if merge_s > 0:
        merger = FinalMerger(merge_s, emit_merged, log=log_merged)

    def on_final(text: str) -> None:
        if merger is not None:
            merger.feed(text)
        else:
            orders.put_nowait(("final", text))

    def on_start() -> None:
        feed.update(phase="hearing", partial="")

    def on_partial(text: str) -> None:
        feed.update(phase="hearing", partial=text)

    def on_ignored(text: str) -> None:
        # The 4th real session: a bare "Sí." answering a question was judged
        # NOT addressed and became kind "ignored" — and ignored finals were
        # logged nowhere, so the session log showed the timeout but never the
        # answer that timed out. Every ignored final is on the record now.
        session.tele.event("heard", kind="ignored", text=text)
        out(f"heard ignored: {text}")

    # Early intent (start the order from a partial while the user is still
    # speaking) is OFF by default: the order starts from the FINAL utterance,
    # which carries the whole request. --early-intent (or
    # listen_early_intent = true) wires the partial intent back.
    early_intent = bool(getattr(cfg, "listen_early_intent", False))
    pipe = VoicePipeline(stt, session.decider, partial_every_s=cfg.partial_every_s,
                         on_intent=on_intent if early_intent else None, on_final=on_final,
                         on_start=on_start, on_partial=on_partial,
                         on_vad=snap.set_speech, on_chunk=on_chunk,
                         # (Task O item 1) a short pause mid-sentence does not
                         # end the utterance: the VAD hangover is 800 ms in
                         # listen (`run` keeps its default 500).
                         hangover_ms=800,
                         # While a voice confirmation/ask question is open the
                         # next final IS the answer: it bypasses the addressed
                         # decision (and needs no wake word — order_loop feeds
                         # the answer slot BEFORE the wake-word filter).
                         bypass_addressed=lambda: slot.pending,
                         on_ignored=on_ignored)
    if early_intent:
        out("early intent: orders may start from a partial, before the user finishes")
    source = wav_chunks(args.voice_file, realtime=True) if getattr(args, "voice_file", None) else mic_chunks()
    gated = mic_gate(source, lambda: session.brain.speaking, mic_open,
                     tele=getattr(session, "tele", None))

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
            # session ends cleanly. (Task O item 1) flush the merger first: a
            # final it is still holding (waiting for a continuation that will
            # never come) is emitted BEFORE the EOF, so the last utterance is
            # not lost.
            if merger is not None:
                await merger.flush()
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
        exit_code = await order_loop(session, orders, wake=wake, feed=feed, out=out,
                                     rules=book, lang=lang, answers=slot)
    finally:
        pipe_task.cancel()
        await asyncio.gather(pipe_task, return_exceptions=True)
        if merger is not None:
            merger.close()  # (Task O item 1) the merge loop is done with the session
        feed.close()  # phase "stopped": readers know the session ended
        await _close_session(session)
        session.tele.close()
        session.tasks.close()
        for sig in installed:
            loop.remove_signal_handler(sig)
    return exit_code