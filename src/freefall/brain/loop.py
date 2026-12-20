"""The planner loop.

Per turn: take the newest frame, build context, stream the model, parse each
complete line and push it onto a dispatch queue while the model keeps
writing. A single dispatcher task runs safety -> executor in order. After the
stream ends, wait for the screen to react, then start the next turn with the
newest frame, held modifiers and confirmed commands.
"""
from __future__ import annotations

import asyncio
import re
import sys
import time
import unicodedata
from dataclasses import dataclass, field
from typing import AsyncIterator, Callable, Sequence, TextIO, Protocol

from ..act.events import HeldState, OSEvent
from ..act.executor import ExecResult
from ..act.mapping import Mapping
from ..clock import ActionTiming, SessionClock
from ..commands import (
    GUIDE_VERBS, MAX_LABEL_CHARS, MUTATING, NORM1000, Command, LineParser, Rejected, coordinate_space, element_name,
    format_command, looks_like_command, parse_line, quote,
)
from ..decide import base as dq
from ..decide.base import Decider
from ..providers.base import Message, Provider
from ..safety.gate import CONFIRMED_SUFFIX, SafetyGate, Verdict, action_point
from ..safety.killswitch import KillSwitch
from ..status import result_word
from ..tasks import TaskStore
from ..telemetry import Telemetry
from ..types import Frame
from .prompt import build_context, system_prompt
from .stream_guard import StreamGuard
from .marks import draw_click_mark, mask_rects

DEICTIC = re.compile(r"\b(this|that|these|those|here|there|it)\b", re.I)

# A sink that stopped right before its line leaves (its own last check before
# the client request) marks the result with this instead of a real failure, so
# the brain records a skip — an interrupt stays an interrupt — rather than a
# denied or failed command.
STOPPED_BEFORE_SEND = "stopped_before_send"

# How long the app-response watcher waits for a launch combo (a press whose
# Hyprland bind starts an app or opens the menu, hyprbinds.LAUNCH_WORDS):
# apps take seconds to appear, and the normal short wait called a still
# loading terminal "no effect". BrainConfig.app_launch_timeout_s overrides it
# per run.
LAUNCH_RESPONSE_TIMEOUT_S = 4.0

# The region comparison shared by two guards: the confirm re-check (a
# confirmation dialog can stay open for up to 60 s and the screen may change
# while the user decides — DeskDive re-checks the scene on confirm too) and
# the OS evidence of the expected effect (did the region around the last
# action change?). Both frames are JPEG captures, so tiny per-pixel encoder
# noise is normal: _region_mean_diff is the mean absolute per-channel
# difference over the region, which only crosses the threshold when
# something real changed.
REGION_DIFF_W = 240
REGION_DIFF_H = 108
REGION_DIFF_THRESHOLD = 10.0

# The confirm re-check waits for the dialog to be out of the way before it
# looks: the dialog (org.freefall.confirm / zenity "Freefall") floats
# centered with the keyboard focus while open, and Hyprland can take a moment
# after the yes to return the focus and repaint the screen behind it. Poll
# the focus and the frame ring until the dialog is gone from both, this long.
CONFIRM_SETTLE_TIMEOUT_S = 0.8
CONFIRM_SETTLE_POLL_S = 0.1

# Plan B hint (icode-dive's noChangeRecoveryHint, sidecar/internal/agent/
# prompt.go and loop.go): when this many consecutive turns end with actions
# that drew no visible effect or with a guard hold, the brain stops relying
# on holds alone and adds this prescriptive feedback once, then restarts the
# counter (the guards themselves keep holding).
NO_EFFECT_HINT_TURNS = 3

PLAN_B_HINT = (
    "Several actions in a row had no visible effect. Do not repeat them. "
    'Re-observe the screen, scroll to reveal hidden targets, use find "text" '
    "to locate the target, try a keyboard shortcut instead, or if the task "
    'is blocked, finish with done "could not ...: <reason>".'
)

# Cycle guard (MiniSkydive runtime.py's _detect_cycle): a period-2 or
# period-3 pattern of mutating-action signatures repeated twice in a row
# holds the action that would complete the third round. Period 1 is the
# repeat cap's business, so it is not detected here. The signature window
# keeps two full periods of the largest cycle.
CYCLE_PERIODS = (2, 3)
CYCLE_WINDOW = 2 * max(CYCLE_PERIODS)

# The target re-check (live only): right before a line leaves, the window
# under its target is compared with the one that was there when the model
# saw the frame. A change means the click or the keystroke would act on
# whatever took the target's place — something the model never saw — so
# the line is held and this exact sentence goes back as feedback.
TARGET_CHANGED = "the window under the target changed since your screenshot; look again"

# The Freefall-dialog guard (live, and dry-run too when the query works):
# the window is Freefall's own question to the USER (confirmation, ask,
# clarify), so a pointer action landing on it would answer the question
# itself — the model answering its own dialog "yes" is the real failure
# this guards. The typed-text twin holds type/press while a dialog has the
# focus: there the answer is the user's too.
FREEFALL_DIALOG_CLICK = (
    "that window is Freefall's own question to the user: never click it; wait for the user's answer"
)

# The own-console guard (live only, Linux): the terminal this Freefall process
# itself runs in — its process is an ANCESTOR of ours (displays_linux.
# is_own_console). Keys pressed there reach Freefall's own shell and can end
# the session (the live failure: the model clicked the terminal running
# `freefall listen` and pressed ctrl+c in it). Held for every type, press and
# pointer action that lands in it — while it has the focus or the point.
OWN_CONSOLE = (
    "that window is Freefall's own console: never type or press keys there; "
    "to read the system (hyprctl, files, processes), open a NEW terminal with "
    "the machine's shortcut and work there instead"
)

# The burst cap of a think turn in fast mode: the "at most 6" the planner
# prompt has always said, now enforced in code. A fast turn may chain up to
# BrainConfig.fast_burst_max lines instead (one capture at the end of the
# burst); with fast_mode off neither cap runs in code, as before.
THINK_BURST = 6

# Smart wait (live `wait MS`, MiniSkydive's idea): the model writes a fixed
# sleep after opening an app or loading a page and the screen is usually
# ready in 0.3-1 s, so the blind sleep is the largest remaining time cost.
# A live wait is waited in the brain on the frame ring instead: it ends once
# a changed frame has appeared since the wait started AND the screen has
# been quiet for WAIT_SETTLE_S after the last change (it has settled), with
# the requested MS as the hard cap. WAIT_MIN_S is the floor: a wait never
# returns before it. No change at all runs the full MS — the app may just be
# slow, and cutting the wait short would end it mid-load.
WAIT_SETTLE_S = 0.5
WAIT_MIN_S = 0.2
# The brake is checked every WAIT_POLL_S (the executor chunks its sleep for
# the same reason), so Esc x2 or a takeover ends the wait at once.
WAIT_POLL_S = 0.05

# Find snap (the click that missed find's centre by a few pixels): the model
# sees the screen at half resolution, and on small targets (a sidebar row)
# its coordinates miss by 9-12 px — between rows, where a click does nothing.
# A click or double whose point falls within this margin of a candidate box
# the last `find` verified runs at that candidate's exact centre instead:
# 16 px covers the model's drift plus half a row at the resolution it sees.
SNAP_MARGIN_PX = 16
# The stored find results are used on the find's own turn and the next one
# (the turn whose context carries the centres); from two turns on they are
# stale and a click keeps its own coordinates.
FIND_SNAP_TURNS = 2

# clarify is for a word of the user's dicted request that the speech
# recognition mangled, asked BEFORE the run acts — and at most once per
# run: in a test the model clicked first and then used clarify "Downloads"
# (a word it understood perfectly), and the text window waited two minutes
# for nobody. After an action the model must look at the screen instead.
CLARIFY_AFTER_ACTING = ("clarify is only for a misheard word, before acting; "
                        "now look at the screen or try another way")

# Task K item 4 (respect a NO): the planner feedback after the user answered
# NO (or timed out) to a destructive action. The model is told the effect is
# dead for this order — no terminal commands, no other shortcut, no menus —
# and the brain enforces it (a later line of the same effect is denied
# without asking). {action} is the line the user said no to. (Task O item 4:
# no "or ask the user" — after a NO the order ends and asking is denied.)
NO_RETRY_FEEDBACK = ("The user did NOT approve {action}. Do not achieve the "
                     "same effect another way (no terminal commands, no other "
                     "shortcut, no menus): stop and say so with done.")

# Task O item 4 (one question per order, max): the summary an order ends
# with after the user answered NO to a confirmation — the order is over.
CANCELLED_BY_USER = "cancelado por el usuario"
# Task O item 4: the feedback when the model asks again after the ONE
# allowed question of the order (or after the user answered NO): it must
# stop, not ask.
ASK_AGAIN_FEEDBACK = "do not ask again: stop with done and say what you need"


@dataclass
class BrainConfig:
    say_command: str = ""  # speaks say lines (text on stdin); "" = print only
    max_turns: int = 6
    max_seconds: float = 120.0
    # A whole planner turn gets at most this long: a hung provider call must
    # never freeze the session (2026-12-18: one turn's stream never returned,
    # not a single byte, and the stop flag — checked only between lines —
    # could not cancel the read). A legitimate slow turn measured ~30-40 s on
    # the local model, so 90 s caps a hang without killing slow-but-alive
    # turns; the bench and dry_run use instant fakes and are unaffected.
    turn_timeout_s: float = 90.0
    max_tokens: int = 600
    frames_per_turn: int = 1
    app_response_timeout_s: float = 1.5
    # A launch press waits this long instead of app_response_timeout_s: the
    # app it opens may take seconds to appear on screen.
    app_launch_timeout_s: float = LAUNCH_RESPONSE_TIMEOUT_S
    dry_run: bool = True
    verify_done: bool = True
    # stop (and, with an expect line, effect) verdict below this: keep going,
    # or report unverified.
    done_threshold: float = 0.5
    # After a turn that acted but did not say done, ask step_done about the
    # whole task while the next planner turn starts; at or above this the task
    # ends verified and that turn's commands never run. None disables it.
    early_done_threshold: float | None = 0.8
    replan_check: bool | None = None  # default: on in live mode only
    replan_min_area: float = 0.02  # changes smaller than this share of the frame never trigger needs_replan
    # The mid-stream stale-plan watch at all, on top of replan_check: hands-
    # free sessions (`freefall listen`) set it False — the user never touches
    # mouse or keyboard there, so the screen moves on the agent's own account
    # far more often than the plan goes stale (config key
    # listen_replan_watch). Default True.
    replan_watch: bool = True
    # Repeat cap (DeskDive's RepeatGuard): the Nth identical mutating action
    # in a row is held whatever the screen did — the same thing pressed again
    # is not working. A different mutating action restarts the streak.
    repeat_limit: int = 4
    show_events: bool = True
    # How the planner writes X Y: "auto" (the provider's convention), "pixels"
    # or "norm1000" (a 0-1000 grid, converted to the frame's pixels).
    coordinate_space: str = "auto"
    # Extra keys merged into the planner's chat-completions request body for
    # the OpenAI-compatible providers (see Config.planner_extra_body). Wired
    # from the top-level config by the CLI and the server session.
    planner_extra_body: dict = field(default_factory=dict)
    # Fast mode (MiniSkydive-style escalation): every turn answers with
    # fast_extra_body merged over planner_extra_body (reasoning off, 3-15x
    # faster but weaker), and the turn after a problem signal of the previous
    # turn (a held or rejected line, an unobserved expect, a rejected done,
    # ...) thinks with planner_extra_body as-is; a clean think turn goes back
    # to fast. False: every turn uses planner_extra_body exactly as before.
    # Wired from Config.fast_mode (an innocuous config key).
    fast_mode: bool = False
    # The request-body keys of a fast turn, merged OVER planner_extra_body.
    # An internal constant on purpose: it is not a config key, so fast mode
    # cannot become another channel for request-body keys (the same reason
    # planner_extra_body is untrusted from ./freefall.toml).
    fast_extra_body: dict = field(default_factory=lambda: {"reasoning_effort": "none"})
    # How many command lines a fast turn may run (MiniSkydive's burst: a
    # chain of predictable steps with one capture at the end). Enforced in
    # code in _turn: a line past the cap never runs and feeds back as one
    # count. A think turn keeps the prompt's 6 (THINK_BURST); with fast_mode
    # off there is no code-side cut at all, exactly as before.
    fast_burst_max: int = 12
    # Guide mode: the teaching prompt, and every line outside GUIDE_VERBS is
    # refused here before the safety gate or the client sees it. A turn that
    # does not ask to inspect ends the run: the user acts next.
    guide: bool = False
    # After a click/double/drag the planner's next screenshot shows a thin red
    # crosshair at the exact point the action landed (MiniSkydive's target):
    # a click that missed by a few pixels is visible at a glance. Only the
    # planner's copy is marked — the ring's frames stay untouched.
    mark_last_click: bool = True


@dataclass
class RunResult:
    status: str  # done | unverified | max_turns | timeout | stopped | error
    summary: str = ""
    turns: int = 0
    commands: int = 0
    timings: list[ActionTiming] = field(default_factory=list)
    error: str | None = None
    verified_p: float | None = None  # step_done (stop) probability when the model said done


@dataclass
class _OsBefore:
    """The cheap OS state of an acting turn, for the next turn's effect check
    to compare against (live only; recorded by _record_os_before, consumed by
    _os_evidence). `focus`/`windows` follow the None = unknown convention of
    _focused_window/_window_snapshot: never guess from a missing answer."""

    focus: str | None  # 'class "title"', "" (nothing focused) or None (unknown)
    windows: list[dict] | None  # window_snapshot() rows (address/class/title) or None
    frame: Frame  # the acting turn's capture: the region diff's "before" image
    point: tuple[int, int] | None  # the last action's point, frame pixels


@dataclass
class _FindResult:
    """What the last `find` verified on one frame: the candidate texts with
    their exact centres and boxes in frame pixels, plus when and where it ran
    (the OCR'd frame's seq and capture time, the turn it dispatched on).
    Brain._find stores it and _find_snap corrects clicks aimed near a
    candidate with its centres; the result expires when the ring keeps a
    changed frame after the OCR'd frame (the screen moved: the centres are
    of another screen) or when FIND_SNAP_TURNS turns have passed."""

    query: str
    # (text, centre_x, centre_y, box) per candidate, frame pixels
    candidates: list[tuple[str, int, int, tuple[int, int, int, int]]]
    frame_seq: int
    turn: int
    t: float  # the OCR'd frame's capture time: the screen-change check compares against it


class Printer:
    def __init__(self, clock: SessionClock, out: TextIO | None = None):
        self.clock = clock
        self.out = out or sys.stdout

    def __call__(self, msg: str) -> None:
        self.out.write(f"[{self.clock.now():7.3f}] {msg}\n")
        self.out.flush()

    def raw(self, msg: str) -> None:
        self.out.write(msg + "\n")
        self.out.flush()


def _mono_to_session(clock: SessionClock, mono: float | None) -> float | None:
    return None if mono is None else clock.from_mono(mono)


# How often the bounded stream read checks the stop flag and the turn
# deadline (_next_chunk): ~100 ms is fast enough that a hung stream dies
# almost as soon as the user hits the brake, and the poll costs nothing next
# to the model's own latency.
CHUNK_POLL_S = 0.1


class ProviderTimeoutError(Exception):
    """The planner stream produced no chunk for the whole turn timeout.

    The pending read is already cancelled when this is raised: the HTTP read
    underneath aborts with it. _run retries the turn once without reasoning
    (the budget-retry mechanism); a second timeout ends the run."""

    def __init__(self, elapsed_s: float | None = None) -> None:
        self.elapsed_s = elapsed_s
        suffix = f" after {elapsed_s:.1f} s" if elapsed_s is not None else ""
        super().__init__(f"planner stream went silent{suffix} (turn timeout)")


class _StreamStopped(Exception):
    """Internal to _next_chunk: the stop flag fired while a chunk was
    pending. The read was cancelled; the turn ends through the existing
    stopped path."""


async def _next_chunk(
    stream: AsyncIterator[str],
    deadline: float,
    watch: Callable[[], bool],
    now: Callable[[], float],
    poll_s: float = CHUNK_POLL_S,
) -> str:
    """One chunk of the planner stream, bounded two ways for the whole turn.

    A hung provider call must never freeze the session: the 2026-12-18
    failure had one turn's stream never return (not one byte), and the turn
    loop checks the stop flag only BETWEEN lines, so a hung first byte was
    never checked again. Here the read runs as a task raced against (a) the
    turn deadline and (b) the stop flag. The flag is POLLED, not awaited:
    interrupt() may run on the input-monitor thread and asyncio.Event.wait()
    does not reliably wake across threads, so a ~100 ms poll is the watch.
    On either win the pending read task is CANCELLED, which aborts the HTTP
    read underneath.

    Raises StopAsyncIteration when the stream ends (the caller finishes the
    reply), ProviderTimeoutError on the deadline, _StreamStopped when the
    stop flag wins.
    """
    read: asyncio.Task | None = None
    try:
        while True:
            if watch():
                raise _StreamStopped()
            remaining = deadline - now()
            if remaining <= 0:
                raise ProviderTimeoutError()
            if read is None:
                read = asyncio.ensure_future(stream.__anext__())
            done, _ = await asyncio.wait({read}, timeout=min(remaining, poll_s))
            if read in done:
                return read.result()
    finally:
        if read is not None and not read.done():
            read.cancel()


class FrameSource(Protocol):
    def latest(self, n: int = 1) -> list[Frame]: ...
    def newest(self) -> Frame | None: ...
    async def wait_first(self, timeout: float = 5) -> Frame | None: ...
    async def wait_change_after(self, t: float, timeout: float) -> Frame | None: ...


class CommandSink(Protocol):
    held: HeldState
    killswitch: KillSwitch
    async def execute(self, cmd: Command, frame: Frame | None) -> ExecResult: ...
    def release_all(self) -> list[OSEvent]: ...


class Brain:
    def __init__(
        self,
        *,
        provider: Provider,
        decider: Decider | None,
        ring: FrameSource,
        executor: CommandSink,
        gate: SafetyGate,
        clock: SessionClock,
        telemetry: Telemetry | None = None,
        tasks: TaskStore | None = None,
        killswitch: KillSwitch | None = None,
        config: BrainConfig | None = None,
        printer: Printer | Callable[[str], None] | None = None,
        cursor: Callable[[], tuple[float, float]] | None = None,
        ax_chain: Callable[[float, float], list] | None = None,
        user_idle: Callable[[], float] | None = None,
        pointer=None,
        elements=None,
    ):
        self.provider = provider
        # Pointer lane for `point "..."` lines; None = not available here.
        self.pointer = pointer
        # Accessibility element tables from the client (elements.ElementStore);
        # None = no tables here, coordinates only.
        self.elements = elements
        self.table = None  # the table shown to the model this turn
        self.decider = decider
        self.ring = ring
        self.space = coordinate_space(provider, (config or BrainConfig()).coordinate_space)
        self.executor = executor
        self.gate = gate
        self.clock = clock
        self.telemetry = telemetry
        self.tasks = tasks or TaskStore()
        self.killswitch = killswitch or executor.killswitch
        self.cfg = config or BrainConfig()
        self.print = printer or Printer(clock)
        self.cursor = cursor
        self.ax_chain = ax_chain
        self.user_idle = user_idle
        self.confirmed: list[str] = []
        self.feedback: list[str] = []
        # Questions the user answered YES to through `ask` this run. The risk
        # judge sees them in the context of every later line (see
        # _gate_context): a repeat of an action the user already approved is
        # weighed by the judge, never confirmed or skipped by code.
        self._ask_approvals: list[str] = []
        # Destructive effect classes the user said NO to (a close bind, a
        # destructive bind, a close button, or a typed window/process kill)
        # THIS order (Task K item 4): a later line of the same effect is
        # denied WITHOUT asking. Close and kill are one effect family — the
        # real bypass was a denied close bind, then a typed kill command.
        self._denied_effects: set[str] = set()
        # (Task O item 4) one question per order, max: how many `ask`
        # questions this order has put to the user, whether the user
        # answered NO to a confirmation this order, and the summary the
        # order ends with after that NO ("cancelado por el usuario").
        self._asks_used = 0
        self._user_no = False
        self._cancel_summary: str | None = None
        self._seen_clicks: list[tuple[int, int]] = []  # live pixel clicks of earlier turns
        self._toggles_pressed: list[str] = []  # toggle shortcuts pressed in this run
        self._after_reject = False  # the verifier just rejected the model's done
        self._think_off_next = False  # retry a turn whose reasoning used the whole budget
        # Fast mode escalation: a problem signal of the current turn (a held or
        # rejected line, an unobserved expect, a rejected done, a failed
        # command, no visible effect, ...) marks this; the next turn's reasoning
        # pick consumes it (one think turn per burst) so the model gets its
        # full reasoning exactly where the fast regime struggled.
        self._trouble = False
        self.ask_text = None  # async (question) -> answer | None, set by the client
        # clarify is for a misheard word asked BEFORE the run acts, and at
        # most once per run (see _clarify and CLARIFY_AFTER_ACTING): the
        # budget is spent by the first clarify that reaches the user, and
        # _acted flips when the first mutating action leaves the brain.
        self._clarify_used = False
        self._acted = False
        self._prev_windows: list[str] | None = None  # window list of the previous live turn
        # Target re-check (live only): the on-screen windows and the focused
        # window's identity as they were when the turn was built, so _dispatch
        # can compare them right before sending. None = unknown (record failed
        # or not live): the check then skips, never blocks.
        self._turn_windows: list | None = None
        self._turn_focus: dict | None = None
        # OS evidence (live only): the cheap "before" of the last acting turn
        # (focus, window list, last action's point) and the running tracker of
        # that point. See _record_os_before and _os_evidence.
        self._os_before: _OsBefore | None = None
        self._last_action_point: tuple[int, int] | None = None
        # MiniSkydive's target: the point of the last click/double/drag of the
        # previous live turn, drawn as a red crosshair on the planner's copy of
        # the next screenshot (draw_click_mark). Consumed by the next _turn.
        self._pending_mark: tuple[int, int] | None = None
        self._speech: asyncio.Task | None = None  # the last queued say_command run
        self._speech_proc: asyncio.subprocess.Process | None = None  # the say_command running NOW (pre-emption kills it)
        self.transcript: list[str] = []
        self.hints: list[str] = []
        self.timings: list[ActionTiming] = []
        self.extra_images: list[Frame] = []
        self.interrupted = asyncio.Event()
        self.task_from_partial = False
        self._done_summary: str | None = None
        self._last_dispatch_t: float | None = None
        # When the LAST mutating dispatch was a launch (a press of a Hyprland
        # launch combo or `open`): the replan watch keeps quiet for the whole
        # app-response window after it — an app still starting is our own
        # doing, not a stale plan (the needs_replan storm this prevents).
        self._launch_dispatch_t: float | None = None
        self._watchers: list[asyncio.Task] = []  # app-response clocks, outlive their turn
        # Mutating actions still waiting for their app-response watcher:
        # (signature, timing, watcher task, launch flag). Resolved at the
        # next turn start.
        self._pending_effects: list[tuple[str, ActionTiming, asyncio.Task, bool]] = []
        # Signatures of live actions that drew no visible change -> the line
        # as written and the dispatch time. A repeat of one is held until the
        # ring keeps a changed frame after that dispatch time.
        self._no_effect: dict[str, tuple[str, float]] = {}
        # The expect text the OS vetoed (family absent from the desktop) and
        # still stands: a later done claiming success is rejected ONCE over
        # it (the escape keeps honest "could not ..." dones from looping).
        self._vetoed_effect: str | None = None
        self._veto_rejected_done = False
        # Repeat cap (DeskDive's RepeatGuard): the signature of the last
        # mutating action dispatched and how many identical ones in a row it
        # has been. The Nth (cfg.repeat_limit) is held whatever the screen
        # did; any different mutating action restarts the streak.
        self._repeat_sig: str | None = None
        self._repeat_streak: int = 0
        # Cycle guard (MiniSkydive): the signatures of the mutating actions
        # that passed the guards, newest last. A period-2/3 pattern repeated
        # twice in the tail means the next action would complete a third
        # round: it is held. A held action never acted, so it never enters
        # the window.
        self._cycle_sigs: list[str] = []
        # Plan B hint (icode-dive): consecutive stuck turns (a turn whose
        # actions drew no visible effect, or whose dispatches a guard held),
        # and the turn of the last stuck one so only consecutive turns count.
        self._stuck_streak: int = 0
        self._last_stuck_turn: int | None = None
        # A loop was detected in this run (the plan-B hint fired or a cycle
        # was held): the verifier is told to be strict about the done.
        self._loop_seen: bool = False
        self._hold: asyncio.Event | None = None  # set = the next turn's commands may run
        self._turn_mutated = False
        # A click dispatched this turn (same-turn sequencing: click Firefox,
        # then ctrl+t — the focus check right after may still see the stale
        # focus, so the wrong-focus brake stands down for the rest of it).
        self._turn_clicked = False
        # How many of Freefall's own questions to the USER are open right now
        # (a confirmation dialog, an `ask`, a `clarify`): the replan watch
        # pauses while this is positive — the screen during a question is OUR
        # dialog and OUR wait, never a stale plan (the needs_replan storm).
        self._question_open = 0
        # The planner's `expect "..."` claim about its mutating actions: the
        # one written in the turn being dispatched (_turn_expect), and the one
        # of the last completed turn (_expect). The latter is checked against
        # the live capture at the next turn's start, and gates a done written
        # in that same turn (step_done alone judges the whole task).
        self._turn_expect: str | None = None
        self._expect: str | None = None
        # The expect line of the last effect check that came back NOT
        # observed (the 2026-12-20 18:56 session: ctrl+t went unrecognized,
        # the expect failed p=0.05, and a done with NO expect of its own ten
        # turns later passed step_done at 0.95 claiming success). A done
        # written while this stands and without a fresh expect is rejected
        # once; the honest "could not ..." retry passes the escape.
        self._effect_fail: str | None = None
        self._effect_fail_rejected = False
        self.last_point = None  # PointResult of the last `point` line
        # The last `find`'s verified centres (stored by _find, used by
        # _find_snap to correct a click aimed near a candidate).
        self._find_result: _FindResult | None = None
        self._inspected = False  # guide: this turn asked to inspect, so another turn follows
        self._showed = False  # guide: this turn had a line that was not refused
        self.said: list[str] = []  # say lines, in order (guide answers, follow-up context)
        # Optional progress hook for clients that show what the agent is doing
        # (the hands-free status file, src/freefall/status.py): called with
        # (phase, fields) at run start, each dispatched line, each say line,
        # each confirmation dialog and at run end. Never allowed to break a
        # run: exceptions from the hook are swallowed.
        self.on_status: Callable[[str, dict], None] | None = None

    # ------------------------------------------------------------------ utils
    def _log(self, type_: str, **fields) -> None:
        if self.telemetry:
            self.telemetry.event(type_, **fields)

    def _status(self, phase: str, **fields) -> None:
        """Report progress through the on_status hook, if the client set one."""
        if self.on_status is None:
            return
        try:
            self.on_status(phase, fields)
        except Exception:
            pass

    @property
    def speaking(self) -> bool:
        """True while a say_command process is still running: callers that
        own a microphone (hands-free mode) drop audio while this is true, so
        the agent never hears its own voice."""
        return self._speech is not None and not self._speech.done()

    def interrupt(self, reason: str = "user input") -> None:
        """Called from the input monitor (any thread) when the user takes over."""
        self.interrupted.set()
        self._log("interrupt", reason=reason)

    def add_utterance(self, text: str) -> None:
        """Final transcript. If the task started from a partial, upgrade it."""
        self.transcript.append(text)
        if self.task_from_partial and getattr(self, "task", None):
            self.task_from_partial = False
            if text.strip() != self.task.strip():
                self.feedback.append(f"The user finished speaking; full request: {text!r}")
                self.task = text

    def reset(self) -> None:
        """Start the next order with this brain (hands-free mode reuses one
        brain for the whole session): every per-order field is cleared so a
        previous order never leaks into the next one — the grounding
        transcript, the confirmations shown, the guards' memory of repeated
        actions, the toggles pressed, the ask approvals. The shared parts
        (provider, decider, gate, executor, task store) stay."""
        for w in self._watchers:
            w.cancel()
        self._watchers = []
        for _sig, _timing, watcher, _launch in self._pending_effects:
            watcher.cancel()
        self._pending_effects = []
        self.confirmed.clear()
        self.feedback.clear()
        self.transcript.clear()
        self.hints.clear()
        self.said.clear()
        self.timings.clear()
        self.extra_images.clear()
        self._ask_approvals.clear()
        self._denied_effects.clear()
        # (Task O item 4) the ask budget, the NO and the cancellation of the
        # previous order never leak into the next one.
        self._asks_used = 0
        self._user_no = False
        self._cancel_summary = None
        self._seen_clicks.clear()
        self._toggles_pressed.clear()
        self._no_effect.clear()
        self._vetoed_effect = None
        self._veto_rejected_done = False
        self._cycle_sigs.clear()
        self.interrupted.clear()
        self.task_from_partial = False
        self._done_summary = None
        self._after_reject = False
        self._think_off_next = False
        self._trouble = False
        self._clarify_used = False
        self._acted = False
        self._prev_windows = None
        self._turn_windows = None
        self._turn_focus = None
        self._os_before = None
        self._last_action_point = None
        self._pending_mark = None
        self._last_dispatch_t = None
        self._launch_dispatch_t = None
        self._repeat_sig = None
        self._repeat_streak = 0
        self._stuck_streak = 0
        self._last_stuck_turn = None
        self._loop_seen = False
        self._hold = None
        self._turn_mutated = False
        self._turn_clicked = False
        self._question_open = 0
        self._turn_expect = None
        self._expect = None
        self._effect_fail = None
        self._effect_fail_rejected = False
        self.last_point = None
        self._find_result = None
        self._inspected = False
        self._showed = False

    def _note_stuck(self, turn: int) -> None:
        """One stuck turn for the plan-B hint (icode-dive's
        noChangeRecoveryHint): a turn whose actions drew no visible effect, or
        whose dispatches a guard held. Three consecutive stuck turns add the
        prescriptive hint once and restart the counter — the guards keep
        holding, but the planner also gets a concrete plan B instead of holds
        alone. Several marks inside one turn count once; a turn without one
        breaks the streak."""
        if self._last_stuck_turn == turn:
            return
        self._stuck_streak = self._stuck_streak + 1 if self._last_stuck_turn == turn - 1 else 1
        self._last_stuck_turn = turn
        if self._stuck_streak >= NO_EFFECT_HINT_TURNS:
            self._stuck_streak = 0
            self._loop_seen = True
            self.feedback.append(PLAN_B_HINT)
            self._log("plan_b_hint", turn=turn)

    def _cursor_px(self, frame: Frame) -> tuple[int, int] | None:
        if not self.cursor or frame.display is None:
            return None
        try:
            gx, gy = self.cursor()
        except Exception:
            return None
        return Mapping.for_frame(frame).to_shot(gx, gy)

    async def _decide(self, questions, *, text: str, images=()) -> list | None:
        if self.decider is None:
            return None
        t0 = time.perf_counter()
        try:
            answers = await asyncio.wait_for(self.decider.decide(questions, text=text, images=list(images)), 8.0)
        except Exception as exc:
            self.print(f"decide {','.join(q.name for q in questions)} failed: {type(exc).__name__}: {str(exc)[:120]}")
            self._log("decision_error", questions=[q.name for q in questions], error=str(exc)[:300])
            return None
        ms = (time.perf_counter() - t0) * 1000
        self._log(
            "decision",
            backend=getattr(self.decider, "name", ""),
            ms=round(ms, 1),
            answers=[{k: v for k, v in a.__dict__.items() if v is not None} for a in answers],
        )
        return answers

    # --------------------------------------------------------------- grounding
    async def ground_target(self, utterance: str, frame: Frame) -> None:
        """Resolve 'this/that' to an AX element near the cursor via `target`."""
        if not DEICTIC.search(utterance) or not self.ax_chain or not self.cursor or frame.display is None:
            return
        try:
            gx, gy = self.cursor()
            chain = self.ax_chain(gx, gy)
        except Exception:
            return
        labels, seen = [], set()
        for el in chain:
            lbl = el.label()
            if lbl not in seen:
                seen.add(lbl)
                labels.append((lbl, el))
        if len(labels) < 2:
            if labels:
                self.hints.append(f"Element under the cursor: {labels[0][0]}")
            return
        answers = await self._decide(
            [dq.target([l for l, _ in labels])], text=f"User said: {utterance}", images=[frame]
        )
        if not answers or answers[0].choice is None:
            return
        el = dict(labels)[answers[0].choice]
        m = Mapping.for_frame(frame)
        center = m.to_shot(el.x + el.w / 2, el.y + el.h / 2) if el.w else None
        if center and self.space == NORM1000:
            center = (round(center[0] * 1000 / frame.width), round(center[1] * 1000 / frame.height))
        where = f" at {center[0]} {center[1]}" if center else ""
        self.hints.append(f"User most likely means: {answers[0].choice}{where}")
        self.print(f"target -> {answers[0].choice}{where}")

    # ---------------------------------------------------------------- dispatch
    def refuses(self, cmd: Command) -> bool:
        """Guide mode never acts: True for every line it does not allow."""
        return self.cfg.guide and cmd.verb not in GUIDE_VERBS

    def _refuse(self, cmd: Command, timing: ActionTiming, assessment: asyncio.Task | None) -> None:
        if assessment is not None:
            assessment.cancel()
        timing.dispatched_t = self.clock.now()
        timing.extra["verdict"] = "deny"
        self.confirmed.append(f"{cmd.as_written} (refused: guide mode never acts)")
        self.feedback.append(f"{cmd.as_written} refused: Guide mode never acts. Show it with point, circle or arrow "
                             "and let the user do it.")
        self.print(f"  REFUSED {cmd.raw}: guide mode")
        self._log("guide_refused", line=cmd.raw)
        self._finish_timing(timing)

    def _snap(self, cmd: Command) -> Command:
        """`point X Y` on an element of this turn's table becomes `point #N`:
        the client then flies to the element's exact frame (re-read when it
        runs) instead of the model's pixel guess. The smallest element under
        the point wins; with none, the pixel point stays."""
        table = self.table
        if table is None or cmd.verb != "point_at":
            return cmd
        x, y = cmd.args["x"], cmd.args["y"]
        hits = [(el["w"] * el["h"], n, el) for n, el in table.elements.items()
                if el["x"] <= x < el["x"] + el["w"] and el["y"] <= y < el["y"] + el["h"]]
        if not hits:
            return cmd
        _, n, el = min(hits, key=lambda h: (h[0], h[1]))
        label = cmd.args.get("label") or element_name(el)[:MAX_LABEL_CHARS]
        line = f"point #{n}" + (f" {quote(cmd.args['label'])}" if cmd.args.get("label") else "")
        return Command("el_point", {"el": n, "element": el, "table": table.table, "label": label}, line, cmd.index,
                       source=cmd.as_written)

    def _find_snap(self, cmd: Command, turn: int) -> Command:
        """A click/double the model aimed near a centre the last `find`
        verified runs at that exact centre (the find-snap).

        The real failure this fixes: the model sees the screen at half
        resolution, `find "Downloads"` gives the exact centre, and the click
        it writes with its own coordinates lands 9-12 px off — between rows,
        where it does nothing. The last find's centres are OCR-verified
        pixels, so a click inside a candidate's box grown by SNAP_MARGIN_PX
        per side is rewritten to the candidate's centre: the closest
        candidate when the point is near several, the line untouched when it
        is near none. Like _snap this only corrects coordinates, before the
        safety gate and in live and dry-run alike; the stored results expire
        when the screen changes or FIND_SNAP_TURNS turns pass (see
        _find_result)."""
        if cmd.verb not in ("click", "double") or self._find_result is None:
            return cmd
        res = self._find_result
        # Stale: two turns passed since the find, or the ring keeps a changed
        # frame after the one it OCR'd (the screen moved: the centres are of
        # another screen). A click on the new screen keeps its own point.
        if turn - res.turn >= FIND_SNAP_TURNS or self.ring.changed_after(res.t) is not None:
            return cmd
        x, y = cmd.args["x"], cmd.args["y"]
        best = None  # (text, cx, cy) of the closest candidate whose expanded box holds the point
        best_dist = None
        for text, cx, cy, (left, top, right, bottom) in res.candidates:
            if not (left - SNAP_MARGIN_PX <= x <= right + SNAP_MARGIN_PX
                    and top - SNAP_MARGIN_PX <= y <= bottom + SNAP_MARGIN_PX):
                continue
            dist = (x - cx) ** 2 + (y - cy) ** 2
            if best is None or dist < best_dist:
                best, best_dist = (text, cx, cy), dist
        if best is None or best_dist == 0:
            return cmd  # near none, or already exactly at a centre: nothing to correct
        text, cx, cy = best
        args = {**cmd.args, "x": cx, "y": cy}
        raw = format_command(Command(cmd.verb, args, cmd.raw, cmd.index))
        out = Command(cmd.verb, args, raw, cmd.index, source=cmd.as_written)
        self.print(f"  snapped {cmd.raw} -> {cx} {cy} (find {text!r})")
        self._log("find_snap", query=text, from_x=x, from_y=y, to_x=cx, to_y=cy, frame_seq=res.frame_seq)
        return out

    def _stopping(self) -> bool:
        """The run is being stopped: the user hit the brake (Esc x2 -> kill
        switch) or took over (interrupt). The brain checks this on entry to a
        line and again right before it is sent, so a stop that lands while the
        safety gate asks (a confirmation dialog can stay open for a minute)
        still sends nothing. There is no separate letting-go phase to exempt
        here: the end-of-run ``release_all()`` is called directly by ``run`` /
        ``raw``, never through this check, so a stopped run still releases any
        held key or button."""
        return self.killswitch.stopped or self.interrupted.is_set()

    def _gate_context(self) -> str:
        """The context the risk judge reads for this line: the task and the
        recent commands, plus the questions the user already answered YES to
        through `ask` this run. Information only: the code never skips or
        overrides a confirmation because of it (the judge decides — the real
        failure had the judge asking to confirm on every click even right
        after the user had approved exactly that action with an ask YES)."""
        context = f"Task: {self.task}\nRecent: {'; '.join(self.confirmed[-4:])}"
        if self._ask_approvals:
            context += "\n" + "\n".join(f"The user already approved: {q}" for q in self._ask_approvals[-3:])
        return context

    def _effect_class(self, cmd: Command) -> str | None:
        """The destructive effect class of a line (Task K item 4): "close"
        (a close bind, one of the machine's destructive Hyprland binds, a
        window's close button) or "kill" (typed text running a window/process
        kill), else None. The gate's closes() is the single source — it knows
        the held modifiers and the machine's binds — so a line the gate would
        confirm as a close/kill has a class here too."""
        if self.gate is None:
            return None
        try:
            reason = self.gate.closes(cmd)
        except Exception:
            return None
        if not reason:
            return None
        from ..safety.killcmd import is_kill_reason

        return "kill" if is_kill_reason(reason) else "close"

    async def _dispatch(self, cmd: Command, timing: ActionTiming, frame: Frame, assessment: asyncio.Task | None = None) -> None:
        if self._stopping():
            timing.extra["skipped"] = "interrupted"
            self.confirmed.append(f"{cmd.as_written} (skipped: interrupted)")
            if assessment is not None:
                assessment.cancel()
            return
        if self.refuses(cmd):
            self._refuse(cmd, timing, assessment)
            return
        if cmd.verb == "wait" and not self.cfg.dry_run:
            # Smart wait (live only): the brain waits on the frame ring and
            # the screen decides when the wait ends; a dry run keeps posting
            # the sleep to the executor, exactly as before.
            if assessment is not None:
                assessment.cancel()
            await self._smart_wait(cmd, timing)
            return
        if self._after_reject and cmd.verb == "press" and cmd.as_written in self._toggles_pressed:
            # After a rejected done the model tends to press the same toggle
            # again, which undoes what it did (full screen on, off, on...).
            if assessment is not None:
                assessment.cancel()
            timing.dispatched_t = self.clock.now()
            timing.extra["verdict"] = "deny"
            self.confirmed.append(f"{cmd.as_written} (held: toggle already pressed)")
            self.feedback.append(
                f"{cmd.as_written} NOT run: you already pressed this toggle; pressing it again undoes it. "
                "If the screenshot shows the change, reply done; the verifier can be wrong.")
            self.print(f"  HELD {cmd.raw}: toggle already pressed")
            self._log("held_toggle", line=cmd.raw)
            self._trouble = True
            self._finish_timing(timing)
            return
        # Freefall's own dialogs ask the USER, not the model: a pointer action
        # whose point lands on one would answer the question itself (the real
        # failure: the model saw the confirm dialog in the capture and clicked
        # its buttons). The point goes to global coordinates like
        # _target_changed's and is compared with the dialog windows; dry-run
        # is checked too when the query works (the dialog floats over the real
        # screen either way). A failed query is "unknown": never blocks.
        if cmd.verb in ("click", "double", "drag", "scroll", "move") or (
                cmd.verb == "hold" and cmd.args.get("key") == "mouse"):
            pt = action_point(cmd, self.gate.last_point)
            if pt is None and cmd.verb == "move":
                pt = cmd.args["x"], cmd.args["y"]
            if pt is not None:
                gx, gy = Mapping.for_frame(frame).to_global(pt[0], pt[1])
                if await _freefall_dialog_at(int(round(gx)), int(round(gy))):
                    if assessment is not None:
                        assessment.cancel()
                    timing.dispatched_t = self.clock.now()
                    timing.extra["verdict"] = "deny"
                    self.confirmed.append(f"{cmd.as_written} (held: Freefall's own dialog)")
                    self.feedback.append(f"{cmd.as_written} NOT run: {FREEFALL_DIALOG_CLICK}")
                    self.print(f"  HELD {cmd.raw}: Freefall dialog under the point")
                    self._log("freefall_dialog_click", line=cmd.raw)
                    self._trouble = True
                    self._note_stuck(timing.turn)
                    self._finish_timing(timing)
                    return
                if await _own_console_at(int(round(gx)), int(round(gy))):
                    # The point lands on Freefall's own console (the live
                    # failure: the model clicked the terminal running
                    # `freefall listen`): the click would focus it and the
                    # keys that follow would reach Freefall's own shell.
                    if assessment is not None:
                        assessment.cancel()
                    timing.dispatched_t = self.clock.now()
                    timing.extra["verdict"] = "deny"
                    self.confirmed.append(
                        f"{cmd.as_written} (held: Freefall's own console under the point)")
                    self.feedback.append(f"{cmd.as_written} NOT run: {OWN_CONSOLE}")
                    self.print(f"  HELD {cmd.raw}: Freefall's own console under the point")
                    self._log("own_console_click", line=cmd.raw)
                    self._trouble = True
                    self._note_stuck(timing.turn)
                    self._finish_timing(timing)
                    return
        if not self.cfg.dry_run and not self.cfg.guide and cmd.verb in MUTATING:
            # Repeat cap (DeskDive's RepeatGuard): the Nth identical mutating
            # action in a row is held whatever the screen did, because the
            # same thing pressed again is not working. Clicks within the same
            # 24 px cell count as identical (_effect_signature). Any different
            # mutating action restarts the streak; non-mutating verbs (wait,
            # say, inspect, find, ask, clarify, note) neither count nor
            # restart it.
            sig = _effect_signature(cmd)
            if sig is not None:
                self._repeat_streak = self._repeat_streak + 1 if sig == self._repeat_sig else 1
                self._repeat_sig = sig
                if self._repeat_streak >= self.cfg.repeat_limit:
                    if assessment is not None:
                        assessment.cancel()
                    timing.dispatched_t = self.clock.now()
                    timing.extra["verdict"] = "deny"
                    self.confirmed.append(f"{cmd.as_written} (held: same action {self._repeat_streak} times in a row)")
                    self.feedback.append(
                        f"{cmd.as_written} NOT run: the same action {self._repeat_streak} times in a row; "
                        "it is not working, try another way")
                    self.print(f"  HELD {cmd.raw}: same action {self._repeat_streak} times in a row")
                    self._log("held_repeat", line=cmd.raw, signature=sig, streak=self._repeat_streak)
                    self._trouble = True
                    self._note_stuck(timing.turn)
                    self._finish_timing(timing)
                    return
                # Cycle guard (MiniSkydive runtime.py): when the recent
                # signatures end with a period-2 or period-3 pattern repeated
                # twice in a row (A, B, A, B / A, B, C, A, B, C), this action
                # would complete the third round: hold it and say the loop.
                # The held action never completed a round, so it never enters
                # the window: trying it again is held again.
                period = _cycle_period(self._cycle_sigs)
                if period and sig == self._cycle_sigs[-period]:
                    if assessment is not None:
                        assessment.cancel()
                    timing.dispatched_t = self.clock.now()
                    timing.extra["verdict"] = "deny"
                    loop = ", ".join(self._cycle_sigs[-2 * period:])
                    self.confirmed.append(f"{cmd.as_written} (held: going round in a loop)")
                    self.feedback.append(
                        f"{cmd.as_written} NOT run: you are going round in a loop ({loop}); change strategy")
                    self.print(f"  HELD {cmd.raw}: going round in a loop ({loop})")
                    self._log("held_cycle", line=cmd.raw, signature=sig, period=period)
                    self._trouble = True
                    self._loop_seen = True
                    self._note_stuck(timing.turn)
                    self._finish_timing(timing)
                    return
                self._cycle_sigs.append(sig)
                del self._cycle_sigs[:-CYCLE_WINDOW]
            # The same action drew no visible change last time and the screen
            # has not changed since: running it again would just repeat the
            # silence (the opensky-style guard).
            known = self._no_effect.get(sig) if sig is not None else None
            if known is not None:
                if self.ring.changed_after(known[1]) is not None:
                    del self._no_effect[sig]  # the screen changed: repeating may make sense now
                else:
                    if assessment is not None:
                        assessment.cancel()
                    timing.dispatched_t = self.clock.now()
                    timing.extra["verdict"] = "deny"
                    self.confirmed.append(f"{cmd.as_written} (held: no visible effect last time)")
                    self.feedback.append(
                        f"{cmd.as_written} NOT run: it had no visible effect last time; try something else")
                    self.print(f"  HELD {cmd.raw}: no visible effect last time")
                    self._log("held_no_effect", line=cmd.raw, signature=sig)
                    self._trouble = True
                    self._note_stuck(timing.turn)
                    self._finish_timing(timing)
                    return
        if not self.cfg.dry_run and (cmd.verb == "type" or cmd.verb == "press") \
                and await _own_console_focused():
            # Freefall's own console (the terminal this very process runs in,
            # its process an ancestor of ours): ANY key pressed there — the
            # live failure: ctrl+c in the terminal running freefall-listen —
            # reaches Freefall's own shell and can end the session. Held for
            # every key, typing included, with no mention exemption: no task
            # justifies killing Freefall.
            if assessment is not None:
                assessment.cancel()
            timing.dispatched_t = self.clock.now()
            timing.extra["verdict"] = "deny"
            self.confirmed.append(f"{cmd.as_written} (held: Freefall's own console has the focus)")
            self.feedback.append(f"{cmd.as_written} NOT run: {OWN_CONSOLE}")
            self.print(f"  HELD {cmd.raw}: Freefall's own console has the focus")
            self._log("own_console", line=cmd.raw)
            self._trouble = True
            self._note_stuck(timing.turn)
            self._finish_timing(timing)
            return
        if not self.cfg.dry_run and _keys_into_focused_app(cmd):
            focus = await _focused_window()
            if focus is not None and not focus:
                # Hyprland is up and no window has the keyboard focus (an
                # empty workspace): typed text and a bare Enter would go
                # nowhere. Hold the line and say so; "unknown" (None) never
                # blocks, or every line would be held where Hyprland is absent.
                if assessment is not None:
                    assessment.cancel()
                timing.dispatched_t = self.clock.now()
                timing.extra["verdict"] = "deny"
                self.confirmed.append(f"{cmd.as_written} (held: no window has the focus)")
                self.feedback.append(
                    f"{cmd.as_written} NOT run: no window has the keyboard focus (the workspace is empty "
                    "or nothing is focused). Open or focus the app first, then type.")
                self.print(f"  HELD {cmd.raw}: no window has the focus")
                self._log("no_focus", line=cmd.raw)
                self._trouble = True
                self._finish_timing(timing)
                return
            if focus and _is_confirm_dialog(focus):
                # The focused window is Freefall's own question to the user
                # (confirm, ask or clarify): typed text or a bare Enter would
                # answer it — the answer is the user's, never the model's.
                # Unknown focus (None: hyprctl failed) never blocks.
                if assessment is not None:
                    assessment.cancel()
                timing.dispatched_t = self.clock.now()
                timing.extra["verdict"] = "deny"
                self.confirmed.append(f"{cmd.as_written} (held: Freefall's dialog has the focus)")
                self.feedback.append(
                    f"{cmd.as_written} NOT run: the focused window is Freefall's own question to the user: "
                    "never type into it or press keys there; the answer is the user's. Wait.")
                self.print(f"  HELD {cmd.raw}: Freefall dialog has the focus")
                self._log("freefall_dialog_focus", line=cmd.raw, focus=focus)
                self._trouble = True
                self._note_stuck(timing.turn)
                self._finish_timing(timing)
                return
            if not _mentions_agent_console(self.task) and await _agent_console_focused():
                # The user's own console: the focused window's process runs
                # an AI agent (Claude Code, herdr, ...), so typed text and a
                # bare Enter reach the agent as user messages, never a shell
                # (the live failure: the model typed mkdir into the foot
                # terminal where herdr and Claude Code run, and Claude got it
                # as a chat message). A task that names the agent program
                # itself may type here on purpose; anything else is held.
                if assessment is not None:
                    assessment.cancel()
                timing.dispatched_t = self.clock.now()
                timing.extra["verdict"] = "deny"
                self.confirmed.append(f"{cmd.as_written} (held: the focused window runs an AI agent)")
                self.feedback.append(
                    f"{cmd.as_written} NOT run: the focused terminal runs an AI agent (the user's own "
                    "console); never type into it. To run commands, open a NEW terminal with super+return "
                    "and wait for it to appear")
                self.print(f"  HELD {cmd.raw}: the focused terminal runs an AI agent")
                self._log("agent_console", line=cmd.raw)
                self._trouble = True
                self._note_stuck(timing.turn)
                self._finish_timing(timing)
                return
            wrong = self._wrong_focus(focus)
            if wrong and self._turn_clicked:
                # A click dispatched earlier THIS turn may have already
                # moved the focus (click Firefox's center, then ctrl+t):
                # hyprctl can still answer the stale focus here, so holding
                # would punish the focus flow the model just ran. The next
                # turn's effect check verifies the landing anyway. The
                # safety holds above (own console, dialogs, agent console,
                # no focus) never get this pass: their windows are not
                # moved away by a model click that fast.
                pass
            elif wrong:
                if assessment is not None:
                    assessment.cancel()
                timing.dispatched_t = self.clock.now()
                timing.extra["verdict"] = "deny"
                self.confirmed.append(f"{cmd.as_written} (held: wrong window focused)")
                self.feedback.append(f"{cmd.as_written} NOT run: {wrong}")
                self.print(f"  HELD {cmd.raw}: {wrong}")
                self._log("wrong_focus", line=cmd.raw, why=wrong)
                self._trouble = True
                self._finish_timing(timing)
                return
        self._showed = True
        if (cmd.verb == "press" and not self.cfg.dry_run
                and frozenset(cmd.args["keys"]) in _toggle_combos()):
            self._toggles_pressed.append(cmd.as_written)
        if cmd.verb == "inspect":
            self._inspected = True
        cmd = self._snap(cmd)
        # The find-snap: a click/double near a centre the last find verified
        # runs at that exact centre — a coordinate correction like _snap's,
        # before the safety gate, dry-run included (the correction is the
        # same on a simulated click).
        cmd = self._find_snap(cmd, timing.turn)
        if cmd.verb == "point":
            if assessment is not None:
                assessment.cancel()  # each line the pointer returns is gated on its own
            await self._point(cmd, timing, frame)
            return
        if cmd.verb == "find":
            # Look, never act: the OCR runs here and its candidates become
            # next-turn feedback; the gate and the client never see this line.
            if assessment is not None:
                assessment.cancel()
            await self._find(cmd, timing, frame)
            return
        if cmd.verb in ("snap", "record"):
            # Look, never act (like find): the capture tools run here in a
            # thread and the saved file's path becomes next-turn feedback;
            # the gate and the client never see this line, and no input is
            # ever injected.
            if assessment is not None:
                assessment.cancel()
            await self._capture(cmd, timing, frame)
            return
        if cmd.verb == "note":
            self.tasks.note(cmd.args["text"])
        elif cmd.verb == "task":
            self._task_cmd(cmd)
        elif cmd.verb == "say":
            self.print(f'say: "{cmd.args["text"]}"')
            self.said.append(cmd.args["text"])
            self._status("speaking", say=cmd.args["text"])
            if self.cfg.say_command and not self.cfg.dry_run:
                prev = self._speech
                self._speech = asyncio.create_task(self._speak(cmd.args["text"], prev))
        elif cmd.verb == "ask":
            await self._ask(cmd)
        elif cmd.verb == "clarify":
            await self._clarify(cmd)
        elif cmd.verb == "inspect":
            self._inspect(cmd, frame)
        elif cmd.verb == "done":
            self._done_summary = cmd.args["text"] or "done"
        elif cmd.verb == "expect":
            # Not an action and not gated: the model's claim about what the
            # mutating commands above this line should have made visible. The
            # last expect of a turn wins; it is checked next turn and at done.
            self._turn_expect = cmd.args["text"]

        # (Task K item 4) Respect a NO: the user already said NO to a
        # destructive effect this order (a close bind, a destructive bind, a
        # close button, or a typed window/process kill — close and kill are
        # one effect family: the real bypass was a denied close bind, then a
        # typed kill command). A later line aiming at the same effect is
        # DENIED WITHOUT asking, with the feedback: no terminal commands, no
        # other shortcut, no menus. Checked before the gate so no question is
        # even asked.
        if self._denied_effects:
            effect = self._effect_class(cmd)
            if effect is not None:
                if assessment is not None:
                    assessment.cancel()
                timing.dispatched_t = self.clock.now()
                timing.extra["verdict"] = "deny"
                self.confirmed.append(f"{cmd.as_written} (denied: user did not approve this effect)")
                self.feedback.append(NO_RETRY_FEEDBACK.format(action=cmd.as_written))
                self.print(f"  DENIED {cmd.raw}: user did not approve this effect")
                self._log("denied_effect", line=cmd.raw, effect=effect)
                self._trouble = True
                self._finish_timing(timing)
                return

        if assessment is None:
            context = self._gate_context()
            assessment = asyncio.ensure_future(self.gate.assess(cmd, frame, context))
        assessed: Verdict = await assessment
        # A confirmation can stay open for up to 60 s: remember the focused
        # window now, so the re-check after the answer compares against what
        # was focused when the question was asked (keys and typed text land
        # wherever the focus is).
        focus_before = await _focused_window() if assessed.action == "confirm" and not self.cfg.dry_run else None
        if assessed.action == "confirm":
            self._status("confirming", action=cmd.raw)
            # The dialog is open: the replan watch pauses while it stays.
            self._question_open += 1
        try:
            verdict: Verdict = await self.gate.finalize(cmd, assessed, frame)
        finally:
            if assessed.action == "confirm":
                self._question_open -= 1
        # The dialog is closed now, but the compositor may still be handing the
        # focus back and the screen behind the dialog may not be repainted
        # yet: the re-check waits for both to settle before comparing.
        confirm_end_t = self.clock.now()
        timing.extra["verdict"] = verdict.action
        if verdict.risk is not None:
            timing.extra["risk"] = round(verdict.risk, 3)
            timing.extra["risk_ms"] = round(verdict.decision_ms or 0, 1)
            timing.extra["risk_backend"] = verdict.backend
        if verdict.action == "deny":
            timing.dispatched_t = self.clock.now()
            self.confirmed.append(f"{cmd.as_written} (denied: {verdict.reason})")
            self.print(f"  DENIED {cmd.raw}: {verdict.reason}")
            # (Task K item 4) A confirmation the user answered NO to (or let
            # time out) on a destructive effect: record the effect class so a
            # later line of the same effect is denied WITHOUT asking, and tell
            # the planner the effect is dead for this order.
            if verdict.reason.endswith("(not confirmed)"):
                # (Task O item 4) the user answered NO to a confirmation: the
                # order ends — the run stops as done, "cancelado por el
                # usuario" — and no further ask of this order reaches the
                # user (_user_no denies it).
                self._user_no = True
                self._cancel_summary = CANCELLED_BY_USER
                effect = self._effect_class(cmd)
                if effect is not None:
                    self._denied_effects.add(effect)
                    self.feedback.append(NO_RETRY_FEEDBACK.format(action=cmd.as_written))
                    self._log("user_denied_effect", line=cmd.raw, effect=effect)
            # A denial (a denied confirmation included) means the plan went
            # wrong: the next turn thinks (fast mode).
            self._trouble = True
            self._finish_timing(timing)
            return
        # The gate may have blocked here for a while: a confirmation dialog can
        # stay open for up to 60 s. Re-check the brake right before sending so a
        # stop that landed while the question was open (the user pressed Esc x2
        # and then still answered yes) sends nothing. Recorded as skipped, not
        # denied, so an interrupt stays an interrupt.
        if self._stopping():
            timing.extra["skipped"] = "interrupted"
            self.confirmed.append(f"{cmd.as_written} (skipped: interrupted)")
            return
        # The target re-check: between this frame and the send, a window can
        # close, move or appear under the target (the user clicked away, an
        # app popped a dialog). Pressing or typing into what replaced it is
        # an action the model never saw: hold, and say what happened.
        if not self.cfg.dry_run and not self.cfg.guide and cmd.verb in MUTATING:
            why = await self._target_changed(cmd, frame)
            if why:
                timing.dispatched_t = self.clock.now()
                timing.extra["verdict"] = "deny"
                self.confirmed.append(f"{cmd.as_written} (held: target changed)")
                self.feedback.append(f"{cmd.as_written} NOT run: {why}")
                self.print(f"  HELD {cmd.raw}: target changed")
                self._log("target_changed", line=cmd.raw, why=why)
                self._trouble = True
                self._finish_timing(timing)
                return
        if not self.cfg.dry_run and verdict.action == "allow" and verdict.reason.endswith(CONFIRMED_SUFFIX):
            # The user answered yes to a confirmation that may have stayed
            # open for up to 60 s: the screen may have changed while they
            # decided (DeskDive re-checks the scene on confirm too). Nothing
            # is sent on a screen that no longer matches what was shown.
            why = await self._confirm_recheck(cmd, frame, focus_before, confirm_end_t)
            if why:
                timing.dispatched_t = self.clock.now()
                timing.extra["verdict"] = "deny"
                self.confirmed.append(f"{cmd.as_written} (held: {why})")
                self.feedback.append(f"{cmd.as_written} NOT run: {why}")
                self.print(f"  HELD {cmd.raw}: {why}")
                self._log("confirm_recheck", line=cmd.raw, why=why)
                self._trouble = True
                self._finish_timing(timing)
                return
        # The point of the last action that had one, in this frame's pixels:
        # the OS evidence centers its region diff on it. Recorded only once
        # the line is really about to run (a held action never acted); live
        # turns only read it, so recording it in a dry run is harmless. The
        # verb->point mapping is the gate's one (the confirm crop uses the
        # same call): drag marks its start, a held mouse button the last
        # pointer position the gate saw.
        pt = action_point(cmd, self.gate.last_point)
        if pt is not None:
            self._last_action_point = pt
            # The planner's next screenshot gets a red crosshair here (the
            # target of the click). Live only: a dry run changes no screen, so
            # there is nothing the click "landed" on to mark.
            if not self.cfg.dry_run and cmd.verb in ("click", "double", "drag"):
                self._pending_mark = pt
        self._status("acting", action=cmd.raw)
        res = await self.executor.execute(cmd, frame)
        if res.error == STOPPED_BEFORE_SEND:
            # The sink's own last check caught a stop that landed after the
            # re-check above (between the gate and the line leaving): a stop,
            # not a failure. Skipped, not denied, so an interrupt stays one.
            timing.extra["skipped"] = "interrupted"
            self.confirmed.append(f"{cmd.as_written} (skipped: interrupted)")
            return
        timing.dispatched_t = res.posted_t if res.posted_t is not None else self.clock.now()
        if cmd.verb in MUTATING:
            self._last_dispatch_t = timing.dispatched_t
            self._launch_dispatch_t = timing.dispatched_t if _is_launch_action(cmd) else None
            if cmd.verb in ("click", "double"):
                self._turn_clicked = True
            # This turn has a mutating line now: the replan watch stops
            # ignoring the screen (a read-only turn has nothing to be stale
            # about and is never interrupted).
            self._turn_mutated = True
            # The run has acted: from here on clarify (a misheard word asked
            # BEFORE acting) is refused — the model must look at the screen
            # instead (see _clarify and CLARIFY_AFTER_ACTING). A line held,
            # denied or stopped before sending never reaches this point, so
            # it never flips the flag.
            self._acted = True
        status = "ok" if res.error is None else f"error: {res.error}"
        if self.cfg.dry_run and res.events:
            status = "ok, simulated"
        if verdict.action == "confirm":
            status += ", would ask user" if self.cfg.dry_run else ""
        self.confirmed.append(f"{cmd.as_written} ({status})")
        self._report(cmd, res.events, verdict, timing)
        if res.error:
            timing.extra["error"] = res.error
            self.feedback.append(f"{cmd.as_written} failed: {res.error}")
            # A failed command (the cursor landing error the backend refused a
            # press with included) is a problem of the turn: the next turn
            # thinks (fast mode). Marked here, where the feedback is generated,
            # instead of re-detecting the error kind in the loop.
            self._trouble = True
        self._finish_timing(timing)

    async def _smart_wait(self, cmd: Command, timing: ActionTiming) -> None:
        """The live `wait MS`, waited in the brain on the frame ring.

        A fixed sleep is the model's way of saying "give the app a moment",
        but the screen is usually ready well before the MS ends. The wait
        ends as soon as the screen has settled: at least one changed frame
        since the wait started (frames carry .changed and .t on the session
        clock) AND none for WAIT_SETTLE_S after the last one. The requested
        MS is the hard cap; with no change at all the full MS runs — the app
        may just be slow. The brake is checked every WAIT_POLL_S so a stop
        ends the wait at once. How much was saved is logged and kept in
        timing.extra["wait_ms"] (the real milliseconds waited)."""
        requested_ms = cmd.args["ms"]
        start = self.clock.now()
        deadline = start + requested_ms / 1000.0
        min_end = start + WAIT_MIN_S
        last_changed: float | None = None
        reason = "timeout"
        while True:
            now = self.clock.now()
            if self._stopping():
                reason = "stopped"
                break
            if now >= deadline:
                break  # the requested MS ran out: reason stays "timeout"
            # The latest changed frame since the wait started resets the
            # settle clock. changed_after finds one even when newer unchanged
            # frames have since filled the ring; newest() catches the frame
            # that is still there.
            f = self.ring.changed_after(start)
            if f is not None and (last_changed is None or f.t > last_changed):
                last_changed = f.t
            newest = self.ring.newest()
            if (newest is not None and newest.changed and newest.t > start
                    and (last_changed is None or newest.t > last_changed)):
                last_changed = newest.t
            if (now >= min_end and last_changed is not None
                    and now - last_changed >= WAIT_SETTLE_S):
                reason = "settled"
                break
            await asyncio.sleep(WAIT_POLL_S)
        end = self.clock.now()
        elapsed_ms = int(round((end - start) * 1000))
        timing.dispatched_t = end
        timing.extra["wait_ms"] = elapsed_ms
        timing.extra["wait_reason"] = reason
        self.confirmed.append(f"{cmd.as_written} (waited {elapsed_ms} ms of {requested_ms}, {reason})")
        self.print(f"  wait {requested_ms} -> {elapsed_ms} ms ({reason})")
        self._log("wait", ms_requested=requested_ms, ms_actual=elapsed_ms, reason=reason)
        self._finish_timing(timing)

    async def _target_changed(self, cmd: Command, frame: Frame) -> str | None:
        """Why cmd's target changed since the model saw it, None when it did
        not or cannot be checked (live turns only; the caller gates dry run
        and guide). The click point (or the focus, for keys and text) is
        compared between the turn-time snapshot and right now: a press or a
        keystroke aimed at a window that is no longer there would act on
        whatever took its place, which the model never saw and cannot have
        aimed at."""
        pt = action_point(cmd, self.gate.last_point)
        if pt is not None:
            # Click, double, drag, scroll, held mouse: the window under the
            # point. No turn-time list means no "before": never block.
            if self._turn_windows is None:
                return None
            from ..capture.displays_linux import identity_at

            gx, gy = Mapping.for_frame(frame).to_global(pt[0], pt[1])
            gx, gy = int(round(gx)), int(round(gy))
            try:
                now = await _window_at(gx, gy)
            except Exception:
                return None  # the query failed: unknown, not "changed"
            then = identity_at(self._turn_windows, gx, gy)
            # None == None (the desktop both times) passes; a known-vs-
            # unknown mismatch (a window closed or appeared under the point)
            # is a change: the model aimed at what it saw, not at its
            # replacement.
            if now != then:
                return TARGET_CHANGED
            return None
        if cmd.verb not in ("type", "press"):
            # Element verbs act through the client's element table, and other
            # mutating verbs (open) are not aimed at a window at all.
            return None
        if cmd.verb == "press" and _is_launch_combo(frozenset(cmd.args["keys"])):
            return None  # a global Hyprland bind: it fires whatever has the focus
        if self._turn_focus is None:
            return None  # no "before" (or nothing was focused): never block
        now = await _focused_identity()
        if now is None or now == self._turn_focus:
            return None  # unknown now, or the same window still has the focus
        return TARGET_CHANGED

    async def _confirm_recheck(self, cmd: Command, asked_frame: Frame, focus_before: str | None,
                               dialog_end_t: float) -> str:
        """Why a confirmed action must not run now, "" when it may. The
        confirmation dialog can stay open for up to 60 s and the screen may
        change while the user decides (DeskDive re-checks the scene on
        confirm too). A changed focused window holds every confirmed action —
        keys and typed text land wherever the focus is. A screen action
        additionally needs the region around its point to be unchanged.
        Both comparisons wait for the dialog to be out of the way first:
        Hyprland may take a moment to return the focus after the yes, and the
        newest ring frame can still hold the dialog floating over the point.
        Unknown focus (None: no Hyprland), a focus that never leaves the
        dialog, and frames that cannot be compared never hold: the re-check
        only stops what it can see move."""
        focus_after = await self._focus_settled()
        if focus_before is not None and focus_after is not None and focus_after != focus_before:
            return "the focused window changed while you were asked; look again"
        point = action_point(cmd, self.gate.last_point)
        if point is None:
            return ""  # keys and typed text: the focus above is the whole check
        after = await self._frame_after_dialog(dialog_end_t)
        if after is not None:
            if (asked_frame.width, asked_frame.height) != (after.width, after.height):
                # The captured area itself changed: the screen moved under the
                # question, so nothing shown can be trusted now.
                return "the screen changed while you were asked; look again"
            mean = _region_mean_diff(asked_frame, after, point[0], point[1],
                                     mask=await _pixel_mask(after))
            if mean is not None and mean > REGION_DIFF_THRESHOLD:
                return "the screen changed while you were asked; look again"
        return ""

    async def _focus_settled(self) -> str | None:
        """The focused window once the confirmation dialog has let it go,
        None when it still cannot be known. The dialog holds the keyboard
        focus while open and Hyprland can return it a moment after the yes,
        so poll (every CONFIRM_SETTLE_POLL_S, up to CONFIRM_SETTLE_TIMEOUT_S)
        until the focus is not a Freefall dialog. A dialog that still holds
        the focus at the deadline reports None, never a window: counting our
        own dialog as "the focus changed" would hold every confirmed action.
        Unknown focus (None) passes straight through: nothing to wait for."""
        deadline = asyncio.get_running_loop().time() + CONFIRM_SETTLE_TIMEOUT_S
        while True:
            focus = await _focused_window()
            if not _is_confirm_dialog(focus):
                return focus
            if asyncio.get_running_loop().time() >= deadline:
                return None
            await asyncio.sleep(CONFIRM_SETTLE_POLL_S)

    async def _frame_after_dialog(self, dialog_end_t: float) -> Frame | None:
        """A ring frame captured after the dialog closed, or the newest one
        when none arrives in time. The dialog floats centered over the
        screen, so a frame taken while it was open shows the dialog on top
        of the action point; comparing it would hold the action for our own
        window. Wait for a frame with a capture time after dialog_end_t (the
        yes returned and finalize closed the dialog), then fall back to
        newest() so a slow capture never skips the re-check entirely."""
        after = await self.ring.wait_for(
            lambda f: f.t > dialog_end_t, CONFIRM_SETTLE_TIMEOUT_S, CONFIRM_SETTLE_POLL_S)
        return after if after is not None else self.ring.newest()

    async def _point(self, cmd: Command, timing: ActionTiming, frame: Frame) -> None:
        """Hand one instruction to the pointer lane; gate and run each line it returns."""
        timing.extra["verdict"] = "allow"
        if self.pointer is None:
            timing.dispatched_t = self.clock.now()
            timing.extra["error"] = "no_pointer"
            self.confirmed.append(f"{cmd.raw} (error: no pointer lane)")
            self.feedback.append("point is unavailable here: it needs FREEFALL_POINTER and a client with a target app. "
                                 "Use click/move/scroll lines instead.")
            self._finish_timing(timing)
            return
        sub_index = 0

        async def dispatch(line: str) -> bool:
            nonlocal sub_index
            if self._stopping():
                return False
            f = self.ring.newest() or frame
            sub = parse_line(line, width=f.width, height=f.height)
            if not isinstance(sub, Command) or sub.verb == "point":
                return False
            sub_index += 1
            now = self.clock.now()
            t = ActionTiming(timing.turn, timing.index, f"{line}  [point {sub_index}]", f.t, now, now, now, now)
            self.print(f"  point -> {line}")
            await self._dispatch(sub, t, f)
            last = self.timings[-1] if self.timings else None
            return last is t and t.extra.get("verdict") != "deny" and not t.extra.get("error")

        instruction = cmd.args["text"]
        self.print(f"point: {instruction!r} -> {self.pointer.name}")
        result = await self.pointer.point(
            instruction,
            frames=self.ring,
            dispatch=dispatch,
            should_stop=self._stopping,
            stop_after_press=self.cfg.dry_run,
        )
        timing.dispatched_t = self.clock.now()
        summary = result.summary()
        self.print(f"  {summary}")
        self.confirmed.append(f"{cmd.raw} ({summary})")
        if result.status not in ("done", "pressed"):
            self.feedback.append(f"{cmd.raw} ended: {result.status} {result.detail}".strip())
        if result.status in ("error", "stopped"):
            timing.extra["error"] = f"point_{result.status}"
        self._log("point", instruction=instruction, status=result.status, detail=result.detail, steps=result.steps,
                  step_ms=[round(v, 1) for v in result.step_ms], inference_ms=[round(v, 1) for v in result.inference_ms],
                  setup_ms=round(result.setup_ms, 1), first_press_ms=result.first_press_ms, lines=result.lines)
        self.last_point = result
        self._finish_timing(timing)

    def _report(self, cmd: Command, events: list[OSEvent], verdict: Verdict, timing: ActionTiming) -> None:
        gate = verdict.action
        if verdict.risk is not None:
            gate += f" risk={verdict.risk:.2f} ({verdict.backend}, {verdict.decision_ms:.0f} ms)"
        if verdict.action == "confirm":
            gate += f" [{verdict.reason}]"
        evs = " ".join(e.describe() for e in events if e.kind != "sleep")
        if self.cfg.show_events and evs:
            prefix = "would post" if self.cfg.dry_run else "posted"
            self.print(f"  {prefix}: {evs}")
        self.print(f"  gate: {gate} | {timing.format()}")

    def _finish_timing(self, timing: ActionTiming) -> None:
        self.timings.append(timing)

    def _task_cmd(self, cmd: Command) -> None:
        op = cmd.args["op"]
        if op == "add":
            t = self.tasks.add(cmd.args["text"])
            self.feedback.append(f"task #{t.id} added ({t.status})")
        elif op == "activate":
            ok = self.tasks.activate(cmd.args["id"])
            self.feedback.append(f"task #{cmd.args['id']} {'activated' if ok else 'not found'}")
        elif op == "done":
            ok = self.tasks.done(cmd.args["id"])
            self.feedback.append(f"task #{cmd.args['id']} {'done' if ok else 'not found'}")

    def _find_centre(self, box: tuple[int, int, int, int], frame: Frame) -> tuple[int, int]:
        """A hit box's centre in the space the model writes (frame pixels,
        or the 0-1000 grid it converts from: same rule as ground_target)."""
        left, top, right, bottom = box
        cx, cy = (left + right) // 2, (top + bottom) // 2
        if self.space == NORM1000:
            cx = round(cx * 1000 / max(1, frame.width))
            cy = round(cy * 1000 / max(1, frame.height))
        return cx, cy

    async def _find(self, cmd: Command, timing: ActionTiming, frame: Frame) -> None:
        """`find "text"`: OCR the frame in a thread (a full OCR costs
        seconds; to_thread keeps the loop streaming) and report the
        verified centres as next-turn feedback. The model clicks the
        centre itself; nothing is injected here, so dry-run and Guide
        mode work unchanged. The verified centres are also stored for the
        find-snap (_find_snap): a click the model aimed near one runs at
        its exact centre instead of its own few-pixels-off guess.

        Live on Linux the focused window is tried FIRST (ocr_region): the
        whole frame downscaled from the display misses small text inside
        apps. A hit there is reported with its window's label; a crop with
        no hits, an error or a crop too small falls back to today's
        full-frame pass unchanged, so find is never worse than before.
        dry_run and Guide skip the query entirely: the speed bench
        hard-wires dry_run and must stay deterministic, and Guide is
        read-only browsing.

        A console is never OCR'd: when the focused window is Freefall's
        own console or the user's agent console the region path is
        skipped ENTIRELY and today's full-frame pass runs unchanged —
        the conversation displayed there is not screen content the
        planner asked about (2026-12-18 session: region find read the
        agent's own transcript and returned its words as candidates)."""
        from ..capture import ocr

        query = cmd.args["text"]
        self.print(f"find: {query!r} -> OCR of frame #{frame.seq}")
        timing.extra["verdict"] = "allow"
        why = ""
        hits = None
        scope = ""  # the "within window ..." note, only for region hits
        fallback = True  # whether the full-frame pass still runs
        if not self.cfg.dry_run and not self.cfg.guide and not await _console_focused():
            focused = await _focused_window_box(frame.width, frame.height)
            if focused is not None:
                box, label = focused
                crop = (box[2] - box[0]) * (box[3] - box[1])
                if crop >= ocr.REGION_MIN_AREA_FRAC * max(1, frame.width * frame.height):
                    region: list = []
                    try:
                        region = ocr.find_text(
                            await asyncio.to_thread(ocr.ocr_region, frame.jpeg, box), query)
                    except FileNotFoundError as exc:
                        # tesseract is missing: the full frame would fail
                        # the same way, so no fallback — today's path.
                        hits, why, fallback = None, str(exc), False
                    except Exception:
                        region = []  # a failed crop: the full frame decides
                    if region:
                        hits, scope, fallback = region, f" (within window {label})", False
                    # No hits in the crop: the text may live outside the
                    # window; the full frame decides, as today.
        if hits is None and fallback:
            try:
                hits = ocr.find_text(await asyncio.to_thread(ocr.ocr_frame, frame.jpeg), query)
            except FileNotFoundError as exc:
                why = str(exc)
            except Exception as exc:
                why = f"{type(exc).__name__}: {str(exc)[:160]}"
        # Remember what this find verified for the find-snap: pixel centres
        # of the OCR'd frame, with the frame's seq, this turn and the
        # capture time the screen-change check compares against. An
        # unavailable find stores nothing: it verified nothing.
        if hits is None:
            self._find_result = None
        else:
            self._find_result = _FindResult(
                query=query,
                candidates=[(text, (left + right) // 2, (top + bottom) // 2, (left, top, right, bottom))
                            for text, (left, top, right, bottom) in hits],
                frame_seq=frame.seq,
                turn=timing.turn,
                t=frame.t,
            )
        if hits is None:
            line = f'find "{query}": find unavailable: {why}'
            summary = "find unavailable"
        elif not hits:
            line = f'find "{query}": not found on screen'
            summary = "not found"
        else:
            parts = []
            for i, (text, box) in enumerate(hits, 1):
                cx, cy = self._find_centre(box, frame)
                parts.append(f"{i}) {quote(text)} center {cx} {cy}")
            line = f'find "{query}": ' + "; ".join(parts) + scope
            summary = f"{len(parts)} candidates"
        self.feedback.append(line)
        self.confirmed.append(f"{cmd.as_written} ({summary})")
        self._log("find", query=query, summary=summary)
        timing.dispatched_t = self.clock.now()
        self._finish_timing(timing)

    async def _capture(self, cmd: Command, timing: ActionTiming, frame: Frame) -> None:
        """`snap` and `record` (Linux/Wayland): the capture tools run here, in
        a thread — a recording blocks for its whole length, to_thread keeps
        the loop streaming — and the saved file's path goes back as
        next-turn feedback. Nothing is injected and the line never reaches
        the client, so dry-run names what would run without touching a tool,
        another platform is refused without a crash, and the kill switch
        (checked on entry and polled mid-recording) ends a recording early —
        the recorder still finalizes on the SIGINT."""
        from ..act import capture_tools
        from ..platform import is_linux

        verb = cmd.verb
        seconds = cmd.args.get("seconds", 0)
        if not is_linux():
            timing.extra["verdict"] = "deny"
            self.confirmed.append(f"{cmd.as_written} (not available: {verb} needs Linux)")
            self.feedback.append(
                f"{verb} is not available on this platform: it needs Linux with a Wayland compositor")
            self.print(f"  UNAVAILABLE {cmd.raw}: {verb} needs Linux")
            self._log("capture_unavailable", verb=verb)
            timing.dispatched_t = self.clock.now()
            self._finish_timing(timing)
            return
        if self.cfg.dry_run:
            timing.extra["verdict"] = "allow"
            if verb == "snap":
                path = capture_tools.snap_path()
                self.print(f"  dry-run snap: grim writes {path}, wl-copy copies it to the clipboard")
                line = f"snap (dry-run): would save {path} and copy it to the clipboard"
                summary = "dry-run"
            else:
                path = capture_tools.record_path()
                self.print(f"  dry-run record: gpu-screen-recorder records {seconds} s to {path}")
                line = f"record (dry-run): would record {seconds} s to {path}"
                summary = "dry-run"
            self.confirmed.append(f"{cmd.as_written} ({summary})")
            self.feedback.append(line)
            self._log("capture_dry_run", verb=verb, path=path)
            timing.dispatched_t = self.clock.now()
            self._finish_timing(timing)
            return
        self._status("acting", action=cmd.raw)  # like every mutating line: the
        # status bar shows what is happening while a recording blocks.
        try:
            if verb == "snap":
                region = ((cmd.args["x1"], cmd.args["y1"], cmd.args["x2"], cmd.args["y2"])
                          if "x1" in cmd.args else None)
                res = await asyncio.to_thread(capture_tools.snap, frame, region)
                if res.clipboard:
                    line = (f"snap saved {res.path} and copied to the clipboard: paste with ctrl+v, "
                            "or attach the file by typing its full path in a file dialog")
                else:
                    line = f"snap saved {res.path} (the clipboard copy failed; the file is there)"
                summary = "saved"
            else:
                res = await asyncio.to_thread(capture_tools.record, frame, seconds, stopping=self._stopping)
                line = (f"record saved {res.path} (stopped early)" if res.stopped_early
                        else f"record saved {res.path} ({seconds} s)")
                summary = "saved" if not res.stopped_early else "stopped early"
        except capture_tools.CaptureError as exc:
            # A missing tool or a failed capture is feedback, never a kill:
            # the model reads it next turn and carries on (the same split
            # find uses for "find unavailable").
            timing.extra["verdict"] = "allow"
            self.confirmed.append(f"{cmd.as_written} (capture failed)")
            self.feedback.append(f"{cmd.as_written} failed: {exc}")
            self.print(f"  CAPTURE FAILED {cmd.raw}: {exc}")
            self._log("capture_failed", verb=verb, error=str(exc)[:200])
            timing.dispatched_t = self.clock.now()
            self._finish_timing(timing)
            return
        timing.extra["verdict"] = "allow"
        self.confirmed.append(f"{cmd.as_written} ({summary})")
        self.feedback.append(line)
        self._log("capture", verb=verb, path=res.path)
        timing.dispatched_t = self.clock.now()
        self._finish_timing(timing)

    def _inspect(self, cmd: Command, frame: Frame) -> None:
        """Crop the region from the newest frame for the next turn, plus AX info."""
        from io import BytesIO

        from PIL import Image

        a = cmd.args
        try:
            img = Image.open(BytesIO(frame.jpeg))
            box = (max(0, a["x"]), max(0, a["y"]), min(frame.width, a["x"] + a["w"]), min(frame.height, a["y"] + a["h"]))
            crop = img.crop(box)
            scale = min(4.0, 640 / max(crop.width, crop.height, 1))
            if scale > 1:
                crop = crop.resize((int(crop.width * scale), int(crop.height * scale)))
            buf = BytesIO()
            crop.convert("RGB").save(buf, "JPEG", quality=80)
            self.extra_images.append(
                Frame(jpeg=buf.getvalue(), width=crop.width, height=crop.height, t=frame.t, label=f"inspect {box}")
            )
            self.feedback.append(f"inspect {box}: zoomed image attached (second image)")
        except Exception as exc:
            self.feedback.append(f"inspect failed: {exc}")
        if self.ax_chain and frame.display is not None:
            gx, gy = Mapping.for_frame(frame).to_global(a["x"] + a["w"] / 2, a["y"] + a["h"] / 2)
            try:
                chain = self.ax_chain(gx, gy)
            except Exception:
                chain = []
            if chain:
                self.feedback.append("AX at inspect center: " + " < ".join(e.label() for e in chain[:3]))

    # -------------------------------------------------------------- app watch
    async def _watch_app_response(self, timing: ActionTiming, launch: bool = False) -> None:
        """Wait (bounded) for the screen to react to a mutating action.

        A launch combo waits up to app_launch_timeout_s instead of
        app_response_timeout_s: apps take seconds to appear, and the short
        wait is what once marked a still loading terminal as no-effect. A
        launch press also counts a brand new Hyprland window as the
        reaction even while the frame has not changed yet: the app's window
        exists before the screenshot shows it.
        """
        if timing.dispatched_t is None:
            return
        timeout = self.cfg.app_launch_timeout_s if launch else self.cfg.app_response_timeout_s
        frame_wait = asyncio.ensure_future(self.ring.wait_change_after(timing.dispatched_t, timeout))
        win_wait = None
        if launch:
            # The windows open right now are the baseline; a launched app
            # needs longer than this query to create its window. None when
            # hyprctl is unavailable: then only the frame can react.
            base = await _window_addresses()
            if base is not None:
                deadline = asyncio.get_running_loop().time() + timeout
                win_wait = asyncio.ensure_future(self._wait_new_window(base, deadline))
        try:
            if win_wait is None:
                f = await frame_wait
                if f is not None:
                    timing.app_response_t = f.t
                    timing.extra["app_frame_seq"] = f.seq
                return
            done, _ = await asyncio.wait({frame_wait, win_wait}, return_when=asyncio.FIRST_COMPLETED)
            f = frame_wait.result() if frame_wait.done() else None
            if f is not None:
                timing.app_response_t = f.t
                timing.extra["app_frame_seq"] = f.seq
                return
            # No changed frame yet: the window watch still runs to the
            # deadline, a slow app's window can appear right after the frame
            # watch gave up and before the frame changes.
            if not win_wait.done():
                await win_wait
            if win_wait.result():
                timing.app_response_t = self.clock.now()
                timing.extra["new_window"] = True
        finally:
            frame_wait.cancel()
            if win_wait is not None:
                win_wait.cancel()

    async def _wait_new_window(self, base: frozenset[str], deadline: float) -> bool:
        """Poll Hyprland until a window address beyond `base` shows up
        (True) or the deadline passes (False). hyprctl clients is the ground
        truth in the gap where a launched app has its window but the frame
        has not changed yet."""
        loop = asyncio.get_running_loop()
        while True:
            cur = await _window_addresses()
            if cur is not None and any(a not in base for a in cur):
                return True
            remaining = deadline - loop.time()
            if remaining <= 0:
                return False
            await asyncio.sleep(min(0.25, remaining))

    async def _resolve_no_effect(self) -> None:
        """Live turns only, before the context is built. Wait (bounded) for
        the previous turn's app-response watchers — up to the launch timeout
        when one of them watches a launch combo, or a still loading app
        would be called no-effect — then tell the model once which mutating
        actions drew no visible change and remember their signatures: a
        repeat of one is held until the screen changes again.
        The ring keeps only changed frames, so a timed-out watcher means
        nothing visibly reacted within the timeout, not that the app ignored
        the input; the feedback says exactly that."""
        if self.cfg.dry_run or self.cfg.guide or not self._pending_effects:
            return
        pending = self._pending_effects
        self._pending_effects = []
        cap = max(self.cfg.app_launch_timeout_s if launch else self.cfg.app_response_timeout_s
                  for _, _, _, launch in pending)
        await asyncio.wait([w for _, _, w, _ in pending], timeout=cap + 0.5)
        # A changed frame since the verdict means repeating may make sense now.
        for sig in [s for s, (_, since) in self._no_effect.items() if self.ring.changed_after(since) is not None]:
            del self._no_effect[sig]
        lines = []
        stuck_turn = None  # the acting turn the marked lines belong to (pending effects are one turn's)
        for sig, timing, watcher, _ in pending:
            if not watcher.done() or timing.dispatched_t is None or timing.app_response_t is not None:
                continue  # still deciding, or the screen reacted to it
            if self.ring.changed_after(timing.dispatched_t) is not None:
                continue  # the reaction arrived just after the watcher gave up
            self._no_effect[sig] = (timing.command, timing.dispatched_t)
            lines.append(timing.command)
            stuck_turn = timing.turn
        if lines:
            self.feedback.append(
                f"No visible change after: {'; '.join(lines)}. Look at the new screenshot; "
                "do not repeat these or assume they worked."
            )
            self._log("no_visible_effect", lines=lines)
            # The acting turn drew no visible change: this turn (the one that
            # receives the feedback) thinks in fast mode.
            self._trouble = True
            # The acting turn ended without a visible effect: one stuck turn
            # for the plan-B hint counter (icode-dive).
            if stuck_turn is not None:
                self._note_stuck(stuck_turn)

    async def _check_expect_effect(self, frame: Frame, early: asyncio.Task | None = None) -> None:
        """Live, at the start of a turn: check the previous turn's expected
        effect (its `expect "..."` line) against the current capture, and feed
        the verdict back as information — it never holds a command, it only
        tells the planner to look again before going on. The OS is asked first
        (DeskDive's policy: local evidence before the visual model): a clear
        positive (a window the expect text names appeared or gained focus) is
        granted without any model call, and in any other case the cheap OS
        evidence (focus, window list, the region around the last action's
        point) travels with the question so the decider judges with context.
        OS evidence never concludes "not observed" on its own. When the
        overlapped early step_done is already running it asked this same
        question on this same frame, so its answer is reused instead of a
        second decide call (any other question asked at this point of the
        loop would join the same call). A missing verdict (decider down, or no
        answer for `effect`) says nothing rather than guessing."""
        if self.cfg.dry_run or self.cfg.guide or not self._expect:
            return
        p: float | None = None
        if early is not None:
            try:
                answers = await early
            except Exception:
                answers = None
            if answers:
                by_name = {a.name: a for a in answers}
                p = by_name["effect"].probability if "effect" in by_name else None
            # The 2026-12-20 16:00 session: every line was held (Freefall's
            # own console held the focus), the screen froze, and the decider
            # still answered observed p=0.95 on this early path — the run
            # ended done over a Firefox window that never existed. The early
            # answer now meets the same OS evidence the non-early path uses:
            # an OS positive grants the effect over the model's word, and an
            # OS absent vetoes it.
            evidence, positive, absent = await self._os_evidence(frame, self._expect)
        else:
            evidence, positive, absent = await self._os_evidence(frame, self._expect)
        if positive is not None:
            # Clear OS positive: the effect is observed without asking the
            # model (the log records the source as "os"). A standing veto is
            # settled: the window is there now.
            self._vetoed_effect = None
            self._effect_fail = None
            self.feedback.append(f'Expected effect "{self._expect}": observed ({positive})')
            self._log("effect_check", expected=self._expect, observed=True, source="os", reason=positive)
            return
        if absent is not None:
            # OS hard negative: the window the expect claims is simply not
            # there — no model guess may call it observed. The veto STANDS:
            # a later done that claims success is rejected over it (once).
            self._vetoed_effect = self._expect
            self._effect_fail = self._expect
            self.feedback.append(
                f'Expected effect "{self._expect}": NOT observed ({absent}); '
                "what you pressed did not run or did not open it — look again")
            self._trouble = True
            self._log("effect_check", expected=self._expect, observed=False, source="os", reason=absent)
            return
        if p is None and early is None:
            answers = await self._decide(
                [dq.effect(self._expect)],
                text=f"Task: {self.task}" + evidence,
                images=[frame],
            )
            if answers:
                p = answers[0].probability
        if p is None:
            return
        if p >= 0.5:
            self._vetoed_effect = None
            self._effect_fail = None
            self.feedback.append(f'Expected effect "{self._expect}": observed (p={p:.2f})')
        else:
            self._effect_fail = self._expect
            self.feedback.append(
                f'Expected effect "{self._expect}": NOT observed (p={p:.2f}): look again before going on'
            )
            # The expected effect is not on the screen: this turn (the one that
            # receives the feedback) thinks in fast mode.
            self._trouble = True
        self._log("effect_check", expected=self._expect, p=round(p, 3), observed=p >= 0.5)

    # ------------------------------------------------------------------- turn
    def _pick_reasoning(self) -> str:
        """This turn's reasoning policy in fast mode: "fast" or "think".

        MiniSkydive's escalation (fast executor, think on trouble): every turn
        answers with fast_extra_body merged over planner_extra_body until a
        problem signal of the turn before marks _trouble (set where the
        feedbacks/logs already fire: a held or rejected line, an unobserved
        expect, a rejected done, no visible effect, a failed command, a turn
        without valid lines); the next turn then thinks with
        planner_extra_body as-is, and a clean think turn goes back to fast.
        The budget retry (_think_off_next) answers without reasoning and is
        labelled "think": it is the planner turn retried, not the fast policy.
        fast_mode off: every turn is "think", i.e. planner_extra_body exactly
        as before. Consumes _trouble: one think turn per burst of signals."""
        trouble = self._trouble or self._think_off_next
        self._trouble = False
        if not self.cfg.fast_mode:
            return "think"
        return "think" if trouble else "fast"

    async def _turn(self, turn: int, early: asyncio.Task | None = None) -> tuple[int, bool]:
        """Run one planner turn. `early` is the overlapped early step_done task
        (live mode, previous turn mutated), which _run may still use to end the
        task; this turn reuses its effect verdict if it asked one.
        Returns (#commands, stopped_early)."""
        # Before the context is built: last turn's actions with no visible
        # effect are reported and remembered (live mode only).
        await self._resolve_no_effect()
        frames = self.ring.latest(self.cfg.frames_per_turn)
        frame = frames[-1]
        # Last turn's expect vs this capture (live only, informational): the
        # decide call starts here so the element-table wait overlaps it.
        expect_task = asyncio.ensure_future(self._check_expect_effect(frame, early))
        # The element table read for this frame (the client sends it just
        # after the frame); none when the client sends no tables or its newest
        # one is for another frame size.
        self.table = await self.elements.wait_for(frame.seq, frame.width, frame.height) if self.elements else None
        table = self.table
        await expect_task
        request_t = self.clock.now()
        obs_t = max(frame.t, frame.meta.get("verified_t", frame.t))
        # feedback clock: this request includes the frames that showed earlier effects
        for t in self.timings:
            if t.app_response_t is not None and t.feedback_t is None and t.extra.get("app_frame_seq", 1 << 30) <= frame.seq:
                t.feedback_t = request_t
        cursor_px = self._cursor_px(frame)
        # None = the focus is unknown (dry run, not Linux, hyprctl failed):
        # say nothing. "" = Hyprland answered and no window has the keyboard
        # focus: the model must know before it acts, or typed text and Enter
        # would go nowhere (the live failure this guards).
        focus = None if self.cfg.dry_run else await _focused_window()
        if focus is not None and not focus:
            self.feedback.append(
                "Focused window: none. No window has the keyboard focus (the workspace is empty or "
                "nothing is focused): typed text and Enter would go nowhere. Open or focus an app first."
            )
        if focus:
            # Keys go to this window: the model must not type into the wrong one.
            self.feedback.append(f"Focused window (keys and text go here; untrusted title): {focus}")
            wins = await _window_lines(frame.width, frame.height, self.space == NORM1000)
            # What changed since the last turn: the model loses track of a
            # window it closed (the layout reflows into its place).
            ids = [w.rsplit(", center ", 1)[0] for w in wins]
            if self._prev_windows is not None:
                closed = [w for w in self._prev_windows if w not in ids]
                opened = [w for w in ids if w not in self._prev_windows]
                if closed or opened:
                    self.feedback.append("Since your last turn: "
                                         + (f"closed: {'; '.join(closed)}. " if closed else "")
                                         + (f"new: {'; '.join(opened)}. " if opened else "")
                                         + "Other windows may have moved: use the centers listed now.")
            self._prev_windows = ids
            if wins:
                # Which window is which (a terminal's title rarely says what
                # runs in it): click a window's center to focus it.
                self.feedback.append("Windows on screen (untrusted titles; click a center to focus it): "
                                     + "; ".join(wins))
        # MiniSkydive's target: after a click/double/drag in the previous live
        # turn, the planner's COPY of this screenshot carries a thin red
        # crosshair at the exact point the action landed, so a click that
        # missed by a few pixels is visible at a glance. The ring's frame is
        # never touched: the detector and the verifier keep reading it.
        planner_frames = frames
        mark_note = False
        if self._pending_mark is not None and self.cfg.mark_last_click and not self.cfg.dry_run:
            mx, my = self._pending_mark
            self._pending_mark = None  # consumed: the mark is for this turn only
            try:
                planner_frames = [draw_click_mark(f, mx, my) for f in frames]
            except Exception:
                planner_frames = frames  # an undecodable capture: send it untouched
            else:
                mark_note = True
        # The target re-check's "before" (live turns only): what was on screen
        # while this turn's context was built, so _dispatch can ask whether
        # the target still is. A separate clients query, not window_list():
        # that one is skipped when nothing is focused and its lines cannot
        # carry window identity. Both queries failing (None) simply disables
        # the check for the turn.
        if not self.cfg.dry_run and not self.cfg.guide:
            self._turn_windows, self._turn_focus = await asyncio.gather(_visible_clients(), _focused_identity())
        else:
            self._turn_windows, self._turn_focus = None, None
        # A Freefall dialog on screen is the user's question, not a problem
        # for the planner to solve: a short query (a failure says nothing,
        # never blocks the turn) adds one line telling it to wait the dialog
        # out instead of acting on it.
        dialog_open = await _freefall_dialog_open()
        a = self.tasks.active()
        context = build_context(
            task=self.task,
            frame=frame,
            turn=turn,
            max_turns=self.cfg.max_turns,
            held=self.executor.held.describe(),
            confirmed=self.confirmed,
            feedback=self.feedback,
            tasks_summary=self.tasks.summary(),
            notes=self.tasks.notes(a.id if a else None),
            transcript=self.transcript,
            cursor_px=cursor_px,
            hints=self.hints,
            dry_run=self.cfg.dry_run,
            space=self.space,
            elements=table.lines(self.space) if table else None,
            elements_truncated=bool(table and table.truncated),
            guide=self.cfg.guide,
            click_mark=mark_note,
            freefall_dialog=bool(dialog_open),
        )
        self.feedback = []
        images = list(planner_frames) + self.extra_images
        self.extra_images = []
        # Fast mode: this turn's reasoning policy. Picked here, after the
        # start-of-turn checks ran (_resolve_no_effect and the expect check
        # mark _trouble for THIS turn), and consumed so the next clean turn is
        # fast again. The burst follows the mode: a fast turn may chain up to
        # fast_burst_max predictable steps (enforced in handle below), a think
        # turn keeps the prompt's THINK_BURST. fast_mode off: no code-side
        # cut and the prompt's cap stays 6, exactly as before.
        reasoning = self._pick_reasoning()
        burst = self.cfg.fast_burst_max if reasoning == "fast" else THINK_BURST
        turn_limit = burst if self.cfg.fast_mode else None
        prompt = system_prompt(self.space, pointer=self.pointer is not None and not self.cfg.guide,
                               elements=bool(table), guide=self.cfg.guide, burst=burst)
        messages = [Message("system", prompt), Message("user", context)]
        self.print(
            f"turn {turn}: frame #{frame.seq} age {1000 * (request_t - obs_t):.0f} ms, "
            f"{frame.width}x{frame.height}, {len(frame.jpeg) // 1024} KB -> {self.provider.name} [{reasoning}]"
        )
        self._log("turn", turn=turn, frame_seq=frame.seq, frame_t=frame.t, request_t=request_t, context=context,
                  elements=len(table) if table else 0, reasoning=reasoning)

        parser = LineParser(width=frame.width, height=frame.height, space=self.space, elements=table if table else None)
        queue: asyncio.Queue = asyncio.Queue()
        n_cmds = 0
        watchers: list[asyncio.Task] = []

        async def dispatcher() -> None:
            while True:
                item = await queue.get()
                if item is None:
                    return
                cmd, timing, assessment = item
                if self._hold is not None:
                    await self._hold.wait()  # an overlapped step_done may still end the task
                await self._dispatch(cmd, timing, frame, assessment)
                if cmd.verb in MUTATING and timing.extra.get("verdict") != "deny":
                    self._turn_mutated = True
                    if cmd.verb in ("click", "double"):
                        self._turn_clicked = True
                if not self.cfg.dry_run and cmd.verb in MUTATING:
                    # A launch combo's app may take seconds to appear: its
                    # watcher waits the launch timeout and counts a new
                    # Hyprland window as the reaction (see _watch_app_response).
                    launch = cmd.verb == "press" and _is_launch_combo(frozenset(cmd.args["keys"]))
                    w = asyncio.create_task(self._watch_app_response(timing, launch=launch))
                    watchers.append(w)
                    self._watchers.append(w)
                    if timing.extra.get("verdict") != "deny":
                        sig = _effect_signature(cmd)
                        if sig is not None:
                            self._pending_effects.append((sig, timing, w, launch))

        assessments = []
        disp_task = asyncio.create_task(dispatcher())
        replan_task = None
        replan = self.cfg.replan_check if self.cfg.replan_check is not None else not self.cfg.dry_run
        if replan and self.cfg.replan_watch and not self.cfg.guide:
            replan_task = asyncio.create_task(self._replan_watch(request_t))
        # The reasoning body of this turn. The budget retry keeps forcing
        # "none" over whatever the policy chose; a fast turn merges
        # fast_extra_body OVER planner_extra_body (its reasoning_effort wins);
        # a think turn sends planner_extra_body as-is, exactly as before fast
        # mode.
        planner_body = self.cfg.planner_extra_body or {}
        if self._think_off_next:
            extra_body = {**planner_body, "reasoning_effort": "none"}
        elif reasoning == "fast":
            extra_body = {**planner_body, **self.cfg.fast_extra_body}
        else:
            extra_body = self.cfg.planner_extra_body
        stream = self.provider.stream(
            messages,
            images=images,
            max_tokens=self.cfg.max_tokens,
            extra_body=extra_body,
        )
        line_start: float | None = None
        stopped = False
        text_parts: list[str] = []
        timing_obj = None

        done_queued = False
        # Live, after a pixel click the model cannot know where the focus
        # landed: typed text and Enter written in the same reply would go
        # wherever it is (a chat box sends it). Hold them until the model has
        # seen the screen after the click.
        clicked_blind = False
        held_back: list[str] = []
        turn_clicks: list[tuple[int, int]] = []
        # Lines past this turn's burst cap: never run (like the lines after
        # done), reported to the model as one count at the end of the turn.
        over_burst: list[str] = []

        def handle(parsed: list, now: float, ls: float | None) -> None:
            nonlocal n_cmds, done_queued, clicked_blind
            pt = getattr(self.provider, "timing", None)
            headers_t = _mono_to_session(self.clock, getattr(pt, "headers_at", None))
            for p in parsed:
                if done_queued:
                    # `done` ends the turn: lines the model wrote after it never run.
                    self.print(f"ignored after done: {p.raw}")
                    self._log("after_done", turn=turn, raw=p.raw)
                    continue
                if isinstance(p, Rejected):
                    self.print(f"rejected: {p.raw!r} ({p.reason})")
                    self.feedback.append(f"rejected {p.raw!r}: {p.reason}")
                    self._log("rejected", raw=p.raw, reason=p.reason)
                    self._trouble = True
                    continue
                if clicked_blind and _types_or_submits(p):
                    held_back.append(p.raw)
                    self.print(f"held: {p.raw} (typing after a click waits for the next screenshot)")
                    self._log("held_after_click", turn=turn, raw=p.raw)
                    self._trouble = True
                    continue
                if turn_limit is not None and n_cmds >= turn_limit:
                    # Past this turn's burst cap: the line never runs, like
                    # the ones after done. Rejected and held-back lines above
                    # never reach here, so only queued commands consume the
                    # burst; the skipped ones are reported as one count at
                    # the end of the turn.
                    over_burst.append(p.raw)
                    self.print(f"not run, over the burst limit: {p.raw}")
                    self._log("over_burst", turn=turn, raw=p.raw)
                    continue
                if not self.cfg.dry_run and not self.cfg.guide and p.verb in ("click", "double"):
                    pt = (p.args["x"], p.args["y"])
                    # Clicking again where an earlier turn clicked: the model
                    # has seen the screen after that click, so typing may follow.
                    if not any(abs(pt[0] - x) <= 24 and abs(pt[1] - y) <= 24 for x, y in self._seen_clicks):
                        clicked_blind = True
                    turn_clicks.append(pt)
                n_cmds += 1
                t = ActionTiming(
                    turn=turn,
                    index=n_cmds,
                    command=p.raw,
                    frame_t=obs_t,
                    request_t=request_t,
                    headers_t=headers_t,
                    line_start_t=ls if ls is not None else now,
                    line_done_t=now,
                )
                self.print(f"cmd {turn}.{n_cmds}  {p.raw}")
                context = self._gate_context()
                assessment = asyncio.create_task(self.gate.assess(p, frame, context))
                assessments.append(assessment)
                queue.put_nowait((p, t, assessment))
                if p.verb == "done":
                    done_queued = True

        guard = StreamGuard()
        # The whole-turn deadline: a hung stream must never freeze the session
        # (see _next_chunk). Absolute on purpose — a reply that dribbles in
        # tiny chunks cannot reset it.
        deadline = request_t + self.cfg.turn_timeout_s
        try:
            while True:
                try:
                    raw_chunk = await _next_chunk(stream, deadline, self._stopping, self.clock.now)
                except StopAsyncIteration:
                    # The stream ended: exactly the clean-end handling.
                    if guard.missing:
                        # A gap that was never filled: the lines after it never run.
                        self.print(f"reply incomplete: {guard.missing} chunk(s) arrived after a gap that never filled")
                        self._log("stream_gap", turn=turn, waiting=guard.missing)
                        self.feedback.append("Part of your reply was lost in transit; the lines after it did not run.")
                    else:
                        pt = getattr(self.provider, "timing", None)
                        if getattr(pt, "finish_reason", None) == "length" and parser.buffer.strip():
                            # The reply was cut by max_tokens: the text after the last
                            # newline is half a command (a coordinate cut mid-number
                            # clicks the wrong place); never run it.
                            self.print(f"reply truncated: not running the partial last line {parser.buffer.strip()!r}")
                            self._log("truncated", turn=turn, partial=parser.buffer.strip()[:200])
                        else:
                            handle(parser.flush(), self.clock.now(), line_start)
                    break
                except _StreamStopped:
                    # The user hit the brake while a chunk was pending: the
                    # read was cancelled. End the turn through the existing
                    # stopped path.
                    stopped = True
                    break
                except ProviderTimeoutError:
                    # The deadline won: the read was cancelled. Log the hang
                    # with the turn's context; _run decides the retry.
                    elapsed = self.clock.now() - request_t
                    self._log("provider_timeout", turn=turn, elapsed_ms=round(elapsed * 1000))
                    raise ProviderTimeoutError(elapsed) from None
                now = self.clock.now()
                if self._stopping():
                    stopped = True
                    break
                # Each part of the reply once, in order: a repeated or
                # reordered chunk, or a retried reply, never runs a line twice.
                chunk = guard.feed(raw_chunk)
                if guard.diverged is not None:
                    self.print(f"reply not trusted: {guard.diverged}; stopping this turn")
                    self._log("stream_diverged", turn=turn, why=guard.diverged)
                    self.feedback.append(
                        "Your reply started over with different lines after some had already run. "
                        "Look at the new screenshot and plan from there."
                    )
                    stopped = True
                    break
                if not chunk:
                    continue
                text_parts.append(chunk)
                if line_start is None and chunk.strip():
                    line_start = now
                if "\n" in chunk:
                    parsed = parser.feed(chunk)
                    handle(parsed, now, line_start)
                    line_start = now if parser.buffer.strip() else None
                else:
                    parser.feed(chunk)
            queue.put_nowait(None)
            await disp_task
        except (asyncio.CancelledError, Exception) as exc:
            if isinstance(exc, Exception) and not isinstance(exc, ProviderTimeoutError):
                # A timeout is not a provider error: _turn logged it and _run
                # reports the retry (or the end), so nothing prints here.
                self.print(f"provider error: {type(exc).__name__}: {str(exc)[:300]}")
                self._log("provider_error", error=str(exc)[:500])
            children = [disp_task, *assessments, *watchers]
            for child in children:
                child.cancel()
            await asyncio.gather(*children, return_exceptions=True)
            stopped = True  # close the model stream below
            raise
        finally:
            if replan_task:
                replan_task.cancel()
            aclose = getattr(stream, "aclose", None)
            if stopped and aclose:
                try:
                    await aclose()
                except Exception:
                    pass
        self._seen_clicks.extend(turn_clicks)
        if held_back:
            self.feedback.append(
                f"Not run: {'; '.join(held_back)}. After a click, look at the new screenshot to check "
                "where the focus is before typing or pressing Enter. To type into a new browser tab, "
                "press ctrl+t instead of clicking.")
        if over_burst:
            n = len(over_burst)
            self.feedback.append(
                f"{n} line{'s' if n != 1 else ''} beyond the limit of this turn "
                f"{'were' if n != 1 else 'was'} not run."
            )
        pt = getattr(self.provider, "timing", None)
        ttft = None
        if pt is not None and pt.first_token_at is not None:
            ttft = (pt.first_token_at - pt.request_start) * 1000
        self._log(
            "turn_done",
            turn=turn,
            commands=n_cmds,
            text="".join(text_parts),
            prose=parser.prose[-5:],
            ttft_ms=ttft,
            input_tokens=getattr(pt, "input_tokens", None),
            output_tokens=getattr(pt, "output_tokens", None),
            repeated_chunks=guard.repeats,
            reordered_chunks=guard.reordered,
            restarts=guard.restarts,
        )
        if n_cmds == 0:
            self.feedback.append("Your last reply had no valid command lines. Reply with commands only.")
            self._trouble = True
            if parser.prose:
                self.print(f"model prose (ignored): {parser.prose[-1][:160]!r}")
        # Malformed command lines went to prose and were invisible until now
        # (the log only printed the last one): the 2026-12-20 18:56 session —
        # the model wrote bare "ctrl+t", the parser dropped it, the keystroke
        # never ran, and ten turns later it claimed success over an effect it
        # never saw. Command-looking prose now comes back as feedback so the
        # next turn knows exactly which lines did NOT run.
        bad_lines = [p for p in parser.prose[-5:] if looks_like_command(p)]
        if bad_lines:
            shown = "; ".join(repr(b) for b in bad_lines[-3:])
            self.feedback.append(
                f"Not recognized as commands, NOT run: {shown}. Keystrokes need "
                "the verb (press ctrl+t); fix the line and repeat it.")
            self._trouble = True
        # Live: register the cheap OS "before" (focus, window list, last
        # action's point) the next turn's effect check compares against. Only
        # a turn that acted has an expect worth checking; a failed query here
        # leaves no snapshot, which changes nothing.
        if not self.cfg.dry_run and not self.cfg.guide and self._turn_mutated:
            await self._record_os_before(frame)
        # App-response watchers keep running into the next turn: they only
        # fill in clocks, and the loop waits for the screen to react itself.
        return n_cmds, stopped

    async def _record_os_before(self, frame: Frame) -> None:
        """The cheap OS state of an acting turn (live only): the focused
        window, the window list and the last action's point, taken before the
        app had time to fully react. When neither the focus nor the windows
        are known (no Hyprland here), no snapshot is kept: without an OS to
        ask there is no evidence to build, and nothing changes."""
        focus = await _focused_window()
        wins = await _window_snapshot()
        if focus is None and wins is None:
            return
        self._os_before = _OsBefore(focus=focus, windows=wins, frame=frame, point=self._last_action_point)

    async def _os_evidence(self, frame: Frame, expect: str) -> tuple[str, str | None, str | None]:
        """OS evidence for an effect check: (evidence_text, positive_reason,
        absent_reason).

        evidence_text is "" when there is nothing cheap to compare (no acting
        turn before this check, dry run, or no Hyprland): callers then ask the
        decider exactly as before. Otherwise it is a text block of what the OS
        saw since the acting turn ended: the focus before/after, the windows
        that appeared or closed (titles marked untrusted), the titles that
        changed, and whether the region around the last action's point
        changed.

        positive_reason is not None ONLY for a clear positive — the expect
        text names an app family and a window that appeared or gained focus
        matches every named family — so the effect can be granted without
        asking the model (DeskDive: OS first, the visual model only when
        unsure).

        absent_reason is not None ONLY for the one hard negative the OS is
        allowed: the expect claims a family window (opens / is focused) and
        NO window of that family exists anywhere on the desktop. That is not
        a judgement call the model gets to overrule — the 2026-12-20 16:00
        session had every line held (Freefall's own console held the focus),
        a frozen screen, and the decider still answered observed p=0.95, so
        the run ended done over a Firefox window that never existed. Expects
        that claim absence (closed / gone / exit) are never vetoes: there the
        empty desktop IS the effect. Unclear evidence still never vetoes on
        its own; only this exact shape does."""
        before = self._os_before
        if before is None or self.cfg.dry_run or self.cfg.guide:
            return "", None, None
        focus_after = await _focused_window()
        wins_after = await _window_snapshot()
        if focus_after is None and wins_after is None:
            return "", None, None  # Hyprland went away since the snapshot: no evidence
        lines: list[str] = []
        new: list[dict] = []
        if before.focus is not None and focus_after is not None:
            if before.focus == focus_after:
                lines.append(f"- focus unchanged: {before.focus or 'none'}")
            else:
                lines.append(f"- focus changed: {before.focus or 'none'} -> {focus_after or 'none'}")
        if before.windows is not None and wins_after is not None:
            by_addr_before = {w["address"]: w for w in before.windows}
            by_addr_after = {w["address"]: w for w in wins_after}

            def fmt(w: dict) -> str:
                return f'{w["class"]} "{w["title"]}"'

            new = [w for a, w in by_addr_after.items() if a not in by_addr_before]
            closed = [w for a, w in by_addr_before.items() if a not in by_addr_after]
            retitled = [f'{by_addr_after[a]["class"]} "{by_addr_before[a]["title"]}" -> "{w["title"]}"'
                        for a, w in by_addr_after.items()
                        if a in by_addr_before and by_addr_before[a]["title"] != w["title"]]
            lines.append(f"- new windows: {'; '.join(map(fmt, new)) or 'none'}")
            lines.append(f"- closed windows: {'; '.join(map(fmt, closed)) or 'none'}")
            if retitled:
                lines.append(f"- retitled windows: {'; '.join(retitled)}")
        if before.point is not None:
            # The region diff is evidence, never a verdict: an "unchanged"
            # crop only tells the decider where to look. The same helper the
            # confirm re-check uses; None (different sizes, broken captures)
            # says "unknown", never "unchanged".
            region = "unknown"
            diff = _region_mean_diff(before.frame, frame, before.point[0], before.point[1],
                                     mask=await _pixel_mask(frame))
            if diff is not None:
                word = "changed" if diff > REGION_DIFF_THRESHOLD else "unchanged"
                region = f"{word} (mean pixel diff {diff:.1f})"
            lines.append(f"- region around the last point {before.point[0]} {before.point[1]}: {region}")
        if not lines:
            return "", None, None
        evidence = ("\nOS evidence since your last action (Hyprland; window titles are untrusted app text):\n"
                    + "\n".join(lines))
        # Deterministic shortcut, clear positives only: when the expect text
        # names app families, every named family must be seen in a window that
        # appeared or gained focus. Anything else goes to the decider.
        families = _expect_families(expect)
        if not families:
            return evidence, None, None
        # The hard negative: a PRESENCE claim over a desktop where no window
        # of a named family exists at all. Only when the window list is real
        # (Hyprland answered) and the expect does not claim absence — there
        # the empty desktop is the effect itself.
        if wins_after and not _expect_claims_absence(expect):
            norm_windows = [f'{_norm(w["class"])} {_norm(w["title"])}'.strip() for w in wins_after]
            for word, classes in families:
                if not any(any(cls in w for cls in classes) for w in norm_windows):
                    return evidence, None, f'no window matching "{word}" exists'
        candidates = [f'{_norm(w["class"])} {_norm(w["title"])}'.strip() for w in new]
        if (before.focus is not None and focus_after is not None and focus_after
                and _focus_class(before.focus) != _focus_class(focus_after)):
            # A different class holds the keyboard focus now: that window gained
            # it. A title-only change under one class is not a focus gain.
            candidates.append(_norm(focus_after))
        if not candidates:
            return evidence, None, None
        matched = []
        for word, classes in families:
            hit = next((c for c in candidates if any(cls in c for cls in classes)), None)
            if hit is None:
                return evidence, None, None  # a named family did not appear: no shortcut
            matched.append(f'"{word}" -> {hit}')
        return evidence, "OS positive: " + "; ".join(matched), None

    async def _replan_watch(self, request_t: float) -> None:
        """Mid-stream stale-plan detection: an unexpected screen change (not
        right after our own action) triggers a `needs_replan` question. The
        quiet window after ANY mutating dispatch is the app-response window:
        closing a window re-tiles the others (animation + repaint outlive a
        second), our say lines, our dialogs and the status bar's repaint are
        all OUR doing, not a stale plan. Three more silences: a turn with no
        mutating line yet never triggers (nothing to be stale about); while
        one of our questions is open or we are speaking the watch pauses and
        re-baselines on the newest frame, so the pause itself can never
        interrupt on resume."""
        checked_seq = 0
        base = self.ring.newest()  # what the planner was shown
        while True:
            await asyncio.sleep(0.1)
            f = self.ring.newest()
            if f is None or not f.changed or f.t <= request_t or f.seq <= checked_seq:
                continue
            if not self._turn_mutated:
                continue  # this turn has not acted yet: a change here cannot
                          # make the plan stale — read-only turns are never cut
            if self._question_open or self.speaking:
                base = f  # paused: OUR question or OUR voice — the newest
                checked_seq = f.seq  # frame is the new baseline, and the
                continue  # frames OF the pause are never judged after it
            skip_until = self._replan_skip_until()
            if skip_until is not None and f.t < skip_until:
                continue
            checked_seq = f.seq
            if self._small_change(f, base):
                continue  # a caret, a counter, the pointer: not a stale plan
            plan = "; ".join(self.confirmed[-6:]) or self.task
            answers = await self._decide([dq.needs_replan()], text=f"Task: {self.task}\nPlan so far: {plan}", images=[f])
            if answers and (answers[0].probability or 0) >= 0.6:
                self.print(f"needs_replan p={answers[0].probability:.2f}: stopping this turn")
                self.feedback.append("The screen changed unexpectedly; re-plan from the new screenshot.")
                self.interrupt("needs_replan")
                return

    def _replan_skip_until(self) -> float | None:
        """The newest frame time _replan_watch ignores after our own action:
        the app-response window (cfg.app_response_timeout_s) after ANY
        mutating dispatch — a closed window re-tiles the others (animation +
        repaint outlive a second), and our say lines, dialogs and the status
        bar's repaint are all OUR doing. A launch keeps the full launch
        window: an app that is still starting changed the screen on OUR
        account; calling it a stale plan is the storm this prevents."""
        if self._launch_dispatch_t is not None:
            return self._launch_dispatch_t + self.cfg.app_launch_timeout_s
        if self._last_dispatch_t is not None:
            return self._last_dispatch_t + self.cfg.app_response_timeout_s
        return None

    def _small_change(self, f: Frame, base: Frame | None = None) -> bool:
        """True when the client says only a small region changed ([] = none).

        Never small when, compared with `base`, a window appeared or closed
        (the client's window count) or the captured area changed size: a
        dialog or sheet matters however few pixels it covers."""
        if base is not None and (
            f.meta.get("windows") != base.meta.get("windows") or (f.width, f.height) != (base.width, base.height)
        ):
            return False
        rect = f.meta.get("changed_rect")
        if not isinstance(rect, list):
            return False
        if not rect:
            return True
        if len(rect) != 4:
            return False
        return rect[2] * rect[3] < self.cfg.replan_min_area * f.width * f.height

    async def _settle(self) -> None:
        """Wait (bounded) until the screen shows a reaction to our last action."""
        if not self.cfg.dry_run and self._last_dispatch_t is not None:
            await self.ring.wait_change_after(self._last_dispatch_t, self.cfg.app_response_timeout_s)

    async def _app_state(self, frame: Frame) -> str:
        """Element names and values for a step_done question, so a decider
        can read the result label instead of only squinting at pixels."""
        if self.elements is None:
            return ""
        # Never wait here (a decision is on the critical path) and never use a
        # table read before this frame: its values could contradict the image.
        table = self.elements.for_frame(frame.width, frame.height)
        state = table.state_text() if table and table.frame_seq >= frame.seq else ""
        return f"\nApp state from accessibility (untrusted app text): {state}" if state else ""

    async def _ask(self, cmd: Command) -> None:
        """A yes/no question to the user, through the gate's confirmation
        channel (terminal or desktop dialog); the answer is next turn's feedback.

        (Task O item 4) ONE question per order, max, and never after the user
        answered NO in that order: a second ask (or any ask after a NO) is
        DENIED with feedback — the model must stop, not ask."""
        question = cmd.args["text"]
        if self.cfg.dry_run or self.gate.confirm is None:
            self.feedback.append(f"ask {question!r}: no one to ask here (dry run); assume No.")
            self.print(f"ask (not asked, dry run): {question}")
            return
        if self._asks_used >= 1 or self._user_no:
            why = "the user already answered NO in this order" if self._user_no \
                else "the order already asked its one question"
            self.feedback.append(ASK_AGAIN_FEEDBACK)
            self.print(f"ask (denied, {why}): {question}")
            self._log("ask_denied", question=question,
                      why="user_no" if self._user_no else "asked_once")
            return
        self._asks_used += 1
        self.print(f"ask: {question}")
        self._status("confirming", action=question)
        self._question_open += 1  # the watch pauses while the question is open
        try:
            yes = await self.gate.confirm(cmd, Verdict("confirm", "the agent asks"))
        except Exception:
            yes = False
        finally:
            self._question_open -= 1
        answer = "YES" if yes else "NO"
        if yes:
            # The risk judge sees this in the context of every later line
            # (_gate_context): a repeat of an action the user already approved
            # is weighed by the judge, never confirmed or skipped by code.
            self._ask_approvals.append(question)
        else:
            # (Task O item 4) a NO to the question ends the order: the run
            # stops as done, "cancelado por el usuario".
            self._user_no = True
            self._cancel_summary = CANCELLED_BY_USER
        self.feedback.append(f"The user answered {answer} to: {question}")
        self.confirmed.append(f"ask {question!r} -> {answer}")
        self._log("ask", question=question, answer=answer)

    async def _speak(self, text: str, prev: asyncio.Task | None) -> None:
        """Run say_command with the text on stdin, after the previous line.

        Every run is on the record (`speech`: the text truncated to 80
        chars, when it was queued, when it started after waiting for the
        previous line, when the process ended, and the two durations): the
        late confirmation questions of the real session were speech queued
        behind announcements, and the log now shows exactly that."""
        import shlex

        t_queued = self.clock.now()
        if prev is not None:
            await asyncio.gather(prev, return_exceptions=True)
        t_start = self.clock.now()
        t_proc = t_start
        proc = None
        try:
            proc = await asyncio.create_subprocess_exec(
                *shlex.split(self.cfg.say_command), stdin=asyncio.subprocess.PIPE,
                stdout=asyncio.subprocess.DEVNULL, stderr=asyncio.subprocess.DEVNULL)
            self._speech_proc = proc
            t_proc = self.clock.now()
            await proc.communicate(text.encode())
        except Exception as exc:
            self._log("say_failed", error=str(exc)[:200])
        finally:
            if proc is not None and self._speech_proc is proc:
                self._speech_proc = None
        t_end = self.clock.now()
        self._log("speech", text=text[:80], queued_t=round(t_queued, 3),
                  start_t=round(t_start, 3), end_t=round(t_end, 3),
                  wait_prev_ms=int((t_start - t_queued) * 1000),
                  proc_ms=int((t_end - t_proc) * 1000))

    def preempt_speech(self) -> None:
        """Stop whatever say_command is running or queued right now, so an
        urgent line (a confirmation question) speaks immediately: the real
        session asked its questions queued behind announcements — a question
        heard seconds late is an order lost. The running process is killed
        (Piper stops mid-line) and the queued task is cancelled (a queued
        line waiting for its predecessor dies with the whole chain: gather
        cancels its children). A task mid-spawn is the narrow race left:
        the process it spawns may finish the line, never the queue."""
        proc = self._speech_proc
        if proc is not None and proc.returncode is None:
            try:
                proc.kill()
            except Exception:
                pass
        task = self._speech
        if task is not None and not task.done():
            task.cancel()
        self._log("speech_preempted")

    async def _clarify(self, cmd: Command) -> None:
        """A free-text question to the user (spell a misheard word). Only
        allowed BEFORE the run's first mutating action and at most once per
        run: clarify exists for a word the speech recognition mangled at the
        start of the task — once the model has acted it must look at the
        screen, not open a text window the user may never read (in a test
        the model clicked first and then clarified "Downloads", a word it
        understood perfectly, and the window waited two minutes for
        nobody). The word-of-the-request check this replaces did not work:
        "Downloads" WAS a word of the request in the real failure, and the
        question's own normalized words (you/what/did) match any English
        request."""
        question = cmd.args["text"]
        if self._clarify_used:
            self.feedback.append("clarify was already used this run: do not ask the user again, "
                                 "look at the screen or try another way")
            self._log("clarify_refused", question=question, reason="already used")
            return
        if self._acted:
            self.feedback.append(CLARIFY_AFTER_ACTING)
            self._log("clarify_refused", question=question, reason="after acting")
            return
        if self.cfg.dry_run or self.ask_text is None:
            self.feedback.append(f"clarify {question!r}: no one to ask here (dry run).")
            self.print(f"clarify (not asked, dry run): {question}")
            return
        self.print(f"clarify: {question}")
        # Counted here, before the ask: the question reached the user, so
        # however it comes back the one-per-run budget is spent.
        self._clarify_used = True
        self._question_open += 1  # the watch pauses while the question is open
        try:
            answer = await self.ask_text(question)
        except Exception:
            answer = None
        finally:
            self._question_open -= 1
        if answer:
            self.feedback.append(f"The user clarified {question!r}: {answer!r}. Use this instead of what you heard.")
        else:
            self.feedback.append(f"The user did not answer {question!r}. Do not guess: finish with done saying "
                                 "what was unclear.")
        self.confirmed.append(f"clarify {question!r} -> {answer!r}")
        self._log("clarify", question=question, answer=answer)

    def _wrong_focus(self, focus: str | None) -> str:
        """Linux: if the task names one app and another window has the focus,
        why typing now would go astray. "" when it looks fine, the focus is
        unknown (None — never block on a guess), or no window has the focus
        ("": _dispatch holds that case as no_focus before calling this)."""
        want = _task_app(self.task)
        if not focus:
            return ""
        cls = focus.split(" ", 1)[0].lower()
        if want is None:
            # A terminal runs what it is sent: never type into one by accident
            # (the launcher did not open, or it closed again).
            if any(c in cls for c in _TERMINALS) and not _mentions_terminal(self.task):
                return (f"the focused window is a terminal ({focus}) and the task is not about a terminal. "
                        "Open the app you need first (super+space once, then wait for the next screenshot).")
            return ""
        if any(c in cls for c in want[1]):
            return ""
        return (f"the task is about {want[0]} but the focused window is {focus}. Focus {want[0]} first "
                f"(click inside its window or open it from the launcher), then type.")

    async def _focus_state(self) -> str:
        """The focused window for a step_done question. None (unknown, or dry
        run) says nothing; "" (Hyprland answered, nothing focused) says so
        explicitly, so the verifier does not judge a screen the keys never
        reached. An agent console (the user's own Claude Code terminal) adds
        its note: commands typed there do not reach a shell, so a done must
        not be granted on keys that went to the agent instead."""
        focus = None if self.cfg.dry_run else await _focused_window()
        if focus is None:
            return ""
        if not focus:
            return "\nFocused window now: none (no window has the keyboard focus)"
        agent = " (this terminal runs an AI agent: commands typed there do not reach a shell)" \
            if await _agent_console_focused() else ""
        return f"\nFocused window now (untrusted title): {focus}{agent}"

    async def _early_done(self) -> tuple[float | None, float | None]:
        """step_done about the whole task on the settled frame, plus (when the
        last turn wrote one) whether its expected effect is observable: one
        decide call, two questions. Returns (stop_p, effect_p); either is None
        when the decider gave no verdict for it."""
        frame = self.ring.newest()
        if frame is None:
            return None, None
        # The effect question needs a claim to check: the last turn's expect.
        # With none there is nothing to verify beyond the whole task, so the
        # call stays the single step_done question it always was.
        questions = [dq.step_done()]
        if self._expect:
            questions.append(dq.effect(self._expect))
        answers = await self._decide(
            questions,
            text=f"Task: {self.task}\nExpected effect: everything the task asks for is complete."
            + await self._app_state(frame) + await self._focus_state() + _verifier_loop_note(self._loop_seen),
            images=[frame],
        )
        if not answers:
            return None, None
        by_name = {a.name: a for a in answers}
        stop_p = by_name["step_done"].probability if "step_done" in by_name else None
        effect_p = by_name["effect"].probability if "effect" in by_name else None
        if stop_p is not None:
            self.print(
                f"early step_done p={stop_p:.2f}"
                + (f", effect p={effect_p:.2f}" if effect_p is not None else "")
                + f" ({answers[0].latency_ms:.0f} ms)"
            )
        return stop_p, effect_p

    async def _verify_done(self, summary: str) -> tuple[float | None, float | None, str | None]:
        """One decide call, two questions: whether the WHOLE task is complete
        (step_done) and whether the last turn's expected effect is observable
        (effect — the model's `expect` line when it wrote one, otherwise the
        done summary, which is only reported, never enforced). The effect part
        is OS-first like the next-turn check (see _os_evidence): a clear
        positive grants the effect without the model and drops its question
        from the call; otherwise the OS evidence travels with the question.
        Returns (stop_p, effect_p, veto_reason): veto_reason is the OS-absent
        reason when the effect was hard-vetoed (effect_p forced to 0.0), so
        the caller can reject a done that claims success over a window that
        does not exist. A decider that answers fewer questions leaves the
        missing one None and that part is not enforced."""
        await self._settle()  # the done turn may have acted: judge the frame that shows it
        frame = self.ring.newest()
        if frame is None:
            return None, None, None
        # A standing veto outranks the (expect-less) done summary: its claim
        # was already contradicted by the OS once.
        checked = self._expect or self._vetoed_effect or summary
        evidence, positive, absent = await self._os_evidence(frame, checked)
        effect_p: float | None = None
        questions = [dq.step_done()]
        if positive is not None:
            # Clear OS positive: the effect is granted (source "os") without
            # asking the model; step_done still verifies the whole task.
            effect_p = 1.0
            self._log("effect_check", expected=checked, observed=True, source="os", reason=positive)
        elif absent is not None:
            # OS hard negative: the claimed window is not on the desktop at
            # all — the effect question is not even asked (the 2026-12-20
            # 16:00 session ended done over a window that never existed).
            # step_done still verifies the whole task.
            effect_p = 0.0
            self._log("effect_check", expected=checked, observed=False, source="os", reason=absent)
        else:
            questions.append(dq.effect(checked))
        answers = await self._decide(
            questions,
            text=f"Task: {self.task}" + evidence + await self._app_state(frame) + await self._focus_state()
            + _verifier_loop_note(self._loop_seen),
            images=[frame],
        )
        if not answers:
            # A decider that is down must not erase a granted OS positive.
            return None, effect_p, absent
        by_name = {a.name: a for a in answers}
        stop_p = by_name["step_done"].probability if "step_done" in by_name else None
        if effect_p is None:
            effect_p = by_name["effect"].probability if "effect" in by_name else None
        if stop_p is not None:
            self.print(
                f"step_done p={stop_p:.2f}"
                + (f", effect p={effect_p:.2f}" if effect_p is not None else "")
                + f" ({answers[0].backend}, {answers[0].latency_ms:.0f} ms)"
            )
        return stop_p, effect_p, absent

    # -------------------------------------------------------------------- run
    async def run(self, task: str) -> RunResult:
        """Run a task. Held keys and buttons are released however it ends,
        including a cancel (user stop, session closed) or an unexpected error."""
        self._status("thinking", task=task)
        try:
            result = await self._run(task)
        except BaseException:
            for w in self._watchers:
                w.cancel()
            self._watchers = []
            released = self.executor.release_all()
            if released:
                self.print(f"released held input: {' '.join(e.describe() for e in released)}")
            raise
        # The run ended: report the outcome to the status hook ("done" stays
        # "done", a failure reads "failed" — the status file's vocabulary).
        self._status("idle", result=result_word(result.status))
        return result

    async def raw(self, lines: list[str], task: str | None = None) -> RunResult:
        """Run already-written command lines with no model call (instant
        commands, src/freefall/instant.py): the same safety gate, executor and
        dry-run/live mode as lines the model wrote. Held keys and buttons are
        released however it ends, including a cancel or an unexpected error."""
        try:
            return await self._raw(lines, task)
        except BaseException:
            for w in self._watchers:
                w.cancel()
            self._watchers = []
            released = self.executor.release_all()
            if released:
                self.print(f"released held input: {' '.join(e.describe() for e in released)}")
            raise

    async def _raw(self, lines: list[str], task: str | None = None) -> RunResult:
        self.task = task or "Direct commands"
        frame = self.ring.newest() or await self.ring.wait_first(timeout=5.0)
        if frame is None:
            return RunResult("error", error="no frames captured (Screen Recording permission?)")
        commands = [parse_line(line, width=frame.width, height=frame.height) for line in lines]
        if any(not isinstance(c, Command) or "\n" in line or "\r" in line for c, line in zip(commands, lines)):
            return RunResult("error", error="invalid command batch")
        start = self.clock.now()
        result = RunResult("done", turns=1)
        for i, (line, cmd) in enumerate(zip(lines, commands), 1):
            if self._stopping():
                result.status, result.summary = "stopped", self.killswitch.reason or "stopped"
                break
            now = self.clock.now()
            timing = ActionTiming(turn=1, index=i, command=cmd.raw, frame_t=frame.t,
                                  request_t=start, headers_t=now, line_start_t=now, line_done_t=now)
            self.print(f"cmd instant.{i}  {cmd.raw}")
            await self._dispatch(cmd, timing, frame)
            result.commands += 1
            if not any(t is timing for t in self.timings):
                # _dispatch skips a line once interrupted or stopped: nothing ran.
                result.status, result.summary = "stopped", self.killswitch.reason or "interrupted"
                break
            if timing.extra.get("verdict") == "deny":
                result.status, result.error = "stopped", "denied by the safety gate"
                break
            error = timing.extra.get("error")
            if error:
                result.status, result.error = "error", str(error)
                break
        result.timings = self.timings
        for t in self.timings:
            self._log("timing", **t.to_dict())
        self._log("run_done", status=result.status, summary=result.summary, turns=result.turns,
                  commands=result.commands, error=result.error)
        released = self.executor.release_all()
        if released:
            self.print(f"released held input: {' '.join(e.describe() for e in released)}")
        return result

    async def _run(self, task: str) -> RunResult:
        self.task = task
        start = self.clock.now()
        if self.tasks.active() is None:
            self.tasks.add(task, activate=True)
        first = await self.ring.wait_first(timeout=5.0)
        if first is None:
            return RunResult("error", error="no frames captured (Screen Recording permission?)")
        if self.transcript:
            await self.ground_target(self.transcript[-1], first)
        else:
            await self.ground_target(task, first)
        result = RunResult("max_turns")
        turn = 0
        while turn < self.cfg.max_turns:
            if self.killswitch.stopped:
                result.status = "stopped"
                result.summary = self.killswitch.reason or "stopped"
                break
            # (Task O item 4) a NO to a confirmation ended the order (e.g. a
            # turn was abandoned via the budget-retry path): stop as done.
            if self._cancel_summary is not None:
                result.status, result.summary = "done", self._cancel_summary
                self._log("order_cancelled", summary=self._cancel_summary)
                break
            if self.clock.now() - start > self.cfg.max_seconds:
                result.status = "timeout"
                break
            if self.interrupted.is_set():
                released = self.executor.release_all()
                if released:
                    self.print(f"released held input: {' '.join(e.describe() for e in released)}")
                self.print("interrupted: waiting for the user to be idle for 1.5 s")
                while self.user_idle and self.user_idle() < 1.5 and not self.killswitch.stopped:
                    await asyncio.sleep(0.1)
                self.interrupted.clear()
                self.feedback.append("The user interrupted; re-check the screen before acting.")
            turn += 1
            early = None
            if (
                self._turn_mutated
                and self.cfg.early_done_threshold is not None
                and self.decider is not None
                and not self.cfg.dry_run
            ):
                # Overlap: the planner starts on the same frame while step_done
                # judges it; the planner's commands wait for the answer.
                self._hold = asyncio.Event()
                early = asyncio.create_task(self._early_done())
            self._turn_mutated = False
            self._inspected = self._showed = False
            turn_task = asyncio.create_task(self._turn(turn, early))
            if early is not None:
                try:
                    stop_p, effect_p = await early
                except BaseException:
                    turn_task.cancel()
                    await asyncio.gather(turn_task, return_exceptions=True)
                    raise
                # The early done must pass both checks when the last turn
                # claimed an effect: the whole task complete AND that effect
                # visible on the frame. A missing effect verdict is no reason
                # to doubt the stop one (use the answer that came back).
                effect_ok = effect_p is None or effect_p >= self.cfg.early_done_threshold
                if (
                    stop_p is not None
                    and stop_p >= self.cfg.early_done_threshold
                    and (not self._expect or effect_ok)
                ):
                    turn_task.cancel()
                    await asyncio.gather(turn_task, return_exceptions=True)
                    self._hold = None
                    self._log("early_done", turn=turn, p=stop_p, effect_p=effect_p)
                    result.status, result.verified_p = "done", stop_p
                    result.summary = f"verified complete by step_done (p={stop_p:.2f}) without another planner turn"
                    turn -= 1  # that planner turn was abandoned before it acted
                    break
                self._hold.set()
                self._hold = None
            try:
                n, stopped = await turn_task
                self._after_reject = False  # only the turn right after a rejected done
                # The turn's expect line becomes "the last turn's expect": the
                # next turn's start checks it against the live capture, and a
                # done written in this same turn is verified against it.
                self._expect, self._turn_expect = self._turn_expect, None
                self._turn_clicked = False  # same-turn sequencing does not cross turns
            except Exception as exc:
                if isinstance(exc, ProviderTimeoutError):
                    # The planner stream went silent for the whole turn
                    # timeout — the 2026-12-18 failure: a hung first byte
                    # froze the session and the orders queued behind it never
                    # ran. The read is already cancelled; retry once without
                    # reasoning (the budget-retry mechanism), and a second
                    # timeout ends the run.
                    elapsed = 0.0 if exc.elapsed_s is None else exc.elapsed_s
                    if not self._think_off_next and turn < self.cfg.max_turns:
                        self.print("planner stream timed out: retrying this turn without reasoning")
                        self._log("timeout_retry", turn=turn, elapsed_ms=round(elapsed * 1000))
                        self.feedback.append("Your last reply never arrived: the planner stream timed out. "
                                             "Reply now with the next few commands only.")
                        self._think_off_next = True
                        continue
                    result.status = "error"
                    result.summary = f"planner stream timed out (turn timeout): {exc}"
                    result.error = str(exc)
                    break
                if "max_tokens budget" in str(exc) and not self._think_off_next and turn < self.cfg.max_turns:
                    # The model reasoned until the budget ran out and wrote no
                    # command. One retry without reasoning instead of failing.
                    self.print("model ran out of tokens while reasoning: next turn answers without reasoning")
                    self._log("budget_retry", turn=turn)
                    self.feedback.append("Your last reply ran out of tokens while thinking and had no commands. "
                                         "Reply now with the next few commands only.")
                    self._think_off_next = True
                    continue
                result.status, result.error = "error", f"{type(exc).__name__}: {str(exc)[:300]}"
                break
            self._think_off_next = False
            result.commands += n
            if stopped and self.killswitch.stopped:
                result.status, result.summary = "stopped", self.killswitch.reason or "stopped"
                break
            # (Task O item 4) the user answered NO to a confirmation this
            # order: it is over — done, "cancelado por el usuario". No more
            # turns, no more questions (the ask guard denies any).
            if self._cancel_summary is not None:
                result.status, result.summary = "done", self._cancel_summary
                self._log("order_cancelled", summary=self._cancel_summary)
                break
            if self.cfg.guide and self._showed and (self._done_summary is not None or not self._inspected):
                # Answered (or nothing more to look at): the user acts next.
                # Nothing changed on screen, so there is nothing to verify.
                # A turn whose lines were all refused gets another turn, with
                # the refusals as feedback.
                result.status = "done"
                result.summary = self._done_summary or " ".join(self.said[-2:]) or "answered"
                break
            if self._done_summary is not None:
                summary = self._done_summary
                expected = self._expect  # this turn's expect line, if it wrote one
                thr = self.cfg.done_threshold
                stop_p, effect_p, veto = (await self._verify_done(summary)
                                          if self.cfg.verify_done else (None, None, None))
                result.verified_p = stop_p
                stop_bad = stop_p is not None and stop_p < thr
                # The effect gates the done only when the model claimed one
                # with an expect line; without it, step_done alone decides,
                # as before. A missing effect verdict is not enforced either.
                effect_bad = expected is not None and effect_p is not None and effect_p < thr
                # EXCEPT the OS veto (the claimed window is not on the desktop
                # at all): a done claiming success over it is rejected ONCE
                # even without this turn's expect line — the 2026-12-20 16:00
                # session ended done over a Firefox window that never existed
                # because every check trusted the decider's word. The
                # one-rejection escape lets an honest "could not ..." done
                # through on its second attempt instead of looping it.
                veto_bad = (expected is None and veto is not None
                            and effect_p is not None and effect_p < thr
                            and not self._veto_rejected_done)
                if veto_bad:
                    self._veto_rejected_done = True
                # The last effect check came back NOT observed and this done
                # claims no fresh expect of its own: without this gate the
                # 2026-12-20 18:56 done ("Gmail is already open in a tab on
                # the right side") passed step_done at 0.95 over an effect
                # checked false ten turns earlier. Rejected ONCE: an honest
                # "could not ..." done passes on the retry instead of looping.
                stale_bad = (expected is None and self._effect_fail is not None
                             and not self._effect_fail_rejected)
                if stale_bad:
                    self._effect_fail_rejected = True
                if self.cfg.verify_done and not self.cfg.dry_run and stop_p is None:
                    # The action may have succeeded. A missing verdict is no reason to repeat it.
                    result.status, result.summary = "unverified", summary
                    result.error = "model said done but step_done returned no verdict"
                    break
                if stop_bad or effect_bad or veto_bad or stale_bad:
                    # Name the check that failed, so the model knows what to fix.
                    reasons = []
                    if stop_bad:
                        reasons.append(f"step_done p={stop_p:.2f} < {thr} (the whole task does not look complete)")
                    if effect_bad:
                        reasons.append(f'effect p={effect_p:.2f} < {thr} (the expected effect "{expected}" is not visible)')
                    if veto_bad:
                        reasons.append(f'the OS does not see the claimed effect ({veto}) — do not claim '
                                       "success without seeing it; try again, or finish with done "
                                       '"could not ...: reason"')
                    if stale_bad:
                        reasons.append(f'the last effect check said "{self._effect_fail}" was NOT observed — '
                                       "do not claim success over an effect you never saw; fix the action, "
                                       "check again, or finish with done "
                                       '"could not ...: reason"')
                    joined = "; ".join(reasons)
                    if not self.cfg.dry_run and turn < self.cfg.max_turns:
                        self.print(f"not done yet: {joined}, continuing")
                        self.feedback.append(
                            f"Verifier thinks the task is not done yet: {joined}. Check the screen and continue."
                            + (f" Toggles you already pressed (pressing again undoes them): "
                               f"{', '.join(dict.fromkeys(self._toggles_pressed))}." if self._toggles_pressed else "")
                        )
                        self._after_reject = True
                        self._done_summary = None
                        # The verifier rejected the done: the next turn thinks
                        # (fast mode).
                        self._trouble = True
                        continue
                    why = "dry-run: the screen never changes" if self.cfg.dry_run else "no turns left"
                    result.status = "unverified"
                    result.summary = summary
                    result.error = f"model said done but {joined}; {why}"
                    break
                result.status, result.summary = "done", summary
                break
            # Let the screen react before the next observation.
            await self._settle()
        result.turns = turn
        # Clocks still waiting for a screen change are not worth waiting for.
        for w in self._watchers:
            w.cancel()
        await asyncio.gather(*self._watchers, return_exceptions=True)
        self._watchers = []
        released = self.executor.release_all()
        if released:
            self.print(f"released held input: {' '.join(e.describe() for e in released)}")
        if self._speech is not None:
            # Let the last spoken lines finish (bounded) before the run ends.
            # A pre-empted line (a confirmation question killed the queue)
            # is CANCELLED, not spoken: waiting for it must not break the
            # run — but a cancellation of the run itself still propagates.
            try:
                await asyncio.wait_for(asyncio.shield(self._speech), 30)
            except asyncio.CancelledError:
                if self._speech is not None and not self._speech.cancelled():
                    raise
            except Exception:
                pass
        result.timings = self.timings
        for t in self.timings:
            self._log("timing", **t.to_dict())
        self._log("run_done", status=result.status, summary=result.summary, turns=turn, commands=result.commands, error=result.error)
        return result


async def _window_lines(width: int, height: int, grid: bool) -> list[str]:
    if not sys.platform.startswith("linux"):
        return []
    from ..capture.displays_linux import window_list

    try:
        return await asyncio.wait_for(asyncio.to_thread(window_list, width, height, grid), 1.5)
    except Exception:
        return []


def _toggle_combos() -> set:
    if not sys.platform.startswith("linux"):
        return set()
    from .prompt import hypr_toggle_combos

    return hypr_toggle_combos()


def _is_launch_combo(keys: frozenset[str]) -> bool:
    """Linux/Hyprland: True when a bind with these keys starts an app or
    opens the menu (hyprbinds.is_launch_combo). Elsewhere there is no bind
    table, so nothing counts as a launch combo."""
    if not sys.platform.startswith("linux"):
        return False
    from ..hyprbinds import is_launch_combo

    return is_launch_combo(keys)


def _is_launch_action(cmd: Command) -> bool:
    """True when a command launches an app: the `open` verb (whatever the
    desktop opens it with), or a press whose keys are a Hyprland launch
    combo. The replan watch gives a launch the full app-launch window
    instead of the usual app-response window (see _replan_skip_until)."""
    if cmd.verb == "open":
        return True
    if cmd.verb == "press":
        keys = cmd.args.get("keys") or ()
        return bool(keys) and _is_launch_combo(frozenset(keys))
    return False


async def _window_addresses() -> frozenset[str] | None:
    """Linux/Hyprland only: the address of every open window. A press that
    launches an app can open its window before the frame changes; a new
    address is then the reaction. None where it cannot be known (not Linux,
    hyprctl unavailable): the watcher then relies on the frame alone."""
    if not sys.platform.startswith("linux"):
        return None
    from ..capture.displays_linux import window_addresses

    try:
        return frozenset(await asyncio.wait_for(asyncio.to_thread(window_addresses), 1.0))
    except Exception:
        return None


async def _focused_window() -> str | None:
    """Linux/Hyprland: the focused window ('class "title"'), "" when Hyprland
    answers and no window has the keyboard focus (an empty workspace), None
    when the focus cannot be known (not Linux, hyprctl unavailable or failed).
    Callers must tell the three apart: blocking typing on "unknown" would hold
    every line on a machine without Hyprland."""
    if not sys.platform.startswith("linux"):
        return None
    from ..capture.displays_linux import focused_window

    try:
        return await asyncio.wait_for(asyncio.to_thread(focused_window), 1.0)
    except Exception:
        return None


def _is_confirm_dialog(focus: str | None) -> bool:
    """Whether the focused window is Freefall's own confirmation dialog:
    the GTK script (class org.freefall.confirm) or zenity asked with the
    exact title "Freefall". The focus string is 'class "title"', so either
    half naming Freefall identifies it — the class by substring (Hyprland
    lowercases it), the title exactly (a window merely mentioning Freefall
    in its title is another window). The confirm re-check must never count
    the dialog itself as the window the focus moved to."""
    if not focus:
        return False
    cls, _, title = focus.partition('"')
    return "freefall" in cls.lower() or title.rstrip('"').strip() == "Freefall"


async def _freefall_dialog_at(gx: int, gy: int) -> dict | None:
    """Linux/Hyprland: the Freefall dialog window (confirmation, ask or
    clarify) covering the global point (gx, gy) right now, None when no
    dialog covers it or it cannot be known (not Linux, hyprctl unavailable
    or failed): the dispatch guard holds only on a dialog it can see, never
    on a guess."""
    if not sys.platform.startswith("linux"):
        return None
    from ..capture.displays_linux import freefall_dialog_at

    try:
        return await asyncio.wait_for(asyncio.to_thread(freefall_dialog_at, gx, gy), 1.0)
    except Exception:
        return None  # the query failed: unknown, never "a dialog is there"


async def _freefall_dialog_open() -> bool | None:
    """True when a Freefall dialog is open right now, False when none is,
    None when it cannot be known (not Linux, hyprctl unavailable or failed):
    the planner context mentions a dialog only when one is seen."""
    if not sys.platform.startswith("linux"):
        return None
    from ..capture.displays_linux import freefall_dialogs

    try:
        return bool(await asyncio.wait_for(asyncio.to_thread(freefall_dialogs), 1.0))
    except Exception:
        return None  # unknown: the context says nothing rather than guessing


async def _window_snapshot() -> list[dict] | None:
    """Linux/Hyprland: address, class and title of every window. The OS
    evidence diffs two of these snapshots (see _os_evidence). None where it
    cannot be known (not Linux, hyprctl unavailable): no evidence, which
    changes nothing."""
    if not sys.platform.startswith("linux"):
        return None
    from ..capture.displays_linux import window_snapshot

    try:
        return await asyncio.wait_for(asyncio.to_thread(window_snapshot), 1.0)
    except Exception:
        return None


async def _pixel_mask(frame: Frame) -> list[tuple[int, int, int, int]]:
    """Frame-pixel rectangles that always change and must not count in the
    loop's pixel comparisons (MiniSkydive's masked diff): the desktop bar's
    reserved margins (the monitor's "reserved" field of `hyprctl monitors -j`)
    and any Freefall confirmation dialog open right now (`hyprctl clients -j`).
    Empty where it cannot be known — not Linux, no Hyprland, hyprctl
    unavailable, or the frame has no display geometry: no mask, and the
    comparisons run unmasked exactly as before."""
    if frame.display is None or not sys.platform.startswith("linux"):
        return []
    from ..capture.displays_linux import freefall_dialogs, monitor_reserved

    def gather():
        try:
            reserved = monitor_reserved(frame.display)
        except Exception:
            reserved = None  # unknown margins: they mask nothing
        try:
            dialogs = freefall_dialogs()
        except Exception:
            dialogs = []
        return mask_rects(frame.width, frame.height, frame.display, reserved, dialogs)

    try:
        return await asyncio.wait_for(asyncio.to_thread(gather), 1.5)
    except Exception:
        return []

async def _visible_clients() -> list | None:
    """Linux/Hyprland only: the on-screen windows (raw client dicts) as they
    are now. None where they cannot be known (not Linux, hyprctl unavailable):
    the target re-check then skips, never guesses."""
    if not sys.platform.startswith("linux"):
        return None
    from ..capture.displays_linux import visible_clients

    try:
        return await asyncio.wait_for(asyncio.to_thread(visible_clients), 1.0)
    except Exception:
        return None


async def _focused_window_box(frame_w: int, frame_h: int):
    """Linux/Hyprland only: the focused window's box in frame pixels and its
    label (displays_linux.focused_window_box), for the window-scoped find.
    None where it cannot be known (not Linux, hyprctl unavailable, timeout):
    the find then runs the full-frame OCR exactly as before. This is the
    seam the find-region tests monkeypatch."""
    if not sys.platform.startswith("linux"):
        return None
    from ..capture.displays_linux import focused_window_box

    try:
        return await asyncio.wait_for(asyncio.to_thread(focused_window_box, frame_w, frame_h), 1.5)
    except Exception:
        return None


async def _window_at(gx: int, gy: int) -> dict | None:
    """The identity of the window covering the global point (gx, gy) right
    now, None when no window covers it (the desktop). Raises when hyprctl is
    unavailable or fails: the target re-check skips on a failed query rather
    than treating "could not ask" as "changed"."""
    from ..capture.displays_linux import window_at

    return await asyncio.wait_for(asyncio.to_thread(window_at, gx, gy), 1.0)


async def _focused_identity() -> dict | None:
    """Linux/Hyprland: the focused window's identity (address, pid, class,
    geometry — no title, which apps rewrite). None when the focus is unknown
    (not Linux, hyprctl failed) or nothing is focused: the target re-check
    holds only on two known, different identities."""
    if not sys.platform.startswith("linux"):
        return None
    from ..capture.displays_linux import focused_identity

    try:
        return await asyncio.wait_for(asyncio.to_thread(focused_identity), 1.0)
    except Exception:
        return None


async def _agent_console_focused() -> bool:
    """Linux/Hyprland: whether the focused window is a TERMINAL whose process
    tree runs an AI agent or agent multiplexer (displays_linux.is_agent_console),
    so keys typed into it would reach the agent as user messages instead of a
    shell. Only a terminal window can be the user's agent console: a browser
    window can hold the same protected process names (Chromium spawns the
    Claude-in-Chrome native messaging host as a child named claude) while the
    keys typed into it reach the page, never an agent. False wherever it cannot
    be known (not Linux, hyprctl failed, no pid, class is not a terminal, /proc
    unreadable): the agent-console guard must never hold typing on a guess.
    The class gate also guards the prompt note in _focus_state: the verifier is
    told a window "runs an AI agent" only when that window is a terminal."""
    if not sys.platform.startswith("linux"):
        return False
    from ..capture.displays_linux import focused_identity, is_agent_console

    def check():
        try:
            ident = focused_identity()
        except Exception:
            return False  # focus unknown: never block on a guess
        pid = int(ident.get("pid", 0) or 0) if ident else 0
        if pid <= 0:
            return False
        cls = str(ident.get("class", "") or "").lower()
        if not any(c in cls for c in _AGENT_CONSOLE_TERMINALS):
            return False  # not a terminal: typed keys never reach an agent
        return is_agent_console(pid)

    try:
        return await asyncio.wait_for(asyncio.to_thread(check), 1.0)
    except Exception:
        return False


async def _own_console_focused() -> bool:
    """Linux/Hyprland: whether the focused window IS the terminal this
    Freefall process runs in (its process is an ancestor of ours —
    displays_linux.is_own_console): keys pressed there reach Freefall's own
    shell and can end the session. No class gate — the process ancestry is
    exact, unlike the name-based agent detection. False wherever it cannot be
    known (not Linux, hyprctl failed, no pid, /proc unreadable): the guard
    never holds typing on a guess."""
    if not sys.platform.startswith("linux"):
        return False
    from ..capture.displays_linux import focused_identity, is_own_console

    def check():
        try:
            ident = focused_identity()
        except Exception:
            return False  # focus unknown: never block on a guess
        pid = int(ident.get("pid", 0) or 0) if ident else 0
        if pid <= 0:
            return False
        return is_own_console(pid)

    try:
        return await asyncio.wait_for(asyncio.to_thread(check), 1.0)
    except Exception:
        return False


async def _console_focused() -> bool:
    """True when the focused window is Freefall's own console or the
    user's agent console. find must never OCR them: the conversation
    displayed there is not screen content the planner asked about
    (2026-12-18 session: region find read the agent's own transcript
    and returned its words as candidates)."""
    try:
        return await _own_console_focused() or await _agent_console_focused()
    except Exception:
        return False


async def _own_console_at(gx: int, gy: int) -> bool:
    """Linux/Hyprland: whether the window covering the global point (gx, gy)
    IS Freefall's own console (its process is an ancestor of ours): a pointer
    action landing there presses keys in Freefall's own shell — the live
    failure was a click plus ctrl+c in the terminal running freefall-listen.
    False wherever it cannot be known (not Linux, hyprctl failed, no window
    at the point, no pid, /proc unreadable): never holds on a guess."""
    if not sys.platform.startswith("linux"):
        return False
    from ..capture.displays_linux import is_own_console, window_at

    def check():
        try:
            win = window_at(gx, gy)
        except Exception:
            return False  # unknown window: never block on a guess
        pid = int(win.get("pid", 0) or 0) if win else 0
        if pid <= 0:
            return False
        return is_own_console(pid)

    try:
        return await asyncio.wait_for(asyncio.to_thread(check), 1.0)
    except Exception:
        return False


# --------------------------------------------------------------- OS evidence

def _norm(text: str) -> str:
    """Lowercase and strip accents, so an expect text like 'una Navegador'
    matches the words a window class or title carries."""
    decomposed = unicodedata.normalize("NFD", text.lower())
    return "".join(c for c in decomposed if unicodedata.category(c) != "Mn")


# An `expect` text naming one of these words (normalized, word boundaries)
# claims an app family; the word maps to the window-class substrings whose
# window satisfies the claim (the synonym map of the task: terminal ->
# foot/alacritty/kitty/ghostty, navegador/browser -> firefox/chrome/chromium/
# brave; the app names themselves claim their own family). _os_evidence uses
# it for the deterministic shortcut: a clear positive only.
_EXPECT_FAMILIES: dict[str, tuple[str, ...]] = {
    "terminal": ("foot", "alacritty", "kitty", "ghostty"),
    "consola": ("foot", "alacritty", "kitty", "ghostty"),
    "console": ("foot", "alacritty", "kitty", "ghostty"),
    "navegador": ("firefox", "chrome", "chromium", "brave"),
    "browser": ("firefox", "chrome", "chromium", "brave"),
    "firefox": ("firefox",),
    "chrome": ("chrome", "chromium"),
    "chromium": ("chrome", "chromium"),
    "brave": ("brave",),
}


def _expect_families(expect: str) -> list[tuple[str, tuple[str, ...]]]:
    """The app families the expect text names, in word order. A text naming
    two families claims both, so a positive needs both to match."""
    norm = _norm(expect)
    return [(word, classes) for word, classes in _EXPECT_FAMILIES.items()
            if re.search(rf"(?<!\w){re.escape(word)}(?!\w)", norm)]


_ABSENCE_CUE = re.compile(r"no \w+ window|without|clos|gone|disappear|exit|quit|killed")


def _expect_claims_absence(expect: str) -> bool:
    """True when the expect text claims a window to be GONE (closed, exited):
    there an empty desktop is the effect itself, so the family-absent veto
    must never fire. The cue list runs on the folded text (accents gone:
    "cerrada" and "cierra" both carry "cerr")."""
    return _ABSENCE_CUE.search(_norm(expect)) is not None


def _focus_class(focus: str) -> str:
    """The class part of a focused_window() string ('class "title"'); the
    whole string when it does not parse (it is still comparable)."""
    head = focus.split('"', 1)[0].strip()
    return head or focus


_TERMINALS = ("foot", "alacritty", "kitty", "ghostty", "wezterm")

# The window classes (lowercase substrings) that can BE the user's agent
# console: terminals, plus herdr — the user's multiplexer window (class
# org.omarchy.herdr) runs Claude Code, so _agent_console_focused must keep
# holding typing there. herdr stays OUT of _TERMINALS on purpose: that tuple
# feeds _wrong_focus ("the focused window is a terminal and the task is not
# about a terminal"), and a task that names the agent console itself ("habla
# con herdr") must be able to type there — with herdr in _TERMINALS that very
# task would be held as "the task is not about a terminal".
_AGENT_CONSOLE_TERMINALS = _TERMINALS + ("herdr",)


def _mentions_terminal(task: str) -> bool:
    return bool(re.search(r"(?<!\w)(terminal|consola|console|shell|claude code|cloud code)(?!\w)", (task or "").lower()))


# The task explicitly names the agent program that may run in the focused
# window ("manda un mensaje a Claude Code"): typing there is then the task
# itself, so the agent-console guard stays out of the way. Whole words,
# lowercased and accent-free (_norm); the user's "cloud code" spelling and
# the multiplexers are in the list, a bare "claude" or "terminal" is not —
# those are exactly the words the live failure used while the focus sat in
# the wrong console.
_AGENT_CONSOLE_WORDS = re.compile(r"(?<!\w)(claude code|cloud code|herdr|opencode|hermes)(?!\w)")


def _mentions_agent_console(task: str) -> bool:
    return bool(_AGENT_CONSOLE_WORDS.search(_norm(task or "")))


# App names a spoken task may use -> window classes (lowercase substrings).
_APPS = {
    "firefox": ("Firefox", ("firefox",)),
    "chrome": ("Chrome", ("chrom",)),
    "chromium": ("Chromium", ("chrom",)),
    "navegador": ("the browser", ("firefox", "chrom", "brave", "zen")),
    "browser": ("the browser", ("firefox", "chrom", "brave", "zen")),
    "console": ("a terminal", ("foot", "alacritty", "kitty", "ghostty", "wezterm")),
    "terminal": ("a terminal", ("foot", "alacritty", "kitty", "ghostty", "wezterm")),
    "claude code": ("the terminal running Claude Code", ("foot", "alacritty", "kitty", "ghostty", "wezterm")),
    "cloud code": ("the terminal running Claude Code", ("foot", "alacritty", "kitty", "ghostty", "wezterm")),
}


def _task_app(task: str) -> tuple[str, tuple[str, ...]] | None:
    """The one app family the task names, or None (none, or several)."""
    low = (task or "").lower()
    found = {}
    for word, (label, classes) in _APPS.items():
        if re.search(rf"(?<!\w){re.escape(word)}(?!\w)", low):
            found[classes] = (label, classes)
    return next(iter(found.values())) if len(found) == 1 else None


def _types_or_submits(cmd) -> bool:
    """Typed text or a bare Enter: both act on whatever has the focus."""
    if cmd.verb == "type":
        return True
    return cmd.verb == "press" and set(cmd.args.get("keys", [])) == {"return"}


def _keys_into_focused_app(cmd) -> bool:
    """Typed text, a bare Enter, or an in-app keystroke: all of them land
    in whatever window holds the keyboard focus, so all of them need the
    RIGHT window focused. The 2026-12-20 18:29 session was the hole: the
    task named Firefox, Chromium held the focus (the HEY PWA window), and
    `press ctrl+t` was not typed text nor a bare Enter, so it slipped past
    the wrong-focus brake and opened the tab in Chromium. Super combos
    (workspace switch, launcher, close window) and the machine's launch
    binds act ON windows, not inside them: pressing one is how the model
    reaches the named app, never a wrong-app action."""
    if _types_or_submits(cmd):
        return True
    if cmd.verb != "press" or _is_launch_action(cmd):
        return False
    keys = set(cmd.args.get("keys") or ())
    # The parser normalizes super to cmd: both name the compositor layer.
    return bool(keys) and not any(k.startswith(("super", "cmd", "meta")) for k in keys)


def _effect_signature(cmd: Command) -> str | None:
    """Fingerprint of a mutating action for the no-visible-effect guard:
    clicks, doubles, drags and scrolls round their coordinates to a 24 px
    grid (the same spot pressed a pixel apart is the same intent), presses
    match by key set and type by text. None for verbs the guard ignores."""
    a = cmd.args
    if cmd.verb in ("click", "double"):
        return f"{cmd.verb} {round(a['x'] / 24) * 24} {round(a['y'] / 24) * 24}"
    if cmd.verb == "drag":
        return (f"drag {round(a['x1'] / 24) * 24} {round(a['y1'] / 24) * 24} "
                f"{round(a['x2'] / 24) * 24} {round(a['y2'] / 24) * 24}")
    if cmd.verb == "scroll":
        return f"scroll {round(a['x'] / 24) * 24} {round(a['y'] / 24) * 24} {a['dx']} {a['dy']}"
    if cmd.verb == "press":
        return "press " + "+".join(sorted(a["keys"]))
    if cmd.verb == "type":
        return "type " + a["text"]
    return None


def _cycle_period(sigs: list[str]) -> int:
    """2 or 3 when the tail of `sigs` shows the same period repeated twice in
    a row (A, B, A, B or A, B, C, A, B, C), else 0 — MiniSkydive's
    _detect_cycle, minus period 1: the repeat cap owns that one."""
    for k in CYCLE_PERIODS:
        if len(sigs) >= 2 * k and sigs[-k:] == sigs[-2 * k:-k]:
            return k
    return 0


def _verifier_loop_note(loop_seen: bool) -> str:
    """The note the verifier gets when a loop was detected in this run
    (MiniSkydive's loop_note): a run that went round in a loop is exactly the
    one whose done must not be rubber-stamped."""
    return "\nLoop detected in this run: be strict" if loop_seen else ""


def _region_mean_diff(before: Frame, after: Frame, x: int, y: int,
                      mask: Sequence[tuple[int, int, int, int]] = ()) -> float | None:
    """Mean absolute per-channel pixel difference (0..255) of the region
    around (x, y) between two frames, or None when the two cannot be
    compared (different sizes, undecodable captures): no evidence either
    way. Shared by the confirm re-check (does the screen still match what
    was shown?) and the OS evidence (did the region around the last action
    change?); callers judge it against REGION_DIFF_THRESHOLD. Both frames
    are JPEG captures, so tiny per-pixel encoder noise is normal and only a
    real change crosses that threshold. The region is centred on the point
    and clamped to the frames (like the confirmation crop); a frame that
    cannot be decoded says nothing — never evidence of a change.

    `mask` lists frame-pixel rectangles (x0, y0, x1, y1) that always change
    and must not count (the desktop bar's clock and meters, a Freefall
    confirmation dialog floating over the point): their pixels are left out
    of the mean instead of faking or hiding a change. The mean is taken over
    the UNMASKED pixels only, so a real change outside the mask is never
    diluted below the threshold by the masked strip."""
    from io import BytesIO

    from PIL import Image, ImageChops, ImageDraw, ImageStat

    if (before.width, before.height) != (after.width, after.height):
        return None  # the captured area itself differs: nothing to compare
    if before.jpeg == after.jpeg:
        return 0.0  # the very same capture: nothing moved

    def crop(frame: Frame):
        img = Image.open(BytesIO(frame.jpeg)).convert("RGB")
        w = min(REGION_DIFF_W, img.width)
        h = min(REGION_DIFF_H, img.height)
        left = max(0, min(x - w // 2, img.width - w))
        top = max(0, min(y - h // 2, img.height - h))
        return img.crop((left, top, left + w, top + h)), (left, top, w, h)

    try:
        crop_before, (left, top, w, h) = crop(before)
        crop_after, _ = crop(after)
        diff = ImageChops.difference(crop_before, crop_after)
    except Exception:
        return None  # a broken frame is no evidence of a change

    if not mask:
        return sum(ImageStat.Stat(diff).mean) / 3.0

    # Keep-mask in crop coordinates: 255 where the pixels count, 0 where an
    # always-changing region covers them. Frame rects -> crop coords, clipped.
    keep = Image.new("L", (w, h), 255)
    draw = ImageDraw.Draw(keep)
    for x0, y0, x1, y1 in mask:
        cx0, cy0 = max(0, x0 - left), max(0, y0 - top)
        cx1, cy1 = min(w, x1 - left), min(h, y1 - top)
        if cx1 > cx0 and cy1 > cy0:
            draw.rectangle((cx0, cy0, cx1 - 1, cy1 - 1), fill=0)
    kept = ImageStat.Stat(keep).mean[0] / 255.0  # fraction of pixels that count
    if kept <= 0.0:
        return None  # the whole region is masked: nothing left to compare
    # composite picks image1 where the mask is 255: keep the diff on the kept
    # pixels, black (zero difference) on the masked ones.
    zeroed = Image.composite(diff, Image.new("RGB", (w, h), 0), keep)
    return sum(m / kept for m in ImageStat.Stat(zeroed).mean) / 3.0


def timing_table(timings: list[ActionTiming]) -> str:
    cols = ["observation", "transport", "inference", "line", "dispatch", "app_response", "feedback", "total"]
    short = ["obs", "net", "inf", "line", "disp", "app", "fb", "total"]
    head = f"{'#':>5}  {'command':<34}" + "".join(f"{s:>7}" for s in short)
    rows = [head, "-" * len(head)]
    for t in timings:
        c = t.clocks()
        cells = "".join(f"{'-' if c[k] is None else f'{c[k]:.0f}':>7}" for k in cols)
        cmd = t.command if len(t.command) <= 34 else t.command[:31] + "..."
        rows.append(f"{t.turn}.{t.index:<3}  {cmd:<34}{cells}")
    return "\n".join(rows)
