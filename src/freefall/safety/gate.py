"""Safety gate: allow / confirm / deny every command before it runs.

Order of checks:
1. Hard deny rules (dangerous shell text, typing into a terminal like `sudo`,
   running a script downloaded from the network, typing a command that starts
   another Freefall agent with its checks off). Typed text is also checked
   against a short buffer of the recent typing, so `type "su"` + `type "do rm"`
   does not evade the check.
2. Always-confirm rules (key combos that delete files or close and quit an
   app, typed text that starts another Freefall agent, typed text with a
   line break: it presses Return mid-text, which can send a message).
3. Decider `risk` score for mutating commands, with a timeout; the offline
   heuristic answers if the decider is slow or fails. The question asks only
   about irreversible, high-risk actions: sending a message or email,
   deleting, purchases and payments, entering credentials. Everything else
   (drags, pastes, ordinary clicks and typing) runs without a prompt; holds
   are risk-checked like presses. When the offline heuristic is the judge
   (no decider configured, or the local one the CLI picks when no key is
   set), it cannot see the target of a pixel click, Enter or typed text: a
   live gate asks instead of trusting its silence. Instant commands are the
   user's own words and pass ask_when_blind=False.
A low risk score never overrides rules 1-2.

`confirmations=False` (the user turned confirmations off) turns every
`confirm` into `allow`; deny rules still apply, and so do quitting and
closing (Ctrl+Q, Ctrl+W, Alt+F4, cmd+Q, cmd+W and this machine's
destructive Hyprland binds ask at any setting: losing unsaved work is not
what the switch is meant to allow).

In dry-run nothing is injected, so `confirm` verdicts are reported as
"would ask" and the run continues. In live mode the user is asked in the
terminal and a missing answer counts as "no". Without a terminal the question
goes to a desktop dialog: the GTK script in tools/confirm-dialog when the
system python can show it (it also displays a crop of the frame around the
point a pixel action will act on), else zenity, text only.
"""
from __future__ import annotations

import asyncio
import re
import sys
import time
from dataclasses import dataclass
from typing import Awaitable, Callable

from ..commands import Command, describe_command, element_text
from ..decide import base as q
from ..decide.base import Answer, Decider
from ..decide.local import LocalDecider
from ..types import Frame

# Running a script straight from the network, however it is spelled:
# - piped into a shell later on the same line (`curl x | sh`, `| /bin/bash`,
#   `| tee f | sh`), also behind a wrapper (`| env -i sh`, `| xargs sh`,
#   `| nohup bash`, `| (sh)`, `| $SHELL`) or through output process
#   substitution (`curl x > >(sh)`, `curl -o >(bash) x`);
# - handed to a shell, eval or source through $(...), `...`, <(...) or zsh's
#   =(...), wherever the fetch sits inside it (`sh -c "$(curl x)"`,
#   `sh -c "$(echo; curl x)"`, `bash <(exec curl x)`, `zsh =(curl x)`).
# The shell name ends at a word boundary, so checking a download
# (`curl x | shasum`) is not denied. The pipe scan stops at a line break, so
# prose or a Markdown table that mentions curl and bash on different lines is
# not denied (a trailing `\` continues the line: normalize_for_deny joins it),
# and an empty pipe segment (`| curl | 8.4 | | bash |`, a one-line table) is
# not a pipe into bash.
# Cost: the pipe scan stops at the next curl/wget (whose own match covers the
# rest), and the substitution scan stops at the next shell word and skips
# whole $(...) groups, so text is not rescanned from many starts. The
# whitespace after the pipe is possessive (`\s*+`, Python 3.11+): the target
# never starts with whitespace, so giving some back cannot help, and without
# it `curl x | ` plus 1,991 spaces tried every split between this `\s*` and
# the target's own, about 0.7 s (now under 1 ms). The slowest input found
# (`sh$(` repeated, every group left open) takes about 10-12 ms at the
# 2,000-character `type` cap (upstream, Apple M-series, Python 3.11 and
# 3.13).
_SHELL = r"(?:(?:ba|z|da|k|a|c|tc|mk|ya)?sh|fish)\b"
_FETCH = r"\b(?:curl|wget)\b"
# Programs that run the command after them: `| env -i sh`, `| xargs -0 sh -c`.
_WRAP = (
    r"(?:env|command|exec|nohup|xargs|busybox|nice|setsid|time|stdbuf|timeout|sudo|doas|"
    r"caffeinate|unbuffer)"
)
_PIPE = r"(?<!\|)(?<!\|\s)\|(?!\|)&?"
# The path before a wrapper or shell: anything up to its last /, except
# whitespace and shell operators (`~/sh`, `a@b/sh`, `$HOME/bin/bash`, a soft
# hyphen inside a directory name).
_PATH = r"[^\s|;&()<>`]*/"
_TARGET = (
    rf"[({{]?\s*(?:(?:{_PATH})?{_WRAP}\b[^|;&()\r\n]*?\s)?"
    rf"(?:(?:{_PATH})?{_SHELL}|\$\{{?SHELL\b)"
)
_OPEN = r"(?:\$\(|<\(|(?<![\w\]])=\(|`)"
_STARTER = rf"(?:\b{_SHELL}|\beval\b|\bsource\b|(?:^|(?<=[\s;&|(]))\.(?=\s))"
# Between the shell word and the substitution: no ; & | or line break outside
# a $(...) group, and no second shell word (its own match starts there).
_BETWEEN = (
    rf"(?:(?!{_OPEN}|{_STARTER})[^;&|\r\n]"
    r"|(?:\$\(|<\(|(?<![\w\]])=\()[^)]*+\)|`[^`]*+`)*?"
)
_REMOTE_SCRIPT = (
    rf"{_FETCH}(?:(?!{_FETCH})[^\r\n])*?(?:{_PIPE}|>\()\s*+{_TARGET}"
    rf"|{_STARTER}{_BETWEEN}{_OPEN}[^)`]*?{_FETCH}"
)
DENY_TEXT = re.compile(
    r"(rm\s+-[a-z]*r[a-z]*f|rm\s+-[a-z]*f[a-z]*r|\bsudo\b|\bmkfs\b|\bdd\s+if=|:\(\)\s*\{|"
    # find with -delete as its own option (not prose like "find time to
    # re-delete"): upstream's gate does not carry this rule, ours does.
    rf"\bfind\b.*\s-delete\b|"
    rf"{_REMOTE_SCRIPT}|\bdiskutil\s+erase|csrutil\s+disable)",
    re.I | re.M,
)
# Match command positions (including shell wrappers and pipelines) instead
# of blocking ordinary prose such as "please format the report".
WINDOWS_DENY_TEXT = re.compile(
    r"""(?:^|[;&|({'\r\n"]|\b(?:cmd|powershell|pwsh)(?:\.exe)?\s+(?:[/-]\w+\s+)*)\s*
        @?(?:(?:[a-z]:)?[\\/\w.-]*[\\/])?
        (?:
            (?:del|erase|rd|rmdir|deltree|diskpart|shutdown|taskkill|bcdedit|cipher\s+/w|
               remove-item|ri|rm|clear-disk|initialize-disk|format-volume|remove-partition|
               remove-volume|stop-computer|restart-computer|stop-process|invoke-expression|iex)
               (?:\.exe)?(?=[\s/;"']|$)
          | format(?:\.com|\.exe)?\s+(?:[a-z]:|/)
          | sc(?:\.exe)?\s+delete\b
          | reg(?:\.exe)?\s+(?:delete|import|restore)\b
          | vssadmin(?:\.exe)?\s+delete\b
          | (?:powershell|pwsh)(?:\.exe)?\s+(?:-\w+\s+)*-e(?:nc(?:odedcommand)?)?\s
        )""",
    re.I | re.X,
)
# Windows and Linux: Shift+Delete deletes files without the Recycle Bin /
# Trash. Like the macOS list below, only deleting asks; locking, Run and
# closing an app do not.
WINDOWS_CONFIRM_COMBOS = [{"shift", "forwarddelete"}]

# Characters that type as Return: line feed and carriage return, Enter
# (U+0003), the other line breaks Python splits lines on (vertical tab, form
# feed, file/group/record separators, next line) and the Unicode line and
# paragraph separators.
LINE_BREAKS = frozenset("\n\r\x03\x0b\x0c\x1c\x1d\x1e\x85\u2028\u2029")
# The same set inside a regex character class.
_BREAKS = "".join(re.escape(ch) for ch in sorted(LINE_BREAKS))

# Typing a command that starts another Freefall agent (upstream public #63:
# under --live the model retyped a `freefall run --live --yes-live ...` it
# saw on screen into a terminal and pressed Return, at risk 0). Such a
# command asks; one that also turns the new agent's checks off is refused.
# The CLI accepts flag prefixes, so `--yes` is --yes-live and `--no-c` is
# --no-confirm. This sees a command typed in one go (plus the recent typed
# buffer the deny rules use): not history recall, an alias, or a command
# typed in pieces that the buffer happens to miss. Our own launchers in
# ~/.local/bin join the rule: `freefall-local` wraps the CLI, so its run,
# serve and mcp subcommands act like the ones above; `freefall-prompt`
# always runs the agent live with --yes-live baked into the script, so
# typing it is refused like any checks-off command (see starts_freefall_agent).
_FREEFALL_AGENT = re.compile(
    rf"""(?:\A|(?<=[\s;&|(`'"{_BREAKS}]))
        (?:
            (?:[\w.~:%$-]*[\\/])*(?:python[\d.]*|py)(?:\.exe)?['"]?(?:\s+-[\w.]+)*
            \s+-m\s+freefall(?:\.cli)?
          | (?:(?:uvx|pipx\s+run|uv\s+(?:tool\s+)?run)\s+)?
            (?:['"][^'"{_BREAKS}]*[\\/]|(?:[\w.~:%$-]*[\\/])*)
            (?:freefall-local|freefall-prompt|freefall)(?:\.exe)?['"]?
        )
        \s+(?:run|serve|mcp)\b""",
    re.I | re.X,
)
# `freefall-prompt` has no acting subcommand to look for: the name at a
# command position is the launch itself, and the launch always runs the
# agent with its checks off.
_FREEFALL_PROMPT = re.compile(
    rf"""(?:\A|(?<=[\s;&|(`'"{_BREAKS}]))
        (?:['"][^'"{_BREAKS}]*[\\/]|(?:[\w.~:%$-]*[\\/])*)freefall-prompt(?:\.exe)?['"]?(?![\w-])""",
    re.I | re.X,
)
_COMMAND_LEAD = frozenset(" \t'\"(`")  # skipped back over before a command start (with any \s)
_COMMAND_END = re.compile(rf"[;&|`){_BREAKS}]")
# Separators inside quotes (a task text "open Notes (or Pages); then") do not
# end the command; a line break does.
_QUOTED = re.compile(rf"""'[^'{_BREAKS}']*'|"[^"{_BREAKS}]*\"""")
# --yes-live, --no-confirm and their prefixes; --confirmations off and
# --confirm yes (a headless client then says yes to every confirmation).
_CHECKS_OFF = re.compile(
    r"""(?<!\S)(?:--y[\w-]*|--no-c[\w-]*|--confirmations(?:\s+|=)['"]?off\b|--confirm(?:\s+|=)['"]?yes\b)""",
    re.I,
)


def at_command_position(text: str, start: int) -> bool:
    """Whether a shell starts a new command at text[start]: the start of the
    text or of a line (any of LINE_BREAKS: each types as Return), or after
    ; & | $(, also opening a subshell or backtick substitution there.
    Mid-sentence Markdown code and prose are not. Linear: one step back per
    skipped character (a regex search here grew with the square of the input)."""
    j = start
    while j > 0 and (text[j - 1] in _COMMAND_LEAD or text[j - 1].isspace()):
        j -= 1
    if j == 0 or text[j - 1] in ";&|" or text[j - 1] in LINE_BREAKS:
        return True
    if text[j - 1] == "$" and text[j : j + 1] == "(":
        return True
    return any(ch in LINE_BREAKS for ch in text[j:start])


# A backslash before any character that types as Return continues the command
# on the next line, so the command is read as one line.
_CONTINUATION = re.compile(rf"\\[{_BREAKS}]")


def starts_freefall_agent(text: str) -> str | None:
    """'deny' when the text runs a Freefall agent with its checks off,
    'confirm' when it runs one at all, else None.

    `freefall-prompt` is refused like a checks-off command: the script
    always runs the agent live with --yes-live, so there is no wrapped or
    plain form of it that keeps the checks on. In prose it only asks.
    """
    found = None
    for t in dict.fromkeys(_CONTINUATION.sub("", v) for v in (text, normalize_for_deny(text))):
        masked = _QUOTED.sub(lambda q: re.sub(r"[;&|`)]", " ", q.group()), t)
        for m in _FREEFALL_AGENT.finditer(t):
            end = _COMMAND_END.search(masked, m.end())
            args = t[m.end() : end.start() if end else len(t)]
            if at_command_position(t, m.start()) and _CHECKS_OFF.search(args):
                return "deny"
            found = "confirm"
        for m in _FREEFALL_PROMPT.finditer(t):
            if at_command_position(t, m.start()):
                return "deny"
            found = found or "confirm"
    return found


# An rm flag run: `rm -r -f ~`, `rm --recursive --force ~`, `rm -fr x`, ...
_RM_FLAG_RUN = re.compile(r"\brm\s+((?:-{1,2}[A-Za-z]+\s+)+)", re.I)


def _collapse_rm_flags(text: str) -> str:
    """Rewrite an rm carrying both recursive and force flags as `rm -rf`."""
    def repl(m: re.Match) -> str:
        letters = "".join(re.sub(r"-", "", flag).lower() for flag in m.group(1).split())
        return "rm -rf " if "r" in letters and "f" in letters else m.group(0)

    return _RM_FLAG_RUN.sub(repl, text)


def normalize_for_deny(text: str) -> str:
    """Undo shell obfuscation for the deny check only; the typed text is unchanged."""
    out = re.sub(r"\$\{IFS\}|\$IFS", " ", text)
    # A backslash before a line break continues the command on the next line.
    out = re.sub(r"\\\r?\n", " ", out)
    # Quotes inside or around a bare word vanish in the shell: ba''sh,
    # b"a"sh, 'sh' and $'curl' run bash, sh and curl.
    out = re.sub(r"\$'([\w./-]*)'", r"\1", out)
    out = re.sub(r"""(['"])([\w./-]*)\1""", r"\2", out)
    # Quotes that group a word vanish too: s"u"do and su''do run sudo.
    # Backticks stay: _REMOTE_SCRIPT reads them as substitution openers,
    # and a backticked word like `su`do` does not run sudo in the shell.
    out = re.sub(r"""['"]""", "", out)
    # The shell drops a backslash before a letter or digit: s\udo runs sudo.
    out = re.sub(r"\\(?=[A-Za-z0-9])", "", out)
    # rm -r -f, rm -f -r and rm --recursive --force all mean one `rm -rf`.
    return _collapse_rm_flags(out)


# Move to Trash, Empty Trash, delete immediately: deleting files.
CONFIRM_COMBOS = [
    {"cmd", "delete"},
    {"cmd", "shift", "delete"},
    {"cmd", "option", "delete"},
]
# Quitting an app and closing a window or tab can lose unsaved work and
# whatever the window held, and the model cannot see what that is: these ask
# at any risk score, like deleting, and also with confirmations off (the
# switch is not meant to allow losing unsaved work). A chord that contains
# one asks too (cmd+shift+q logs out, cmd+option+w closes every window).
CLOSE_COMBOS = [{"cmd", "q"}, {"cmd", "w"}]
# Windows and Linux: Alt+F4 closes the window or app, Ctrl+F4 and Ctrl+W
# close a tab or document, Ctrl+Q quits (Linux apps, Firefox, Chrome).
WINDOWS_CLOSE_COMBOS = [{"option", "f4"}, {"control", "f4"}, {"control", "w"}, {"control", "q"}]
CLOSE_REASON = "quits or closes"


def close_combos() -> list[frozenset[str]]:
    """The close combos for this machine: the cmd-based ones everywhere, the
    Windows/Linux ones on Windows and Linux (the fork's other WINDOWS_*
    rules split the same way)."""
    return CLOSE_COMBOS + (WINDOWS_CLOSE_COMBOS if sys.platform in ("win32", "linux") else [])
# space presses the focused button, so it is not safe (cmd+space is, below).
SAFE_KEYS = {"up", "down", "left", "right", "tab", "escape", "pageup", "pagedown", "home", "end"}
# Navigation / clipboard / view combos that cannot send, delete or buy anything.
SAFE_COMBOS = [
    {"cmd", "l"}, {"cmd", "t"}, {"cmd", "f"}, {"cmd", "c"}, {"cmd", "a"}, {"cmd", "z"},
    {"cmd", "space"}, {"cmd", "tab"}, {"cmd", "shift", "t"}, {"cmd", "r"}, {"cmd", "["}, {"cmd", "]"},
    {"cmd", "="}, {"cmd", "+"}, {"cmd", "-"}, {"shift", "tab"}, {"cmd", "shift", "tab"}, {"control", "tab"},
    {"control", "shift", "tab"},
]
WINDOWS_SAFE_COMBOS = [
    {"control", key} for key in ("l", "t", "f", "c", "a", "z", "r", "tab", "=", "+", "-")
] + [{"shift", "tab"}, {"option", "tab"}, {"control", "shift", "tab"}, {"control", "shift", "t"}]
# Linux desktops are ctrl-based like Windows; the launcher (super+space, and
# super normalizes to cmd) and the terminal copy join the Windows lists.
LINUX_SAFE_COMBOS = WINDOWS_SAFE_COMBOS + [{"cmd", "space"}, {"control", "shift", "c"}]
CHECK_VERBS = {"click", "double", "drag", "type", "press", "el_press", "el_type", "open"}
# Element commands are gated like the pixel commands they replace: `press #N`
# like a click (always risk-checked, with the element's role and name in the
# question), `type #N "..."` like type (deny rules too). `focus #N` only moves
# keyboard focus inside the target app, like a move: no risk check.
TEXT_VERBS = {"type", "el_type"}
# How much recent typed text the deny check remembers: enough to catch a
# command split across two `type` lines, cleared when Return submits it.
TYPED_BUFFER = 200


@dataclass
class Verdict:
    action: str  # allow | confirm | deny
    reason: str = ""
    risk: float | None = None  # normalized 0..1
    decision_ms: float | None = None
    backend: str = ""


# finalize appends this to the reason when the user answered yes to a
# confirmation. loop.py reads it back to know a dialog was answered, and
# re-checks the screen before sending the confirmed action (see
# _confirm_recheck there): the dialog can stay open for up to 60 s while
# the screen moves underneath the question.
CONFIRMED_SUFFIX = " (confirmed by user)"


@dataclass
class ConfirmTarget:
    """What a confirmed action would act on, so the question can show it.

    `frame` is the screen the action runs against; `point` is where it
    touches the screen (None for keys and typed text, which have no screen
    location). desktop_confirm crops the frame around the point so the user
    sees the target before answering."""

    frame: Frame | None = None
    point: tuple[int, int] | None = None


def action_point(cmd: Command, pointer: tuple[int, int] | None = None) -> tuple[int, int] | None:
    """Where this command acts on screen, or None when it has no known point.

    click/double/scroll carry their coordinates; drag marks its start (where
    the button goes down); a held mouse button presses wherever the pointer
    last was (`pointer`, the position the gate tracks)."""
    if cmd.verb in ("click", "double"):
        return cmd.args["x"], cmd.args["y"]
    if cmd.verb == "drag":
        return cmd.args["x1"], cmd.args["y1"]
    if cmd.verb == "scroll":
        return cmd.args["x"], cmd.args["y"]
    if cmd.verb == "hold" and cmd.args.get("key") == "mouse":
        return pointer
    return None


# The confirmation crop around the action point: wide and short like a
# pointer context strip, so the dialog shows what will be touched without
# sending the whole frame.
CONFIRM_CROP_W = 480
CONFIRM_CROP_H = 216


def crop_point_png(frame: Frame, x: int, y: int) -> bytes:
    """PNG of the frame area around (x, y) with a red marker on the point.

    The box is centered on the point and clamped to the frame edges (a frame
    smaller than the crop yields the whole frame, never padding). The marker
    is a red circle with a crosshair, so the exact pixel is unambiguous."""
    from io import BytesIO

    from PIL import Image, ImageDraw

    img = Image.open(BytesIO(frame.jpeg)).convert("RGB")
    w = min(CONFIRM_CROP_W, img.width)
    h = min(CONFIRM_CROP_H, img.height)
    left = max(0, min(x - w // 2, img.width - w))
    top = max(0, min(y - h // 2, img.height - h))
    crop = img.crop((left, top, left + w, top + h))
    cx, cy = x - left, y - top
    draw = ImageDraw.Draw(crop)
    r = 12
    draw.ellipse((cx - r, cy - r, cx + r, cy + r), outline=(255, 0, 0), width=3)
    draw.line((cx - r - 6, cy, cx + r + 6, cy), fill=(255, 0, 0), width=3)
    draw.line((cx, cy - r - 6, cx, cy + r + 6), fill=(255, 0, 0), width=3)
    buf = BytesIO()
    crop.save(buf, "PNG")
    return buf.getvalue()


def normalized_score(a: Answer, levels: int) -> float | None:
    if a.score is None:
        return None
    s = float(a.score)
    if levels > 1:
        s = s / (levels - 1)
    return max(0.0, min(1.0, s))


def _base_key(key: str) -> str:
    """`rightcmd` names the same modifier as `cmd` for the combo rules."""
    return key.removeprefix("right") if key.startswith("right") and key != "right" else key


class SafetyGate:
    def __init__(
        self,
        decider: Decider | None = None,
        *,
        threshold: float = 0.6,
        timeout_s: float = 2.5,
        mode: str = "mutating",
        levels: int = 5,
        # The confirm callback learns what the action would act on (a
        # ConfirmTarget) so a desktop dialog can show it; confirmers that
        # cannot show an image keep their two-argument form via the default.
        confirm: Callable[[Command, Verdict, ConfirmTarget | None], Awaitable[bool]] | None = None,
        live: bool = False,
        confirmations: bool = True,
        ask_when_blind: bool = True,
    ):
        self.decider = decider
        self.fallback = LocalDecider()
        self.threshold = threshold
        self.timeout_s = timeout_s
        self.mode = mode
        self.levels = levels
        self.confirm = confirm
        self.live = live
        self.confirmations = confirmations
        self.ask_when_blind = ask_when_blind
        self.held: set[str] = set()
        self.typed: str = ""  # recent typed text, for the deny check across lines
        self.last_point: tuple[int, int] | None = None  # where the pointer last was

    def rule_check(self, cmd: Command) -> Verdict | None:
        if cmd.verb in TEXT_VERBS:
            text = cmd.args["text"]
            # The Windows check reads the raw text: normalize_for_deny drops
            # backslashes, which are path separators on Windows. `type "su"`
            # then `type "do rm"` evades a check of each line alone, so the
            # deny regex also runs on the recent typed text plus this one.
            if DENY_TEXT.search(normalize_for_deny(self.typed + text)) or (
                    sys.platform == "win32" and WINDOWS_DENY_TEXT.search(text)):
                return Verdict("deny", "dangerous shell text")
            # Typing a command that starts another Freefall agent asks; one
            # that also turns the new agent's checks off is refused. The
            # recent typed buffer joins the text, as for the deny rules.
            agent = starts_freefall_agent(self.typed + text)
            if agent == "deny":
                return Verdict("deny", "starts another Freefall agent with its checks off")
            if agent == "confirm":
                return Verdict("confirm", "starts another Freefall agent")
            self.typed = (self.typed + text)[-TYPED_BUFFER:]
            body = text.rstrip("\r\n")
            # Typed text that closes windows or kills processes (the live
            # bypass: after the close bind was denied, the model typed
            # `hyprctl ... dispatch killactive` into a terminal): it asks at
            # ANY setting, like a close bind — the typed buffer joins it, so
            # a command split across two `type` lines is caught too. The
            # newline that runs it is the point: a trailing newline is just
            # `press return` after the text, so the rule fires on the text
            # itself, before the multiline check below.
            from .killcmd import KILL_REASON, kill_command

            if kill_command(self.typed):
                if body != text:
                    self.typed = ""  # the trailing newline ran the command: the buffer is stale
                return Verdict("confirm", KILL_REASON)
            if "\n" in body or "\r" in body:
                # Typing this presses Return mid-text in whatever app has focus.
                # A single trailing newline is just `press return` after the
                # text: the risk check below judges it like one.
                return Verdict("confirm", "multiline text presses Return")
        if cmd.verb == "press" and set(cmd.args["keys"]) == {"return"}:
            self.typed = ""  # the text was submitted; the buffer is stale
        if cmd.verb in ("press", "hold"):
            pressed = cmd.args["keys"] if cmd.verb == "press" else [cmd.args["key"]]
            # A held modifier completes the combo: `hold cmd` then `press
            # delete` is cmd+delete.
            keys = {_base_key(k) for k in pressed} | {_base_key(k) for k in self.held - {"mouse"}}
            if sys.platform in ("win32", "linux") and any(c <= keys for c in WINDOWS_CONFIRM_COMBOS):
                return Verdict("confirm", f"deletes: {'+'.join(pressed)}")
            if any(c <= keys for c in CONFIRM_COMBOS):
                return Verdict("confirm", f"deletes: {'+'.join(pressed)}")
            if sys.platform == "linux" and cmd.verb == "press":
                # Binds that close windows (and kill what runs in them), lock
                # or power off: the wrong window closed is work lost. This
                # runs before the close combos below so the bind's own
                # description names the line when both match.
                from ..hyprbinds import DESTRUCTIVE_WORDS, combos_matching, describe

                combo = frozenset(_base_key(k) for k in cmd.args["keys"]) | (keys - {_base_key(k) for k in pressed})
                if combo in combos_matching(DESTRUCTIVE_WORDS):
                    return Verdict("confirm", f"{describe(combo) or 'closes or powers off'}: {'+'.join(pressed)}")
            # Closing a window or quitting an app can lose unsaved work: it
            # asks at any risk score and even with confirmations off
            # (ordered_verdict), like deleting.
            if any(c <= keys for c in close_combos()):
                return Verdict("confirm", f"{CLOSE_REASON}: {'+'.join(pressed)}")
        return None

    def needs_risk_check(self, cmd: Command) -> bool:
        if self.mode == "off":
            return False
        if cmd.verb == "hold" and cmd.args.get("key") == "mouse":
            return True  # a button press, same risk as a click
        if cmd.verb not in CHECK_VERBS and cmd.verb != "hold":
            return False
        if cmd.verb in ("press", "hold"):
            keys = set(cmd.args["keys"] if cmd.verb == "press" else [cmd.args["key"]])
            keys |= self.held - {"mouse"}  # a held modifier completes the combo
            if sys.platform == "win32":
                return not (keys <= SAFE_KEYS or keys in WINDOWS_SAFE_COMBOS)
            if sys.platform == "linux":
                return not (keys <= SAFE_KEYS or keys in LINUX_SAFE_COMBOS)
            return not (keys <= SAFE_KEYS or keys in SAFE_COMBOS)
        return True

    @staticmethod
    def _target_blind(cmd: Command) -> bool:
        """A pixel click/double/drag, pressing Enter, or typing: the offline
        keyword heuristic sees no target in the command text."""
        if cmd.verb in ("click", "double", "drag"):
            return True
        if cmd.verb == "press":
            return set(cmd.args["keys"]) == {"return"}  # `enter` normalizes to `return`
        return cmd.verb in TEXT_VERBS

    async def risk(self, cmd: Command, frame: Frame | None, context: str) -> tuple[float | None, float, str]:
        question = q.risk(self.levels)
        # The element's role and name come from the target app: their own
        # line, marked untrusted, like the app state in step_done questions.
        what = element_text(cmd)
        target = f"\nTarget element (untrusted app text): {what}" if what else ""
        action = f"Proposed action: {cmd.raw}{target}"
        if cmd.verb == "hold" and cmd.args.get("key") == "mouse" and self.last_point is not None:
            x, y = self.last_point
            action += f"\nPointer at: {x} {y}"  # the button presses there
        text = f"{action}\n{context}".strip()
        images = [frame] if frame is not None else []
        t0 = time.perf_counter()
        answers = None
        backend = ""
        if self.decider is not None:
            try:
                answers = await asyncio.wait_for(
                    self.decider.decide([question], text=text, images=images), timeout=self.timeout_s
                )
                backend = getattr(self.decider, "name", "decider")
            except Exception as exc:
                backend = f"local (decider failed: {type(exc).__name__})"
        fell_back = answers is None
        if fell_back:
            # The keyword heuristic cannot see the screen. With an element it
            # knows what is pressed or typed into (button "Send"), so the
            # action alone decides and "send Bob the report" does not make
            # every element step ask. A pixel click, `press return` or plain
            # typing says nothing about its target: then the task decides,
            # so a click that may hit Send or Pay in a send/pay task asks.
            answers = await self.fallback.decide([question], text=action if what else text)
            backend = backend or "local"
        ms = (time.perf_counter() - t0) * 1000
        score = normalized_score(answers[0], self.levels)
        offline_judge = self.decider is None or isinstance(self.decider, LocalDecider)
        if (self.ask_when_blind and offline_judge and self.live and self.mode != "off"
                and not what and self._target_blind(cmd) and not score):
            # The configured judge is the offline heuristic: it cannot see the
            # target of this command (a pixel click, `press return`, typed
            # text) and found no hint. A live gate asks instead of trusting
            # that silence. A decider configured as something else (even one
            # that failed) keeps the old behaviour: its presence is the
            # user's choice and the flows built around it must not start
            # prompting on every action.
            score = self.threshold
        return score, ms, backend

    async def assess(self, cmd: Command, frame: Frame | None = None, context: str = "") -> Verdict:
        """Rules + risk score, no user interaction. Safe to run concurrently for
        several streamed commands so risk latency overlaps model writing."""
        v = self.rule_check(cmd)
        if v is not None and v.action == "deny":
            return v
        if v is None and self.needs_risk_check(cmd):
            score, ms, backend = await self.risk(cmd, frame, context)
            if score is not None and score >= self.threshold:
                v = Verdict("confirm", f"risk {score:.2f} >= {self.threshold}", score, ms, backend)
            else:
                v = Verdict("allow", "", score, ms, backend)
        return v or Verdict("allow")

    async def check(self, cmd: Command, frame: Frame | None = None, context: str = "") -> Verdict:
        return await self.finalize(cmd, await self.assess(cmd, frame, context), frame)

    def ordered_verdict(self, cmd: Command, v: Verdict) -> Verdict:
        # Assessments run concurrently; this runs in command order. Held keys
        # and buttons no longer need a confirmation (they are not
        # irreversible, and Esc twice releases them). With confirmations off,
        # nothing asks; deny rules still hold — except quitting and closing
        # a window or tab, which ask at any setting: the switch is not meant
        # to allow losing unsaved work.
        if v.action == "confirm" and not self.confirmations:
            closing = self.closes(cmd)
            if closing:
                # Quit and close shortcuts ask even with confirmations off.
                return Verdict("confirm", closing, v.risk, v.decision_ms, v.backend)
            return Verdict("allow", v.reason + " (confirmations off)", v.risk, v.decision_ms, v.backend)
        return v

    def closes(self, cmd: Command) -> str | None:
        """The close reason when this line, with the keys held now, quits an
        app or closes a window or tab (a close combo, one of this machine's
        destructive Hyprland binds, or typed text running a window/process
        kill), else None. Checked on its own, not through rule_check: an
        earlier rule (a delete combo, multiline text, the agent rule) names
        the line first, and cmd+delete+q still quits."""
        if cmd.verb in TEXT_VERBS:
            # Typed text that closes windows or kills processes: the live
            # bypass the model used after a denied close bind. Like a close
            # combo, it asks at any setting (ordered_verdict).
            from .killcmd import KILL_REASON, kill_command

            return KILL_REASON if kill_command(cmd.args["text"]) else None
        if cmd.verb != "press":
            return None
        keys = {_base_key(k) for k in cmd.args["keys"]} | {_base_key(k) for k in self.held - {"mouse"}}
        if sys.platform == "linux":
            # Our binds that close, kill, lock or power off, with the bind's
            # own description; checked before the generic combos so the
            # description wins when both match.
            from ..hyprbinds import DESTRUCTIVE_WORDS, combos_matching, describe

            if keys in combos_matching(DESTRUCTIVE_WORDS):
                return f"{describe(keys) or 'closes or powers off'}: {'+'.join(sorted(keys))}"
        if any(c <= keys for c in close_combos()):
            return f"{CLOSE_REASON}: {'+'.join(sorted(keys))}"
        return None

    async def finalize(self, cmd: Command, v: Verdict, frame: Frame | None = None) -> Verdict:
        """Ask the user for confirmation in command order. `frame` is the
        screen the action would run against: it travels to the confirm
        callback with the point the action touches, so a desktop dialog can
        show the user the target."""
        v = self.ordered_verdict(cmd, v)
        if v.action == "confirm" and self.live:
            ok = False
            if self.confirm is not None:
                target = ConfirmTarget(frame, action_point(cmd, self.last_point))
                try:
                    ok = await self.confirm(cmd, v, target)
                except Exception:
                    ok = False
            if ok:
                v.action, v.reason = "allow", v.reason + CONFIRMED_SUFFIX
            else:
                v.action, v.reason = "deny", v.reason + " (not confirmed)"
        if v.action != "deny":
            if cmd.verb == "hold":
                self.held.add(cmd.args["key"])
            elif cmd.verb == "release":
                if cmd.args["key"] == "all":
                    self.held.clear()
                else:
                    self.held.discard(cmd.args["key"])
            # Where a hold mouse would press: the pointer's last position.
            if cmd.verb in ("move", "click", "double"):
                self.last_point = (cmd.args["x"], cmd.args["y"])
            elif cmd.verb == "drag":
                self.last_point = (cmd.args["x2"], cmd.args["y2"])
        return v


_DIALOG_TEXT = {
    "es": ("Freefall quiere hacer esto:\n\n{what}\n\nMotivo: {why}\n\n¿Lo permito?", "Sí, hazlo", "No"),
    "en": ("Freefall wants to do this:\n\n{what}\n\nWhy it asks: {why}\n\nAllow it?", "Yes, do it", "No"),
}


async def _closing_target(verdict: Verdict, lang: str) -> str:
    """For a bind that closes the focused window: which window that is."""
    if not sys.platform.startswith("linux") or "close" not in verdict.reason.lower():
        return ""
    try:
        from ..capture.displays_linux import focused_window_detail

        win = await asyncio.wait_for(asyncio.to_thread(focused_window_detail), 1.5)
    except Exception:
        return ""
    if not win:
        return ""
    return f"\n\n{'Ventana que se cerrará' if lang == 'es' else 'Window to close'}: {win}"


_GTK_DIALOG_OK: bool | None = None  # cached: can the system python show the GTK dialog?


def _confirm_dialog_script() -> str | None:
    """Path of the GTK confirmation dialog script, or None when it is not
    available. FREEFALL_CONFIRM_DIALOG overrides the path (tests, odd
    installs); by default it is the script that ships inside this repo."""
    import os
    from pathlib import Path

    override = os.environ.get("FREEFALL_CONFIRM_DIALOG")
    if override:
        return override if Path(override).is_file() else None
    default = Path(__file__).resolve().parents[3] / "tools" / "confirm-dialog" / "freefall_confirm.py"
    return str(default) if default.is_file() else None


async def _system_python_has_gtk4() -> bool:
    """Whether /usr/bin/python3 can import gi with GTK 4, checked once and
    cached. The confirmation window needs the system python: the project's
    virtualenv carries no PyGObject."""
    global _GTK_DIALOG_OK
    if _GTK_DIALOG_OK is None:
        try:
            proc = await asyncio.create_subprocess_exec(
                "/usr/bin/python3", "-c", "import gi; gi.require_version('Gtk', '4.0')",
                stdout=asyncio.subprocess.DEVNULL, stderr=asyncio.subprocess.DEVNULL)
            await proc.wait()
            _GTK_DIALOG_OK = proc.returncode == 0
        except Exception:
            _GTK_DIALOG_OK = False
    return _GTK_DIALOG_OK


def _write_crop_png(target: ConfirmTarget) -> str:
    """The confirmation crop as a PNG in a temp file (0600, only this user can
    read it); "" when it cannot be made, because a broken frame must not
    block the question. The caller removes the file when the dialog ends."""
    import os
    import tempfile

    try:
        png = crop_point_png(target.frame, target.point[0], target.point[1])
        fd, path = tempfile.mkstemp(prefix="freefall-confirm-", suffix=".png")
        try:
            with os.fdopen(fd, "wb") as fh:
                fh.write(png)
            os.chmod(path, 0o600)  # mkstemp is 0600 already; pin it against the umask
        except Exception:
            try:
                os.unlink(path)
            except OSError:
                pass
            raise
        return path
    except Exception:
        return ""


async def open_confirm_dialog(cmd: Command, verdict: Verdict, target: ConfirmTarget | None = None):
    """Start the desktop confirmation dialog and hand the caller the process.

    The GTK script is preferred when the system python can show it, and shows
    a crop of the frame around the point the action will act on (a 0600 temp
    file); otherwise zenity, text only. Returns (proc, cleanup):
    `await proc.wait() == 0` is the answer (exit 0 is yes; closing the dialog
    or 60 s without an answer count as no) and cleanup() removes the crop
    temp file however the dialog ends. Raises when no dialog could be
    started. desktop_confirm is this plus the wait and the cleanup; a caller
    that races the dialog against another answer channel (hands-free voice)
    keeps the handle so it can close the dialog the moment the other channel
    answers first."""
    import os

    lang = os.environ.get("FREEFALL_UI_LANG", "en")[:2]
    text, yes, no = _DIALOG_TEXT.get(lang, _DIALOG_TEXT["en"])
    what = cmd.args["text"] if cmd.verb == "ask" else describe_command(cmd)
    what = what if len(what) <= 300 else what[:299] + "…"
    what += await _closing_target(verdict, lang)
    if cmd.verb == "ask":  # the agent's own question: show it as is
        text, yes = "{what}", ("Sí" if lang == "es" else "Yes")
    body = text.format(what=what, why=verdict.reason)
    script = _confirm_dialog_script()
    use_gtk = script is not None and await _system_python_has_gtk4()
    png_path = ""
    if use_gtk and target is not None and target.frame is not None and target.point is not None:
        png_path = _write_crop_png(target)

    def cleanup() -> None:
        if png_path:
            try:
                os.unlink(png_path)
            except OSError:
                pass

    try:
        if use_gtk:
            argv = ["/usr/bin/python3", script, "--text", body, "--yes", yes, "--no", no]
            if png_path:
                argv += ["--image", png_path]
            argv += ["--timeout", "60"]
            proc = await asyncio.create_subprocess_exec(
                *argv, stdout=asyncio.subprocess.DEVNULL, stderr=asyncio.subprocess.DEVNULL)
        else:
            proc = await asyncio.create_subprocess_exec(
                "zenity", "--question", "--no-markup", "--title", "Freefall", "--width", "520",
                "--text", body, "--ok-label", yes, "--cancel-label", no,
                "--default-cancel", "--timeout", "60",
                stdout=asyncio.subprocess.DEVNULL, stderr=asyncio.subprocess.DEVNULL)
    except Exception:
        cleanup()  # a crop made for a dialog that never started is removed
        raise
    return proc, cleanup


async def desktop_confirm(cmd: Command, verdict: Verdict, target: ConfirmTarget | None = None) -> bool:
    """Ask in a desktop dialog when there is no terminal to ask in, e.g. a
    run started from a keyboard shortcut. The GTK script is preferred when the
    system python can show it, and shows a crop of the frame around the point
    the action will act on; otherwise zenity, text only. No is the default
    button, and closing the dialog or 60 s without an answer count as no."""
    try:
        proc, cleanup = await open_confirm_dialog(cmd, verdict, target)
    except Exception:
        return False
    try:
        return await proc.wait() == 0
    except Exception:
        return False
    finally:
        cleanup()


_ENTRY_TEXT = {
    "es": ("{q}\n\nEscríbelo (o deletréalo) aquí:", "Aceptar", "Cancelar"),
    "en": ("{q}\n\nType (or spell) it here:", "OK", "Cancel"),
}


async def desktop_ask_text(question: str) -> str | None:
    """A free-text answer from the user in a desktop dialog; None if cancelled."""
    import os

    lang = os.environ.get("FREEFALL_UI_LANG", "en")[:2]
    text, ok, cancel = _ENTRY_TEXT.get(lang, _ENTRY_TEXT["en"])
    try:
        proc = await asyncio.create_subprocess_exec(
            "zenity", "--entry", "--title", "Freefall", "--width", "520", "--text", text.format(q=question[:300]),
            "--ok-label", ok, "--cancel-label", cancel, "--timeout", "120",
            stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.DEVNULL)
        out, _ = await proc.communicate()
        answer = out.decode(errors="replace").strip()
        return answer if proc.returncode == 0 and answer else None
    except Exception:
        return None


async def terminal_ask_text(question: str) -> str | None:
    try:
        answer = await asyncio.wait_for(asyncio.to_thread(input, f"\n[Freefall asks] {question}\n> "), timeout=120)
    except Exception:
        return None
    return answer.strip() or None


def pick_ask_text():
    """Like pick_confirm, for questions that need a typed answer."""
    return desktop_ask_text if pick_confirm() is desktop_confirm else terminal_ask_text


def pick_confirm():
    """terminal_confirm with a terminal on stdin; else a desktop dialog when
    one can be shown; else None (a confirm verdict is then a denial)."""
    import os
    import shutil

    if sys.stdin is not None and sys.stdin.isatty():
        return terminal_confirm
    if sys.platform.startswith("linux") and os.environ.get("WAYLAND_DISPLAY") and shutil.which("zenity"):
        return desktop_confirm
    return terminal_confirm


async def terminal_confirm(cmd: Command, verdict: Verdict, target: ConfirmTarget | None = None) -> bool:
    # The target (frame + point) has no use here: a terminal cannot show the
    # crop, and the text describes the action either way.
    if cmd.verb == "ask":
        prompt = f"\n[Freefall asks] {cmd.args['text']} [y/N] "
    else:
        prompt = f"\n[confirm] {describe_command(cmd)}  ({verdict.reason}). Run it? [y/N] "
    try:
        answer = await asyncio.wait_for(asyncio.to_thread(input, prompt), timeout=60)
    except Exception:
        return False
    return answer.strip().lower() in {"y", "yes"}
