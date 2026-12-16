"""The agent must not start a second Freefall agent by typing its CLI into a
terminal (upstream public #63 ported to this gate, plus our own launchers).
On a real run under `--live`, `open` failed and the model typed the
`freefall run --live --yes-live ...` command it saw on screen into a
terminal, then pressed Return, at risk 0.

A typed Freefall command that can act (run, serve, mcp) asks. One that also
turns the new agent's checks off (--yes-live, --no-confirm, any prefix the
CLI accepts, or --confirmations off) is refused. Our own launchers in
~/.local/bin join the rule: `freefall-local` wraps the CLI, so its run,
serve and mcp subcommands act like the ones above, and `freefall-prompt`
always runs the agent live with --yes-live baked into the script, so typing
it is refused like any checks-off command. The fake decider scores every
action 0 (as in the report), so no model is called.
"""
import asyncio
import time

import pytest

from freefall.commands import MAX_TYPE_CHARS, parse_line, quote
from freefall.decide.fake import FakeDecider
from freefall.safety.gate import LINE_BREAKS, SafetyGate, starts_freefall_agent

DENY = [
    "freefall run --live --yes-live --text hi",
    'freefall run --live --yes-live --max-turns 3 --text "open a terminal and type: hello"',
    "freefall run --li --yes --text hi",  # argparse prefixes: live, yes-live
    "python -m freefall run --live --no-c --text hi",
    "python3.12 -m freefall run --live --no-confirm",
    "FREEFALL run --LIVE --YES-LIVE --text hi",
    "uvx freefall run --live --yes-live --text hi",
    "~/.local/bin/freefall run --live --yes-live --text hi",
    "fr''eefall run --live --yes-live --text hi",
    "cd ~; freefall run --live --yes-live --text hi",
    "true && freefall run --live --no-confirm --text hi",
    # Our launchers: freefall-local wraps the CLI; freefall-prompt always
    # runs the agent live with its checks off (--yes-live is in the script).
    "freefall-local run --live --yes-live --text hi",
    "~/.local/bin/freefall-local run --live --yes-live --text hi",
    "freefall-local run --li --no-confirm",
    "freefall-prompt",
    "freefall-prompt en",
    "~/.local/bin/freefall-prompt es",
    "cd ~; freefall-prompt",
    # Separators inside the quoted task text do not end the command.
    'freefall run --live --text "open a terminal (or xterm) and type hi" --yes-live',
    'freefall run --live --text "open Notes; type a, b & c" --yes-live',
    # An interpreter by path, and the -m form with .cli the app itself uses.
    ".venv/bin/python -m freefall run --live --yes-live",
    "/usr/bin/python3 -I -B -m freefall.cli run --live --no-confirm",
    "`freefall run --live --yes-live --text hi`",  # raw Markdown pasted into a shell substitutes it
    "cd x; (freefall run --live --yes-live --text hi)",
    # A line that starts with the command is refused, even in a Markdown code block.
    "```\nfreefall run --live --yes-live\n```",
    "    freefall run --live --yes-live",
    "x=$(freefall run --live --yes-live --text hi)",
]

CONFIRM = [
    "freefall run --live --text hi",
    "freefall run --text hi",
    "uvx freefall serve",
    "freefall serve --port 8765",
    "freefall mcp",
    "python3 -I -B -u -m freefall.cli serve --host 127.0.0.1",
    # Our launcher: freefall-local acts like the CLI (run, serve, mcp).
    "freefall-local run --live --text hi",
    "freefall-local serve",
    "freefall-local mcp",
    # In prose, Markdown code or a docs table the command asks; only the start
    # of a shell command (a line, or after ; & | $( ) refuses.
    "| Command line `freefall run` | Dry-run; `--live` posts real input after you type `live` | `--yes-live` skips that prompt |",
    "To try it, type freefall run --live --yes-live in a terminal",
    "The model typed `freefall run --live --yes-live` into a terminal",
    "(see freefall run --live --yes-live)",
    # Wrapped forms ask rather than being refused (docs/safety.md).
    "nohup freefall run --live --yes-live",
    "env X=1 freefall run --live --yes-live",
    "pipx run --spec freefall freefall run --live --yes-live",
    'bash -c "freefall run --live --yes-live"',
    # freefall-prompt in prose asks; at a command position it is refused.
    "I use freefall-prompt to dictate orders",
]

ALLOW = [
    "Freefall is a computer-use agent",
    "freefall doctor",
    "freefall --version",
    "freefall://ask?text=hi",
    "freefall-local",  # no acting subcommand: the CLI would only print help
    "freefall-local doctor",
    "freefall-local --help",
    "npm run dev --live",
    "the runway is clear",
]


def typed(text: str) -> str:
    return "type " + quote(text)


def verdict(line: str, **kw) -> str:
    # As in the report: the decider scores the typing 0.
    gate = SafetyGate(FakeDecider({"risk": 0}), **kw)
    return asyncio.run(gate.check(parse_line(line))).action


@pytest.mark.parametrize("text", DENY)
def test_typing_a_freefall_agent_with_its_checks_off_is_refused(text):
    assert starts_freefall_agent(text) == "deny"
    assert verdict(typed(text)) == "deny"


@pytest.mark.parametrize("text", CONFIRM)
def test_typing_a_freefall_command_that_acts_asks(text):
    assert starts_freefall_agent(text) == "confirm"
    assert verdict(typed(text)) == "confirm"


@pytest.mark.parametrize("text", ALLOW)
def test_ordinary_text_mentioning_freefall_is_not_flagged(text):
    assert starts_freefall_agent(text) is None
    assert verdict(typed(text)) == "allow"


def test_dangerous_shell_text_still_wins():
    # The new rule sits after the deny rules: a confirm never downgrades a deny.
    assert verdict(typed("freefall run --live --text hi; rm -rf ~")) == "deny"


def test_confirmations_off_still_refuses_but_lets_a_plain_run_through():
    # With confirmations off every confirm runs; the deny holds.
    assert verdict(typed("freefall run --live --yes-live --text hi"), confirmations=False) == "deny"
    assert verdict(typed("freefall run --live --text hi"), confirmations=False) == "allow"


def test_a_command_split_across_two_type_lines_is_caught():
    # The recent typed buffer joins the text, as for the deny rules: typing
    # the command in pieces does not evade the rule.
    gate = SafetyGate(FakeDecider({"risk": 0}))
    assert asyncio.run(gate.check(parse_line('type "free"'))).action == "allow"
    assert asyncio.run(gate.check(parse_line('type "fall run --yes-live"'))).action == "deny"


@pytest.mark.parametrize("brk", sorted(LINE_BREAKS), ids=lambda ch: f"U+{ord(ch):04X}")
def test_every_line_break_starts_a_command(brk):
    # Each of these types as Return, so the text after it is a new command:
    # "cd ~<U+2028>freefall run --live --yes-live" once only asked, and ran
    # with confirmations off.
    text = "cd ~" + brk + "freefall run --live --yes-live --text hi"
    assert starts_freefall_agent(text) == "deny"
    assert verdict(typed(text), confirmations=False) == "deny"


@pytest.mark.parametrize("brk", sorted(LINE_BREAKS), ids=lambda ch: f"U+{ord(ch):04X}")
def test_a_backslash_continuation_across_any_line_break_is_one_command(brk):
    # A backslash before Return continues the command, so the flag on the next
    # line belongs to it: refused, not just asked.
    text = "freefall run --live \\" + brk + "--yes-live --text hi"
    assert starts_freefall_agent(text) == "deny"
    assert verdict(typed(text), confirmations=False) == "deny"


@pytest.mark.parametrize(
    "unit",
    [
        "'a/freefall' run ",  # after 1,333 x U+2028: 2.4 s when the command start was a regex search
        "freefall run ",
        "'freefall' run ",
        " freefall run x ",
    ],
)
def test_the_rule_stays_fast_at_the_type_cap(unit):
    lead = " " * 1333 if unit.startswith("'a/") else ""
    text = (lead + unit * MAX_TYPE_CHARS)[:MAX_TYPE_CHARS]
    best = 1.0
    for _ in range(3):
        t0 = time.perf_counter()
        starts_freefall_agent(text)
        best = min(best, time.perf_counter() - t0)
    assert best < 0.015, (unit, best)  # about 2 ms here
