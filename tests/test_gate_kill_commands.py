"""Typed window/process kill commands ALWAYS confirm (Task K, item 3).

The live bypass (.session-3.jsonl, turns 6-15): the close bind was denied,
so the model opened a terminal and typed a hyprctl kill pipeline. One test
per pattern the rule knows, plus the pipeline the bypass hid behind, the
confirmations-off setting (like a close bind it asks at any setting), the
typed buffer across lines, and the spoken question."""
from __future__ import annotations

import pytest

from freefall.commands import Command
from freefall.listen_confirm import confirm_question
from freefall.safety.gate import SafetyGate, Verdict
from freefall.safety.killcmd import KILL_REASON, kill_command


def typed(text: str) -> Command:
    return Command(verb="type", args={"text": text}, raw=f'type "{text}"')


# One test per pattern the task lists.
@pytest.mark.parametrize("text", [
    "hyprctl dispatch killactive",
    "hyprctl dispatch closewindow",
    "hyprctl dispatch killwindow",
    "hyprctl dispatch exit",
    "hyprctl dispatch forcekillactive",
    "hyprctl kill",
    "kill -9 4242",
    "kill 4242",
    "pkill -f firefox",
    "killall firefox",
    "xkill",
    "wmctrl -c :ACTIVE:",
    "xdotool windowclose 0x123",
    "xdotool windowkill 0x123",
    "loginctl terminate-user javi",
    "loginctl terminate-session 5",
    "systemctl --user stop firefox",
    "systemctl stop --user firefox",
])
def test_every_kill_pattern_always_confirms(text):
    gate = SafetyGate()
    v = gate.rule_check(typed(text))
    assert v is not None and v.action == "confirm"
    assert v.reason == KILL_REASON


def test_the_pipeline_bypass_from_the_real_session():
    # The exact shape of turns 6-15: the kill hid behind xargs in a pipeline.
    line = ("hyprctl clients -j | jq -r '.[] | select(.title|test(\"DuckDuckGo\")) | .address' "
            "| xargs -r hyprctl dispatch killactive\n")
    gate = SafetyGate()
    v = gate.rule_check(typed(line))
    assert v is not None and v.action == "confirm" and v.reason == KILL_REASON


def test_a_command_split_across_two_type_lines_is_caught():
    gate = SafetyGate()
    assert gate.rule_check(typed("ki")) is None  # alone it is nothing
    v = gate.rule_check(typed("llall firefox"))  # the buffer joins: killall
    assert v is not None and v.action == "confirm" and v.reason == KILL_REASON


def test_a_submitted_kill_command_clears_the_typed_buffer():
    # The trailing newline ran the command: the next ordinary line must not
    # inherit the stale buffer and ask again.
    gate = SafetyGate()
    assert gate.rule_check(typed("killall firefox\n")) is not None
    assert gate.rule_check(typed("echo done")) is None


def test_prose_about_killing_is_not_a_command():
    assert kill_command("do not kill the process") is None
    assert kill_command("the kill switch is Esc twice") is None
    assert kill_command("hello world") is None


def test_a_kill_command_asks_even_with_confirmations_off():
    # Like a close bind: the switch is not meant to allow it.
    gate = SafetyGate(confirmations=False)
    out = gate.ordered_verdict(typed("killall firefox"), Verdict("confirm", KILL_REASON))
    assert out.action == "confirm"


def test_the_spoken_question_names_it_a_terminal_command():
    cmd = typed("killall firefox")
    es = confirm_question(cmd, Verdict("confirm", KILL_REASON), "es")
    en = confirm_question(cmd, Verdict("confirm", KILL_REASON), "en")
    assert es == "¿Ejecuto un comando que cierra ventanas? Di sí o no."
    assert en == "Run a command that closes windows? Say yes or no."
    # the command itself is never read aloud
    assert "killall" not in es and "firefox" not in en
