"""Quitting an app and closing a window or tab always ask, even at risk 0
and even with confirmations off, like deleting: cmd+q and cmd+w; on
Windows and Linux also alt+f4, ctrl+f4, ctrl+w and ctrl+q, and this
machine's destructive Hyprland binds. Before, the gate allowed them in
every acting mode whenever the decider scored them low.

Upstream's version of this file drives the real wire (Session, WireGate)
and patches the platform per client; this fork has no such harness here,
so the rules are pinned at the gate on the machine's own platform. The
wire-level path (a confirm.request goes to the client, a no posts nothing)
is covered by tests/test_server.py.
"""
import asyncio
import sys

import pytest

from freefall.commands import parse_line
from freefall.decide.fake import FakeDecider
from freefall.safety.gate import SafetyGate

# cmd+q and cmd+w ask everywhere; the Windows/Linux close combos ask there.
MAC_CLOSE = ["cmd+q", "cmd+w", "command+q", "cmd+shift+q", "cmd+option+w", "cmd+shift+w"]
WIN_CLOSE = ["alt+f4", "rightalt+f4", "ctrl+f4", "ctrl+w", "ctrl+shift+w", "ctrl+q", "ctrl+shift+q"]
MUST_CONFIRM = MAC_CLOSE + (WIN_CLOSE if sys.platform in ("win32", "linux") else [])


@pytest.mark.parametrize("combo", MUST_CONFIRM)
def test_quit_and_close_confirm_at_risk_zero_without_asking_the_decider(combo):
    decider = FakeDecider({"risk": 0})
    v = asyncio.run(SafetyGate(decider).check(parse_line(f"press {combo}")))
    assert v.action == "confirm" and v.reason.startswith("quits or closes:"), (combo, v)
    assert not decider.calls  # a rule, not a score
    # Losing unsaved work is not something the confirmations switch allows:
    # with confirmations off these still ask.
    off = SafetyGate(FakeDecider({"risk": 0}), confirmations=False)
    v = asyncio.run(off.check(parse_line(f"press {combo}")))
    assert v.action == "confirm" and v.reason.startswith("quits or closes:"), (combo, v)


def test_a_held_modifier_then_q_or_w_asks_too():
    gate = SafetyGate(FakeDecider({"risk": 0}))
    gate.held.add("cmd" if sys.platform == "darwin" else "control")
    for key in ("q", "w"):
        assert gate.rule_check(parse_line(f"press {key}")).action == "confirm", key


@pytest.mark.parametrize("combo", ["ctrl+t", "ctrl+l", "ctrl+r", "ctrl+tab"])
def test_other_shortcuts_do_not_ask_by_rule(combo):
    assert SafetyGate().rule_check(parse_line(f"press {combo}")) is None


@pytest.mark.skipif(sys.platform not in ("win32", "linux"), reason="Windows/Linux close combos")
def test_a_close_named_after_another_rule_still_asks_with_confirmations_off():
    # Another rule (a delete combo) reads the line first; the close inside
    # it must still ask with confirmations off. Nobody answers here, so in
    # live mode asking would end in a refusal; the dry-run gate keeps the
    # confirm verdict it would ask with.
    lines = ["hold ctrl", "hold delete", "press w"]
    gate = SafetyGate(FakeDecider({"risk": 0}), confirmations=False)
    verdicts = [asyncio.run(gate.check(parse_line(line))) for line in lines]
    *before, last = verdicts
    assert all(v.action == "allow" for v in before), [(v.action, v.reason) for v in before]
    assert last.action == "confirm" and last.reason.startswith("quits or closes:"), (lines, last)


@pytest.mark.skipif(sys.platform == "darwin", reason="Hyprland binds are a Linux thing")
def test_a_destructive_hyprland_bind_asks_with_confirmations_off(monkeypatch):
    from freefall import hyprbinds

    monkeypatch.setattr(hyprbinds, "_binds", [
        {"modmask": 64, "key": "W", "description": "Close window"},
    ])
    gate = SafetyGate(FakeDecider({"risk": 0}), confirmations=False)
    v = asyncio.run(gate.check(parse_line("press super+w")))
    assert v.action == "confirm" and "Close window" in v.reason, v
    # With confirmations on the bind's own description names the line, like
    # tests/test_safety_tasks_capture.py pins.
    on = SafetyGate(FakeDecider({"risk": 0}))
    v = asyncio.run(on.check(parse_line("press super+w")))
    assert v.action == "confirm" and "Close window" in v.reason, v


@pytest.mark.skipif(sys.platform != "linux", reason="this fork's gate runs here")
def test_a_lock_bind_asks_too_with_confirmations_off(monkeypatch):
    from freefall import hyprbinds

    monkeypatch.setattr(hyprbinds, "_binds", [
        {"modmask": 64, "key": "L", "description": "Lock system"},
    ])
    gate = SafetyGate(FakeDecider({"risk": 0}), confirmations=False)
    v = asyncio.run(gate.check(parse_line("press super+l")))
    assert v.action == "confirm" and "Lock system" in v.reason, v
