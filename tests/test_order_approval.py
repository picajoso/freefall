"""An order is its own approval (Task O item 2; 7th session, evidence 2),
and the RIGHT thing is named (item 3).

The user explicitly ordered closing a TAB ("Quiero que cierres la
pestaña ... de YouTube"), yet the gate asked to confirm ctrl+w — and the
question said "¿Cierro la ventana de navegador Firefox…?": it was a TAB,
not a window. Now, when the running order's text explicitly asks for the
action the gate wants to confirm (a close verb + the noun matching the
press's kind), the confirmation is SKIPPED and the action is only
ANNOUNCED in the status bar. ctrl+w / ctrl+F4 is "la pestaña «title»",
super+w / super+q is "la ventana …". Typed kills are never auto-approved.
Offline: fake window resolution, stub brain, no input injection."""
from __future__ import annotations

import asyncio
from types import SimpleNamespace

import pytest

from freefall.capture import displays_linux
from freefall.commands import parse_line
from freefall.listen_confirm import (AnswerSlot, VoiceConfirmer, close_question,
                                     order_requests, press_target_kind)
from freefall.safety.gate import Verdict
from test_voice_confirm import NullFeed, StubBrain

TAB_CMD = parse_line("press ctrl+w")
WINDOW_CMD = parse_line("press super+w")
FAKE_WINDOW = {"class": "firefox", "title": "YouTube — Mozilla Firefox",
               "at": (0, 0), "size": (800, 600), "pid": 4242, "address": "0x1",
               "peers": []}


@pytest.fixture(autouse=True)
def _fake_window(monkeypatch):
    monkeypatch.setattr(displays_linux, "window_target", lambda point=None: dict(FAKE_WINDOW))
    monkeypatch.setattr(displays_linux, "is_own_console", lambda pid: False)
    monkeypatch.setattr(displays_linux, "is_agent_console", lambda pid: False)


def test_the_press_kind_matches_the_nouns():
    assert press_target_kind(TAB_CMD) == "tab"
    assert press_target_kind(parse_line("press ctrl+F4")) == "tab"
    assert press_target_kind(WINDOW_CMD) == "window"
    assert press_target_kind(parse_line("press super+q")) == "window"
    # a typed kill targets no window: never auto-approved, never renamed
    assert press_target_kind(parse_line('type "killall firefox"')) is None


def test_real_spanish_orders_request_their_action():
    yes_tab = "Quiero que cierres la pestaña de YouTube"
    assert order_requests(yes_tab, "tab") is True
    assert order_requests("ciérrame la pestaña", "tab") is True
    assert order_requests("Cierra la ventana de Firefox", "window") is True
    assert order_requests("salir de la aplicación", "window") is True
    # the KIND must match: a tab order does not approve a window close
    assert order_requests(yes_tab, "window") is False
    assert order_requests("Cierra la ventana", "tab") is False
    # no close verb, no order, no kind: never auto-approved
    assert order_requests("abre YouTube", "tab") is False
    assert order_requests("", "tab") is False
    assert order_requests(yes_tab, None) is False


def test_a_tab_order_skips_the_confirmation_and_announces_only():
    brain, feed, slot = StubBrain(), NullFeed(), AnswerSlot()
    events = []
    tele = SimpleNamespace(event=lambda type_, **f: events.append((type_, f)))
    confirmer = VoiceConfirmer(brain=brain, feed=feed, out=lambda m: None, lang="es",
                               slot=slot, timeout_s=5.0, tele=tele)
    brain.task = "Quiero que cierres la pestaña de YouTube"

    async def main():
        return await asyncio.wait_for(
            confirmer(TAB_CMD, Verdict("confirm", "quits or closes: ctrl+w")), 5)

    assert asyncio.run(main()) is True
    # NO spoken question: the action is only ANNOUNCED in the status bar
    assert brain.spoken == []
    assert any(u.get("say", "").startswith("Cierro la pestaña «YouTube")
               for u in feed.updates)
    autos = [e for e in events if e[0] == "confirm_auto"]
    assert len(autos) == 1 and autos[0][1]["reason"] == "order approval"


def test_an_unidentified_window_is_never_auto_approved_by_the_order(monkeypatch):
    # The target window could NOT be resolved (info None): the own-console /
    # agent-console denial is skipped, so the order-is-its-own-approval
    # shortcut must NOT fire — a close on a window Freefall could not
    # identify is asked by voice, never auto-approved.
    monkeypatch.setattr(displays_linux, "window_target", lambda point=None: None)
    brain, feed, slot = StubBrain(), NullFeed(), AnswerSlot()
    events = []
    tele = SimpleNamespace(event=lambda type_, **f: events.append((type_, f)))
    confirmer = VoiceConfirmer(brain=brain, feed=feed, out=lambda m: None, lang="es",
                               slot=slot, timeout_s=0.3, tele=tele)
    brain.task = "Quiero que cierres la pestaña de YouTube"  # the order asks for a close

    async def main():
        return await asyncio.wait_for(
            confirmer(TAB_CMD, Verdict("confirm", "quits or closes: ctrl+w")), 5)

    # The confirmation still comes (voice): no confirm_auto, just the
    # question. (No answer in time -> the safe default No.)
    assert asyncio.run(main()) is False
    assert any("?" in s for s in brain.spoken)
    assert not [e for e in events if e[0] == "confirm_auto"]


def test_a_typed_kill_is_never_auto_approved_by_the_order():
    brain, slot = StubBrain(), AnswerSlot()
    confirmer = VoiceConfirmer(brain=brain, feed=NullFeed(), out=lambda m: None,
                               lang="es", slot=slot, timeout_s=0.3)
    brain.task = "Cierra la ventana de Firefox"  # the order asks for a close
    kill = parse_line('type "killall firefox"')

    async def main():
        return await asyncio.wait_for(
            confirmer(kill, Verdict("confirm", "quits or closes: killall firefox")), 5)

    # The confirmation still comes (voice): a typed kill is never the order's
    # own approval. (No answer in time -> the safe default No.)
    assert asyncio.run(main()) is False
    assert any("?" in s for s in brain.spoken)


def test_the_question_names_the_tab_not_the_window():
    q_tab = close_question(FAKE_WINDOW, "es", hint=False, want="tab")
    assert "la pestaña" in q_tab and "ventana" not in q_tab
    assert "«YouTube" in q_tab  # the focused window's title IS the tab's
    q_win = close_question(FAKE_WINDOW, "es", hint=False, want="window")
    assert "la ventana" in q_win and "pestaña" not in q_win
    q_en = close_question(FAKE_WINDOW, "en", hint=False, want="tab")
    assert "Close the" in q_en and "tab" in q_en and "window" not in q_en
