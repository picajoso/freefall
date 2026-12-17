"""The bulk answer: "sí a todas" (Task H, build item 4).

One bulk answer approves this confirmation AND every later confirmation of
the SAME action kind for the rest of the CURRENT order — each then
announced briefly by voice with the highlight, no waiting. order_loop
calls reset_order when the next order starts, so the approvals never leak
into a later task. Offline: the window resolution is a replaced
displays_linux.window_target."""
from __future__ import annotations

import asyncio
from types import SimpleNamespace

import pytest

from freefall.capture import displays_linux
from freefall.commands import parse_line
from freefall.listen_confirm import (AnswerSlot, VoiceConfirmer,
                                     install_voice_confirm)
from freefall.safety.gate import Verdict
from test_listen import wait_until
from test_voice_confirm import NullFeed, StubBrain, feed_answer

FAKE_WINDOW = {
    "class": "firefox",
    "title": "DuckDuckGo - Protección. Privacidad. Tranquilidad. — Mozilla Firefox",
    "at": (1280, 40), "size": (1270, 690), "pid": 4242, "address": "0xabc123",
    "peers": [],
}
CLOSE_CMD = parse_line("press super+w")
OTHER_CMD = parse_line("press cmd+q")


def close_verdict(cmd):
    return Verdict("confirm", f"quits or closes: {cmd.raw}")


@pytest.fixture(autouse=True)
def _fake_window(monkeypatch):
    """A normal Firefox window, resolvable; the console guard never fires."""
    monkeypatch.setattr(displays_linux, "window_target", lambda point=None: dict(FAKE_WINDOW))
    monkeypatch.setattr(displays_linux, "is_own_console", lambda pid: False)
    monkeypatch.setattr(displays_linux, "is_agent_console", lambda pid: False)


def make_confirmer(tele=None):
    brain = StubBrain()
    feed = NullFeed()
    lines: list[str] = []
    slot = AnswerSlot()
    confirmer = VoiceConfirmer(brain=brain, feed=feed, out=lines.append, lang="es",
                               slot=slot, timeout_s=5.0, tele=tele)
    return confirmer, brain, feed, lines, slot


def test_the_bulk_answer_approves_the_later_confirmations_of_the_same_kind():
    events: list[tuple] = []
    tele = SimpleNamespace(event=lambda type_, **fields: events.append((type_, fields)))
    confirmer, brain, feed, lines, slot = make_confirmer(tele=tele)

    async def main():
        task = asyncio.create_task(confirmer(CLOSE_CMD, close_verdict(CLOSE_CMD)))
        await wait_until(lambda: brain.spoken, "the question was never spoken")
        await feed_answer(slot, "sí a todas")
        first = await asyncio.wait_for(task, 5)
        # the same bind on the next window: ONE kind, no second question
        second = await asyncio.wait_for(confirmer(CLOSE_CMD, close_verdict(CLOSE_CMD)), 5)
        # the auto-approved action is announced briefly (a background task):
        # the RIGHT thing named (Task O item 3) — super+w is a WINDOW
        await wait_until(lambda: any(s.startswith("Cierro la ventana «") for s in brain.spoken),
                         "the auto-approved action was never announced")
        return first, second

    assert asyncio.run(main()) == (True, True)
    # announced briefly by voice, never asked: the slot never reopened
    assert not slot.pending
    assert any(s.startswith("Cierro la ventana «DuckDuckGo") for s in brain.spoken)
    # the auto-approved action is still named in the highlight
    assert any(u.get("say", "").startswith("Cierro la ventana «") for u in feed.updates)
    kinds = [e for e in events if e[0] == "confirm_auto"]
    assert len(kinds) == 1
    assert kinds[0][1]["kind"].startswith("press:")  # super+w: one kind
    asked = [e for e in events if e[0] == "confirm_answer"]
    assert asked == [("confirm_answer", {"heard": "sí a todas", "result": "all"})]


def test_a_different_action_kind_asks_again():
    # "sí a todas" covers the KIND, not the session: a different bind is a
    # new kind and the question comes back.
    confirmer, brain, feed, lines, slot = make_confirmer()

    async def main():
        task = asyncio.create_task(confirmer(CLOSE_CMD, close_verdict(CLOSE_CMD)))
        await wait_until(lambda: brain.spoken, "the question was never spoken")
        await feed_answer(slot, "sí a todas")
        await asyncio.wait_for(task, 5)
        task2 = asyncio.create_task(confirmer(OTHER_CMD, close_verdict(OTHER_CMD)))
        await wait_until(lambda: len(brain.spoken) > 1, "the new kind was never asked")
        await feed_answer(slot, "no")
        return await asyncio.wait_for(task2, 5)

    assert asyncio.run(main()) is False


def test_the_approvals_last_only_for_the_current_order():
    # order_loop calls reset_order when the next order starts: the bulk
    # answer of the previous order is spent, the same bind asks again.
    confirmer, brain, feed, lines, slot = make_confirmer()

    async def main():
        task = asyncio.create_task(confirmer(CLOSE_CMD, close_verdict(CLOSE_CMD)))
        await wait_until(lambda: brain.spoken, "the question was never spoken")
        await feed_answer(slot, "sí a todas")
        await asyncio.wait_for(task, 5)
        confirmer.reset_order()  # a NEW order starts
        task2 = asyncio.create_task(confirmer(CLOSE_CMD, close_verdict(CLOSE_CMD)))
        await wait_until(lambda: len(brain.spoken) > 1, "the new order never asked")
        await feed_answer(slot, "sí")
        return await asyncio.wait_for(task2, 5)

    assert asyncio.run(main()) is True


def test_install_wires_the_voice_confirmer_into_the_gate():
    # one install covers every confirmation of the session (the ask path
    # goes through the same gate.confirm); the dialog flag and the session's
    # telemetry travel along.
    gate = SimpleNamespace(confirm=None, closes=lambda cmd: None)
    tele = SimpleNamespace()
    session = SimpleNamespace(gate=gate, brain=StubBrain(), tele=tele, killswitch=None)
    slot = install_voice_confirm(session, NullFeed(), lambda msg: None, "es", dialog=True)
    confirmer = gate.confirm
    assert isinstance(confirmer, VoiceConfirmer)
    assert confirmer.dialog is True  # --confirm-dialog turned the dialog back on
    assert confirmer.gate is gate  # the gate travels along: its closes(cmd)
    assert confirmer.tele is tele  # the session's telemetry logs every answer
    assert confirmer.slot is slot  # order_loop feeds the very same slot
