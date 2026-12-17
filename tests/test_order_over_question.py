"""A new order cancels the question (Task O item 5; 7th session, evidence 4).

While a question was open, NEW ORDERS ("Busca el vídeo de la demo de
OpenAI Skydive en YouTube", "Abre el vídeo de Skydive de OpenAI") were
consumed as "unclear" answers ("No te he entendido: ¿sí o no?") and never
ran. Now an utterance that is not a yes/no/all answer and has >= 3 words
is NO for the question AND queued as the next order (heard kind
"order_over_question"). Only SHORT unclear utterances (< 3 words) get ONE
re-ask; a second unclear is NO, no more re-asks. A yes answer still wins.
Offline: stub brain, AnswerSlot, no mic, no audio."""
from __future__ import annotations

import asyncio
from types import SimpleNamespace

import pytest

from freefall.commands import parse_line
from freefall.listen import order_loop
from freefall.listen_confirm import AnswerSlot, VoiceConfirmer
from freefall.safety.gate import Verdict
from test_listen import make_session, wait_until
from test_voice_confirm import NullFeed, StubBrain, feed_answer

CLOSE_CMD = parse_line("press cmd+q")
CLOSE_V = Verdict("confirm", "quits or closes: cmd+q")
NEW_ORDER = "Busca el vídeo de la demo de OpenAI Skydive en YouTube"


@pytest.fixture(autouse=True)
def _no_desktop_dialog(monkeypatch):
    monkeypatch.delenv("WAYLAND_DISPLAY", raising=False)


@pytest.fixture(autouse=True)
def _no_window_target(monkeypatch):
    """Offline: the question never names a real window (the generic phrase
    is asked when the window cannot be resolved), and the console guard
    never fires on the machine running the tests."""
    from freefall.capture import displays_linux

    monkeypatch.setattr(displays_linux, "window_target", lambda point=None: None)
    monkeypatch.setattr(displays_linux, "is_own_console", lambda pid: False)
    monkeypatch.setattr(displays_linux, "is_agent_console", lambda pid: False)


def make_confirmer(timeout_s=5.0):
    events: list[tuple] = []
    tele = SimpleNamespace(event=lambda type_, **f: events.append((type_, f)))
    brain, feed, slot = StubBrain(), NullFeed(), AnswerSlot()
    confirmer = VoiceConfirmer(brain=brain, feed=feed, out=lambda m: None,
                               lang="es", slot=slot, timeout_s=timeout_s, tele=tele)
    return confirmer, brain, feed, slot, events


def test_a_new_order_over_a_question_is_no_and_is_queued():
    confirmer, brain, feed, slot, events = make_confirmer()
    seen: list[str] = []
    slot.new_order_hook = seen.append  # order_loop wires this to the orders queue

    async def main():
        task = asyncio.create_task(confirmer(CLOSE_CMD, CLOSE_V))
        await wait_until(lambda: brain.spoken, "the question was never spoken")
        await feed_answer(slot, NEW_ORDER)  # a NEW ORDER, not an answer
        return await asyncio.wait_for(task, 5)

    assert asyncio.run(main()) is False  # NO for the question
    assert seen == [NEW_ORDER]  # ...and queued as the next order
    # no re-ask for a new order: it was never "unclear"
    assert not any("No te he entendido" in s for s in brain.spoken)
    answers = [e for e in events if e[0] == "confirm_answer"]
    assert answers == [("confirm_answer", {"heard": NEW_ORDER,
                                           "result": "order_over_question"})]


def test_order_loop_wires_the_new_order_hook(tmp_path):
    # The wiring: order_loop attaches the hook to the slot, so a new order
    # over an open question is queued instead of lost.
    session = make_session(tmp_path, 'done "ok"\n')
    orders: asyncio.Queue = asyncio.Queue()
    slot = AnswerSlot()

    async def main():
        task = asyncio.create_task(order_loop(session, orders, wake="",
                                              feed=NullFeed(),
                                              out=lambda m: None,
                                              answers=slot))
        await wait_until(lambda: slot.new_order_hook is not None,
                         "the hook was never wired")
        orders.put_nowait(("stop", ""))
        return await task

    assert asyncio.run(main()) == 0


def test_a_short_unclear_gets_one_reask_then_a_second_unclear_is_no():
    confirmer, brain, feed, slot, events = make_confirmer()
    seen: list[str] = []
    slot.new_order_hook = seen.append

    async def main():
        task = asyncio.create_task(confirmer(CLOSE_CMD, CLOSE_V))
        await wait_until(lambda: brain.spoken, "the question was never spoken")
        await feed_answer(slot, "mmm")  # short, unclear: ONE re-ask
        await wait_until(lambda: any("No te he entendido" in s for s in brain.spoken),
                         "the question was never re-asked")
        await wait_until(lambda: slot.pending, "the second question never opened")
        assert slot.feed("final", "mhh")  # short, unclear AGAIN: No
        return await asyncio.wait_for(task, 5)

    assert asyncio.run(main()) is False
    reasks = [s for s in brain.spoken if "No te he entendido" in s]
    assert len(reasks) == 1  # exactly ONE re-ask, never more
    assert seen == []  # a short unclear is NOT a new order


def test_a_yes_answer_still_wins_and_is_not_queued():
    confirmer, brain, feed, slot, events = make_confirmer()
    seen: list[str] = []
    slot.new_order_hook = seen.append

    async def main():
        task = asyncio.create_task(confirmer(CLOSE_CMD, CLOSE_V))
        await wait_until(lambda: brain.spoken, "the question was never spoken")
        await feed_answer(slot, "sí")
        return await asyncio.wait_for(task, 5)

    assert asyncio.run(main()) is True
    assert seen == []  # a yes answer is never a new order
