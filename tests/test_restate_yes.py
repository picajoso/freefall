"""A re-stated order is a YES (the 4th real session, evidence item 2):
answering "¿Cierro la ventana …?" by repeating the order ("Cierra la ventana
de terminal de abajo a la derecha") used to be "unclear" — re-asked once and
then counted as No. Now the re-statement of the pending action (the running
order comes back, or a close verb + the target's name) is an approval.
Offline: the question parsing is a pure function; the end-to-end test uses
the voice-confirm harness (stub brain, fake window, AnswerSlot)."""
from __future__ import annotations

import asyncio

from freefall.capture import displays_linux
from freefall.commands import parse_line
from freefall.listen_confirm import AnswerSlot, VoiceConfirmer, restates_action
from freefall.safety.gate import Verdict
from test_listen import wait_until
from test_voice_confirm import NullFeed, StubBrain, feed_answer

CLOSE_CMD = parse_line("press super+w")
CLOSE_V = Verdict("confirm", "quits or closes: super+w")
# The real foot window of the 4th session: a shell prompt as title.
FOOT = {"class": "foot", "title": "javipas@omarchy:~", "at": (0, 0),
        "size": (800, 600), "pid": 4242, "address": "0x1", "peers": []}


def test_a_close_verb_plus_the_target_is_a_restatement():
    assert restates_action("Cierra la ventana de terminal de abajo a la derecha",
                           info=FOOT) is True
    # the app's own name counts as a target word too
    assert restates_action("cierra el Foot", info=FOOT) is True
    # a close verb with NO target word is not a re-statement
    assert restates_action("cierra", info=FOOT) is False
    # no close verb: never a re-statement
    assert restates_action("la ventana de terminal", info=FOOT) is False


def test_the_running_order_coming_back_is_a_restatement():
    order = "Cierra la ventana de Firefox de abajo a la izquierda"
    assert restates_action(order, order=order) is True
    # a partial re-statement (missing a content word) is not
    assert restates_action("Cierra la ventana", order=order) is False
    # with no order text and no target words: nothing to restate
    assert restates_action("close it", order="") is False


def test_an_unclear_answer_stays_unclear():
    assert restates_action("hola", info=FOOT) is False
    assert restates_action("la otra", info=FOOT) is False
    assert restates_action("", info=FOOT) is False


def test_the_confirmer_takes_a_restated_order_as_yes(monkeypatch):
    # End to end: the question is asked, the user re-states the order, the
    # confirmation is approved — no re-ask, no timeout.
    monkeypatch.setattr(displays_linux, "window_target", lambda point=None: FOOT)
    monkeypatch.setattr(displays_linux, "is_own_console", lambda pid: False)
    monkeypatch.setattr(displays_linux, "is_agent_console", lambda pid: False)
    slot = AnswerSlot()
    brain = StubBrain()
    confirmer = VoiceConfirmer(brain=brain, feed=NullFeed(), out=lambda m: None,
                               lang="es", slot=slot, timeout_s=5.0)

    async def main():
        task = asyncio.create_task(confirmer(CLOSE_CMD, CLOSE_V))
        await wait_until(lambda: brain.spoken, "the question was never spoken")
        await feed_answer(slot, "Cierra la ventana de terminal de abajo a la derecha")
        return await asyncio.wait_for(task, 5)

    assert asyncio.run(main()) is True


def test_the_confirmer_takes_the_running_order_back_as_yes(monkeypatch):
    # The answer repeats the ORDER TEXT (brain.task), not the question. The
    # order asks for closing a TAB while the gate confirms super+w (a
    # WINDOW): the order is NOT the approval of THIS action (Task O item 2),
    # so the question comes back and the re-stated order is a YES.
    monkeypatch.setattr(displays_linux, "window_target", lambda point=None: FOOT)
    monkeypatch.setattr(displays_linux, "is_own_console", lambda pid: False)
    monkeypatch.setattr(displays_linux, "is_agent_console", lambda pid: False)
    slot = AnswerSlot()
    brain = StubBrain()
    brain.task = "Cierra la pestaña de abajo a la derecha"
    confirmer = VoiceConfirmer(brain=brain, feed=NullFeed(), out=lambda m: None,
                               lang="es", slot=slot, timeout_s=5.0)

    async def main():
        task = asyncio.create_task(confirmer(CLOSE_CMD, CLOSE_V))
        await wait_until(lambda: brain.spoken, "the question was never spoken")
        await feed_answer(slot, "Cierra la pestaña de abajo a la derecha")
        return await asyncio.wait_for(task, 5)

    assert asyncio.run(main()) is True
