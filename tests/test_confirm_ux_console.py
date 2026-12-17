"""Freefall's own console is never a target (Task H, build item 5).

The live failure: the model pressed the close bind on the foot terminal
where `freefall listen` runs — closing it would close Freefall. A window
whose process is an ANCESTOR of this Freefall process (or that runs the
user's AI agent) is denied WITHOUT asking for close actions: the reason
replaces the gate's so the model learns what not to touch, and the denial
is printed. Offline: the /proc walk runs on a fake process tree."""
from __future__ import annotations

import asyncio
import os

import pytest

from freefall.capture import displays_linux
from freefall.commands import parse_line
from freefall.listen_confirm import (_AGENT_CONSOLE_REASON, _OWN_CONSOLE_REASON,
                                     AnswerSlot, VoiceConfirmer)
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


def make_confirmer(monkeypatch, *, own=False, agent=False):
    monkeypatch.setattr(displays_linux, "window_target", lambda point=None: dict(FAKE_WINDOW))
    monkeypatch.setattr(displays_linux, "is_own_console", lambda pid: own)
    monkeypatch.setattr(displays_linux, "is_agent_console", lambda pid: agent)
    brain = StubBrain()
    feed = NullFeed()
    lines: list[str] = []
    slot = AnswerSlot()
    confirmer = VoiceConfirmer(brain=brain, feed=feed, out=lines.append, lang="es",
                               slot=slot, timeout_s=5.0)
    return confirmer, brain, feed, lines, slot


# ------------------------------------------------------------- the /proc walk

def test_is_own_console_walks_the_parent_chain(monkeypatch):
    me = os.getpid()
    mid, top = me + 1, me + 2  # the window runs the terminal that runs Freefall
    children = {top: [mid], mid: [me]}
    monkeypatch.setattr(displays_linux, "_process_tree", lambda: (children, {}))
    assert displays_linux.is_own_console(top) is True  # grandparent: the terminal
    assert displays_linux.is_own_console(mid) is True  # parent: the shell
    assert displays_linux.is_own_console(me) is True  # this process itself
    assert displays_linux.is_own_console(999999) is False  # an unrelated window
    assert displays_linux.is_own_console(0) is False
    assert displays_linux.is_own_console(-1) is False


def test_the_guard_never_denies_on_a_guess(monkeypatch):
    # any read error answers False: the guard cannot protect what it cannot
    # see, but it never blocks a normal window because /proc was unreadable.
    def boom():
        raise OSError("/proc unreadable")

    monkeypatch.setattr(displays_linux, "_process_tree", boom)
    assert displays_linux.is_own_console(123) is False


# ----------------------------------------------------------- the denial flow

def test_the_own_console_is_denied_without_asking(monkeypatch):
    confirmer, brain, feed, lines, slot = make_confirmer(monkeypatch, own=True)
    verdict = Verdict("confirm", "quits or closes: super+w")

    async def main():
        return await asyncio.wait_for(confirmer(CLOSE_CMD, verdict), 5)

    assert asyncio.run(main()) is False
    assert brain.spoken == []  # no question: the denial is instant
    assert not slot.pending  # and no question was ever opened
    # the model learns what not to touch: the reason replaces the gate's
    assert verdict.reason == _OWN_CONSOLE_REASON
    assert any("refused" in s for s in lines)  # and the session log says it


def test_the_agent_console_is_denied_without_asking(monkeypatch):
    confirmer, brain, feed, lines, slot = make_confirmer(monkeypatch, agent=True)
    verdict = Verdict("confirm", "quits or closes: super+w")

    async def main():
        return await asyncio.wait_for(confirmer(CLOSE_CMD, verdict), 5)

    assert asyncio.run(main()) is False
    assert brain.spoken == []
    assert verdict.reason == _AGENT_CONSOLE_REASON


def test_a_normal_window_is_still_asked(monkeypatch):
    confirmer, brain, feed, lines, slot = make_confirmer(monkeypatch)

    async def main():
        task = asyncio.create_task(
            confirmer(CLOSE_CMD, Verdict("confirm", "quits or closes: super+w")))
        await wait_until(lambda: brain.spoken, "the question was never spoken")
        await feed_answer(slot, "sí")
        return await asyncio.wait_for(task, 5)

    assert asyncio.run(main()) is True
    assert brain.spoken[0].startswith("¿Cierro la ventana de navegador Firefox")


def test_a_non_closing_action_never_consults_the_guard(monkeypatch):
    # the guard exists for CLOSE actions: a risky click on a console window
    # is still asked about (and a yes there is the user's own choice).
    confirmer, brain, feed, lines, slot = make_confirmer(monkeypatch, own=True)
    verdict = Verdict("confirm", "risk 0.83 >= 0.6")

    async def main():
        task = asyncio.create_task(confirmer(parse_line("click 640 360"), verdict))
        await wait_until(lambda: brain.spoken, "the question was never spoken")
        await feed_answer(slot, "sí")
        return await asyncio.wait_for(task, 5)

    assert asyncio.run(main()) is True
    assert verdict.reason == "risk 0.83 >= 0.6"  # never replaced: not denied
