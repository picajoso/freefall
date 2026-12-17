"""The spoken questions of same-class windows (Task K item 5, evidence item 3
of the 4th real session).

Three windows of the same app at different places on the screen: the question
points at each by its position ("de abajo a la izquierda") — the primary
disambiguator — instead of counting the group. And when no geometry can tell
two same-named windows apart (a hidden twin, no usable title), the question
still falls back to "the other one". Offline: the window resolution is a
replaced displays_linux.window_target, the speech is the StubBrain, the
answer arrives through the AnswerSlot."""
from __future__ import annotations

import asyncio

import pytest

from freefall.capture import displays_linux
from freefall.commands import parse_line
from freefall.listen_confirm import AnswerSlot, VoiceConfirmer
from freefall.safety.gate import Verdict
from test_listen import wait_until
from test_voice_confirm import NullFeed, StubBrain, feed_answer

CLOSE_CMD = parse_line("press super+w")
CLOSE_V = Verdict("confirm", "quits or closes: super+w")
# A 1920x1080 desktop at the origin: the position words point at the screen.
SCREEN = (0, 0, 1920, 1080)
# The real foot window of the 4th session: a shell prompt as title.
PROMPT_TITLE = "javipas@omarchy:~"


def row(address, at, cls="firefox", title="Docs — Mozilla Firefox"):
    return {"class": cls, "title": title, "at": at, "size": (800, 600),
            "pid": 4242, "address": address, "screen": SCREEN}


@pytest.fixture(autouse=True)
def _no_desktop_dialog(monkeypatch):
    monkeypatch.delenv("WAYLAND_DISPLAY", raising=False)


def make_confirmer():
    slot = AnswerSlot()
    brain = StubBrain()
    confirmer = VoiceConfirmer(brain=brain, feed=NullFeed(), out=lambda m: None,
                               lang="es", slot=slot, timeout_s=5.0)
    return confirmer, brain, slot


async def ask_one(confirmer, brain, slot):
    """One close confirmation, answered yes; returns the question spoken."""
    n = len(brain.spoken)
    task = asyncio.create_task(confirmer(CLOSE_CMD, CLOSE_V))
    await wait_until(lambda: len(brain.spoken) > n, "the question was never spoken")
    await feed_answer(slot, "sí")
    assert await asyncio.wait_for(task, 5)
    return brain.spoken[n]


def test_three_windows_of_the_same_app_are_pointed_at_by_position(monkeypatch):
    rows = [row("0x1", (0, 0)), row("0x2", (0, 800)), row("0x3", (900, 0))]
    for r in rows:
        r["class_rows"] = list(rows)
    it = iter(rows)
    monkeypatch.setattr(displays_linux, "window_target",
                        lambda point=None: next(it, rows[-1]))
    monkeypatch.setattr(displays_linux, "is_own_console", lambda pid: False)
    monkeypatch.setattr(displays_linux, "is_agent_console", lambda pid: False)
    confirmer, brain, slot = make_confirmer()

    async def main():
        return [await ask_one(confirmer, brain, slot) for _ in rows]

    questions = asyncio.run(main())
    # each window is pointed at by its place on the screen; no title, no
    # ordinal, and the "sí a todas" hint rides the FIRST question only
    assert questions == [
        "¿Cierro la ventana de navegador Firefox de arriba a la izquierda?"
        " Di sí, no, o sí a todas.",
        "¿Cierro la ventana de navegador Firefox de abajo a la izquierda?",
        "¿Cierro la ventana de navegador Firefox de arriba a la derecha?",
    ]
    assert len(set(questions)) == 3  # never the same sentence twice


def test_a_hidden_twin_is_the_other_one(monkeypatch):
    # no geometry tells them apart (the twin is hidden, not in the clients)
    # and a terminal title is a prompt: never read aloud. The second question
    # must still differ — "la otra" does.
    a = row("0xaaa", (0, 0), cls="foot", title=PROMPT_TITLE)
    b = row("0xbbb", (0, 0), cls="foot", title=PROMPT_TITLE)
    for r in (a, b):
        r["class_rows"] = [r]  # only itself: nothing to count
        r.pop("screen")
    rows = iter((a, b))
    monkeypatch.setattr(displays_linux, "window_target",
                        lambda point=None: next(rows, b))
    monkeypatch.setattr(displays_linux, "is_own_console", lambda pid: False)
    monkeypatch.setattr(displays_linux, "is_agent_console", lambda pid: False)
    confirmer, brain, slot = make_confirmer()

    async def main():
        return [await ask_one(confirmer, brain, slot) for _ in (a, b)]

    first, second = asyncio.run(main())
    assert first == "¿Cierro la ventana de terminal? Di sí, no, o sí a todas."
    assert second != first
    assert second == "¿Cierro la ventana de terminal, la otra?"
