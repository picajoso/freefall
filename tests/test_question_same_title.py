"""The spoken questions of same-title windows (Task K, item 5).

Three windows with the same title: three consecutive close confirmations
must never ask the same sentence twice — each question counts the windows
sharing the name ("la primera de las tres"...) from the clients geometry.
And when no geometry can tell two same-named windows apart (a hidden
twin), the question falls back to "the other one". Offline: the window
resolution is a replaced displays_linux.window_target, the speech is the
StubBrain, the answer arrives through the AnswerSlot."""
from __future__ import annotations

import asyncio

import pytest

from freefall.capture import displays_linux
from freefall.commands import parse_line
from freefall.listen_confirm import AnswerSlot, VoiceConfirmer
from freefall.safety.gate import Verdict
from test_listen import wait_until
from test_voice_confirm import NullFeed, StubBrain, feed_answer

TITLE = "DuckDuckGo - Protección. Privacidad. Tranquilidad. — Mozilla Firefox"
CLOSE_CMD = parse_line("press super+w")
CLOSE_V = Verdict("confirm", "quits or closes: super+w")
NAME = "Firefox «DuckDuckGo - Protección. Privacidad. Tranquilidad»"


def row(address, at):
    return {"class": "firefox", "title": TITLE, "at": at, "size": (800, 600),
            "pid": 4242, "address": address, "peers": []}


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


def test_three_same_title_windows_never_share_a_question(monkeypatch):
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
    # each window is counted in reading order: top left first, top right
    # second, the one below third
    assert questions == [
        f"¿Cierro la ventana de {NAME}, la primera de las tres? Di sí, no, o sí a todas.",
        f"¿Cierro la ventana de {NAME}, la tercera de las tres? Di sí, no, o sí a todas.",
        f"¿Cierro la ventana de {NAME}, la segunda de las tres? Di sí, no, o sí a todas.",
    ]
    assert len(set(questions)) == 3  # never the same sentence twice


def test_a_hidden_twin_is_the_other_one(monkeypatch):
    # no geometry tells them apart (the twin is hidden, not in the clients):
    # the second question must still differ — "la otra" does
    a, b = row("0xaaa", (0, 0)), row("0xbbb", (0, 0))
    for r in (a, b):
        r["class_rows"] = [r]  # only itself: nothing to count
    rows = iter((a, b))
    monkeypatch.setattr(displays_linux, "window_target",
                        lambda point=None: next(rows, b))
    monkeypatch.setattr(displays_linux, "is_own_console", lambda pid: False)
    monkeypatch.setattr(displays_linux, "is_agent_console", lambda pid: False)
    confirmer, brain, slot = make_confirmer()

    async def main():
        return [await ask_one(confirmer, brain, slot) for _ in (a, b)]

    first, second = asyncio.run(main())
    assert first == f"¿Cierro la ventana de {NAME}? Di sí, no, o sí a todas."
    assert second != first
    assert f"¿Cierro la ventana de {NAME}, la otra?" in second
