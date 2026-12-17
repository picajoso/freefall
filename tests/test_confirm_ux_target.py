"""The confirmation highlight in the status file (Task H, build item 2).

The window a close action acts on is written to the status file as
`target` (rectangle in Hyprland global coordinates + short label) while
the question is open and cleared as soon as it is answered — another agent
draws it. Offline: the window resolution is a replaced displays_linux
.window_target, the status stand-in records every update."""
from __future__ import annotations

import asyncio
import json
from types import SimpleNamespace

import pytest

from freefall.capture import displays_linux
from freefall.commands import Command, parse_line
from freefall.listen_confirm import AnswerSlot, VoiceConfirmer
from freefall.safety.gate import ConfirmTarget, Verdict
from freefall.status import StatusFeed, clean_target
from test_listen import wait_until
from test_voice_confirm import NullFeed, StubBrain, feed_answer

# The window of the real session: a DuckDuckGo page in Firefox, rectangle in
# Hyprland global layout coordinates (at/size, logical px, offsets included).
FAKE_WINDOW = {
    "class": "firefox",
    "title": "DuckDuckGo - Protección. Privacidad. Tranquilidad. — Mozilla Firefox",
    "at": (1280, 40), "size": (1270, 690), "pid": 4242, "address": "0xabc123",
    "peers": [],
}
LABEL = "Firefox «DuckDuckGo - Protección. Privacidad. Tranquilidad»"
CLOSE_CMD = parse_line("press super+w")
CLOSE_VERDICT = lambda: Verdict("confirm", "quits or closes: super+w")


@pytest.fixture(autouse=True)
def _no_console_denial(monkeypatch):
    """The target tests ask about a NORMAL window: the console guard is
    replaced (the console tests in test_confirm_ux_console.py own that)."""
    monkeypatch.setattr(displays_linux, "is_own_console", lambda pid: False)
    monkeypatch.setattr(displays_linux, "is_agent_console", lambda pid: False)


def make_confirmer(monkeypatch, *, window=FAKE_WINDOW, recorded=None):
    """A confirmer whose window resolution returns `window` (None: the window
    cannot be known — hyprctl unavailable); `recorded`, when given, collects
    the point each resolution was asked about."""
    def fake(point=None):
        if recorded is not None:
            recorded.append(point)
        return window

    monkeypatch.setattr(displays_linux, "window_target", fake)
    brain = StubBrain()
    feed = NullFeed()
    lines: list[str] = []
    slot = AnswerSlot()
    confirmer = VoiceConfirmer(brain=brain, feed=feed, out=lines.append, lang="es",
                               slot=slot, timeout_s=5.0)
    return confirmer, brain, feed, lines, slot


def test_the_question_names_the_resolved_window(monkeypatch):
    confirmer, brain, feed, lines, slot = make_confirmer(monkeypatch)

    async def main():
        task = asyncio.create_task(confirmer(CLOSE_CMD, CLOSE_VERDICT()))
        await wait_until(lambda: brain.spoken, "the question was never spoken")
        await feed_answer(slot, "sí")
        return await asyncio.wait_for(task, 5)

    assert asyncio.run(main()) is True
    # evidence item 3: the class as the user names the app and the title cut
    # to 4 words (never a prompt or a path) — a SHORT question
    assert brain.spoken[0] == ("¿Cierro la ventana de navegador Firefox"
                               " «DuckDuckGo - Protección. Privacidad»?"
                               " Di sí, no, o sí a todas.")


def test_the_target_is_written_while_confirming_and_cleared_right_after(monkeypatch):
    confirmer, brain, feed, lines, slot = make_confirmer(monkeypatch)

    async def main():
        task = asyncio.create_task(confirmer(CLOSE_CMD, CLOSE_VERDICT()))
        await wait_until(lambda: any("target" in u for u in feed.updates),
                         "the target was never written")
        await feed_answer(slot, "sí")
        await asyncio.wait_for(task, 5)

    asyncio.run(main())
    written = [u["target"] for u in feed.updates if u.get("target") is not None]
    assert written == [{"x": 1280, "y": 40, "w": 1270, "h": 690, "label": LABEL}]
    assert feed.updates[-1].get("target") is None  # cleared as the last word


def test_a_press_asks_about_the_focused_window(monkeypatch):
    # a key press has no screen point: the resolution asks for the FOCUSED
    # window (point None), what the press acts on.
    recorded: list = []
    confirmer, brain, feed, lines, slot = make_confirmer(monkeypatch, recorded=recorded)

    async def main():
        task = asyncio.create_task(confirmer(CLOSE_CMD, CLOSE_VERDICT()))
        await wait_until(lambda: brain.spoken, "the question was never spoken")
        await feed_answer(slot, "sí")
        return await asyncio.wait_for(task, 5)

    asyncio.run(main())
    assert recorded == [None]


def test_a_close_button_click_resolves_the_window_under_the_point(monkeypatch):
    # a click on a window's close button is a window action like any close
    # bind: the resolution asks for the window under the action point, with
    # the frame mapped to global coordinates.
    recorded: list = []
    confirmer, brain, feed, lines, slot = make_confirmer(monkeypatch, recorded=recorded)
    from freefall.act.mapping import Mapping
    monkeypatch.setattr(Mapping, "for_frame", classmethod(
        lambda cls, frame: SimpleNamespace(to_global=lambda x, y: (x + 7, y + 3))))
    cmd = Command(verb="el_press",
                  args={"keys": ["return"],
                        "element": {"role": "AXButton", "title": "Close"}},
                  raw="el_press #3")
    target = ConfirmTarget(frame=SimpleNamespace(), point=(640, 360))

    async def main():
        task = asyncio.create_task(confirmer(cmd, Verdict("confirm", "risk 0.83"), target))
        await wait_until(lambda: brain.spoken, "the question was never spoken")
        await feed_answer(slot, "sí")
        return await asyncio.wait_for(task, 5)

    assert asyncio.run(main()) is True
    assert recorded == [(647, 363)]  # the action point, mapped to global


def test_an_unresolvable_window_is_never_a_guess(monkeypatch):
    # hyprctl unavailable: the question falls back to the generic phrase and
    # no highlight is written — never a window made up.
    confirmer, brain, feed, lines, slot = make_confirmer(monkeypatch, window=None)

    async def main():
        task = asyncio.create_task(confirmer(CLOSE_CMD, CLOSE_VERDICT()))
        await wait_until(lambda: brain.spoken, "the question was never spoken")
        await feed_answer(slot, "sí")
        return await asyncio.wait_for(task, 5)

    assert asyncio.run(main()) is True
    assert brain.spoken[0] == "¿Cierro la ventana o la aplicación? Di sí, no, o sí a todas."
    # no highlight was ever written (the final clear keeps the key out of the
    # document: update(target=None) drops it)
    assert not any(u.get("target") is not None for u in feed.updates)


def test_clean_target_fixes_the_contract_shape():
    good = {"x": 1, "y": 2, "w": 3, "h": 4, "label": "Firefox «DuckDuckGo»"}
    assert clean_target(good) == good
    assert clean_target(None) is None
    assert clean_target("nonsense") is None
    assert clean_target({"x": "a", "y": 0, "w": 0, "h": 0}) is None
    long = clean_target({"x": 0, "y": 0, "w": 0, "h": 0, "label": "x" * 100})
    assert len(long["label"]) == 60  # the untrusted label is truncated


def test_the_status_feed_writes_and_drops_the_target_key(tmp_path):
    path = tmp_path / "status.json"
    feed = StatusFeed(path)
    feed.update(phase="confirming",
                target={"x": 1, "y": 2, "w": 3, "h": 4, "label": "Firefox «DuckDuckGo»"})
    doc = json.loads(path.read_text())
    assert doc["target"] == {"x": 1, "y": 2, "w": 3, "h": 4, "label": "Firefox «DuckDuckGo»"}
    feed.update(target=None)
    assert "target" not in json.loads(path.read_text())  # absent, not null: schema v stays 1
