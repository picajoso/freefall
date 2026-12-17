"""The answer prompt in the status file (Task M, build item 3).

While a confirmation question is open the status file carries `say` (the
question) AND the optional `prompt` — what the bar asks the user to say
("sí / no", or "sí / no / sí a todas" when the bulk answer works). It is
cleared as soon as an answer is heard. Offline: the window resolution is a
replaced displays_linux.window_target, the status stand-in records every
update."""
from __future__ import annotations

import asyncio
import json

import pytest

from freefall.capture import displays_linux
from freefall.commands import parse_line
from freefall.listen_confirm import AnswerSlot, VoiceConfirmer
from freefall.safety.gate import Verdict
from freefall.status import PROMPT_MAX, StatusFeed, clean_prompt
from test_listen import wait_until
from test_voice_confirm import NullFeed, StubBrain, feed_answer

FAKE_WINDOW = {"class": "firefox", "title": "DuckDuckGo", "at": (0, 0),
               "size": (800, 600), "pid": 1, "address": "0x1", "peers": []}
CLOSE_CMD = parse_line("press super+w")


@pytest.fixture(autouse=True)
def _window(monkeypatch):
    monkeypatch.setattr(displays_linux, "window_target", lambda point=None: FAKE_WINDOW)
    monkeypatch.setattr(displays_linux, "is_own_console", lambda pid: False)
    monkeypatch.setattr(displays_linux, "is_agent_console", lambda pid: False)


def make_confirmer(**kw):
    brain, feed, slot = StubBrain(), NullFeed(), AnswerSlot()
    lines: list[str] = []
    return (VoiceConfirmer(brain=brain, feed=feed, out=lines.append, lang="es",
                           slot=slot, **kw), brain, feed, lines, slot)


def test_clean_prompt_fixes_the_contract_shape():
    assert clean_prompt("sí / no") == "sí / no"
    assert clean_prompt(None) is None
    assert clean_prompt("") is None  # empty drops the key
    assert clean_prompt("  sí / no  ") == "sí / no"  # trimmed
    long = clean_prompt("x" * 100)
    assert len(long) == PROMPT_MAX == 40  # the untrusted string is truncated


def test_the_status_feed_writes_and_drops_the_prompt_key(tmp_path):
    path = tmp_path / "status.json"
    feed = StatusFeed(path)
    feed.update(phase="confirming", say="¿Cierro la ventana?", prompt="sí / no")
    assert json.loads(path.read_text())["prompt"] == "sí / no"
    feed.update(prompt=None)
    assert "prompt" not in json.loads(path.read_text())  # absent, not null


def test_a_gate_question_offers_the_bulk_answer_and_clears_it():
    # A window close is a gate confirmation: the prompt lists the bulk answer.
    # It is written while the question is open and cleared as the last word.
    confirmer, brain, feed, lines, slot = make_confirmer(timeout_s=5.0)

    async def main():
        task = asyncio.create_task(confirmer(CLOSE_CMD, Verdict("confirm", "quits: super+w")))
        await wait_until(lambda: any("prompt" in u for u in feed.updates),
                         "the prompt was never written")
        await feed_answer(slot, "sí")
        return await asyncio.wait_for(task, 5)

    assert asyncio.run(main()) is True
    assert any(u.get("prompt") == "sí / no / sí a todas" for u in feed.updates)
    assert feed.updates[-1].get("prompt") is None  # cleared as the last word


def test_an_ask_question_is_plain_yes_no():
    # An ask line has no bulk answer: the prompt is plain yes/no.
    confirmer, brain, feed, lines, slot = make_confirmer(timeout_s=5.0)
    cmd = parse_line('ask "¿Cierro la ventana?"')

    async def main():
        task = asyncio.create_task(confirmer(cmd, Verdict("confirm", "the agent asks")))
        await wait_until(lambda: any("prompt" in u for u in feed.updates),
                         "the prompt was never written")
        await feed_answer(slot, "sí")
        return await asyncio.wait_for(task, 5)

    assert asyncio.run(main()) is True
    prompts = [u["prompt"] for u in feed.updates if u.get("prompt")]
    assert prompts == ["sí / no"]
