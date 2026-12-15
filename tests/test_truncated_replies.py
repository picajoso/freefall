"""Truncated model replies: finish_reason "length" must not run half a command.

The OpenAI-compatible provider records the finish_reason of the last streamed
chunk and raises when the whole budget went to reasoning with no content at
all; the brain refuses to run the text after the last newline of a reply cut
by the length limit. Faked SSE via httpx MockTransport, like
tests/test_provider_sse.py.
"""
import asyncio
import json

import httpx
import pytest

from freefall.act.executor import Executor
from freefall.act.quartz import DryRunBackend
from freefall.brain import Brain, BrainConfig
from freefall.capture.ring import FrameRing
from freefall.clock import SessionClock
from freefall.decide.fake import FakeDecider
from freefall.providers import _http
from freefall.providers.base import Message, ProviderError
from freefall.providers.openai_compatible import OpenAICompatibleProvider
from freefall.safety.gate import SafetyGate
from freefall.safety.killswitch import KillSwitch
from freefall.types import DisplayGeometry, Frame

DISPLAY = DisplayGeometry(1, 0, 0, 1512, 982, 2.0)


def sse(*events) -> str:
    return "".join(f"data: {json.dumps(ev)}\n\n" for ev in events) + "data: [DONE]\n\n"


def delta(text: str) -> dict:
    return {"choices": [{"delta": {"content": text}}]}


def finish(reason: str) -> dict:
    return {"choices": [{"delta": {}, "finish_reason": reason}]}


def make_provider() -> OpenAICompatibleProvider:
    return OpenAICompatibleProvider("test", None, "https://example.invalid")


def stream_once(monkeypatch, body: str, max_tokens: int = 800):
    async def go():
        transport = httpx.MockTransport(lambda _: httpx.Response(200, text=body))
        async with httpx.AsyncClient(transport=transport) as client:
            monkeypatch.setattr(_http, "client", lambda base_url: client)
            p = make_provider()
            chunks = [s async for s in p.stream([Message("user", "hi")], max_tokens=max_tokens)]
        return p, chunks

    return asyncio.run(go())


def test_length_with_empty_content_raises_about_max_tokens(monkeypatch):
    # A reasoning model spent the whole budget thinking: no content at all.
    with pytest.raises(ProviderError, match=r"max_tokens.*600"):
        stream_once(monkeypatch, sse(finish("length")), max_tokens=600)


def test_length_with_content_is_visible_via_finish_reason(monkeypatch):
    p, chunks = stream_once(monkeypatch, sse(delta("press ctrl+t\n"), delta("click 12"), finish("length")))
    assert chunks == ["press ctrl+t\n", "click 12"]
    assert p.timing.finish_reason == "length"


def test_normal_stop_records_finish_reason_stop(monkeypatch):
    p, chunks = stream_once(monkeypatch, sse(delta('done "ok"\n'), finish("stop")))
    assert chunks == ['done "ok"\n']
    assert p.timing.finish_reason == "stop"


def make_brain(p, max_turns: int = 1):
    clock = SessionClock()
    ring = FrameRing()
    ring.push(Frame(b"\xff\xd8jpeg", 1280, 831, clock.now(), display=DISPLAY))
    backend = DryRunBackend()
    ks = KillSwitch()
    decider = FakeDecider({"risk": 0, "step_done": 0.9})
    brain = Brain(
        provider=p,
        decider=decider,
        ring=ring,
        executor=Executor(backend, clock, ks),
        gate=SafetyGate(decider),
        clock=clock,
        killswitch=ks,
        config=BrainConfig(max_turns=max_turns),
        printer=lambda msg: None,
    )
    return brain, backend


def run_brain(monkeypatch, brain, body: str):
    async def go():
        transport = httpx.MockTransport(lambda _: httpx.Response(200, text=body))
        async with httpx.AsyncClient(transport=transport) as client:
            monkeypatch.setattr(_http, "client", lambda base_url: client)
            return await brain.run("open a new tab")

    return asyncio.run(go())


def test_truncated_reply_never_runs_the_partial_last_line(monkeypatch):
    brain, backend = make_brain(make_provider())
    result = run_brain(monkeypatch, brain, sse(delta("press ctrl+t\n"), delta("click 12"), finish("length")))
    assert [t.command for t in result.timings] == ["press ctrl+t"]  # the complete line ran
    kinds = [e.kind for e in backend.posted]
    assert "mouse_down" not in kinds  # "click 12" was cut mid-command, never ran
    assert kinds.count("key_down") == 2  # ctrl and t went down


def test_a_cut_that_is_still_a_valid_command_is_not_run(monkeypatch):
    # "click 1234 567" cut to "click 1234 5" parses as a valid command that
    # clicks the wrong place: only the length flag stops it.
    brain, backend = make_brain(make_provider())
    result = run_brain(monkeypatch, brain, sse(delta("click 1234 567\n"), delta("click 1234 5"), finish("length")))
    assert [t.command for t in result.timings] == ["click 1234 567"]
    assert [e.kind for e in backend.posted].count("mouse_down") == 1  # the complete click ran


def test_a_normal_stop_still_runs_the_last_line_without_newline(monkeypatch):
    brain, backend = make_brain(make_provider())
    result = run_brain(monkeypatch, brain, sse(delta("press ctrl+t\n"), delta("click 10 10"), finish("stop")))
    assert [t.command for t in result.timings] == ["press ctrl+t", "click 10 10"]
    assert "mouse_down" in [e.kind for e in backend.posted]
