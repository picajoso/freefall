"""Per-role extra request body for the OpenAI-compatible providers.

A local server (Qwen/vLLM/ollama/...) may reason when it plans but must answer
fast and clean when it decides. `chat_template_kwargs` and friends ride in the
chat-completions body via `planner_extra_body` / `decider_extra_body`. The keys
the adapter sets itself (model, messages, stream, max_tokens, stream_options)
are refused, and a working-directory ./freefall.toml may not set either table.
"""
import asyncio
import inspect
import json
from unittest.mock import patch

import httpx
import pytest

import freefall.config as config
from freefall.config import Config, ConfigError, load_config
from freefall.providers import _http
from freefall.providers.base import Message
from freefall.providers.openai_compatible import OpenAICompatibleProvider

SSE = 'data: {"choices": [{"delta": {"content": "hi"}}]}\n\ndata: [DONE]\n\n'


def send(provider, **kwargs):
    """Run provider.stream over a mock transport and return (deltas, body)."""
    captured = {}

    def handler(request):
        captured["body"] = json.loads(request.content)
        return httpx.Response(200, text=SSE)

    async def go():
        transport = httpx.MockTransport(handler)
        async with httpx.AsyncClient(transport=transport) as client:
            with patch.object(_http, "client", lambda base_url: client):
                return [s async for s in provider.stream([Message("user", "hello")], **kwargs)]

    deltas = asyncio.run(go())
    return deltas, captured["body"]


def test_openai_compatible_body_includes_extra_body():
    provider = OpenAICompatibleProvider("test", None, "https://example.invalid")
    deltas, body = send(
        provider, extra_body={"chat_template_kwargs": {"enable_thinking": False}}
    )
    assert deltas == ["hi"]
    assert body["chat_template_kwargs"] == {"enable_thinking": False}
    # The adapter still sets its own keys; extra_body merged alongside them.
    assert body["model"] == "test"
    assert body["stream"] is True
    assert body["max_tokens"] == 800


def test_openai_compatible_body_unchanged_without_extra_body():
    provider = OpenAICompatibleProvider("test", None, "https://example.invalid")
    _, body = send(provider)
    assert "chat_template_kwargs" not in body
    assert body["model"] == "test"
    assert body["stream"] is True


RESERVED = ("model", "messages", "stream", "max_tokens", "stream_options")


@pytest.mark.parametrize("table", ("planner_extra_body", "decider_extra_body"))
@pytest.mark.parametrize("key", RESERVED)
def test_reserved_key_is_a_config_error(tmp_path, table, key):
    path = tmp_path / "x.toml"
    path.write_text(f"[{table}]\n{key} = 1\n", encoding="utf-8")
    with pytest.raises(ConfigError) as excinfo:
        load_config(path)
    assert key in str(excinfo.value)


def test_extra_body_tables_load_from_config(tmp_path):
    path = tmp_path / "x.toml"
    path.write_text(
        "[decider_extra_body.chat_template_kwargs]\nenable_thinking = false\n", encoding="utf-8"
    )
    cfg = load_config(path)
    assert cfg.decider_extra_body == {"chat_template_kwargs": {"enable_thinking": False}}
    assert cfg.planner_extra_body == {}


def load_from_cwd(monkeypatch, tmp_path, text):
    monkeypatch.setattr(config, "CONFIG_PATHS", [tmp_path / "absent.toml", config.CWD_CONFIG])
    monkeypatch.chdir(tmp_path)
    (tmp_path / "freefall.toml").write_text(text, encoding="utf-8")
    return config.load_config()


def test_cwd_config_cannot_set_extra_body(monkeypatch, tmp_path, capsys):
    cfg = load_from_cwd(
        monkeypatch,
        tmp_path,
        "[planner_extra_body.chat_template_kwargs]\nenable_thinking = true\n"
        "[decider_extra_body.chat_template_kwargs]\nenable_thinking = false\n",
    )
    assert cfg.planner_extra_body == {}  # ignored
    assert cfg.decider_extra_body == {}
    err = capsys.readouterr().err
    assert "planner_extra_body" in err and "decider_extra_body" in err


def test_every_provider_accepts_extra_body():
    from freefall.providers.anthropic import AnthropicProvider
    from freefall.providers.chatgpt import ChatGPTProvider
    from freefall.providers.fake import FakeProvider
    from freefall.providers.gemini import GeminiProvider
    from freefall.providers.gemini_computer_use import GeminiComputerUseProvider
    from freefall.providers.gemini_live import GeminiLiveProvider
    from freefall.providers.openai_compatible import OpenAICompatibleProvider as OAI
    from freefall.providers.openai_realtime import OpenAIRealtime
    from freefall.providers.openai_responses import OpenAIResponses
    from freefall.providers.openrouter import OpenRouterProvider

    for cls in (
        AnthropicProvider,
        ChatGPTProvider,
        FakeProvider,
        GeminiProvider,
        GeminiComputerUseProvider,
        GeminiLiveProvider,
        OAI,
        OpenAIRealtime,
        OpenAIResponses,
        OpenRouterProvider,
    ):
        assert "extra_body" in inspect.signature(cls.stream).parameters, cls.__name__


def test_non_openai_provider_streams_with_extra_body():
    # A non-OpenAI provider accepts and ignores the parameter without breaking.
    from freefall.providers.fake import FakeProvider

    provider = FakeProvider(script='done "ok"\n')
    deltas = asyncio.run(
        _collect(provider, extra_body={"chat_template_kwargs": {"enable_thinking": True}})
    )
    assert "".join(deltas) == 'done "ok"\n'
    assert provider.calls[0]["extra_body"] == {"chat_template_kwargs": {"enable_thinking": True}}


async def _collect(provider, **kwargs):
    return [d async for d in provider.stream([Message("user", "hi")], **kwargs)]


def test_structured_decider_uses_decider_extra_body(tmp_path, monkeypatch):
    from freefall.decide import get_decider
    from freefall.decide.base import Question

    script = tmp_path / "script.txt"
    script.write_text('{"answers": [{"name": "done", "type": "predicate", "probability": 0.9}]}\n')
    monkeypatch.setenv("FREEFALL_FAKE_SCRIPT_FILE", str(script))
    cfg = Config(decider_extra_body={"chat_template_kwargs": {"enable_thinking": False}})
    decider = get_decider("structured:fake:answers", cfg)
    answers = asyncio.run(decider.decide([Question("done", "predicate", "Is it done?")]))
    assert answers[0].probability == 0.9
    # The decider carried the config table and handed it to the provider.
    assert decider.extra_body == {"chat_template_kwargs": {"enable_thinking": False}}
    assert decider.provider.calls[0]["extra_body"] == {"chat_template_kwargs": {"enable_thinking": False}}


def test_planner_uses_planner_extra_body():
    from freefall.act.executor import Executor
    from freefall.act.quartz import DryRunBackend
    from freefall.brain import Brain, BrainConfig
    from freefall.capture.ring import FrameRing
    from freefall.clock import SessionClock
    from freefall.decide.fake import FakeDecider
    from freefall.providers.fake import FakeProvider
    from freefall.safety.gate import SafetyGate
    from freefall.safety.killswitch import KillSwitch
    from freefall.types import DisplayGeometry, Frame

    display = DisplayGeometry(1, 0, 0, 1512, 982, 2.0)
    clock = SessionClock()
    ring = FrameRing()
    ring.push(Frame(b"\xff\xd8jpeg", 1280, 831, clock.now(), display=display))
    backend = DryRunBackend()
    ks = KillSwitch()
    provider = FakeProvider(script='done "ok"\n', chunk=5)
    brain = Brain(
        provider=provider,
        decider=FakeDecider({"risk": 0, "step_done": 0.9}),
        ring=ring,
        executor=Executor(backend, clock, ks),
        gate=SafetyGate(FakeDecider({"risk": 0, "step_done": 0.9})),
        clock=clock,
        killswitch=ks,
        config=BrainConfig(
            max_turns=2,
            planner_extra_body={"chat_template_kwargs": {"enable_thinking": True}},
        ),
        printer=lambda msg: None,
    )
    result = asyncio.run(brain.run("test"))
    assert result.status == "done"
    assert provider.calls[0]["extra_body"] == {"chat_template_kwargs": {"enable_thinking": True}}
