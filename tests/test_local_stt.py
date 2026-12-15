"""local: STT vendor and the PipeWire microphone source."""
import asyncio

import httpx
import pytest

from freefall.audio import sources
from freefall.audio.stt import LOCAL_STT_URL, OpenAITranscription, make_stt
from freefall.config import Config


def test_local_vendor_defaults_to_loopback_server():
    stt = make_stt("local:cohere-transcribe-2.0-nano", Config())
    assert isinstance(stt, OpenAITranscription)
    assert stt.base_url == LOCAL_STT_URL
    assert stt.name == "local:cohere-transcribe-2.0-nano"


def test_local_vendor_honours_base_urls():
    cfg = Config()
    cfg.base_urls["local"] = "http://127.0.0.1:9999/v1"
    assert make_stt("local:x", cfg).base_url == "http://127.0.0.1:9999/v1"


def test_loopback_needs_no_key_and_sends_no_auth(monkeypatch):
    seen = {}

    def handler(request: httpx.Request) -> httpx.Response:
        seen["auth"] = request.headers.get("authorization")
        return httpx.Response(200, json={"text": " Abre Firefox. "})

    transport = httpx.MockTransport(handler)
    monkeypatch.setattr("freefall.audio.stt.client",
                        lambda base: httpx.AsyncClient(transport=transport))
    stt = OpenAITranscription("m", None, "http://127.0.0.1:8085/v1", "local")
    assert asyncio.run(stt.transcribe(b"\0\0" * 1600, 16000)) == "Abre Firefox."
    assert seen["auth"] is None


def test_remote_still_needs_key():
    stt = OpenAITranscription("m", None, "https://api.example.com/v1", "groq")
    with pytest.raises(RuntimeError, match="no API key"):
        asyncio.run(stt.transcribe(b"\0\0", 16000))


def test_pw_record_cmd_asks_for_raw_pcm():
    cmd = sources.pw_record_cmd(16000, "bluez_input.x")
    assert "--raw" in cmd and cmd[-1] == "-"
    assert cmd[cmd.index("--target") + 1] == "bluez_input.x"
    assert "--target" not in sources.pw_record_cmd(16000)


def test_pw_mic_chunks_reads_fixed_chunks(monkeypatch):
    payload = bytes(range(256)) * 10  # 2560 bytes

    async def fake_exec(*cmd, **kw):
        class P:
            returncode = None
            stdout = asyncio.StreamReader()

            def terminate(self):
                self.returncode = 0

            async def wait(self):
                return 0
        p = P()
        p.stdout.feed_data(payload)
        p.stdout.feed_eof()
        return p

    monkeypatch.setattr(asyncio, "create_subprocess_exec", fake_exec)

    async def collect():
        got = []
        with pytest.raises(RuntimeError, match="pw-record stopped"):
            async for chunk, rate in sources.pw_mic_chunks(16000, 30):
                got.append(chunk)
        return got

    got = asyncio.run(collect())
    assert b"".join(got) == payload
    assert len(got[0]) == 960  # 30 ms at 16 kHz, 2 bytes per sample
