"""Pluggable speech-to-text. Specs:

  openai:<model>      OpenAI /v1/audio/transcriptions (e.g. gpt-4o-mini-transcribe)
  groq:<model>        any OpenAI-compatible transcription endpoint via base_urls
  local:<model>       an OpenAI-compatible server on this machine, e.g.
                      tools/local-stt (base_urls.local, default
                      http://127.0.0.1:8085/v1); no API key needed on loopback
  gemini:<model>      Google Gemini generateContent with inline WAV audio
  fake:<text>         returns fixed text (tests)

Every real backend (not fake) applies ~/.config/freefall/stt-corrections.toml
to its transcripts — whole-word replacements like "omarchi" = "Omarchy",
the same file the local server uses for its streaming partials.
"""
from __future__ import annotations

import base64
import io
import os
import re
import time
import tomllib
import wave
from pathlib import Path
from typing import Protocol

import httpx

from ..config import Config, split_spec
from ..providers._http import _safe_error_text, client


LOCAL_STT_URL = "http://127.0.0.1:8085/v1"
CORRECTIONS_PATH = os.environ.get("FREEFALL_STT_CORRECTIONS") or str(
    Path.home() / ".config/freefall/stt-corrections.toml")


class STT(Protocol):
    name: str

    async def transcribe(self, pcm: bytes, rate: int) -> str: ...


def pcm_to_wav(pcm: bytes, rate: int) -> bytes:
    buf = io.BytesIO()
    with wave.open(buf, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(rate)
        w.writeframes(pcm)
    return buf.getvalue()


class OpenAITranscription:
    def __init__(self, model: str, api_key: str | None, base_url: str, vendor: str = "openai",
                 language: str | None = None):
        self.model = model
        self.name = f"{vendor}:{model}"
        self._key = api_key
        self.base_url = base_url
        self.last_ms = 0.0
        # Language sent with every request to servers that honour it (the
        # local STT server reads the `language` form field, tools/local-stt).
        # None = the request carries no language and the server decides.
        self.language = language

    async def transcribe(self, pcm: bytes, rate: int) -> str:
        if not self._key and not _is_loopback_url(self.base_url):
            raise RuntimeError(f"no API key for STT {self.name}")
        data = {"model": self.model, "response_format": "json"}
        if self.language:
            data["language"] = self.language
        t0 = time.perf_counter()
        resp = await client(self.base_url).post(
            f"{self.base_url}/audio/transcriptions",
            headers={"authorization": f"Bearer {self._key}"} if self._key else {},
            data=data,
            files={"file": ("audio.wav", pcm_to_wav(pcm, rate), "audio/wav")},
            timeout=httpx.Timeout(30.0),
        )
        self.last_ms = (time.perf_counter() - t0) * 1000
        if resp.status_code >= 400:
            raise RuntimeError(f"STT HTTP {resp.status_code}: {resp.text[:200]}")
        return (resp.json().get("text") or "").strip()


def _is_loopback_url(url: str) -> bool:
    from urllib.parse import urlsplit

    from ..config import _is_loopback

    try:
        host = urlsplit(url).hostname
    except ValueError:
        return False
    return bool(host) and _is_loopback(host)


class GeminiTranscription:
    _PROMPT = (
        "Transcribe this audio verbatim. Return only the spoken words, "
        "or an empty string if there is no speech."
    )

    def __init__(self, model: str, api_key: str | None, base_url: str):
        self.model = (model or "gemini-3.5-flash-lite").removeprefix("models/")
        self.name = f"gemini:{self.model}"
        self._key = api_key
        self.base_url = base_url
        self.last_ms = 0.0

    async def transcribe(self, pcm: bytes, rate: int) -> str:
        if not self._key:
            raise RuntimeError(f"no API key for STT {self.name}")
        audio_b64 = base64.b64encode(pcm_to_wav(pcm, rate)).decode("ascii")
        payload = {
            "contents": [
                {
                    "role": "user",
                    "parts": [
                        {"inline_data": {"mime_type": "audio/wav", "data": audio_b64}},
                        {"text": self._PROMPT},
                    ],
                }
            ],
            "generationConfig": {"temperature": 0.0, "maxOutputTokens": 256},
        }
        t0 = time.perf_counter()
        resp = await client(self.base_url).post(
            f"{self.base_url}/models/{self.model}:generateContent",
            headers={"x-goog-api-key": self._key, "content-type": "application/json"},
            json=payload,
            timeout=httpx.Timeout(30.0),
        )
        self.last_ms = (time.perf_counter() - t0) * 1000
        if resp.status_code >= 400:
            raise RuntimeError(f"STT HTTP {resp.status_code}: {_safe_error_text(resp.content, 200)}")
        parts = [
            part.get("text", "")
            for cand in resp.json().get("candidates", [])
            for part in cand.get("content", {}).get("parts", [])
            if part.get("text") and not part.get("thought")
        ]
        return "".join(parts).strip()


class FakeSTT:
    def __init__(self, text: str = ""):
        self.text = text
        self.name = "fake"
        self.calls = 0

    async def transcribe(self, pcm: bytes, rate: int) -> str:
        self.calls += 1
        # Partial transcripts grow with audio length, like a real recognizer.
        words = self.text.split()
        secs = len(pcm) / 2 / rate
        n = max(1, min(len(words), int(secs * 3)))
        return " ".join(words[:n])


class Corrections:
    """Whole-word, case-insensitive replacements: "omarchi" = "Omarchy".
    The same file and semantics as tools/local-stt's server (longest pattern
    first, re-read when the file changes), so one corrections file serves
    every STT: the server fixes its own streaming partials, the brain fixes
    whatever a cloud backend (Gemini) or the HTTP final returns."""

    def __init__(self, path: str | os.PathLike[str] | None = None):
        self.path = Path(path) if path is not None else Path(CORRECTIONS_PATH)
        self._mtime: float | None = None
        self._rules: list[tuple[re.Pattern[str], str]] = []

    def _load(self) -> None:
        try:
            mtime = self.path.stat().st_mtime
        except OSError:
            self._mtime, self._rules = None, []
            return
        if mtime == self._mtime:
            return
        try:
            data = tomllib.loads(self.path.read_text(encoding="utf-8"))
        except (OSError, tomllib.TOMLDecodeError):
            return  # keep the previous rules, like the local server does
        rules = []
        for heard, written in sorted(data.items(), key=lambda kv: -len(kv[0])):
            if isinstance(written, str) and heard.strip():
                words = r"\s+".join(re.escape(w) for w in heard.split())
                rules.append((re.compile(rf"(?<!\w){words}(?!\w)", re.IGNORECASE), written))
        self._mtime, self._rules = mtime, rules

    def apply(self, text: str) -> str:
        self._load()
        for pattern, written in self._rules:
            text = pattern.sub(lambda _m, w=written: w, text)
        return text


class CorrectedSTT:
    """An STT backend whose transcripts go through Corrections. The 2026-12-20
    Gemini session heard "Umachí" for Omarchy and fought "javipaz.com" for
    five orders: the corrections file existed but only the LOCAL server read
    it, so a cloud STT returned raw. Wrapped in make_stt for every real
    backend; FakeSTT stays bare (tests assert exact text)."""

    def __init__(self, inner: STT, corrections: Corrections | None = None):
        self.inner = inner
        self.corrections = corrections or Corrections()
        self.name = f"corrected:{inner.name}"

    async def transcribe(self, pcm: bytes, rate: int) -> str:
        return self.corrections.apply(await self.inner.transcribe(pcm, rate))


def make_stt(spec: str, config: Config, language: str | None = None) -> STT:
    """Build the recognizer for `spec`. `language` (e.g. "es") is sent to the
    OpenAI-compatible servers that accept a language hint; Gemini and the
    fake STT ignore it (the Gemini prompt already says "transcribe verbatim").
    Real backends come wrapped in CorrectedSTT (the shared corrections file);
    the fake stays bare so tests keep asserting exact text."""
    vendor, model = split_spec(spec)
    if vendor == "fake":
        return FakeSTT(model)
    if vendor == "local":
        return CorrectedSTT(OpenAITranscription(model, config.api_key(vendor),
                                                config.base_url(vendor) or LOCAL_STT_URL, vendor,
                                                language=language))
    if vendor in {"openai", "groq", "openai-compatible"}:
        return CorrectedSTT(OpenAITranscription(model, config.api_key(vendor),
                                                config.base_url(vendor), vendor,
                                                language=language))
    if vendor == "gemini":
        return CorrectedSTT(GeminiTranscription(model, config.api_key("gemini"),
                                                config.base_url("gemini")))
    raise ValueError(f"unknown STT {spec!r}")
