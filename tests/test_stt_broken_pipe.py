"""The STT server must not turn a cancelled partial into a journal traceback.

`listen` cancels an in-flight partial transcription the moment the phrase
closes; the server used to answer the write failure with a BrokenPipeError
traceback (session 2026-12-18). The module is imported by path: it is a tool
script, and importing it must stay side-effect free (Models() is lazy)."""
import importlib.util
from pathlib import Path

SERVER = (Path(__file__).resolve().parents[1]
          / "tools" / "local-stt" / "freefall_stt_server.py")


def _load_module():
    spec = importlib.util.spec_from_file_location("freefall_stt_server", SERVER)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


class _VanishedClient:
    """A client socket that is gone: every write fails the way a cancelled
    partial's does."""

    def write(self, data):
        raise BrokenPipeError(32, "Broken pipe")

    def flush(self):
        raise BrokenPipeError(32, "Broken pipe")


def _handler(mod):
    h = mod.Handler.__new__(mod.Handler)
    h.wfile = _VanishedClient()
    h._headers_buffer = []
    h.request_version = "HTTP/1.1"
    h.requestline = "POST /v1/audio/transcriptions HTTP/1.1"
    return h


def test_json_response_swallows_a_vanished_client():
    mod = _load_module()
    _handler(mod)._json(200, {"text": "hola"})  # must not raise


def test_text_response_swallows_a_vanished_client():
    mod = _load_module()
    _handler(mod)._write(200, "text/plain; charset=utf-8", b"hola")  # must not raise
