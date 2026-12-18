#!/usr/bin/env python3
"""Local speech-to-text server for Freefall: two CPU models, nothing leaves the machine.

* Final transcripts: Cohere Transcribe 2 Nano (transformers), behind an
  OpenAI-compatible ``POST /v1/audio/transcriptions`` on 127.0.0.1.
* Live partials while you speak: NVIDIA Nemotron 3.5 ASR Streaming (sherpa-onnx)
  over a Unix socket. The client writes raw 16 kHz mono s16le PCM and reads one
  JSON object per line: {"partial": text}, {"endpoint": text} when the speaker
  pauses, and {"final": text} after the client shuts down its write side.

Both transcripts go through a replacement dictionary (``FREEFALL_STT_CORRECTIONS``,
default ~/.config/freefall/stt-corrections.toml), re-read when it changes.

The HTTP port answers at once; requests wait while the models load (~3 s).
With no request for ``FREEFALL_STT_IDLE_S`` seconds (default 300) the server
exits, so it holds no RAM while unused. Start it again on demand, e.g.
``systemctl --user start freefall-stt``.

Env: FREEFALL_STT_PORT (8085), FREEFALL_STT_SOCKET
($XDG_RUNTIME_DIR/freefall-stt.sock), FREEFALL_STT_LANG (es), FREEFALL_STT_IDLE_S,
FREEFALL_STT_THREADS (6), FREEFALL_STT_NO_STREAM=1 (skip Nemotron), HF_HOME.
"""
from __future__ import annotations

import io
import json
import os
import re
import socket
import sys
import threading
import time
import tomllib
from email.parser import BytesParser
from email.policy import HTTP
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

PORT = int(os.environ.get("FREEFALL_STT_PORT", "8085"))
SOCK = os.environ.get("FREEFALL_STT_SOCKET") or os.path.join(
    os.environ.get("XDG_RUNTIME_DIR", "/tmp"), "freefall-stt.sock")
LANG = os.environ.get("FREEFALL_STT_LANG", "es")
IDLE_S = float(os.environ.get("FREEFALL_STT_IDLE_S", "300"))
THREADS = int(os.environ.get("FREEFALL_STT_THREADS", "6"))
STREAM = os.environ.get("FREEFALL_STT_NO_STREAM") != "1"
CORRECTIONS = Path(os.environ.get("FREEFALL_STT_CORRECTIONS")
                   or Path.home() / ".config/freefall/stt-corrections.toml")
COHERE_ID = "CohereLabs/cohere-transcribe-2.0-nano"
NEMOTRON_ID = "csukuangfj2/sherpa-onnx-nemotron-3.5-asr-streaming-0.6b-560ms-int8-2026-06-11"
NEMOTRON_LANG = {"es": "es-ES", "en": "en-US"}.get(LANG, LANG)
SR = 16000
MAX_UPLOAD = 25 * 1024 * 1024


def log(msg: str) -> None:
    print(f"[freefall-stt] {msg}", file=sys.stderr, flush=True)


# --- corrections --------------------------------------------------------------

class Corrections:
    """Whole-word, case-insensitive replacements: "heard" = "Written"."""

    def __init__(self, path: Path):
        self.path = path
        self._mtime: float | None = None
        self._rules: list[tuple[re.Pattern, str]] = []
        self._lock = threading.Lock()

    def _load(self) -> None:
        try:
            mtime = self.path.stat().st_mtime
        except FileNotFoundError:
            self._mtime, self._rules = None, []
            return
        if mtime == self._mtime:
            return
        try:
            data = tomllib.loads(self.path.read_text(encoding="utf-8"))
        except (OSError, tomllib.TOMLDecodeError) as exc:
            log(f"corrections not loaded ({exc}); keeping the previous ones")
            self._mtime = mtime
            return
        rules = []
        # Longest first, so "hiperland os" wins over "hiperland".
        for heard, written in sorted(data.items(), key=lambda kv: -len(kv[0])):
            if isinstance(written, str) and heard.strip():
                words = r"\s+".join(re.escape(w) for w in heard.split())
                rules.append((re.compile(rf"(?<!\w){words}(?!\w)", re.IGNORECASE), written))
        self._mtime, self._rules = mtime, rules
        log(f"{len(rules)} corrections from {self.path}")

    def apply(self, text: str) -> str:
        with self._lock:
            self._load()
            rules = list(self._rules)
        for pattern, written in rules:
            text = pattern.sub(lambda _m, w=written: w, text)
        return text


# --- models -------------------------------------------------------------------

class Models:
    def __init__(self):
        self.ready = threading.Event()
        self.stream_ready = threading.Event()  # Nemotron loads first (~1 s)
        self.error: str | None = None
        self.cohere_lock = threading.Lock()
        self.stream_lock = threading.Lock()
        self.processor = self.model = self.torch = None
        self.recognizer = None

    def load(self) -> None:
        try:
            t0 = time.perf_counter()
            import torch
            from transformers import AutoModelForSpeechSeq2Seq, AutoProcessor

            if STREAM:
                # The small streaming model first: live text shows up in ~1 s
                # while the big one is still loading.
                self.recognizer = self._nemotron()
                log(f"streaming ready in {time.perf_counter() - t0:.1f}s")
            self.stream_ready.set()
            torch.set_num_threads(THREADS)
            self.torch = torch
            self.processor = AutoProcessor.from_pretrained(COHERE_ID)
            self.model = AutoModelForSpeechSeq2Seq.from_pretrained(
                COHERE_ID, dtype=torch.float32, device_map="cpu").eval()
            import numpy as np
            self._cohere(np.zeros(SR // 2, dtype=np.float32))  # warm-up
            log(f"models ready in {time.perf_counter() - t0:.1f}s (lang {LANG})")
        except Exception as exc:  # pragma: no cover - surfaced to clients
            self.error = f"{type(exc).__name__}: {exc}"
            log(f"model load failed: {self.error}")
        finally:
            self.stream_ready.set()
            self.ready.set()

    def _nemotron(self):
        import sherpa_onnx
        from huggingface_hub import snapshot_download

        try:
            d = Path(snapshot_download(NEMOTRON_ID, local_files_only=True))
        except Exception:
            d = Path(snapshot_download(NEMOTRON_ID))
        return sherpa_onnx.OnlineRecognizer.from_transducer(
            tokens=str(d / "tokens.txt"), encoder=str(d / "encoder.int8.onnx"),
            decoder=str(d / "decoder.int8.onnx"), joiner=str(d / "joiner.int8.onnx"),
            num_threads=max(1, THREADS // 2), sample_rate=SR, decoding_method="greedy_search",
            enable_endpoint_detection=True, rule1_min_trailing_silence=2.4,
            rule2_min_trailing_silence=0.8, rule3_min_utterance_length=30.0, provider="cpu")

    def wait(self, timeout: float = 120.0) -> None:
        if not self.ready.wait(timeout):
            raise RuntimeError("models still loading")
        if self.error:
            raise RuntimeError(f"models failed to load: {self.error}")

    def _cohere(self, wav, language: str = LANG) -> str:
        with self.cohere_lock:
            inputs = self.processor.apply_transcription_request(wav, language=language,
                                                                transcript_mode="verbatim")
            inputs = inputs.to(self.model.device, dtype=self.model.dtype)
            with self.torch.inference_mode():
                out = self.model.generate(**inputs)
            return self.processor.decode(out, skip_special_tokens=True,
                                         audio_chunk_index=inputs.get("audio_chunk_index"))[0].strip()

    def transcribe(self, audio: bytes, language: str = LANG) -> str:
        import numpy as np
        import soundfile as sf

        self.wait()
        wav, sr = sf.read(io.BytesIO(audio), dtype="float32", always_2d=True)
        wav = wav.mean(axis=1)
        if sr != SR:
            n = int(len(wav) * SR / sr)
            wav = np.interp(np.linspace(0, len(wav), n, endpoint=False), np.arange(len(wav)), wav)
        wav = np.ascontiguousarray(wav, dtype=np.float32)
        if len(wav) < SR // 10:
            return ""
        return self._cohere(wav, language)


MODELS = Models()
FIX = Corrections(CORRECTIONS)
_last_use = time.monotonic()
_active = 0
_active_lock = threading.Lock()


def touch(delta: int = 0) -> None:
    global _last_use, _active
    with _active_lock:
        _active += delta
        _last_use = time.monotonic()


# --- HTTP (OpenAI-compatible) ----------------------------------------------------

class Handler(BaseHTTPRequestHandler):
    server_version = "freefall-stt/1"

    def log_message(self, fmt, *args):  # quieter than the default
        pass

    def _write(self, code: int, ctype: str, body: bytes) -> None:
        """Write one response. A vanished client is normal here, not an
        error: `listen` cancels an in-flight partial transcription the
        moment the phrase closes, and every cancellation used to end as a
        BrokenPipeError traceback in the journal (session 2026-12-18)."""
        try:
            self.send_response(code)
            self.send_header("content-type", ctype)
            self.send_header("content-length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
        except (BrokenPipeError, ConnectionError):
            pass

    def _json(self, code: int, obj) -> None:
        self._write(code, "application/json; charset=utf-8",
                    json.dumps(obj, ensure_ascii=False).encode())

    def do_GET(self):
        touch()
        if self.path.rstrip("/") in ("/health", "/v1/health"):
            self._json(200, {"ready": MODELS.ready.is_set() and not MODELS.error, "error": MODELS.error,
                             "stream": STREAM, "language": LANG})
        elif self.path.rstrip("/") == "/v1/models":
            self._json(200, {"object": "list", "data": [
                {"id": COHERE_ID.split("/")[-1], "object": "model", "owned_by": "local"}]})
        else:
            self._json(404, {"error": {"message": "not found"}})

    def do_POST(self):
        if self.path.rstrip("/") != "/v1/audio/transcriptions":
            return self._json(404, {"error": {"message": "not found"}})
        touch(+1)
        try:
            n = int(self.headers.get("content-length") or 0)
            if n <= 0 or n > MAX_UPLOAD:
                return self._json(413 if n else 411, {"error": {"message": "bad content-length"}})
            raw = self.rfile.read(n)
            ctype = self.headers.get("content-type", "")
            msg = BytesParser(policy=HTTP).parsebytes(
                f"content-type: {ctype}\r\n\r\n".encode() + raw)
            fields, audio = {}, None
            for part in msg.iter_parts():
                name = part.get_param("name", header="content-disposition")
                if name == "file":
                    audio = part.get_payload(decode=True)
                elif name:
                    fields[name] = part.get_content().strip()
            if not audio:
                return self._json(400, {"error": {"message": "missing file"}})
            lang = (fields.get("language") or LANG).split("-")[0]
            t0 = time.perf_counter()
            raw_text = MODELS.transcribe(audio, lang)
            text = FIX.apply(raw_text)
            log(f"transcribed in {time.perf_counter() - t0:.2f}s: {text!r}")
            if fields.get("response_format") == "text":
                self._write(200, "text/plain; charset=utf-8", text.encode())
            else:
                self._json(200, {"text": text})
        except Exception as exc:
            if isinstance(exc, (BrokenPipeError, ConnectionError)):
                return  # the client vanished mid-response: nothing to report
            log(f"transcription failed: {type(exc).__name__}: {exc}")
            self._json(500, {"error": {"message": f"{type(exc).__name__}: {exc}"}})
        finally:
            touch(-1)


# --- streaming partials (Unix socket) -------------------------------------------

def stream_client(conn: socket.socket) -> None:
    import numpy as np

    touch(+1)
    out = conn.makefile("w", encoding="utf-8", buffering=1)

    def send(kind: str, text: str) -> None:
        out.write(json.dumps({kind: FIX.apply(text)}, ensure_ascii=False) + "\n")

    try:
        MODELS.stream_ready.wait(120)
        rec = MODELS.recognizer
        if rec is None:
            raise RuntimeError("streaming is off (FREEFALL_STT_NO_STREAM=1)")
        # Optional first line "FFSTT lang=en\n" picks this stream's language.
        lang, last, pending = NEMOTRON_LANG, "", b""
        head = conn.recv(6400)
        if head.startswith(b"FFSTT "):
            line, _, head = head.partition(b"\n")
            for kv in line.decode(errors="ignore").split()[1:]:
                if kv.startswith("lang="):
                    code = kv[5:].split("-")[0].lower()
                    lang = {"es": "es-ES", "en": "en-US"}.get(code, kv[5:])
        pending = head
        s = rec.create_stream()
        s.set_option("language", lang)
        out.write(json.dumps({"ready": True}) + "\n")
        first = True
        while True:
            data = b"" if first else conn.recv(6400)
            if not first and not data:
                break
            first = False
            pending += data
            usable = len(pending) - len(pending) % 2
            samples = np.frombuffer(pending[:usable], dtype="<i2").astype(np.float32) / 32768.0
            pending = pending[usable:]
            with MODELS.stream_lock:
                s.accept_waveform(SR, samples)
                while rec.is_ready(s):
                    rec.decode_stream(s)
                text = rec.get_result(s)
                endpoint = rec.is_endpoint(s)
                if endpoint:
                    rec.reset(s)
            if endpoint and text:
                send("endpoint", text)
                last = ""
            elif text and text != last:
                send("partial", text)
                last = text
            touch()
        with MODELS.stream_lock:
            s.accept_waveform(SR, np.zeros(int(0.8 * SR), dtype=np.float32))
            s.input_finished()
            while rec.is_ready(s):
                rec.decode_stream(s)
            text = rec.get_result(s)
        send("final", text)
    except (BrokenPipeError, ConnectionResetError):
        pass
    except Exception as exc:
        try:
            out.write(json.dumps({"error": f"{type(exc).__name__}: {exc}"}) + "\n")
        except OSError:
            pass
    finally:
        try:
            out.close()
            conn.close()
        except OSError:
            pass
        touch(-1)


def serve_socket() -> None:
    try:
        os.unlink(SOCK)
    except FileNotFoundError:
        pass
    srv = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    old = os.umask(0o177)  # only this user may connect
    try:
        srv.bind(SOCK)
    finally:
        os.umask(old)
    srv.listen(4)
    while True:
        conn, _ = srv.accept()
        threading.Thread(target=stream_client, args=(conn,), daemon=True).start()


def idle_watch() -> None:
    while True:
        time.sleep(5)
        with _active_lock:
            idle = _active == 0 and time.monotonic() - _last_use > IDLE_S
        if idle and IDLE_S > 0:
            log(f"idle for {IDLE_S:.0f}s, exiting")
            try:
                os.unlink(SOCK)
            except OSError:
                pass
            os._exit(0)


def _on_term(signum, frame) -> None:
    try:
        os.unlink(SOCK)
    except OSError:
        pass
    os._exit(0)


def main() -> None:
    import signal

    signal.signal(signal.SIGTERM, _on_term)
    httpd = ThreadingHTTPServer(("127.0.0.1", PORT), Handler)
    threading.Thread(target=MODELS.load, daemon=True).start()
    if STREAM:
        threading.Thread(target=serve_socket, daemon=True).start()
    threading.Thread(target=idle_watch, daemon=True).start()
    log(f"listening on http://127.0.0.1:{PORT}/v1" + (f" and {SOCK}" if STREAM else ""))
    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
