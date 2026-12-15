#!/usr/bin/env python3
"""Dictate one order in a terminal and print it on stdout (stdlib only).

Listens on the microphone with PipeWire (`pw-record`) and shows the live
transcript from the local freefall-stt server (Nemotron streaming). When you
pause, the whole recording is transcribed again with the more accurate model
(Cohere Nano) and shown; it is accepted after a short countdown.

Keys while listening:  Enter = done  ·  Tab = type instead  ·  Esc = cancel
Keys on the result:    Enter = accept now  ·  e = edit  ·  Esc = cancel

Exit status 0 with the text on stdout, 1 if cancelled or nothing was heard,
2 on error. The server is started on demand with
`systemctl --user start freefall-stt`; audio is buffered meanwhile.

A Bluetooth headset in music mode (A2DP) has no microphone: the script switches
it to headset mode while listening and restores the previous profile after.

Env: FREEFALL_STT_URL (http://127.0.0.1:8085/v1), FREEFALL_STT_SOCKET,
FREEFALL_DICTATE_SOURCE (PipeWire source), FREEFALL_DICTATE_ACCEPT_S (2).
"""
from __future__ import annotations

import io
import json
import os
import select
import shutil
import socket
import subprocess
import sys
import termios
import threading
import time
import tty
import urllib.request
import uuid
import wave

URL = os.environ.get("FREEFALL_STT_URL", "http://127.0.0.1:8085/v1").rstrip("/")
SOCK = os.environ.get("FREEFALL_STT_SOCKET") or os.path.join(
    os.environ.get("XDG_RUNTIME_DIR", "/tmp"), "freefall-stt.sock")
ACCEPT_S = float(os.environ.get("FREEFALL_DICTATE_ACCEPT_S", "2"))
SR = 16000
# Language of this dictation: --lang en|es (or FREEFALL_DICTATE_LANG); the
# server is asked for it per request, so one server serves both.
LANG = os.environ.get("FREEFALL_DICTATE_LANG", "es")
for _i, _a in enumerate(sys.argv[1:]):
    if _a.startswith("--lang="):
        LANG = _a.split("=", 1)[1]
    elif _a == "--lang" and _i + 2 < len(sys.argv):
        LANG = sys.argv[_i + 2]
LANG = (LANG or "es").split("-")[0].lower()

_MSG = {
    "es": {
        "mic": "Micrófono", "default": "por defecto", "keys": "Enter = listo · Tab = escribir · Esc = cancelar",
        "noserver": "no arranca el servidor de voz (systemctl --user status freefall-stt)",
        "notheard": "No te he oído.", "warming": "Preparando el micrófono… espera al punto rojo",
        "loading": "Habla · (el texto saldrá al cargar el reconocimiento)", "listening": "Te escucho, habla",
        "transcribing": "Transcribiendo…", "loading_final": "aún está cargando", "failed": "falló",
        "fallback": "El modelo preciso {why}; uso el texto en directo (edítalo con e si hace falta).",
        "nothing": "No he entendido nada.", "hint": "({n} s · Enter = ya · e = editar · Esc = cancelar)",
        "cancelled": "Cancelado.",
    },
    "en": {
        "mic": "Microphone", "default": "default", "keys": "Enter = done · Tab = type · Esc = cancel",
        "noserver": "the speech server does not start (systemctl --user status freefall-stt)",
        "notheard": "I did not hear you.", "warming": "Warming up the microphone… wait for the red dot",
        "loading": "Speak · (text shows up once recognition has loaded)", "listening": "Listening, go ahead",
        "transcribing": "Transcribing…", "loading_final": "is still loading", "failed": "failed",
        "fallback": "The precise model {why}; using the live text (press e to edit it).",
        "nothing": "I did not catch anything.", "hint": "({n} s · Enter = now · e = edit · Esc = cancel)",
        "cancelled": "Cancelled.",
    },
}
M = _MSG.get(LANG, _MSG["en"])
NO_SPEECH_S = 12.0
FINAL_WAIT_S = float(os.environ.get("FREEFALL_DICTATE_FINAL_WAIT_S", "6"))
# The server marks an endpoint after 0.8 s of silence; we wait this much more
# before closing, so a pause between two sentences does not cut the order.
PAUSE_S = float(os.environ.get("FREEFALL_DICTATE_PAUSE_S", "1.0"))
MAX_S = 45.0

B, D, R, RED, GREEN = "\033[1m", "\033[2m", "\033[0m", "\033[31m", "\033[32m"
tty_out = sys.stderr


def say(s: str = "", end: str = "\n") -> None:
    tty_out.write(s + end)
    tty_out.flush()


def fit(text: str, reserve: int = 0) -> str:
    """Shorten plain text from the left to fit one terminal row (before any
    colour codes are added, so an escape sequence is never cut in half)."""
    room = shutil.get_terminal_size((100, 20)).columns - reserve - 2
    return text if len(text) <= room else "…" + text[-max(1, room - 1):]


def line(s: str) -> None:
    say("\r\033[2K" + s, end="")


def sh(*cmd: str, timeout: float = 5) -> str:
    try:
        return subprocess.run(cmd, capture_output=True, text=True, timeout=timeout).stdout
    except (OSError, subprocess.TimeoutExpired):
        return ""


# --- microphone -------------------------------------------------------------------

def bluez_source() -> str | None:
    for row in sh("pactl", "list", "short", "sources").splitlines():
        parts = row.split("\t")
        if len(parts) > 1 and parts[1].startswith("bluez_input."):
            return parts[1]
    return None


def headset_to_mic() -> tuple[str, str] | None:
    """If a Bluetooth headset is in a profile without a mic, switch it to
    headset mode. Returns (card, old_profile) to restore, or None."""
    if bluez_source():
        return None
    card = old = None
    for block in sh("pactl", "list", "cards").split("\nCard #"):
        name = next((l.split(":", 1)[1].strip() for l in block.splitlines() if l.strip().startswith("Name:")), "")
        if name.startswith("bluez_card."):
            card = name
            old = next((l.split(":", 1)[1].strip() for l in block.splitlines()
                        if l.strip().startswith("Active Profile:")), None)
            break
    if not card or not old:
        return None
    for profile in ("headset-head-unit", "headset-head-unit-msbc", "headset-head-unit-cvsd"):
        if subprocess.run(["pactl", "set-card-profile", card, profile], capture_output=True).returncode == 0:
            break
    else:
        return None
    for _ in range(30):
        if bluez_source():
            break
        time.sleep(0.1)
    return card, old


class Mic:
    def __init__(self, source: str | None):
        cmd = ["pw-record", "--raw", "--rate", str(SR), "--channels", "1", "--format", "s16"]
        if source:
            cmd += ["--target", source]
        self.proc = subprocess.Popen(cmd + ["-"], stdout=subprocess.PIPE, stderr=subprocess.DEVNULL)
        self.pcm = bytearray()
        self.lock = threading.Lock()
        self.new = threading.Condition(self.lock)
        self.closed = False
        # A Bluetooth mic that was idle sends ~1.5 s of exact zeros while the
        # link comes up; speech in that window is lost. `live` turns true with
        # the first real sample, and only then the UI says it is listening.
        self.live = False
        threading.Thread(target=self._read, daemon=True).start()

    def _read(self) -> None:
        while True:
            data = self.proc.stdout.read1(3200) if hasattr(self.proc.stdout, "read1") else self.proc.stdout.read(3200)
            with self.lock:
                if not data:
                    self.closed = True
                    self.new.notify_all()
                    return
                self.pcm += data
                if not self.live and data.strip(b"\0"):
                    self.live = True
                self.new.notify_all()

    def stop(self) -> bytes:
        if self.proc.poll() is None:
            self.proc.terminate()
            try:
                self.proc.wait(timeout=2)
            except subprocess.TimeoutExpired:
                self.proc.kill()
        with self.lock:
            return bytes(self.pcm)


def wav_bytes(pcm: bytes) -> bytes:
    buf = io.BytesIO()
    with wave.open(buf, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(SR)
        w.writeframes(pcm)
    return buf.getvalue()


# --- server -----------------------------------------------------------------------

def start_server() -> None:
    # Always ask: a server stopped with SIGTERM can leave its socket file behind,
    # and starting a running unit is a no-op.
    subprocess.run(["systemctl", "--user", "start", "--no-block", "freefall-stt"],
                   capture_output=True, timeout=5)


def connect_stream(deadline: float) -> socket.socket | None:
    while time.monotonic() < deadline:
        try:
            s = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
            s.connect(SOCK)
            return s
        except OSError:
            s.close()
            time.sleep(0.15)
    return None


def transcribe(pcm: bytes, timeout: float = 60) -> str:
    boundary = uuid.uuid4().hex
    body = (f"--{boundary}\r\ncontent-disposition: form-data; name=\"model\"\r\n\r\n"
            f"cohere-transcribe-2.0-nano\r\n--{boundary}\r\n"
            f"content-disposition: form-data; name=\"language\"\r\n\r\n{LANG}\r\n--{boundary}\r\n"
            f"content-disposition: form-data; name=\"file\"; filename=\"audio.wav\"\r\n"
            f"content-type: audio/wav\r\n\r\n").encode() + wav_bytes(pcm) + f"\r\n--{boundary}--\r\n".encode()
    req = urllib.request.Request(f"{URL}/audio/transcriptions", data=body, method="POST",
                                 headers={"content-type": f"multipart/form-data; boundary={boundary}"})
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return (json.load(resp).get("text") or "").strip()


# --- keyboard ---------------------------------------------------------------------

def key(timeout: float) -> str | None:
    """One key from the terminal in cbreak mode: 'enter', 'esc', 'tab' or the char."""
    fd = sys.stdin.fileno()
    r, _, _ = select.select([fd], [], [], timeout)
    if not r:
        return None
    ch = os.read(fd, 1)
    if ch == b"\x1b":
        r, _, _ = select.select([fd], [], [], 0.03)
        if r:
            os.read(fd, 32)  # an escape sequence (arrow key...), not a bare Esc
            return None
        return "esc"
    return {b"\r": "enter", b"\n": "enter", b"\t": "tab", b"\x03": "esc", b"\x04": "esc"}.get(
        ch, ch.decode(errors="ignore"))


def typed(prefill: str = "") -> str:
    import readline

    readline.set_startup_hook(lambda: readline.insert_text(prefill))
    try:
        return input("> ").strip()
    except EOFError:
        return ""
    finally:
        readline.set_startup_hook()


# --- main -------------------------------------------------------------------------

def listen() -> tuple[str, bytes]:
    """Returns ("audio", pcm), ("text", b"") to type instead, or ("cancel", b"")."""
    restore = headset_to_mic()
    source = os.environ.get("FREEFALL_DICTATE_SOURCE") or bluez_source()
    mic = Mic(source)  # first: a Bluetooth mic takes the longest to wake up
    start_server()
    say(f"{D}{M['mic']}: {source or M['default']}{R}")
    say(f"{D}{M['keys']}{R}")
    state = {"segments": [], "partial": "", "heard": False, "error": None, "stream": None,
             "ready": False, "last": time.monotonic()}

    def spoken() -> str:
        return " ".join(state["segments"] + ([state["partial"]] if state["partial"] else []))

    def stream() -> None:
        s = connect_stream(time.monotonic() + 25)
        if s is None:
            state["error"] = M["noserver"]
            return
        try:
            s.sendall(f"FFSTT lang={LANG}\n".encode())  # per-stream language header
        except OSError:
            pass
        state["stream"] = s
        sent = 0

        def reader():
            for raw in s.makefile("r", encoding="utf-8"):
                try:
                    msg = json.loads(raw)
                except ValueError:
                    continue
                if "error" in msg:
                    state["error"] = msg["error"]
                if msg.get("ready"):
                    state["ready"] = True
                if msg.get("partial"):
                    state["partial"] = msg["partial"]
                elif msg.get("endpoint"):
                    state["segments"].append(msg["endpoint"])
                    state["partial"] = ""
                else:
                    continue
                state["heard"] = True
                state["last"] = time.monotonic()

        threading.Thread(target=reader, daemon=True).start()
        try:
            while True:
                with mic.lock:
                    while len(mic.pcm) == sent and not mic.closed:
                        mic.new.wait(0.5)
                    chunk = bytes(mic.pcm[sent:])
                    done = mic.closed
                sent += len(chunk)
                if chunk:
                    s.sendall(chunk)
                if done:
                    break
        except OSError:
            pass

    threading.Thread(target=stream, daemon=True).start()
    t0 = time.monotonic()
    shown = None
    try:
        while True:
            k = key(0.1)
            if k == "esc":
                return "cancel", b""
            if k == "tab":
                mic.stop()
                return "text", b""
            paused = (state["segments"] and not state["partial"]
                      and time.monotonic() - state["last"] > PAUSE_S)
            if k == "enter" or paused:
                if k == "enter":
                    time.sleep(0.3)  # keep the last syllable
                listen.last_partial = spoken()  # type: ignore[attr-defined]
                return "audio", mic.stop()
            if state["error"]:
                line("")
                say(f"{RED}{state['error']}{R}")
                mic.stop()
                return "text", b""
            elapsed = time.monotonic() - t0
            if not mic.live or not state["ready"]:
                t0 = time.monotonic()  # the no-speech timeout starts once both are up
            if not state["heard"] and elapsed > NO_SPEECH_S:
                line(f"{D}{M['notheard']}{R}")
                say()
                return "cancel", b""
            if elapsed > MAX_S:
                return "audio", mic.stop()
            if not mic.live:
                now = f"{D}{M['warming']}{R}"
            elif not state["ready"]:
                now = f"{RED}●{R} {D}{M['loading']}{R}"
            elif spoken():
                now = f"{RED}●{R} {fit(spoken(), 2)}"
            else:
                now = f"{RED}●{R} {M['listening']}"
            if now != shown:
                line(now)
                shown = now
    finally:
        mic.stop()
        s = state["stream"]
        if s:
            try:
                s.close()
            except OSError:
                pass
        if restore:
            subprocess.run(["pactl", "set-card-profile", *restore], capture_output=True)


def main() -> int:
    if not sys.stdin.isatty():
        say("freefall_dictate needs a terminal")
        return 2
    fd = sys.stdin.fileno()
    saved = termios.tcgetattr(fd)
    text = ""
    try:
        tty.setcbreak(fd)
        kind, value = listen()
        if kind == "cancel":
            line("")
            return 1
        if kind == "audio":
            pcm = value
            line(f"{D}{M['transcribing']}{R}")
            quick = getattr(listen, "last_partial", "")
            try:
                # With live text in hand, do not wait long for the precise
                # model: on a cold start it may still be loading.
                text = transcribe(pcm, timeout=FINAL_WAIT_S if quick else 60)
            except Exception as exc:
                text = quick
                line("")
                why = M["loading_final"] if "timed out" in str(exc) else f"{M['failed']}: {exc}"
                say(f"{D}{M['fallback'].format(why=why)}{R}")
            if not text:
                line(f"{D}{M['nothing']}{R}")
                say()
                return 1
            deadline = time.monotonic() + ACCEPT_S
            while True:
                left = deadline - time.monotonic()
                hint = M["hint"].format(n=f"{max(0, left):.0f}")
                line(f"{GREEN}→{R} {B}{fit(text, len(hint) + 4)}{R}  {D}{hint}{R}")
                if left <= 0:
                    break
                k = key(min(0.2, left))
                if k == "enter":
                    break
                if k == "esc":
                    line("")
                    say(f"{D}{M['cancelled']}{R}")
                    return 1
                if k in ("e", "E", "tab"):
                    kind = "edit"
                    break
            say()
        if kind in ("text", "edit"):
            termios.tcsetattr(fd, termios.TCSADRAIN, saved)
            line("")
            text = typed(text if kind == "edit" else "")
            if not text:
                return 1
    except KeyboardInterrupt:
        return 1
    finally:
        termios.tcsetattr(fd, termios.TCSADRAIN, saved)
    print(text)
    return 0


if __name__ == "__main__":
    sys.exit(main())
