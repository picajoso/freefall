#!/usr/bin/env python3
"""Dictate one order in a terminal and print it on stdout (stdlib only).

Listens on the microphone with PipeWire (`pw-record`) and shows the live
transcript from the local freefall-stt server (Nemotron streaming). When you
pause, the whole recording is transcribed again with the more accurate model
(Cohere Nano). On a cold start that model is still loading, so the quick live
text takes the screen first and the precise one replaces it the moment it
lands; the text is accepted after a short countdown.

Keys while listening:  Enter = done  ·  Tab = type instead  ·  Esc = cancel
Keys on the result:    Enter = accept now  ·  e = edit  ·  Esc = cancel

Exit status 0 with the text on stdout, 1 if cancelled or nothing was heard,
2 on error. The server is started on demand with
`systemctl --user start freefall-stt`; audio is buffered meanwhile.

A Bluetooth headset in music mode (A2DP) has no microphone: the script switches
it to headset mode while listening and restores the previous profile after.

Env: FREEFALL_STT_URL (http://127.0.0.1:8085/v1), FREEFALL_STT_SOCKET,
FREEFALL_DICTATE_SOURCE (PipeWire source), FREEFALL_DICTATE_ACCEPT_S (2),
FREEFALL_DICTATE_FINAL_WAIT_S (6), FREEFALL_DICTATE_FINAL_MAX_S (25).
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
        "silent": "no entendió nada",
        "corrected": "✓ texto corregido por el modelo preciso",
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
        "silent": "heard nothing",
        "corrected": "✓ text corrected by the precise model",
        "nothing": "I did not catch anything.", "hint": "({n} s · Enter = now · e = edit · Esc = cancel)",
        "cancelled": "Cancelled.",
    },
}
M = _MSG.get(LANG, _MSG["en"])
NO_SPEECH_S = 12.0
FINAL_WAIT_S = float(os.environ.get("FREEFALL_DICTATE_FINAL_WAIT_S", "6"))
# Total patience for the precise transcript. On a cold start the model is
# still loading and may answer long after FINAL_WAIT_S; the quick text is
# shown meanwhile and the precise one replaces it whenever it lands.
FINAL_MAX_S = float(os.environ.get("FREEFALL_DICTATE_FINAL_MAX_S", "25"))
# While the precise transcript is still pending the countdown may not accept
# by itself before FINAL_WAIT_S + GRACE_S have passed since the user stopped
# speaking: a late correction needs time to land.
GRACE_S = 4.0
# A Bluetooth mic emits ~1.5 s of exact zeros while the link wakes up; the
# precise transcription keeps only a short margin before the first real
# sample, which saves the model time without changing the result.
TRIM_KEEP_S = 0.2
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


def trim_leading_zeros(pcm: bytes, rate: int, keep_s: float) -> bytes:
    """Cut the digital silence at the start of `pcm` (mono s16le): a Bluetooth
    mic emits exact zeros while the link wakes up and they only slow the
    precise model down. Keep `keep_s` of silence before the first non-zero
    sample so the onset of the first word is never cut. Returns b"" when the
    recording is all silence."""
    step = 2  # one s16le sample
    first = -1
    for i in range(0, len(pcm) - len(pcm) % step, step):
        if pcm[i] or pcm[i + 1]:
            first = i
            break
    if first < 0:
        return b""
    margin = int(keep_s * rate) * step
    return pcm[max(0, first - margin):]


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


# --- final choice -----------------------------------------------------------------

class FinalChoice:
    """Which text the accept step shows and when the countdown may accept it
    on its own. A cold start makes the precise model answer late: the quick
    live text is shown first and the precise one replaces it when it lands,
    restarting the countdown. Once the user accepts or edits, the text is
    final. All times are monotonic values the caller passes in, so this is
    pure decision logic that can be tested without a terminal.

    `earliest_auto_s` is how long after the user stopped speaking the countdown
    may accept without the user pressing anything; 0 means "no guard", as when
    the precise text is already in hand.
    """

    def __init__(self, accept_s: float, earliest_auto_s: float = 0.0):
        self.accept_s = accept_s
        self.earliest_auto_s = earliest_auto_s
        self.shown = ""
        self.corrected = False  # the precise text replaced the quick one
        self.locked = False     # the user accepted or edited: no more replacement
        self._deadline = 0.0
        self._stop_at = 0.0

    def on_quick(self, text: str, now: float) -> None:
        """Show `text` (the quick live transcript) and start the countdown.
        `now` is when the user stopped speaking; the countdown may not accept
        by itself before now + earliest_auto_s, so a late correction still
        gets a chance."""
        self._stop_at = now
        self.shown = text
        self._deadline = max(now + self.accept_s, now + self.earliest_auto_s)

    def on_precise(self, text: str, now: float) -> bool:
        """The precise transcript arrived. When it differs from the shown text
        and the user has not accepted or edited yet, replace it and restart
        the countdown; returns True so the caller announces the correction."""
        if self.locked or not text or text == self.shown:
            return False
        self.shown = text
        self.corrected = True
        self._deadline = max(now + self.accept_s, self._stop_at + self.earliest_auto_s)
        return True

    def on_user_accept(self) -> None:
        """The user pressed Enter or chose to edit: the shown text is final."""
        self.locked = True

    def should_accept(self, now: float) -> bool:
        """True when the countdown may accept the shown text by itself."""
        return now >= self._deadline

    @property
    def deadline(self) -> float:
        """Monotonic time at which the countdown may accept on its own."""
        return self._deadline


class PreciseResult:
    """One slot for the background precise transcription: the countdown waits
    on `done` while the quick text is shown, then reads `.text` ("" when the
    model timed out, errored or heard nothing) and `.error`."""

    def __init__(self):
        self._done = threading.Event()
        self.text = ""
        self.error: Exception | None = None

    def run(self, pcm: bytes) -> None:
        """Thread body: transcribe `pcm`, capturing the outcome either way so
        a cold-start load never crashes the dictation."""
        try:
            self.text = transcribe(pcm, timeout=FINAL_MAX_S)
        except Exception as exc:
            self.error = exc
        finally:
            self._done.set()

    @property
    def done(self) -> bool:
        return self._done.is_set()

    def wait(self, timeout: float) -> bool:
        """True when the transcription finished within `timeout` seconds."""
        return self._done.wait(timeout)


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
                # When the user stopped speaking; the precise-transcript guard
                # in main() is measured from here.
                listen.last_stop = time.monotonic()  # type: ignore[attr-defined]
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
            # Cut the Bluetooth wake-up zeros before the precise model: same
            # result, less audio to process.
            pcm = trim_leading_zeros(value, SR, TRIM_KEEP_S)
            quick = getattr(listen, "last_partial", "")
            t_stop = getattr(listen, "last_stop", time.monotonic())
            line(f"{D}{M['transcribing']}{R}")
            # The precise model may still be loading on a cold start, so the
            # transcription runs in its own thread: the countdown runs on the
            # quick text meanwhile and the precise one replaces it the moment
            # it lands.
            precise = PreciseResult()
            threading.Thread(target=precise.run, args=(pcm,), daemon=True).start()
            arrived = precise.wait(FINAL_WAIT_S)
            if not arrived and not quick:
                # Nothing to show yet: keep waiting for the precise transcript.
                arrived = precise.wait(FINAL_MAX_S + 1.0)
            if arrived and precise.text:
                # The precise model answered within the wait: show its text.
                fc = FinalChoice(ACCEPT_S)
                fc.on_quick(precise.text, time.monotonic())
            elif quick:
                # The precise model has not answered (or heard nothing): show
                # the quick text and keep watching for the precise one.
                line("")
                if precise.error is not None:
                    why = f"{M['failed']}: {precise.error}"
                elif not arrived:
                    why = M["loading_final"]
                else:
                    why = M["silent"]
                say(f"{D}{M['fallback'].format(why=why)}{R}")
                if precise.done:
                    # The model already answered (or failed): no correction is
                    # coming anymore, so a plain countdown suffices.
                    fc = FinalChoice(ACCEPT_S)
                    fc.on_quick(quick, time.monotonic())
                else:
                    # The precise transcript may still land: hold the countdown
                    # until FINAL_WAIT_S + GRACE_S after the user stopped
                    # speaking, so a late correction gets time to arrive.
                    fc = FinalChoice(ACCEPT_S, FINAL_WAIT_S + GRACE_S)
                    fc.on_quick(quick, t_stop)
            else:
                # Neither the precise nor the quick text: nothing to accept.
                line("")
                say(f"{D}{M['nothing']}{R}")
                return 1
            while True:
                now = time.monotonic()
                if precise.done and fc.on_precise(precise.text, now):
                    # A late precise transcript replaced the quick one: one
                    # line of notice, and the countdown below restarts.
                    line("")
                    say(f"{GREEN}{M['corrected']}{R}")
                hint = M["hint"].format(n=f"{max(0.0, fc.deadline - now):.0f}")
                line(f"{GREEN}→{R} {B}{fit(fc.shown, len(hint) + 4)}{R}  {D}{hint}{R}")
                if fc.should_accept(now):
                    break
                k = key(min(0.2, max(0.0, fc.deadline - time.monotonic())))
                if k == "enter":
                    fc.on_user_accept()
                    break
                if k == "esc":
                    line("")
                    say(f"{D}{M['cancelled']}{R}")
                    return 1
                if k in ("e", "E", "tab"):
                    fc.on_user_accept()
                    kind = "edit"
                    break
            text = fc.shown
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
