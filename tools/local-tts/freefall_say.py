#!/usr/bin/env python3
"""Speak text from stdin with Piper (local, CPU) through PipeWire.

Freefall runs it for each `say` line (config `say_command`). The language
comes from FREEFALL_UI_LANG (es|en, default es); the voice from
FREEFALL_TTS_VOICE_ES / FREEFALL_TTS_VOICE_EN (a Piper voice name in
FREEFALL_TTS_VOICES, default ~/.local/share/freefall-tts/voices).
Run it with the Piper venv's python:
    echo "Hola" | ~/.local/share/freefall-tts/venv/bin/python freefall_say.py
"""
import os
import subprocess
import sys
import tempfile
import wave
from pathlib import Path

VOICES = Path(os.environ.get("FREEFALL_TTS_VOICES", Path.home() / ".local/share/freefall-tts/voices"))
DEFAULTS = {"es": "es_ES-sharvard-medium", "en": "en_US-lessac-medium"}


def main() -> int:
    text = " ".join(sys.stdin.read().split())[:1000]
    if not text:
        return 0
    lang = os.environ.get("FREEFALL_UI_LANG", "es")[:2].lower()
    lang = lang if lang in DEFAULTS else "en"
    name = os.environ.get(f"FREEFALL_TTS_VOICE_{lang.upper()}", DEFAULTS[lang])
    model = VOICES / f"{name}.onnx"
    if not model.exists():
        print(f"freefall_say: no voice {model}", file=sys.stderr)
        return 1
    import warnings

    warnings.filterwarnings("ignore")
    from piper import PiperVoice

    voice = PiperVoice.load(str(model))
    with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as f:
        path = f.name
    try:
        with wave.open(path, "wb") as w:
            voice.synthesize_wav(text, w)
        return subprocess.run(["pw-play", path]).returncode
    finally:
        os.unlink(path)


if __name__ == "__main__":
    sys.exit(main())
