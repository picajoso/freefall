#!/usr/bin/env python3
"""Speak text from stdin with Piper (local, CPU) through PipeWire.

Freefall runs it for each `say` line (config `say_command`). The language
comes from FREEFALL_UI_LANG (es|en, default es); the voice from
FREEFALL_TTS_VOICE_ES / FREEFALL_TTS_VOICE_EN (a Piper voice name in
FREEFALL_TTS_VOICES, default ~/.local/share/freefall-tts/voices). A voice
name may carry a speaker suffix, "name:F" or "name:1", for multi-speaker
voices (the speaker_id_map in the voice's .onnx.json); an unknown or
out-of-range suffix warns on stderr and falls back to speaker 0.
Before speaking, whole words are replaced from a pronunciation dictionary
(tomllib TOML, one table per language) so the Spanish voice does not
mangle English words; see tools/local-tts/tts-pronunciations.example.toml.
Run it with the Piper venv's python:
    echo "Hola" | ~/.local/share/freefall-tts/venv/bin/python freefall_say.py
"""
import json
import os
import re
import subprocess
import sys
import tempfile
import tomllib
import wave
from pathlib import Path

VOICES = Path(os.environ.get("FREEFALL_TTS_VOICES", Path.home() / ".local/share/freefall-tts/voices"))
DEFAULTS = {"es": "es_ES-sharvard-medium:F", "en": "en_US-lessac-medium"}
PRONUNCIATIONS = Path(os.environ.get(
    "FREEFALL_TTS_PRONUNCIATIONS",
    Path.home() / ".config" / "freefall" / "tts-pronunciations.toml"))
PHONEMES = re.compile(r"\[\[.*?\]\]", re.DOTALL)


def _speaker_info(json_path: Path) -> tuple[dict[str, int], int]:
    """The voice's (speaker_id_map, speaker count); ({}, 1) if unreadable."""
    try:
        data = json.loads(json_path.read_text())
    except (OSError, ValueError):
        return {}, 1
    id_map = {str(k): int(v) for k, v in (data.get("speaker_id_map") or {}).items()}
    count = data.get("num_speakers")
    if not isinstance(count, int) or count < 1:
        count = len(set(id_map.values())) or 1
    return id_map, count


def resolve_voice(name: str, voices_dir: Path) -> tuple[Path, int | None]:
    """Map a voice name to (model path, speaker id).

    The name is "voice" or "voice:speaker", the suffix being a name from the
    voice's speaker_id_map ("es_ES-sharvard-medium:F") or a speaker number.
    Without a suffix the speaker is None (Piper picks its own default). An
    unknown name or an out-of-range number warns on stderr and uses speaker
    0, so we always speak something rather than fail.
    """
    base, _, suffix = name.partition(":")
    voices_dir = Path(voices_dir)
    model = voices_dir / f"{base}.onnx"
    if not suffix:
        return model, None
    id_map, count = _speaker_info(voices_dir / f"{base}.onnx.json")
    if suffix in id_map:
        return model, id_map[suffix]
    try:
        number = int(suffix)
    except ValueError:
        number = None
    if number is not None and 0 <= number < count:
        return model, number
    print(f"freefall_say: voice {base} has no speaker {suffix!r}; using speaker 0",
          file=sys.stderr)
    return model, 0


def load_pronunciations(path: Path, lang: str) -> dict[str, str]:
    """The [lang] table of a pronunciation TOML file.

    Returns {} when the file is missing (nothing configured, the normal
    case) or cannot be read or parsed — a file that exists but is broken
    warns on stderr — so the text is simply spoken without a dictionary.
    """
    path = Path(path)
    try:
        raw = path.read_text(encoding="utf-8")
    except FileNotFoundError:
        return {}
    except OSError as exc:
        print(f"freefall_say: cannot read {path}: {exc}", file=sys.stderr)
        return {}
    try:
        data = tomllib.loads(raw)
    except tomllib.TOMLDecodeError as exc:
        print(f"freefall_say: bad TOML in {path}: {exc}", file=sys.stderr)
        return {}
    table = data.get(lang)
    if not isinstance(table, dict):
        return {}
    return {k: v for k, v in table.items() if isinstance(k, str) and isinstance(v, str) and k}


def apply_pronunciations(text: str, table: dict[str, str]) -> str:
    """Replace whole words or phrases of `table` in `text`, case-insensitively.

    The value is inserted verbatim (Piper inline phonemes [[ ... ]] or a
    respelling); longer keys win over shorter ones ("Claude Code" before
    "Claude"). Each part of the text is replaced at most once: a single
    alternation regex (longest keys first) scans the original text in one
    pass, so an inserted value is never re-replaced by another key, and
    the replacement function keeps backslashes in a value literal. Text
    already inside [[ ... ]] is never touched.
    """
    if not table:
        return text
    keys = [key for key in sorted(table, key=len, reverse=True) if key]
    if not keys:
        return text
    pattern = re.compile(
        r"(?<!\w)(?:" + "|".join(re.escape(key) for key in keys) + r")(?!\w)",
        re.IGNORECASE)
    values = {key.lower(): value for key, value in table.items()}

    def replace_outside(segment: str) -> str:
        return pattern.sub(lambda m: values[m.group(0).lower()], segment)

    out, pos = [], 0
    for match in PHONEMES.finditer(text):
        out.append(replace_outside(text[pos:match.start()]))
        out.append(match.group(0))
        pos = match.end()
    out.append(replace_outside(text[pos:]))
    return "".join(out)


def main() -> int:
    text = " ".join(sys.stdin.read().split())
    if not text:
        return 0
    lang = os.environ.get("FREEFALL_UI_LANG", "es")[:2].lower()
    lang = lang if lang in DEFAULTS else "en"
    text = apply_pronunciations(text, load_pronunciations(PRONUNCIATIONS, lang))[:1000]
    name = os.environ.get(f"FREEFALL_TTS_VOICE_{lang.upper()}", DEFAULTS[lang])
    model, speaker = resolve_voice(name, VOICES)
    if not model.exists():
        print(f"freefall_say: no voice {model}", file=sys.stderr)
        return 1
    import warnings

    warnings.filterwarnings("ignore")
    from piper import PiperVoice
    from piper.config import SynthesisConfig

    voice = PiperVoice.load(str(model))
    syn_config = SynthesisConfig(speaker_id=speaker)
    with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as f:
        path = f.name
    try:
        with wave.open(path, "wb") as w:
            voice.synthesize_wav(text, w, syn_config=syn_config)
        return subprocess.run(["pw-play", path]).returncode
    finally:
        os.unlink(path)


if __name__ == "__main__":
    sys.exit(main())
