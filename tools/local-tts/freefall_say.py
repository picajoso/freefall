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
A Bluetooth sink resuming from suspend swallows the first words (the 6th
real session: Piper ran, the transport was (re)acquiring, the user heard
nothing), so FREEFALL_TTS_LEAD_MS milliseconds of silence are written in
front of the speech in the WAV — default 300 when the default sink is a
bluez_output node, else 0 (the env wins; 0 disables the warm-up).
Run it with the Piper venv's python:
    echo "Hola" | ~/.local/share/freefall-tts/venv/bin/python freefall_say.py
"""
import io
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


def _default_runner(cmd: list[str], timeout: float = 5.0) -> str:
    """The command's stdout. Tests inject their own runner; the inspection
    only reads node properties — no audio is ever played by it."""
    proc = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)
    if proc.returncode != 0:
        raise RuntimeError(f"{' '.join(cmd)} exited {proc.returncode}")
    return proc.stdout


def sink_node_name(runner=_default_runner) -> str:
    """The default sink's node.name: `wpctl inspect @DEFAULT_AUDIO_SINK@`
    first (the authoritative resolution), `pw-dump` as the second source.
    "" when neither answers — the caller then warms up nothing."""
    try:
        text = runner(["wpctl", "inspect", "@DEFAULT_AUDIO_SINK@"])
        match = re.search(r'node\.name\s*=\s*"([^"]+)"', text)
        if match:
            return match.group(1)
    except Exception:
        pass
    try:
        doc = json.loads(runner(["pw-dump"]))
    except Exception:
        return ""
    if not isinstance(doc, list):
        return ""
    for obj in doc:
        info = obj.get("info") if isinstance(obj, dict) else None
        props = info.get("props") if isinstance(info, dict) else None
        if not isinstance(props, dict):
            continue
        name = str(props.get("node.name", ""))
        if name.startswith("bluez_output") or props.get("media.class") == "Audio/Sink":
            return name
    return ""


# How much silence warms up a Bluetooth sink that is resuming from suspend.
BLUEZ_LEAD_MS = 300


def resolve_lead_ms(env=None, runner=_default_runner) -> int:
    """FREEFALL_TTS_LEAD_MS milliseconds of silence before the speech: the
    env value when it is a non-negative integer, else the sink default —
    300 when the default sink's node.name starts with "bluez_output" (the
    transport is resuming and swallows the first words), 0 everywhere else
    and whenever the sink cannot be read."""
    env = os.environ if env is None else env
    raw = str(env.get("FREEFALL_TTS_LEAD_MS", "")).strip()
    if raw:
        try:
            value = int(raw)
        except ValueError:
            value = -1
        if value >= 0:
            return value
    node = sink_node_name(runner)
    return BLUEZ_LEAD_MS if node.startswith("bluez_output") else 0


def write_wav(path, synth, lead_ms: int) -> None:
    """Synthesize through `synth(w)` (a callable writing a WAV to a file
    object, like PiperVoice.synthesize_wav) into `path`, with `lead_ms`
    milliseconds of silence in front — a sink resuming from suspend does not
    swallow the first words. lead_ms <= 0 writes the speech alone."""
    if lead_ms <= 0:
        with wave.open(str(path), "wb") as w:
            synth(w)
        return
    buf = io.BytesIO()
    with wave.open(buf, "wb") as w:
        synth(w)
    buf.seek(0)
    with wave.open(buf, "rb") as src:
        params = src.getparams()
        frames = src.readframes(src.getnframes())
    n = int(params.framerate * lead_ms / 1000)
    with wave.open(str(path), "wb") as w:
        w.setparams(params)
        if n > 0:
            w.writeframes(b"\x00" * (n * params.nchannels * params.sampwidth))
        w.writeframes(frames)


def play(path, run=subprocess.run) -> int:
    """Hand the WAV to pw-play; tests inject the runner, nothing plays."""
    return run(["pw-play", path]).returncode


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
    lead_ms = resolve_lead_ms()
    with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as f:
        path = f.name
    try:
        write_wav(path, lambda w: voice.synthesize_wav(text, w, syn_config=syn_config), lead_ms)
        return play(path)
    finally:
        os.unlink(path)


if __name__ == "__main__":
    sys.exit(main())
