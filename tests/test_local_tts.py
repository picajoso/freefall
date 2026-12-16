"""The voice-name -> speaker resolution of tools/local-tts/freefall_say.py.

resolve_voice is imported by path and only reads a fake .onnx.json: these
tests never load Piper nor play audio, so they run on the plain dev venv.
"""
import importlib.util
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "tools" / "local-tts" / "freefall_say.py"


def load():
    spec = importlib.util.spec_from_file_location("freefall_say", SCRIPT)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def voice_dir(tmp_path: Path) -> Path:
    """A fake two-speaker voice with sharvard's es_ES map {M: 0, F: 1}."""
    (tmp_path / "es_ES-sharvard-medium.onnx").write_bytes(b"")
    (tmp_path / "es_ES-sharvard-medium.onnx.json").write_text(json.dumps(
        {"num_speakers": 2, "speaker_id_map": {"M": 0, "F": 1}}))
    return tmp_path


def test_name_suffix_picks_the_speaker(tmp_path):
    mod = load()
    model, speaker = mod.resolve_voice("es_ES-sharvard-medium:F", voice_dir(tmp_path))
    assert model == tmp_path / "es_ES-sharvard-medium.onnx"
    assert speaker == 1


def test_number_suffix_picks_the_speaker(tmp_path):
    mod = load()
    _, speaker = mod.resolve_voice("es_ES-sharvard-medium:1", voice_dir(tmp_path))
    assert speaker == 1


def test_no_suffix_leaves_the_speaker_to_piper(tmp_path):
    mod = load()
    model, speaker = mod.resolve_voice("es_ES-sharvard-medium", voice_dir(tmp_path))
    assert model == tmp_path / "es_ES-sharvard-medium.onnx"
    assert speaker is None


def test_unknown_suffix_warns_and_uses_speaker_zero(tmp_path, capsys):
    mod = load()
    _, speaker = mod.resolve_voice("es_ES-sharvard-medium:X", voice_dir(tmp_path))
    assert speaker == 0
    assert "'X'" in capsys.readouterr().err


def test_out_of_range_number_warns_and_uses_speaker_zero(tmp_path, capsys):
    mod = load()
    _, speaker = mod.resolve_voice("es_ES-sharvard-medium:9", voice_dir(tmp_path))
    assert speaker == 0
    assert "'9'" in capsys.readouterr().err


def test_es_default_voice_has_the_female_speaker():
    mod = load()
    assert mod.DEFAULTS["es"] == "es_ES-sharvard-medium:F"