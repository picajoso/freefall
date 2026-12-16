"""The voice-name -> speaker resolution and the pronunciation dictionary of
tools/local-tts/freefall_say.py.

resolve_voice, load_pronunciations and apply_pronunciations are imported by
path and only read fake files: these tests never load Piper nor play audio,
so they run on the plain dev venv.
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


PRON = {
    "Freefall": "[[fɾˈiːfol]]",
    "Claude Code": "[[klˈod kˈoud]]",
    "Claude": "[[klˈod]]",
}


def test_whole_word_only():
    mod = load()
    out = mod.apply_pronunciations("Freefall cae, Freefalling no", PRON)
    assert out == "[[fɾˈiːfol]] cae, Freefalling no"


def test_case_insensitive():
    mod = load()
    out = mod.apply_pronunciations("freefall FREEFALL FreeFall", PRON)
    assert out == "[[fɾˈiːfol]] [[fɾˈiːfol]] [[fɾˈiːfol]]"


def test_longer_key_wins_whatever_the_order():
    mod = load()
    table = {"Claude": "[[klˈod]]", "Claude Code": "[[klˈod kˈoud]]"}
    out = mod.apply_pronunciations("Claude Code vs Claude", table)
    assert out == "[[klˈod kˈoud]] vs [[klˈod]]"


def test_multi_word_key_is_case_insensitive_too():
    mod = load()
    out = mod.apply_pronunciations("opens claude code", PRON)
    assert out == "opens [[klˈod kˈoud]]"


def test_text_inside_double_brackets_is_untouched():
    mod = load()
    out = mod.apply_pronunciations("Hola [[Freefall]] y Freefall", PRON)
    assert out == "Hola [[Freefall]] y [[fɾˈiːfol]]"


def test_empty_table_leaves_the_text_alone():
    mod = load()
    assert mod.apply_pronunciations("Hola", {}) == "Hola"


def test_an_inserted_value_is_never_replaced_again():
    mod = load()
    table = {"Foo": "Bar baz", "Bar": "X"}
    assert mod.apply_pronunciations("Foo", table) == "Bar baz"
    assert mod.apply_pronunciations("Foo and Bar", table) == "Bar baz and X"


def test_backslashes_in_a_value_are_inserted_literally():
    mod = load()
    table = {"Foo": r"\1 a\g<0>b"}
    assert mod.apply_pronunciations("say Foo", table) == r"say \1 a\g<0>b"


def test_missing_file_gives_an_empty_dict_quietly(tmp_path, capsys):
    mod = load()
    assert mod.load_pronunciations(tmp_path / "absent.toml", "es") == {}
    assert capsys.readouterr().err == ""


def test_broken_toml_gives_an_empty_dict_with_a_warning(tmp_path, capsys):
    mod = load()
    path = tmp_path / "broken.toml"
    path.write_text("[es\nnope =")
    assert mod.load_pronunciations(path, "es") == {}
    assert str(path) in capsys.readouterr().err


def test_language_tables_are_isolated(tmp_path):
    mod = load()
    path = tmp_path / "pron.toml"
    path.write_text('[es]\n"Freefall" = "[[fɾˈiːfol]]"\n[en]\n"Firefox" = "[[fˈaiɾfoks]]"\n')
    assert mod.load_pronunciations(path, "es") == {"Freefall": "[[fɾˈiːfol]]"}
    assert mod.load_pronunciations(path, "en") == {"Firefox": "[[fˈaiɾfoks]]"}
    table = mod.load_pronunciations(path, "de")  # no [de] table in the file
    assert table == {}
    assert mod.apply_pronunciations("Freefall", table) == "Freefall"


def test_example_file_parses():
    mod = load()
    example = ROOT / "tools" / "local-tts" / "tts-pronunciations.example.toml"
    es = mod.load_pronunciations(example, "es")
    assert es["Freefall"] == "[[fɾˈiːfol]]"
    assert es["Claude Code"] == "[[klˈod kˈoud]]"
    assert len(es) == 14
    assert mod.load_pronunciations(example, "en") == {}