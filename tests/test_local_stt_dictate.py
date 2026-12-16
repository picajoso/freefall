"""The cold-start dictation helpers of tools/local-stt/freefall_dictate.py.

freefall_dictate.py is a standalone stdlib-only terminal tool (not part of the
freefall package), so it is imported by path with importlib. The tests cover
the pure decision logic only: trimming the Bluetooth wake-up zeros and the
quick-vs-precise countdown. No microphone, network or terminal involved.
"""
import importlib.util
import sys
from pathlib import Path

import pytest

SCRIPT = Path(__file__).resolve().parents[1] / "tools" / "local-stt" / "freefall_dictate.py"
RATE = 16000


def _load(name: str = "freefall_dictate"):
    """Import the script by path. Its module body reads sys.argv for --lang,
    so pytest's own arguments are hidden to keep the load deterministic."""
    spec = importlib.util.spec_from_file_location(name, SCRIPT)
    module = importlib.util.module_from_spec(spec)
    saved = sys.argv
    sys.argv = [str(SCRIPT)]
    try:
        spec.loader.exec_module(module)
    finally:
        sys.argv = saved
    return module


@pytest.fixture(scope="module")
def stt():
    return _load()


def test_trim_leading_zeros_keeps_a_margin_before_the_first_sound(stt):
    zeros = b"\0\0" * RATE        # 1 s of exact zeros: the Bluetooth wake-up
    voice = bytes([1, 0]) * RATE  # 1 s of non-zero samples
    kept = stt.trim_leading_zeros(zeros + voice, RATE, 0.2)
    assert kept == b"\0\0" * int(0.2 * RATE) + voice


def test_trim_leading_zeros_finds_samples_zero_in_either_byte(stt):
    # one byte zero, the other not: still a real sample, and close enough to
    # the start that the margin keeps everything
    pcm = b"\0\0" * 10 + bytes([0, 1]) + b"\0\0" * 10
    assert stt.trim_leading_zeros(pcm, RATE, 0.2) == pcm


def test_trim_leading_zeros_all_silence_or_empty(stt):
    assert stt.trim_leading_zeros(b"", RATE, 0.2) == b""
    assert stt.trim_leading_zeros(b"\0\0" * 100, RATE, 0.2) == b""


def test_late_precise_text_replaces_and_restarts_the_countdown(stt):
    fc = stt.FinalChoice(accept_s=2.0, earliest_auto_s=10.0)
    fc.on_quick("España nueva", 100.0)  # the live text lost the beginning
    assert not fc.should_accept(109.9)  # guard: no auto-accept before stop+10
    assert fc.on_precise("Abre una pestaña nueva", 109.0) is True
    assert fc.shown == "Abre una pestaña nueva"
    assert fc.corrected is True
    assert not fc.should_accept(109.9)
    # the countdown restarted: accept_s after the correction, but never before
    # the guard floor (stop + 10); without the restart it would end at 110
    assert not fc.should_accept(110.9)
    assert fc.should_accept(111.0)


def test_precise_text_after_enter_does_not_replace(stt):
    fc = stt.FinalChoice(accept_s=2.0, earliest_auto_s=10.0)
    fc.on_quick("España nueva", 100.0)
    fc.on_user_accept()
    assert fc.locked is True
    assert fc.on_precise("Abre una pestaña nueva", 105.0) is False
    assert fc.shown == "España nueva"


def test_no_precise_text_accepts_the_quick_one_when_due(stt):
    fc = stt.FinalChoice(accept_s=2.0, earliest_auto_s=10.0)
    fc.on_quick("España nueva", 100.0)
    assert fc.shown == "España nueva"
    assert not fc.should_accept(100.0 + 6.0)  # still inside the wait window
    assert not fc.should_accept(100.0 + 9.9)
    assert fc.should_accept(100.0 + 10.0)  # guard elapsed: the quick one goes


def test_precise_equal_to_the_shown_text_is_silent(stt):
    fc = stt.FinalChoice(accept_s=2.0)
    fc.on_quick("Abre Firefox", 100.0)
    assert fc.on_precise("Abre Firefox", 100.5) is False
    assert fc.shown == "Abre Firefox"
    assert fc.corrected is False


def test_empty_precise_text_never_replaces(stt):
    fc = stt.FinalChoice(accept_s=2.0, earliest_auto_s=10.0)
    fc.on_quick("España nueva", 100.0)
    assert fc.on_precise("", 105.0) is False
    assert fc.shown == "España nueva"


def test_plain_countdown_accepts_after_accept_s(stt):
    fc = stt.FinalChoice(accept_s=2.0)
    fc.on_quick("Abre Firefox", 100.0)
    assert not fc.should_accept(101.9)
    assert fc.should_accept(102.0)


def test_cold_start_budget_defaults(monkeypatch):
    monkeypatch.delenv("FREEFALL_DICTATE_FINAL_WAIT_S", raising=False)
    monkeypatch.delenv("FREEFALL_DICTATE_FINAL_MAX_S", raising=False)
    mod = _load("freefall_dictate_defaults")
    assert mod.FINAL_WAIT_S == 6.0
    assert mod.FINAL_MAX_S == 25.0
    assert mod.GRACE_S == 4.0
    assert mod.TRIM_KEEP_S == 0.2
