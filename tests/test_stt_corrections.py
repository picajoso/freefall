"""STT corrections apply to every backend, not only the local server.

The corrections file (~/.config/freefall/stt-corrections.toml) was read by
tools/local-stt's server alone, so a cloud STT (Gemini) returned raw — the
2026-12-20 session fought "Umachí"/"javipaz.com" for whole orders while the
file sat inert. Corrections is the same semantics as the server (whole word,
case-insensitive, longest pattern first, re-read on file change), wrapped
around any real backend by make_stt; the fake STT stays bare.
Offline: tmp files, FakeSTT, no network.
"""
from __future__ import annotations

import asyncio
import os

from freefall.audio.stt import Corrections, CorrectedSTT, FakeSTT, make_stt
from freefall.config import Config


def _write(path, text: str) -> None:
    path.write_text(text, encoding="utf-8")
    # Ensure a distinct mtime so the reload path fires on fast filesystems.
    st = path.stat()
    os.utime(path, (st.st_mtime + 2, st.st_mtime + 2))


def test_whole_word_case_insensitive_longest_first(tmp_path):
    f = tmp_path / "stt-corrections.toml"
    _write(f, '"omarchi" = "Omarchy"\n"umachi" = "Omarchy"\n"hiper land" = "Hyprland"\n')
    c = Corrections(f)
    assert c.apply("abre omarchi en Hiper Land") == "abre Omarchy en Hyprland"
    assert c.apply("UMACHI segunda") == "Omarchy segunda"
    # Whole word: "omarchis" is a different word, never rewritten.
    assert c.apply("omarchis") == "omarchis"


def test_missing_and_broken_files_are_identity(tmp_path):
    c = Corrections(tmp_path / "nope.toml")
    assert c.apply("abre omarchi") == "abre omarchi"
    f = tmp_path / "broken.toml"
    f.write_text('"omarchi" = [1, 2]\n', encoding="utf-8")  # value must be str
    c = Corrections(f)
    assert c.apply("abre omarchi") == "abre omarchi"


def test_rules_reload_when_the_file_changes(tmp_path):
    f = tmp_path / "stt-corrections.toml"
    _write(f, '"omarchi" = "Omarchy"\n')
    c = Corrections(f)
    assert c.apply("omarchi") == "Omarchy"
    _write(f, '"omarchi" = "OMARCHY"\n')
    assert c.apply("omarchi") == "OMARCHY"  # re-read on mtime change


def test_make_stt_wraps_real_backends_and_leaves_the_fake_bare():
    cfg = Config()
    gemini = make_stt("gemini:gemini-3.5-flash-lite", cfg)
    assert isinstance(gemini, CorrectedSTT)
    assert isinstance(gemini.inner, __import__("freefall.audio.stt", fromlist=["GeminiTranscription"]).GeminiTranscription)
    assert isinstance(make_stt("local:cohere-nano", cfg), CorrectedSTT)
    fake = make_stt("fake:hola", cfg)
    assert isinstance(fake, FakeSTT)  # bare: tests assert exact text


def test_transcripts_go_through_the_corrections(tmp_path):
    f = tmp_path / "stt-corrections.toml"
    _write(f, '"umachi" = "Omarchy"\n')
    stt = CorrectedSTT(FakeSTT("cierra la terminal de umachi"), Corrections(f))
    out = asyncio.run(stt.transcribe(b"\x00\x00" * 64000, 16000))
    assert out == "cierra la terminal de Omarchy"
