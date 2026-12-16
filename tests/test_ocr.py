"""`find "text"`: OCR grounding of the planner, without tesseract or a screen.

parse_tsv and find_text are pure; the loop tests monkeypatch ocr_frame,
the one function the loop calls, so no test here reaches tesseract, the
desktop or the network.
"""

import asyncio
import types

from freefall.act.executor import Executor
from freefall.act.quartz import DryRunBackend
from freefall.brain import Brain, BrainConfig
from freefall.capture import ocr
from freefall.capture.ring import FrameRing
from freefall.clock import SessionClock
from freefall.commands import GUIDE_VERBS, MAX_FIND_CHARS, MUTATING, NORM1000, Rejected, parse_line
from freefall.decide.fake import FakeDecider
from freefall.providers.fake import FakeProvider
from freefall.safety.gate import SafetyGate
from freefall.safety.killswitch import KillSwitch
from freefall.types import DisplayGeometry, Frame

DISPLAY = DisplayGeometry(1, 0, 0, 1512, 982, 2.0)

# A small tesseract TSV: two lines carry "Descargar" (one of them with
# "todo"), a third line has a word with a tilde, plus the header and the
# structural rows the parser must skip.
SAMPLE_TSV = (
    "level\tpage_num\tblock_num\tpar_num\tline_num\tword_num\tleft\ttop\twidth\theight\tconf\ttext\n"
    "1\t1\t1\t0\t0\t0\t0\t0\t900\t300\t-1\t\n"
    "2\t1\t1\t1\t0\t0\t0\t0\t900\t300\t-1\t\n"
    "3\t1\t1\t1\t1\t0\t0\t0\t900\t300\t-1\t\n"
    "4\t1\t1\t1\t1\t1\t0\t0\t900\t300\t-1\t\n"
    "5\t1\t1\t1\t1\t1\t120\t40\t310\t42\t95.10\tDescargar\n"
    "4\t1\t1\t1\t2\t0\t0\t0\t900\t300\t-1\t\n"
    "5\t1\t1\t1\t2\t1\t120\t180\t312\t40\t93.20\tDescargar\n"
    "5\t1\t1\t1\t2\t2\t440\t180\t96\t40\t90.40\ttodo\n"
    "4\t1\t1\t1\t3\t0\t0\t0\t900\t300\t-1\t\n"
    "5\t1\t1\t1\t3\t1\t60\t260\t220\t38\t91.70\tinformación\n"
)


# ------------------------------------------------------------- language choice


def test_language_choice_is_always_a_single_language():
    # spa+eng measured 4.8 s on a full screen, over the old 4 s bound; one
    # language runs in ~2.4 s, so only one is ever chosen.
    assert ocr.pick_lang("", ["spa", "eng"]) == "spa"  # unset: Spanish when installed
    assert ocr.pick_lang("es_ES.UTF-8", ["spa", "eng"]) == "spa"
    assert ocr.pick_lang("en_US.UTF-8", ["spa", "eng"]) == "eng"
    assert ocr.pick_lang("es", ["eng"]) == "eng"  # chosen not installed: the other
    assert ocr.pick_lang("en", ["spa"]) == "spa"
    assert ocr.pick_lang("", ["eng"]) == "eng"


def test_languages_reads_the_install_once(monkeypatch):
    calls = []

    def run(cmd, **kw):
        calls.append(cmd)
        return types.SimpleNamespace(
            returncode=0, stderr=b"",
            stdout='List of available languages in "/usr/share/tessdata/" (2):\nspa\neng\nosd\n')

    monkeypatch.setattr(ocr.subprocess, "run", run)
    monkeypatch.setattr(ocr, "_LANGS", None)
    monkeypatch.delenv("FREEFALL_UI_LANG", raising=False)
    assert ocr._languages() == "spa"
    assert ocr._languages() == "spa"
    assert calls == [["tesseract", "--list-langs"]]  # the check runs once per process


def test_languages_falls_back_when_the_choice_is_not_installed(monkeypatch):
    def run(cmd, **kw):
        return types.SimpleNamespace(returncode=0, stderr=b"",
                                     stdout="List of available languages (1):\nspa\n")

    monkeypatch.setattr(ocr.subprocess, "run", run)
    monkeypatch.setattr(ocr, "_LANGS", None)
    monkeypatch.setenv("FREEFALL_UI_LANG", "en_US.UTF-8")
    assert ocr._languages() == "spa"  # English asked, spa installed: the other one


def test_tesseract_gets_one_thread_and_a_single_language(monkeypatch):
    import shutil

    monkeypatch.setattr(shutil, "which", lambda name: "/usr/bin/tesseract")
    monkeypatch.setattr(ocr, "_installed_langs", lambda: ["spa", "eng"])
    monkeypatch.setattr(ocr, "_LANGS", None)
    monkeypatch.setenv("FREEFALL_UI_LANG", "es")
    seen = {}

    def run(cmd, **kw):
        seen["cmd"] = cmd
        seen.update(kw)
        # A real subprocess returns bytes; the test mirrors that.
        return types.SimpleNamespace(returncode=0, stdout=SAMPLE_TSV.encode(), stderr=b"")

    monkeypatch.setattr(ocr.subprocess, "run", run)
    assert ocr.run_tesseract(b"\xff\xd8frame") == SAMPLE_TSV
    assert seen["cmd"][0] == "tesseract" and seen["cmd"][-1] == "tsv"
    assert seen["cmd"][seen["cmd"].index("-l") + 1] == "spa"  # one language, not spa+eng
    assert seen["env"]["OMP_THREAD_LIMIT"] == "1"
    assert seen["timeout"] == ocr.TSV_TIMEOUT_S == 8.0


def test_ocr_frame_scales_x2_and_returns_frame_coordinates(monkeypatch):
    from io import BytesIO

    from PIL import Image

    small = BytesIO()
    Image.new("RGB", (320, 200), "white").save(small, "JPEG")
    seen = {}

    def fake_run_tesseract(jpeg, timeout=None):
        seen["jpeg"] = jpeg
        with Image.open(BytesIO(jpeg)) as up:
            seen["size"] = up.size
        return SAMPLE_TSV  # boxes in the magnified image's pixels

    monkeypatch.setattr(ocr, "run_tesseract", fake_run_tesseract)
    words = ocr.ocr_frame(small.getvalue())
    assert seen["size"] == (640, 400)  # x2 before tesseract
    # SAMPLE_TSV's first box (120 40 310 42) comes back halved: frame pixels.
    w = words[0]
    assert w.text == "Descargar"
    assert (w.left, w.top, w.width, w.height) == (60, 20, 155, 21)
    assert w.box == (60, 20, 215, 41)


def test_fuzzy_threshold_keeps_spurious_pairs_out():
    words = [ocr.Word(text="confirm-crop", left=10, top=10, width=120, height=20, conf=90.0, line=(1, 1, 1))]
    assert ocr.FUZZY_MIN_RATIO == 0.82
    # 'confirmación' vs 'confirm-crop' scores 0.78: a hit at the old 0.75
    # threshold (a spurious candidate on a real screen), out at the new one.
    assert ocr.find_text(words, "confirmación") == []
    # An OCR-style typo still matches (0.96 >= 0.82).
    typed = [ocr.Word(text="confirmación", left=10, top=60, width=140, height=20, conf=90.0, line=(1, 1, 2))]
    assert ocr.find_text(typed, "confirmacin") == [("confirmación", (10, 60, 150, 80))]


def make(script, space="pixels", **cfg):
    clock = SessionClock()
    ring = FrameRing()
    ring.push(Frame(b"\xff\xd8jpeg", 1280, 831, clock.now(), display=DISPLAY))
    backend = DryRunBackend()
    ks = KillSwitch()
    provider = FakeProvider(script=script, chunk=5)
    decider = FakeDecider({"risk": 0, "step_done": 0.9})
    brain = Brain(
        provider=provider,
        decider=decider,
        ring=ring,
        executor=Executor(backend, clock, ks),
        gate=SafetyGate(decider),
        clock=clock,
        killswitch=ks,
        config=BrainConfig(**{"max_turns": 3, "coordinate_space": space, **cfg}),
        printer=lambda msg: None,
    )
    return brain, provider, backend, decider


# ------------------------------------------------------------------- pure OCR


def test_parse_tsv_reads_words_with_box_and_line():
    words = ocr.parse_tsv(SAMPLE_TSV)
    assert [w.text for w in words] == ["Descargar", "Descargar", "todo", "información"]
    w = words[0]
    assert (w.left, w.top, w.width, w.height, w.conf) == (120, 40, 310, 42, 95.10)
    assert w.line == (1, 1, 1)  # (block, par, line) from the TSV
    assert [x.line for x in words] == [(1, 1, 1), (1, 1, 2), (1, 1, 2), (1, 1, 3)]
    # Malformed or truncated rows never crash the caller.
    assert ocr.parse_tsv("garbage\n5\t1\n") == []


def test_find_text_matches_exact_words_of_one_line():
    words = ocr.parse_tsv(SAMPLE_TSV)
    hits = ocr.find_text(words, "DESCARGAR")  # case-insensitive
    # Both lines carry the word; the more confident one (95.10) comes first.
    assert hits[0] == ("Descargar", (120, 40, 430, 82))
    assert hits[1] == ("Descargar", (120, 180, 432, 220))
    assert len(hits) == 2
    # Several words: consecutive words of the same line only.
    assert ocr.find_text(words, "descargar todo") == [("Descargar todo", (120, 180, 536, 220))]


def test_find_text_ignores_accents_and_case():
    words = ocr.parse_tsv(SAMPLE_TSV)
    assert ocr.find_text(words, "informacion")[0][0] == "información"
    assert ocr.find_text(words, "Información")[0][0] == "información"


def test_find_text_falls_back_to_close_matches():
    words = ocr.parse_tsv(SAMPLE_TSV)
    hits = ocr.find_text(words, "descarg")  # ratio 0.875 against "descargar"
    assert hits and hits[0][0] == "Descargar"
    assert len(hits) <= ocr.FUZZY_MAX_HITS


def test_find_text_without_a_hit():
    words = ocr.parse_tsv(SAMPLE_TSV)
    assert ocr.find_text(words, "zzzz") == []
    assert ocr.find_text(words, "") == []


# -------------------------------------------------------------------- grammar


def test_find_is_a_string_command_and_guide_safe():
    p = parse_line('find "Descargar"')
    assert p.verb == "find" and p.args["text"] == "Descargar"
    assert "find" in GUIDE_VERBS and "find" not in MUTATING
    r = parse_line('find ""')
    assert isinstance(r, Rejected) and "needs the text" in r.reason
    r = parse_line('find "' + "x" * (MAX_FIND_CHARS + 1) + '"')
    assert isinstance(r, Rejected)
    # A capitalised prose sentence is prose, not a command.
    assert parse_line("Find the download button") is None


# ----------------------------------------------------------------- the loop


def test_find_feeds_verified_centers_back_next_turn(monkeypatch):
    monkeypatch.setattr(ocr, "ocr_frame", lambda jpeg: ocr.parse_tsv(SAMPLE_TSV))
    brain, provider, backend, _ = make(['find "Descargar"\n', 'done "ok"\n'])
    result = asyncio.run(brain.run("download the file"))
    assert result.status == "done"
    second = provider.calls[1]["messages"][1].content
    # (120+310/2, 40+42/2) = 275 61 and (120+312/2, 180+40/2) = 276 200.
    assert 'find "Descargar": 1) "Descargar" center 275 61; 2) "Descargar" center 276 200' in second
    # Nothing was injected: find only looks.
    assert not any(e.kind in ("mouse_down", "key_down", "unicode") for e in backend.posted)


def test_find_centers_follow_the_model_coordinate_space(monkeypatch):
    monkeypatch.setattr(ocr, "ocr_frame", lambda jpeg: ocr.parse_tsv(SAMPLE_TSV))
    brain, provider, _, _ = make(['find "Descargar"\n', 'done "ok"\n'], space=NORM1000)
    asyncio.run(brain.run("download the file"))
    second = provider.calls[1]["messages"][1].content
    # 275x61 px of a 1280x831 frame -> 215,73 on the 0-1000 grid; 276x200 -> 216,241.
    assert '1) "Descargar" center 215 73' in second
    assert '2) "Descargar" center 216 241' in second


def test_find_reports_not_found(monkeypatch):
    monkeypatch.setattr(ocr, "ocr_frame", lambda jpeg: ocr.parse_tsv(SAMPLE_TSV))
    brain, provider, _, _ = make(['find "zzz"\n', 'done "ok"\n'])
    asyncio.run(brain.run("t"))
    assert 'find "zzz": not found on screen' in provider.calls[1]["messages"][1].content


def test_find_reports_unavailable_tesseract(monkeypatch):
    def missing(jpeg):
        raise FileNotFoundError("tesseract is not installed")

    monkeypatch.setattr(ocr, "ocr_frame", missing)
    brain, provider, _, _ = make(['find "Descargar"\n', 'done "ok"\n'])
    asyncio.run(brain.run("t"))
    assert ('find "Descargar": find unavailable: tesseract is not installed'
            in provider.calls[1]["messages"][1].content)


def test_find_works_in_guide_mode_and_points_after_it(monkeypatch):
    monkeypatch.setattr(ocr, "ocr_frame", lambda jpeg: ocr.parse_tsv(SAMPLE_TSV))
    brain, provider, backend, _ = make(['find "Descargar"\npoint 275 61\n'], guide=True, dry_run=False)
    result = asyncio.run(brain.run("where is the download button"))
    # Guide mode ends the run after a turn that showed something.
    assert result.status == "done" and result.turns == 1
    assert any(c.startswith('find "Descargar"') and "2 candidates" in c for c in brain.confirmed)
    assert not any(e.kind in ("mouse_down", "key_down") for e in backend.posted)
