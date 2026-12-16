"""Instant commands in Spanish: the same grammar rules and the same safety
gate as the English ones (test_instant.py). Phrases whose meaning depends on
the host platform (the zoom modifier, open/abre) pin sys.platform so they
read the same everywhere."""

import sys

import pytest

from freefall import instant
from freefall.commands import Command, parse_line
from freefall.platform import primary_modifier
from freefall.safety.gate import SafetyGate


# ------------------------------------------------------------------ grammar
@pytest.mark.parametrize(
    "text, kind, extra",
    [
        ("baja", "scroll", dict(dy=360)),
        ("baja un poco", "scroll", dict(dy=120)),
        ("sube", "scroll", dict(dy=-360)),
        ("sube más", "scroll", dict(dy=-360)),
        ("baja mucho", "scroll", dict(dy=960)),
        ("sube bastante", "scroll", dict(dy=-960)),
        ("baja 5", "scroll", dict(dy=600)),
        ("desplázate hacia abajo", "scroll", dict(dy=360)),
        ("desplazate hacia arriba", "scroll", dict(dy=-360)),
        ("Desplázate hacia abajo, por favor.", "scroll", dict(dy=360)),
        ("pestaña siguiente", "press", dict(keys=("control", "tab"))),
        ("pestaña anterior", "press", dict(keys=("control", "shift", "tab"))),
        ("siguiente pestaña", "press", dict(keys=("control", "tab"))),
        ("anterior pestaña", "press", dict(keys=("control", "shift", "tab"))),
        ("ve a la pestaña siguiente", "press", dict(keys=("control", "tab"))),
        ("nueva pestaña", "press", dict(keys=("control", "t"))),
        ("pestaña nueva", "press", dict(keys=("control", "t"))),
        ("cierra la pestaña", "press", dict(keys=("control", "w"))),
        ("cierra pestaña", "press", dict(keys=("control", "w"))),
        ("recarga", "press", dict(keys=("f5",))),
        ("recarga la página", "press", dict(keys=("f5",))),
        ("Recarga la página.", "press", dict(keys=("f5",))),  # case and final punctuation
        ("RECARGA LA PÁGINA?", "press", dict(keys=("f5",))),
        ("pulsa intro", "press", dict(keys=("return",))),
        ("pulsa la tecla intro", "press", dict(keys=("return",))),
        ("pulsa suprimir", "press", dict(keys=("forwarddelete",))),
        ("pulsa control+t", "press", dict(keys=("control", "t"))),
        ("pulsa f5", "press", dict(keys=("f5",))),
        ("escribe hola mundo", "type", dict(text="hola mundo")),
        ('escribe "hola, mundo"', "type", dict(text="hola, mundo")),
    ],
)
def test_spanish_grammar_matches(text, kind, extra):
    m = instant.match(text)
    assert m is not None, text
    assert m.kind == kind
    for k, v in extra.items():
        assert getattr(m, k) == v, text


@pytest.mark.parametrize(
    "text",
    [
        # Compound phrases read like tasks: they go to the model, as in English.
        "baja y sube",
        "sube y baja la página",
        "recarga y espera",
        "escribe hola y adiós",
        "escribe un mensaje",
        "escribe el texto de gracias",
        "cierra la pestaña y abre Firefox",
        # Only tabs, not windows or anything else.
        "cierra la ventana",
        "nueva ventana",
        "baja el volumen",
        "sube el brillo",
        # Unknown keys are not instant commands.
        "pulsa el ratón",
        "pulsa la tecla azul",
    ],
)
def test_spanish_tasky_goes_to_the_model(text):
    assert instant.match(text) is None, text


def test_repeat_only_within_15_s_of_a_scroll():
    last = (100.0, 0, 360)
    assert instant.match("otra vez", last_scroll=last, now=110).scale == 1.0
    assert instant.match("un poco más", last_scroll=last, now=110).scale == 0.5
    assert instant.match("más", last_scroll=last, now=110).scale == 1.0
    assert instant.match("otra vez", last_scroll=last, now=115.1) is None
    assert instant.match("otra vez") is None  # no scroll in this session yet
    assert instant.match("un poco más") is None


# ------------------------------------------------------- platform specifics
@pytest.mark.parametrize("platform, mod", [("darwin", "cmd"), ("linux", "ctrl"), ("win32", "ctrl")])
def test_zoom_uses_the_platform_modifier(monkeypatch, platform, mod):
    monkeypatch.setattr(sys, "platform", platform)
    for text in ("amplía", "Amplía el zoom", "más zoom", "acerca"):
        assert instant.match(text).keys == (mod, "="), text
    for text in ("reduce", "reduce el zoom", "menos zoom", "aleja"):
        assert instant.match(text).keys == (mod, "-", ), text


def test_open_and_abre_never_match_on_linux(monkeypatch):
    # The Linux client cannot open apps: the phrase is a task for the model.
    monkeypatch.setattr(sys, "platform", "linux")
    assert instant.match("open Firefox") is None
    assert instant.match("abre Firefox") is None
    assert instant.match("abre la carpeta Descargas") is None
    monkeypatch.setattr(sys, "platform", "darwin")
    assert instant.match("open Firefox").kind == "open"
    m = instant.match("abre Firefox")
    assert m.kind == "open" and m.text == "Firefox"
    m = instant.match("abre la carpeta Descargas")
    assert m.kind == "open" and m.text == "Descargas"


def test_close_tab_is_risk_checked_like_any_line():
    # control+w is not a safe navigation combo: the safety gate risk-checks
    # the instant line exactly like a line the model wrote.
    cmd = parse_line("press control+w")
    assert isinstance(cmd, Command)
    assert SafetyGate().needs_risk_check(cmd)


def test_spanish_plan_lines_parse(monkeypatch):
    monkeypatch.setattr(sys, "platform", "linux")
    mod = primary_modifier()
    for text in ("baja un poco", "pestaña siguiente", "nueva pestaña", "cierra la pestaña",
                 "recarga la página", "amplía", "escribe hola", "pulsa intro"):
        m = instant.match(text)
        assert m is not None, text
        lines = instant.plan(m, 640, 400)
        assert lines, text
        for line in lines:
            assert isinstance(parse_line(line, width=640, height=400), Command), line
    # The zoom lines carry the Linux shortcut, not the macOS one.
    assert instant.plan(instant.match("más zoom"), 640, 400) == [f"press {mod}+="]
    assert instant.plan(instant.match("menos zoom"), 640, 400) == [f"press {mod}+-"]
