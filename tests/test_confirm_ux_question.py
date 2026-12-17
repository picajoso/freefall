"""The confirmation question NAMES the window (Task H, build item 1) and is
SHORT and human (evidence item 3 of the 4th real session: the old question
"¿Cierro la ventana de Foot «javipas@omarchy:~», la segunda de las dos? Di
sí, no, o sí a todas." took ~7 s to speak; target <= ~12 words, ~2.5 s).

Pure functions only — no window, no mic, no desktop: the name helpers
(class as the user names the app, spoken title, screen-relative position
words) and the question builder. The window itself is resolved and
highlighted in tests/test_confirm_ux_target.py."""
from __future__ import annotations

from freefall.commands import parse_line
from freefall.listen_confirm import (app_label, close_question, confirm_question,
                                     position_phrase, prettify_class,
                                     short_title, spoken_title, window_name)
from freefall.safety.gate import Verdict

# A 1920x1080 desktop at the origin: position words are relative to it.
SCREEN = (0, 0, 1920, 1080)
# The real foot window of the 4th session: a shell prompt as title.
FOOT_PROMPT = {"class": "foot", "title": "javipas@omarchy:~", "screen": SCREEN}


def test_app_label_is_what_a_user_calls_the_app():
    # terminals are "terminal" in both languages, never the app's name
    assert app_label("foot", "es") == "terminal"
    assert app_label("foot", "en") == "terminal"
    assert app_label("org.omarchy.herdr", "es") == "terminal"
    # browsers by name; a fallback keeps the prettified class speakable
    assert app_label("firefox", "es") == "navegador Firefox"
    assert app_label("firefox", "en") == "Firefox"
    assert app_label("chromium", "en") == "Chromium"
    assert app_label("foot", "") == "terminal"  # default language es


def test_spoken_title_never_reads_a_prompt_or_a_path():
    # the 4th session read "javipas@omarchy:~" aloud
    assert spoken_title({"title": "javipas@omarchy:~"}) == ""
    assert spoken_title({"title": "/home/javipas"}) == ""
    assert spoken_title({"title": ""}) == ""
    # app suffixes stripped, at most 4 words
    assert spoken_title({"title": "Docs — Mozilla Firefox"}) == "Docs"
    assert spoken_title({"title": "one two three four five"}) == "one two three four"


def test_short_title_keeps_its_own_contract():
    assert short_title("New Tab — Mozilla Firefox") == "New Tab"
    assert short_title("one two three four five six seven") == \
        "one two three four five six"


def test_window_name_is_class_plus_short_title():
    assert window_name({"class": "firefox", "title": "Docs — Mozilla Firefox"}) \
        == "Firefox «Docs»"
    assert window_name({"class": "foot", "title": ""}) == "Foot"


def test_position_words_come_from_the_screen_box():
    # the position is relative to the whole desktop, never a peer group
    assert position_phrase(100, 100, SCREEN, "es") == "de arriba a la izquierda"
    assert position_phrase(1400, 800, SCREEN, "es") == "de abajo a la derecha"
    assert position_phrase(960, 540, SCREEN, "es") == "del centro"
    assert position_phrase(1400, 800, SCREEN, "en") == "at the bottom right"
    # no monitors: no guess
    assert position_phrase(1400, 800, None, "es") == ""


def test_position_is_the_primary_disambiguator():
    info = {"class": "foot", "title": "javipas@omarchy:~",
            "screen": SCREEN, "at": (1000, 600), "size": (800, 400)}
    q = close_question(info, "es")
    assert q == "¿Cierro la ventana de terminal de abajo a la derecha? " \
                "Di sí, no, o sí a todas."
    assert close_question(info, "en") == \
        "Close the terminal window at the bottom right? " \
        "Say yes, no, or yes to all."
    # a twin window sharing the same screen corner: position alone does not
    # tell them apart, the ordinal counting the group does (class_rows, like
    # the real window_target rows, includes the window itself)
    twin = dict(info, address="0x2",
                class_rows=[dict(info, address="0x1", at=(1000, 600)),
                            dict(info, address="0x2", at=(1000, 600))])
    assert "la segunda de las dos" in close_question(twin, "es", hint=False)


def test_the_title_only_when_position_does_not_disambiguate():
    # no monitors known: the short title is the disambiguator
    info = {"class": "firefox", "title": "Docs — Mozilla Firefox", "screen": None}
    q = close_question(info, "es", hint=False)
    assert q == "¿Cierro la ventana de navegador Firefox «Docs»?"
    # a prompt title is never read: the question stays short
    info = dict(FOOT_PROMPT, screen=None)
    assert close_question(info, "es", hint=False) == "¿Cierro la ventana de terminal?"
    # coordinates are never read aloud: the question is heard, not read
    assert not any(c.isdigit() for c in
                   close_question(info, "es") + close_question(info, "en"))


def test_gate_questions_document_the_bulk_answer():
    cmd = parse_line("press cmd+q")
    es = confirm_question(cmd, Verdict("confirm", "quits or closes: cmd+q"), "es")
    assert es == "¿Cierro la ventana o la aplicación? Di sí, no, o sí a todas."
    # hint False: the tail rides the FIRST question of the session only
    assert confirm_question(cmd, Verdict("confirm", "quits or closes: cmd+q"), "es",
                            hint=False) == "¿Cierro la ventana o la aplicación?"


def test_ask_lines_keep_the_models_own_question():
    cmd = parse_line('ask "¿Abro el navegador?"')
    assert confirm_question(cmd, Verdict("confirm", "the agent asks"), "es") \
        == "¿Abro el navegador? Di sí o no."
