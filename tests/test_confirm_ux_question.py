"""The confirmation question NAMES the window (Task H, build item 1).

Pure functions only — no window, no mic, no desktop: the name helpers
(class prettified, title suffix stripped, position words) and the answer
vocabulary ("sí a todas" read before a lone "sí"). The window itself is
resolved and highlighted in tests/test_confirm_ux_target.py."""
from __future__ import annotations

import pytest

from freefall.commands import parse_line
from freefall.listen_confirm import (confirm_question, parse_answer,
                                     position_phrase, prettify_class,
                                     short_title, window_close_question,
                                     window_name)
from freefall.safety.gate import Verdict

# The title of the real session (.session-2.jsonl): a DuckDuckGo page in
# Firefox, with the suffix the browser appends to every page title.
REAL_TITLE = "DuckDuckGo - Protección. Privacidad. Tranquilidad. — Mozilla Firefox"
SHORT_NAME = "Firefox «DuckDuckGo - Protección. Privacidad. Tranquilidad»"


def test_prettify_class_is_a_speakable_app_name():
    assert prettify_class("firefox") == "Firefox"
    assert prettify_class("foot") == "Foot"
    # desktop prefixes name the desktop, not the app: org.omarchy.herdr
    assert prettify_class("org.omarchy.herdr") == "Omarchy Herdr"
    assert prettify_class("com.mitchellh.ghostty") == "Mitchellh Ghostty"


def test_short_title_strips_the_app_suffix():
    assert short_title(REAL_TITLE) == "DuckDuckGo - Protección. Privacidad. Tranquilidad"
    assert short_title("New Tab — Mozilla Firefox") == "New Tab"
    # a title that merely mentions a browser earlier keeps it
    assert short_title("Firefox market news") == "Firefox market news"


def test_short_title_is_at_most_six_words():
    assert short_title("one two three four five six seven eight") == "one two three four five six"


def test_window_name_is_class_plus_short_title():
    assert window_name({"class": "firefox", "title": REAL_TITLE}) == SHORT_NAME
    # a window with no title is just its app
    assert window_name({"class": "foot", "title": ""}) == "Foot"


def test_position_words_exist_only_when_a_peer_window_shares_the_class():
    # no peers: nothing to point at
    assert position_phrase(640, 360, [], "es") == ""
    assert position_phrase(640, 360, [], "en") == ""
    # one peer bottom-right of this window: it is the top-left one
    assert position_phrase(100, 100, [(300, 300)], "es") == "la de arriba a la izquierda"
    assert position_phrase(100, 100, [(300, 300)], "en") == "the top left one"


def test_the_close_question_names_the_window_and_the_bulk_answer():
    info = {"class": "firefox", "title": REAL_TITLE, "peers": []}
    es = window_close_question("es", info)
    en = window_close_question("en", info)
    assert es == f"¿Cierro la ventana de {SHORT_NAME}? Di sí, no, o sí a todas."
    assert en == f"Close the {SHORT_NAME} window? Say yes, no, or yes to all."
    # coordinates are never read aloud: the question is heard, not read
    assert not any(c.isdigit() for c in es + en)


def test_the_close_question_carries_the_position_words():
    info = {"class": "firefox", "title": "DuckDuckGo — Mozilla Firefox"}
    q = window_close_question("es", info, position_phrase(100, 100, [(300, 300)], "es"))
    assert q == ("¿Cierro la ventana de Firefox «DuckDuckGo», la de arriba a la izquierda?"
                 " Di sí, no, o sí a todas.")


def test_gate_questions_document_the_bulk_answer():
    cmd = parse_line("press cmd+q")
    es = confirm_question(cmd, Verdict("confirm", "quits or closes: cmd+q"), "es")
    assert es == "¿Cierro la ventana o la aplicación? Di sí, no, o sí a todas."
    en = confirm_question(cmd, Verdict("confirm", "risk 0.83 >= 0.6"), "en")
    assert en.endswith("Say yes, no, or yes to all.")


def test_ask_lines_keep_the_models_own_question():
    # the ask text stays exactly as the model wrote it (the task: never
    # rewritten), with the plain yes/no tail — no bulk answer there.
    cmd = parse_line('ask "¿Abro el navegador?"')
    assert confirm_question(cmd, Verdict("confirm", "the agent asks"), "es") \
        == "¿Abro el navegador? Di sí o no."


@pytest.mark.parametrize("heard", [
    "sí a todas", "¡Sí a todas!", "TODAS", "sí a todo", "yes to all", "all of them",
])
def test_the_bulk_answer_is_read_before_a_lone_yes(heard):
    verdict, rest = parse_answer(heard)
    assert verdict == "all"
    assert rest == []


def test_yes_and_no_still_fold_and_unclear_has_no_word():
    assert parse_answer("sí")[0] == "yes"
    assert parse_answer("no, la otra") == ("no", ["la", "otra"])
    assert parse_answer("hola")[0] == "?"
