"""Confirmations BY VOICE in hands-free mode (`freefall listen`).

The complaint this module answers: a confirmation used to appear as a
`[y/N]` prompt in the terminal the session was started from, so the user had
to walk to the terminal and type y/n. In hands-free mode Freefall must ASK
BY VOICE and the user must ANSWER BY VOICE.

The 2nd real session sharpened it: "Cierra todas las ventanas excepto la que
tiene YouTube" asked "¿Cierro la ventana…?" over and over WITHOUT saying
which window (the user answered no to every one), popped the desktop dialog
for every single confirmation, tried to close the foot terminal Freefall
itself runs in, and left no trace in the log. This module now:

`install_voice_confirm` swaps the gate's confirmer for a `VoiceConfirmer`
(the same (cmd, verdict, target=None) -> bool shape as terminal_confirm and
desktop_confirm), which for every confirmation:

  a. builds a short spoken question in the session language (the model's own
     question for `ask` lines, a natural phrase from the action and the
     reason otherwise — never coordinates, it is heard, not read). When the
     action targets a WINDOW (a close/kill bind press, a click on a window's
     close button), the question NAMES it — SHORT and human (evidence item
     3, the old question took ~7 s to speak): the class prettified (terminals
     -> "terminal", firefox -> "navegador Firefox"), position words relative
     to the SCREEN ("de abajo a la derecha") as the primary disambiguator,
     the title only when position does not disambiguate (<= 4 words, never
     user@host prompts or paths), and the "sí a todas" hint the FIRST time
     in the session only (later: just the question);
  b. speaks it through the brain's say_command (Piper), registered on the
     brain so the half-duplex gate keeps dropping the mic while it speaks;
  b2. writes the `target` highlight (the window rectangle + label) into the
     status file while the question is open and clears it as soon as the
     question is answered (another agent draws it);
  c. the desktop dialog is OFF by default in listen sessions (hands-free
     means the voice question only): `dialog=True` (config
     listen_confirm_dialog / CLI --confirm-dialog) opens it again, FIRST
     answer wins (voice or click), the other channel is cancelled;
  d. takes the NEXT final utterance as the answer — the slot opens
     IMMEDIATELY at confirm_asked, so an answer heard while the question is
     still being spoken counts (the user reads it in the bar, and on
     headphones the mic stays open); order_loop feeds it through the
     pending-question slot before any other handling — it is NOT an order,
     NOT a correction, NOT a rule; yes/no words are folded
     (accent- and punctuation-insensitive, a few filler words tolerated),
     an answer that RE-STATES the pending action (the running order comes
     back, or a close verb + the target's name) is a YES,
     "sí a todas" / "yes to all" approves this question AND every later
     confirmation of the SAME action kind for the rest of the CURRENT order
     (each then announced briefly by voice with the highlight, no waiting;
     order_loop resets at the next order), an unclear answer is re-asked
     once, then counts as No;
  e. times out 30 s after the question finished playing (hard cap 60 s from
     confirm_asked) with a spoken "Vale, no lo hago." / "OK, I won't.", and
     Esc x2 (the killswitch) is an immediate No;
  f. NEVER targets Freefall's own console: a window whose process is an
     ancestor of this Freefall process (or runs the user's AI agent) is
     denied without asking, with model feedback and a print line;
  g. every question, answer and auto-approval lands in the telemetry log
     (confirm_asked / confirm_answer / confirm_auto).

Everything here is offline-testable: the question and the answer parsing are
pure functions, the voice answer arrives through the AnswerSlot, the dialog
is a process handle the tests stand in for, and the window resolution goes
through displays_linux.window_target the tests replace.
"""
from __future__ import annotations

import asyncio
import re
import shutil
import sys
import unicodedata
from typing import Callable

from .commands import Command, element_text
from .safety.gate import ConfirmTarget, Verdict, _base_key, open_confirm_dialog
from .safety.killcmd import is_kill_reason

# How long the voice answer gets AFTER the question finished playing before
# No is spoken (the desktop dialog has its own 60 s timeout and races the
# same question). The answer SLOT opens IMMEDIATELY at confirm_asked — an
# answer heard while the question is still being spoken counts (the user
# reads it in the bar; on headphones the mic stays open) — but the WINDOW
# is counted from when the question FINISHED playing (+ the half-duplex
# tail), never from the moment it was asked: a question queued behind an
# announcement used to burn its own answer window before it was even heard.
# The TOTAL from the moment it was asked is capped (max_total_s), so a stuck
# say_command cannot hold the order hostage.
CONFIRM_TIMEOUT_S = 30.0
# The total cap from confirm_asked, however long the question took to play.
CONFIRM_MAX_TOTAL_S = 60.0
# The half-duplex tail: the mic stays dropped this long after speech ends,
# so the user physically cannot answer before question_end + tail. Mirrors
# listen.HALF_DUPLEX_TAIL_S (listen_confirm must not import listen: it is
# imported BY listen, so the value is repeated here).
CONFIRM_TAIL_S = 0.3
# How often the killswitch is polled while a question is open (Esc x2 -> No).
_STOP_POLL_S = 0.2
# Extra words around the decisive yes/no word that are still filler
# ("sí, ciérrala" = yes; "no, la otra" = no + a correction).
MAX_FILLER = 3
# (Task O item 6) the model's `ask` text is capped to this many words FOR
# SPEECH (cut at the first "(" as well): the spoken question stays short,
# the bar shows the full text.
ASK_SPEAK_WORDS = 15

# The tail of an `ask` line: the model's own question, yes/no only.
_TAIL = {"es": "Di sí o no.", "en": "Say yes or no."}
# The tail of every GATE question: the "all" answer is documented here, the
# first time, so "sí a todas" is discoverable by voice.
_GATE_TAIL = {"es": "Di sí, no, o sí a todas.", "en": "Say yes, no, or yes to all."}
# The status file's `prompt` while a question is open: what the bar asks the
# user to say. The bulk answer rides the GATE confirmations only (the same
# gate the "sí a todas" tail rides): an `ask` line or a typed window/process
# kill has no bulk answer, so it is plain yes/no. Bounded to PROMPT_MAX.
_PROMPT = {"es": "sí / no", "en": "yes / no"}
_PROMPT_ALL = {"es": "sí / no / sí a todas", "en": "yes / no / yes to all"}
_NO_SAY = {"es": "Vale, no lo hago.", "en": "OK, I won't."}
_REASK = {"es": "No te he entendido: ¿sí o no?", "en": "I didn't understand: yes or no?"}
# The last resort of (Task K item 5): when no geometry can tell two
# same-named windows apart (a hidden twin), "the other one" does.
_OTHER = {"es": "la otra", "en": "the other one"}
_GENERIC_HEAD = {"es": "¿Hago la acción?", "en": "Run the action?"}
# The denials for a window that must never be a target (item f): the reason
# replaces the gate's, so the model sees WHY it was denied and does not try
# the same window again.
_OWN_CONSOLE_REASON = "that window is Freefall's own console: never close it; leave it open"
_AGENT_CONSOLE_REASON = "that window runs the user's AI agent console: never close it; leave it open"

# A confirmation whose reason says the action quits or closes something: the
# spoken question names the risk in words, never the key combo.
_CLOSE_HINTS = ("quit", "close", "kill", "lock", "power", "log out", "logout",
               "logoff", "shut down", "shutdown", "cierra", "cerrar", "salir")
# The element name of a window's close button (a click on it is a window
# action like any close bind).
_BUTTON_CLOSE_HINTS = ("close", "cerrar")

# The answer vocabulary, folded (case, accents and punctuation stripped).
_YES_WORDS = {"si", "vale", "venga", "adelante", "hazlo", "confirmo",
              "correcto", "claro", "ok", "okay", "yes", "yeah", "yep", "sure"}
_NO_WORDS = {"no", "nope", "cancela", "cancelar", "para", "espera", "dejalo",
             "dont", "stop", "cancel"}
_YES_PHRASES = {"go ahead", "do it"}
_NO_PHRASES = {"mejor no"}
# "Approve this AND every later confirmation of the same action kind for the
# rest of the current order" — checked BEFORE the single yes/no words at the
# same position, so "sí a todas" is not read as a lone "sí".
_ALL_PHRASES = {"si a todas", "todas", "si a todo", "yes to all", "all of them"}

# Punctuation dropped from every token of an answer (apostrophes too, so
# "don't" folds to "dont").
_PUNCT = ".,;:!?¡¿\"'`«»()[]{}…·-"

# Evidence item 2 (the 4th real session): answering the confirmation by
# RE-STATING the pending action ("Cierra la ventana de terminal de abajo a
# la derecha" to "¿Cierro la ventana …?") is a YES — the user repeating the
# order is approving it, not an unclear answer. The verb family of a close
# action: a re-statement carries one of these plus a word of the target.
_CLOSE_VERBS = {"cierra", "cerrar", "close"}
# The window classes a user calls "terminal" (the spoken name, item 3): a
# re-statement may say the family word instead of the app ("Foot").
_TERMINAL_CLASSES = ("foot", "alacritty", "kitty", "ghostty", "wezterm", "herdr")


def _fold(text: str) -> str:
    """Case- and accent-insensitive form (the listen.py fold, reused here)."""
    text = unicodedata.normalize("NFD", text.lower())
    return "".join(c for c in text if unicodedata.category(c) != "Mn")


def _fold_tokens(text: str) -> list[str]:
    """An utterance as folded words: punctuation inside or around each word
    is gone, so "¡No!" and "no" and "don't" ("dont") fold the same way."""
    folded = _fold(text)
    tokens = []
    for token in folded.split():
        token = "".join(c for c in token if c not in _PUNCT)
        if token:
            tokens.append(token)
    return tokens


def parse_answer(text: str) -> tuple[str, list[str]]:
    """The verdict of a spoken confirmation answer, es or en.

    Returns (verdict, rest): the verdict is "yes", "no", "all" (approve this
    AND every later confirmation of the same action kind for the rest of the
    current order) or "?" (unclear — the utterance carries no yes/no word at
    all); `rest` is the words after the decisive one ("no, la otra" ->
    ("no", ["la", "otra"])), kept as a correction when the verdict is no. The
    first decisive phrase or word wins, filler before or after it is
    tolerated; the "all" phrases are checked before the single yes words at
    the same position, so "sí a todas" is never read as a lone "sí"."""
    tokens = _fold_tokens(text)
    i = 0
    while i < len(tokens):
        for length in (4, 3, 2, 1):
            phrase = " ".join(tokens[i:i + length])
            if phrase and phrase in _ALL_PHRASES:
                return "all", tokens[i + length:]
        pair = " ".join(tokens[i:i + 2])
        if pair in _NO_PHRASES:
            return "no", tokens[i + 2:]
        if pair in _YES_PHRASES:
            return "yes", tokens[i + 2:]
        if tokens[i] in _NO_WORDS:
            return "no", tokens[i + 1:]
        if tokens[i] in _YES_WORDS:
            return "yes", tokens[i + 1:]
        i += 1
    return "?", []


def _action_words(cmd: Command | None, info: dict | None) -> set[str]:
    """The content words that NAME the pending action: the element a command
    acts on, the app class (terminals also as "terminal"/"consola" — the word
    a user says) and the (short) title of the window it acts on. Folded,
    punctuation-free, words longer than 2 letters."""
    words: set[str] = set()
    if cmd is not None:
        words |= {t for t in _fold_tokens(_spoken_target(cmd)) if len(t) > 2}
    if info is not None:
        cls = str(info.get("class", "")).lower()
        words |= {t for t in _fold_tokens(prettify_class(str(info.get("class", "")))) if len(t) > 2}
        if any(t in cls for t in _TERMINAL_CLASSES):
            words |= {"terminal", "consola"}
        words |= {t for t in _fold_tokens(short_title(str(info.get("title", "")), 4)) if len(t) > 2}
    return words


def restates_action(heard: str, cmd: Command | None = None, info: dict | None = None,
                    order: str = "") -> bool:
    """Whether a spoken answer RE-STATES the pending action — a YES (evidence
    item 2). Two ways, both conservative:

      - the RUNNING ORDER comes back: every content word of the order text
        (brain.task, the order being run) is in the answer;
      - a close verb family word (cierra/cerrar/close) PLUS a word that names
        the target (the element, the app class, the short title): "Cierra la
        ventana de terminal de abajo a la derecha" to a foot window.

    Anything else stays "?" (unclear): a single generic word is never read as
    a re-statement."""
    tokens = set(_fold_tokens(heard))
    if not tokens:
        return False
    order_tokens = {t for t in _fold_tokens(order) if len(t) > 2}
    if order_tokens and order_tokens <= tokens:
        return True
    if not (tokens & _CLOSE_VERBS):
        return False
    return bool(tokens & _action_words(cmd, info))


def _spoken_target(cmd: Command) -> str:
    """The element a command acts on, as a speakable name: the quoted name of
    `button "Send"` ("Send"), or "" for pixel commands and keys."""
    match = re.search(r'"([^"]+)"', element_text(cmd))
    return match.group(1) if match else ""


# ------------------------------------------------------------------ the window
# The name a window gets when a question or the highlight must say WHICH one
# it is: the app class prettified plus a short title. Titles and classes are
# untrusted app text; nothing here reads coordinates aloud.

# Trailing app-name suffixes web pages and apps append to their titles:
# "DuckDuckGo … — Mozilla Firefox", "New Tab - Firefox". Matched at the very
# end behind a separator, so a title that merely contains "Firefox" earlier
# keeps it.
_APP_SUFFIX = re.compile(
    r"\s*[—–\-|:]\s*(?:mozilla\s+)?(?:firefox|chromium|chrome|brave|edge|safari|opera)\s*$",
    re.IGNORECASE,
)
# Prefixes of a window class that name the desktop, not the app
# (org.omarchy.herdr is "Herdr").
_CLASS_SKIP = {"org", "www", "com", "net", "io", "dev"}


def prettify_class(cls: str) -> str:
    """'firefox' -> 'Firefox', 'org.omarchy.herdr' -> 'Herdr': the class as a
    speakable app name."""
    words = [w for w in re.split(r"[^a-z0-9]+", (cls or "").lower()) if w and w not in _CLASS_SKIP]
    if not words:
        return (cls or "").strip()
    return " ".join(w[0].upper() + w[1:] for w in words)


# The spoken app name of a window class (evidence item 3): the raw class is
# never read aloud ("Foot", "org.omarchy.herdr" are not what a user calls a
# window). Terminals are "terminal" in both languages, browsers by name;
# anything else falls back to the prettified class.
_TERMINAL_APP_CLASSES = ("foot", "alacritty", "kitty", "ghostty", "wezterm", "herdr")


def app_label(cls: str, lang: str) -> str:
    """The class as the user names the app: 'foot' -> 'terminal',
    'firefox' -> 'navegador Firefox' / 'Firefox', 'chromium' -> 'Chromium'.
    A webapp window (chromium, titled by the page) is named by its class
    here and by its title when the question needs one."""
    lang = "es" if (lang or "es").strip().lower().startswith("es") else "en"
    c = (cls or "").lower()
    if any(t in c for t in _TERMINAL_APP_CLASSES):
        return "terminal"
    if "firefox" in c:
        return "navegador Firefox" if lang == "es" else "Firefox"
    if "chrom" in c:
        return "Chromium"
    return prettify_class(cls)


def short_title(title: str, max_words: int = 6) -> str:
    """The title as it is spoken: app-name suffixes stripped (" — Mozilla
    Firefox", " - Firefox", …, repeatedly), at most `max_words` words."""
    text = " ".join((title or "").split())
    while True:
        stripped = _APP_SUFFIX.sub("", text).rstrip(" .-—–|:")
        if stripped == text:
            break
        text = stripped
    words = text.split()
    if len(words) > max_words:
        words = words[:max_words]
    return " ".join(words)


# Evidence item 3: a terminal's title is a shell prompt ("javipas@omarchy:~")
# or a path — never read aloud. A title carrying a user@host prompt, a path
# separator or a ~ is dropped; the question then relies on position.
_PROMPT_MARKS = ("@", "/", "~", "\\")


def spoken_title(info: dict) -> str:
    """The title a question may say about a window_target row: at most 4
    words, app suffixes stripped, and NEVER a shell prompt or a path (the
    7-second question of the 4th session read "javipas@omarchy:~" aloud)."""
    title = short_title(str(info.get("title", "")), max_words=4)
    if not title:
        return ""
    if any(mark in title for mark in _PROMPT_MARKS):
        return ""
    words = title.split()
    while words and not any(ch.isalnum() for ch in words[-1]):
        words.pop()  # the 4-word cut may end on punctuation alone
    return " ".join(words).rstrip(" .-—–|:,;")


def position_phrase(cx: float, cy: float, screen, lang: str) -> str:
    """The position words of the point (cx, cy) on the SCREEN: "" when the
    screen is unknown, else the suffix "de abajo a la derecha" / "at the
    bottom right" and friends. Evidence item 3: position relative to the
    SCREEN is the PRIMARY disambiguator of same-named windows (the old
    peer-group bounding box made the question long and still ambiguous).
    Sides come from the desktop bounding box (the monitors' union, logical
    px — the same space at/size live in)."""
    if not screen:
        return ""
    x0, y0, x1, y1 = screen
    hx = "left" if cx < (x0 + x1) / 2 else ("right" if cx > (x0 + x1) / 2 else "")
    vy = "top" if cy < (y0 + y1) / 2 else ("bottom" if cy > (y0 + y1) / 2 else "")
    lang = "es" if (lang or "es").strip().lower().startswith("es") else "en"
    if lang == "es":
        table = {
            ("top", "left"): "de arriba a la izquierda", ("top", "right"): "de arriba a la derecha",
            ("bottom", "left"): "de abajo a la izquierda", ("bottom", "right"): "de abajo a la derecha",
        }
        both = table.get((vy, hx))
        if both:
            return both
        return {"top": "de arriba", "bottom": "de abajo",
                "left": "de la izquierda", "right": "de la derecha"}.get(vy or hx) \
            or "del centro"
    table = {
        ("top", "left"): "at the top left", ("top", "right"): "at the top right",
        ("bottom", "left"): "at the bottom left", ("bottom", "right"): "at the bottom right",
    }
    both = table.get((vy, hx))
    if both:
        return both
    return {"top": "at the top", "bottom": "at the bottom",
            "left": "on the left", "right": "on the right"}.get(vy or hx) \
        or "in the middle"


def window_name(info: dict) -> str:
    """The speakable name of a window_target row: the prettified class plus
    the short title in «» when there is one ('Firefox «DuckDuckGo»')."""
    app = prettify_class(str(info.get("class", "")))
    title = short_title(str(info.get("title", "")))
    return f"{app} «{title}»" if title else app


def _position_shared(info: dict, pos: str, lang: str) -> bool:
    """Whether another visible window of the same class sits at the same
    place on the screen, so the position words would NOT tell this one
    apart: the siblings' phrases come from the same screen box and their own
    geometry (class_rows, the clients geometry window_target resolved). An
    unknown position is never a disambiguator."""
    screen = info.get("screen")
    if not screen or not pos:
        return True
    address = str(info.get("address", ""))
    at = info.get("at")
    for r in info.get("class_rows") or []:
        if str(r.get("address", "")) == address and r.get("at") == at:
            continue  # the window itself
        ax, ay = r.get("at", (0, 0))
        w, h = r.get("size", (0, 0))
        if position_phrase(ax + w / 2, ay + h / 2, screen, lang) == pos:
            return True
    return False


def close_question(info: dict, lang: str, hint: bool = True, dis: str = "",
                   want: str | None = None) -> str:
    """The SHORT spoken question naming the window a close action acts on
    (evidence item 3: the old question took ~7 s to speak; target <= ~2.5 s,
    ~12 words). Position relative to the screen is the primary
    disambiguator ("¿Cierro la ventana de terminal de abajo a la derecha?");
    the title — <= 4 words, never a prompt or a path — only when position
    does not tell the windows apart; the ordinal counting same-named windows
    is the last resort. `dis` forces a disambiguator ("la otra"); `hint`
    adds the "sí a todas" tail, which the confirmer says only the FIRST time
    in the session. Coordinates are never read.

    `want` (Task O item 3) names the RIGHT thing: a tab close (ctrl+w /
    ctrl+F4) is "la pestaña «title»" — the focused window's title IS the
    active tab, so the title is the disambiguator, never the window's
    position; a window close (super+w / super+q) is "la ventana …"."""
    lang = "es" if (lang or "es").strip().lower().startswith("es") else "en"
    is_tab = want == "tab"
    noun_es = "pestaña" if is_tab else "ventana"
    noun_en = "tab" if is_tab else "window"
    label = app_label(str(info.get("class", "")), lang)
    screen = info.get("screen")
    ax, ay = info.get("at", (0, 0))
    w, h = info.get("size", (0, 0))
    pos = position_phrase(ax + w / 2, ay + h / 2, screen, lang) if screen else ""
    tail = ""
    if dis:
        tail = f", {dis}"
    elif pos and not is_tab and not _position_shared(info, pos, lang):
        tail = f" {pos}"  # position alone tells it apart: no title, no ordinal
    else:
        title = spoken_title(info)
        if title:
            tail = f" «{title}»"
        else:
            ordinal = _ordinal_for(info, lang)
            if ordinal:
                tail = f", {ordinal}"
    if lang == "es":
        head = f"¿Cierro la {noun_es} de {label}" if label else f"¿Cierro la {noun_es}"
        q = f"{head}{tail}?"
        return f"{q} {_GATE_TAIL['es']}" if hint else q
    head = f"Close the {label} {noun_en}" if label else f"Close the {noun_en}"
    q = f"{head}{tail}?"
    return f"{q} {_GATE_TAIL['en']}" if hint else q


# Ordinal counting words for the windows sharing a speakable name (Task K
# item 5): "la primera de las tres" / "the first of three". A window past
# ten gets its number spoken (still never a coordinate).
_ES_ORDINAL = {1: "primera", 2: "segunda", 3: "tercera", 4: "cuarta", 5: "quinta",
               6: "sexta", 7: "séptima", 8: "octava", 9: "novena", 10: "décima"}
_ES_COUNT = {2: "dos", 3: "tres", 4: "cuatro", 5: "cinco", 6: "seis",
             7: "siete", 8: "ocho", 9: "nueve", 10: "diez"}
_EN_ORDINAL = {1: "first", 2: "second", 3: "third", 4: "fourth", 5: "fifth",
               6: "sixth", 7: "seventh", 8: "eighth", 9: "ninth", 10: "tenth"}
_EN_COUNT = {2: "two", 3: "three", 4: "four", 5: "five", 6: "six",
             7: "seven", 8: "eight", 9: "nine", 10: "ten"}


def ordinal_phrase(index: int, total: int, lang: str) -> str:
    """The counting words of the window at `index` (0-based) among `total`
    windows sharing its speakable name, counted in reading order: "la
    primera de las tres" / "the first of three". Coordinates never enter
    the phrase (it is heard, not read)."""
    lang = "es" if (lang or "es").strip().lower().startswith("es") else "en"
    n = index + 1
    if lang == "es":
        word = _ES_ORDINAL.get(n, f"número {n}")
        count = _ES_COUNT.get(total, str(total))
        return f"la {word} de las {count}"
    word = _EN_ORDINAL.get(n, f"number {n}")
    count = _EN_COUNT.get(total, str(total))
    return f"the {word} of {count}"


def _ordinal_for(info: dict, lang: str) -> str:
    """The counting words of a window_target row among the windows sharing
    its SPEAKABLE name (the grouping window_name does: class plus short
    title — two raw titles that shorten alike are the same name), from the
    clients geometry window_target resolved. Reading order (top to bottom,
    left to right) with the address as the tie-break, so stacked windows
    still get different ordinals. "" when no sibling shares the name: the
    name alone tells the windows apart and there is nothing to count."""
    rows = info.get("class_rows") or []
    if len(rows) < 2:
        return ""
    name = window_name(info)
    group = [r for r in rows if window_name(r) == name]
    if len(group) < 2:
        return ""

    def key(row):
        ax, ay = row.get("at", (0, 0))
        w, h = row.get("size", (0, 0))
        return (ay + h // 2, ax + w // 2, str(row.get("address", "")))

    group.sort(key=key)
    address = str(info.get("address", ""))
    index = next((i for i, r in enumerate(group) if str(r.get("address", "")) == address), None)
    if index is None:
        return ""
    return ordinal_phrase(index, len(group), lang)


def action_kind(cmd: Command) -> str:
    """The kind of action a "sí a todas" approves in bulk: the same key combo
    (`press super+w` on window after window is ONE kind), the same verb +
    element for element actions, the bare verb otherwise."""
    if cmd.verb == "press":
        return "press:" + "+".join(sorted(_base_key(k) for k in cmd.args["keys"]))
    if cmd.verb == "hold":
        return "hold:" + _base_key(cmd.args["key"])
    name = _spoken_target(cmd)
    return f"{cmd.verb}:{name}" if name else cmd.verb


def confirm_question(cmd: Command, verdict: Verdict, lang: str = "es", hint: bool = True) -> str:
    """The short spoken question for a confirmation, in the session language.

    For `ask` lines the model's own question is the question (it already
    asks Yes/No); for gate confirmations a natural phrase from the action and
    the reason — a close/quit names the risk in words, an element action
    names the element, anything else stays generic. Coordinates are never
    read aloud: the question is heard, not read. The gate tail documents the
    "sí a todas" answer — `hint` False leaves it out (the confirmer says it
    only the FIRST time in the session, evidence item 3)."""
    lang = "es" if (lang or "es").strip().lower().startswith("es") else "en"
    if cmd.verb == "ask":
        question = " ".join((cmd.args.get("text") or "").split())
        return f"{question} {_TAIL[lang]}" if question else _TAIL[lang]
    if is_kill_reason(verdict.reason):
        # Typed text running a window/process kill (Task K item 3): the
        # question names it a terminal command, never the command itself
        # (it is heard, not read) and never a window (there is none yet).
        head = ("¿Ejecuto un comando que cierra ventanas?" if lang == "es"
                else "Run a command that closes windows?")
        return f"{head} {_TAIL[lang]}"
    reason = (verdict.reason or "").lower()
    if any(hint_word in reason for hint_word in _CLOSE_HINTS):
        head = ("¿Cierro la ventana o la aplicación?" if lang == "es"
                else "Close the window or quit the app?")
    else:
        target = _spoken_target(cmd)
        head = (f"¿Toco {target}?" if lang == "es" else f"Touch {target}?") if target \
            else _GENERIC_HEAD[lang]
    return f"{head} {_GATE_TAIL[lang]}" if hint else head


# ------------------------------------------------- the order is the approval
# (Task O item 2) An order is its own approval: when the RUNNING order
# explicitly asks for the action the gate wants to confirm, the question is
# skipped and the action is only announced. The action KIND a press closes
# (evidence item 2: the user ordered closing a TAB, the gate asked to confirm
# ctrl+w): ctrl+w / ctrl+F4 close the focused window's active TAB, super+w /
# super+q close the WINDOW. Typed kills are never auto-approved.
_TAB_CLOSE_KEYS = {frozenset({"control", "w"}), frozenset({"control", "f4"})}
_WINDOW_CLOSE_KEYS = {frozenset({"cmd", "w"}), frozenset({"cmd", "q"})}
# The close-verb family of the order text: the infinitive "cerrar" (cerr-)
# and its conjugated forms "cierra/cierres/cierre" (cierr-), plus quit/salir
# and the English close. Matched by stem so "quiero que CIERRES" counts.
_ORDER_CLOSE_STEMS = ("cierr", "cerr", "quit", "salir")
_ORDER_CLOSE_EXACT = {"close"}
# The noun that must accompany the verb, per action kind (folded: accents
# and case stripped, so "pestaña" reads "pestana").
_TAB_NOUNS = {"tab", "tabs", "pestana", "pestanas"}
_WINDOW_NOUNS = {"ventana", "ventanas", "window", "windows", "app", "apps",
                 "aplicacion", "aplicaciones"}


def press_target_kind(cmd: Command, gate=None) -> str | None:
    """The kind of action a close press performs: "tab" for ctrl+w / ctrl+F4
    (the focused window's title is the active tab), "window" for super+w /
    super+q, None for anything else (a typed kill, another combo). Keys held
    at confirm time count too, exactly as the gate's closes() unions them."""
    if cmd.verb != "press":
        return None
    keys = {_base_key(k) for k in cmd.args["keys"]}
    if gate is not None:
        try:
            keys |= {_base_key(k) for k in gate.held - {"mouse"}}
        except Exception:
            pass
    fs = frozenset(keys)
    if fs in _TAB_CLOSE_KEYS:
        return "tab"
    if fs in _WINDOW_CLOSE_KEYS:
        return "window"
    return None


def order_requests(order: str, want: str | None) -> bool:
    """True when the RUNNING order explicitly asks for the action kind `want`
    (Task O item 2): it carries a close verb (cierra/cerrar/quit/salir/close)
    AND the noun matching the kind — a tab word for a tab close, a
    window/app word for a window close. `want` None (not a tab/window press)
    is never auto-approved. A destructive action the order did NOT ask for
    still confirms."""
    if want not in ("tab", "window"):
        return False
    tokens = _fold_tokens(order)
    if not tokens:
        return False
    if not any(t.startswith(_ORDER_CLOSE_STEMS) or t in _ORDER_CLOSE_EXACT
               for t in tokens):
        return False
    nouns = _TAB_NOUNS if want == "tab" else _WINDOW_NOUNS
    return any(t in nouns for t in tokens)


def _speech_ask(text: str, lang: str) -> str:
    """The model's `ask` text as spoken (Task O item 6): cut at the first "("
    and capped at ASK_SPEAK_WORDS words. The bar shows the full text."""
    body = " ".join((text or "").split())
    if "(" in body:
        body = body.split("(", 1)[0].strip()
    words = body.split()
    if len(words) > ASK_SPEAK_WORDS:
        words = words[:ASK_SPEAK_WORDS]
    return " ".join(words)


class AnswerSlot:
    """The pending-question slot: order_loop feeds EVERY pair it receives to
    feed() before any other handling; while a voice confirmation is open the
    next FINAL utterance is the answer and is consumed here — it is never an
    order, never a correction, never a rule."""

    def __init__(self):
        self.future: asyncio.Future | None = None
        # (Task O item 5) a new order over an open question: VoiceConfirmer
        # calls this hook with the heard text when an utterance that is not a
        # yes/no/all answer has >= 3 words — order_loop wires it to queue the
        # text as the next order and log `heard` kind "order_over_question".
        self.new_order_hook: Callable[[str], None] | None = None

    @property
    def pending(self) -> bool:
        return self.future is not None and not self.future.done()

    def open(self) -> asyncio.Future:
        """Open a pending question: the next FINAL fed to the slot resolves
        this future with the heard text (its answer)."""
        self.future = asyncio.get_running_loop().create_future()
        return self.future

    def feed(self, kind: str, text: str) -> bool:
        """True when this pair was consumed as the answer of the open
        question (only FINALs answer; intents, snaps and control messages
        pass through untouched)."""
        if kind != "final" or self.future is None or self.future.done():
            return False
        self.future.set_result(text)
        self.future = None
        return True

    def close(self) -> None:
        """Drop the pending question without an answer: another channel won,
        the timeout elapsed or the switch stopped the order."""
        self.future = None


class VoiceConfirmer:
    """The gate's confirmer for a listen session: `__call__(cmd, verdict,
    target=None) -> bool`, the shape terminal_confirm and desktop_confirm
    have. Built by install_voice_confirm; ask by voice, answer by voice.

    The window a close action acts on is RESOLVED and NAMED in the question
    (the focused window for a key press, the window under the point for a
    click), highlighted in the status file while the question is open, and
    never is Freefall's own console. "Sí a todas" approves every later
    confirmation of the same action kind for the rest of the current order
    (reset_order, called when the next order starts). The desktop dialog is
    OFF unless `dialog` (hands-free is the voice question only). Every
    question, answer and auto-approval lands in the telemetry log."""

    def __init__(self, *, brain, feed=None, out: Callable[[str], None] | None = None,
                 lang: str = "es", slot: AnswerSlot | None = None,
                 killswitch=None, timeout_s: float = CONFIRM_TIMEOUT_S,
                 tail_s: float = CONFIRM_TAIL_S, max_total_s: float = CONFIRM_MAX_TOTAL_S,
                 gate=None, dialog: bool = False, tele=None):
        self.brain = brain
        self.feed = feed
        self.out = out or (lambda msg: None)
        self.lang = lang
        self.slot = slot if slot is not None else AnswerSlot()
        self.killswitch = killswitch
        self.timeout_s = timeout_s
        # The answer window opens when the question FINISHED playing (+ tail);
        # the total from confirm_asked is capped (max_total_s).
        self.tail_s = tail_s
        self.max_total_s = max_total_s
        # The gate: its closes(cmd) is the authoritative "this press closes a
        # window" check (it knows the held modifiers and the machine's binds).
        self.gate = gate
        # The desktop dialog: OFF by default in listen sessions.
        self.dialog = dialog
        self.tele = tele
        # The action kinds approved by "sí a todas" in the CURRENT order.
        self._approved: set[str] = set()
        # (Task K item 5) The last question spoken and the window it named
        # (address): the same sentence must never be asked twice in a row
        # for DIFFERENT windows — the ordinal (or the position words) tell
        # the same-title windows apart. Kept across reset_order: the speech
        # is continuous even when the orders are not.
        self._last_question: str = ""
        self._last_ident: str = ""
        # Evidence item 3: the "sí a todas" tail is spoken the FIRST time in
        # the session only — later questions are just the question. Session
        # scope on purpose: reset_order (a new order) must NOT bring it back.
        self._hinted = False

    def reset_order(self) -> None:
        """A new order starts (order_loop calls it): the "sí a todas"
        approvals of the previous order are spent — every confirmation of the
        new order asks again."""
        self._approved = set()

    # -------------------------------------------------------------- helpers
    def _lang(self) -> str:
        return "es" if (self.lang or "es").strip().lower().startswith("es") else "en"

    def _announce(self, text: str, prompt: str | None = None) -> None:
        """Status phase "confirming" with the question as `say` and the
        answer prompt (what the bar asks the user to say) while the question
        is open, plus the session log line."""
        if self.feed is not None:
            try:
                fields = {"phase": "confirming", "say": text}
                if prompt is not None:
                    fields["prompt"] = prompt
                self.feed.update(**fields)
            except Exception:
                pass
        self.out(f"confirm (voice): {text}")

    async def _speak(self, text: str, urgent: bool = False) -> None:
        """Speak through the brain's say_command (Piper), registered on the
        brain so the half-duplex gate drops the microphone while Freefall
        speaks. A QUESTION is urgent (Task K item 1): it pre-empts whatever
        is running or queued — the real session asked its confirmation
        questions queued behind announcements, heard seconds late, an order
        lost. The brief announcement of an auto-approved action stays
        queued: it is an announcement, never a question."""
        cfg = getattr(self.brain, "cfg", None)
        if not getattr(cfg, "say_command", "") or getattr(cfg, "dry_run", False):
            return
        if urgent:
            preempt = getattr(self.brain, "preempt_speech", None)
            if callable(preempt):
                try:
                    preempt()
                except Exception:
                    pass
            prev = None  # never wait for the queue: the question speaks NOW
        else:
            prev = getattr(self.brain, "_speech", None)
        task = asyncio.create_task(self.brain._speak(text, prev))
        self.brain._speech = task  # brain.speaking -> half_duplex drops the mic
        try:
            await task
        except Exception:
            pass

    def _close_dialog(self, wait, proc, cleanup) -> None:
        """Cancel the dialog wait, kill the dialog process if it is still up
        (voice answered first: the dialog must not stay open) and remove the
        crop temp file however the dialog ended."""
        if wait is not None and not wait.done():
            wait.cancel()
        if proc is not None and getattr(proc, "returncode", None) is None:
            try:
                proc.kill()
            except Exception:
                pass
        if cleanup is not None:
            try:
                cleanup()
            except Exception:
                pass

    async def _wait_stop(self) -> None:
        """Completes when the killswitch trips (Esc x2): a question the user
        cancelled with the switch is an immediate No."""
        while self.killswitch is not None and not self.killswitch.stopped:
            await asyncio.sleep(_STOP_POLL_S)

    # ------------------------------------------------------- window targeting
    def _closing(self, cmd: Command, verdict: Verdict) -> bool:
        """Whether the confirmed action closes or kills a WINDOW: a close
        combo or one of this machine's destructive Hyprland binds (the gate's
        own closes(), which knows the held modifiers), a press on a window's
        close button element, or — with no gate — a reason that says the
        action quits or closes."""
        if self.gate is not None:
            try:
                if self.gate.closes(cmd):
                    return True
            except Exception:
                pass
        if cmd.verb == "el_press":
            name = _spoken_target(cmd).lower()
            if any(hint in name for hint in _BUTTON_CLOSE_HINTS):
                return True
        if cmd.verb in ("press", "hold"):
            reason = (verdict.reason or "").lower()
            return any(hint in reason for hint in _CLOSE_HINTS)
        return False

    async def _window_info(self, cmd: Command, target: ConfirmTarget | None,
                           closing: bool) -> dict | None:
        """The window a closing action acts on, resolved at confirm time:
        the FOCUSED window for a key press, the window under the action point
        for a click. None when the action does not target a window, this is
        not Linux, or hyprctl cannot answer — the question then falls back to
        the generic phrase, never to a guess."""
        if not closing or not sys.platform.startswith("linux"):
            return None
        point = None
        if target is not None and target.point is not None and target.frame is not None:
            from .act.mapping import Mapping

            gx, gy = Mapping.for_frame(target.frame).to_global(target.point[0], target.point[1])
            point = (int(gx), int(gy))

        def fetch():
            from .capture.displays_linux import window_target

            return window_target(point)

        try:
            return await asyncio.wait_for(asyncio.to_thread(fetch), 1.5)
        except Exception:
            return None

    async def _console_denial(self, info: dict) -> str | None:
        """The denial reason when the window must never be a target:
        Freefall's OWN console (its process is an ancestor of this Freefall
        process — closing the window closes Freefall) or the user's agent
        console. None when the window is a normal target or cannot be
        checked."""
        pid = int(info.get("pid", 0) or 0)
        if pid <= 0:
            return None

        def check():
            from .capture.displays_linux import is_agent_console, is_own_console

            if is_own_console(pid):
                return _OWN_CONSOLE_REASON
            if is_agent_console(pid):
                return _AGENT_CONSOLE_REASON
            return None

        try:
            return await asyncio.wait_for(asyncio.to_thread(check), 1.5)
        except Exception:
            return None

    # --------------------------------------------------- highlight and log
    def _set_target(self, info: dict | None, say: str | None = None) -> None:
        """The status file's `target` highlight: the window rectangle in
        Hyprland global layout coordinates plus the short label, while the
        question is open (another agent draws it)."""
        if self.feed is None or info is None:
            return
        ax, ay = info.get("at", (0, 0))
        w, h = info.get("size", (0, 0))
        fields = {"target": {"x": int(ax), "y": int(ay), "w": int(w), "h": int(h),
                             "label": window_name(info)}}
        if say is not None:
            fields["say"] = say
        try:
            self.feed.update(**fields)
        except Exception:
            pass

    def _clear_target(self) -> None:
        """The highlight is gone: the question is answered or the action
        ended (the contract: key absent or null)."""
        if self.feed is None:
            return
        try:
            self.feed.update(target=None)
        except Exception:
            pass

    def _clear_prompt(self) -> None:
        """The answer prompt is gone: the question is answered or the session
        gave up on it (the contract: key absent or null)."""
        if self.feed is None:
            return
        try:
            self.feed.update(prompt=None)
        except Exception:
            pass

    def _tele(self, type_: str, **fields) -> None:
        if self.tele is None:
            return
        try:
            self.tele.event(type_, **fields)
        except Exception:
            pass

    def _brief(self, lang: str, info: dict | None, want: str | None = None) -> str:
        """The brief announcement of an auto-approved action ("sí a todas",
        Task O item 2): "Cierro la pestaña «DuckDuckGo»" — the window is
        still named (and the RIGHT thing named, item 3: a tab close says
        pestaña, a window close ventana), without asking."""
        is_tab = want == "tab"
        noun_es = "pestaña" if is_tab else "ventana"
        noun_en = "tab" if is_tab else "window"
        if info is not None:
            title = short_title(str(info.get("title", "")))
            if title:
                return (f"Cierro la {noun_es} «{title}»" if lang == "es"
                        else f"Closing the {noun_en} «{title}»")
            app = prettify_class(str(info.get("class", "")))
            if lang == "es":
                return f"Cierro la {noun_es} de {app}" if app else "Cierro."
            return f"Closing the {app} {noun_en}" if app else "Closing."
        return "Cierro." if lang == "es" else "Closing."

    # ------------------------------------------------------------ the flow
    async def __call__(self, cmd: Command, verdict: Verdict,
                      target: ConfirmTarget | None = None) -> bool:
        lang = self._lang()
        if self.killswitch is not None and self.killswitch.stopped:
            return False  # Esc x2 already landed: the order is stopping anyway
        kind = action_kind(cmd)
        # A typed window/process kill (Task K item 3) targets no window: the
        # question is the terminal-command one, and neither the window
        # resolution nor the console guard applies to it.
        closing = (not is_kill_reason(verdict.reason)) and self._closing(cmd, verdict)
        info = await self._window_info(cmd, target, closing)
        # (Task O items 2-3) the kind of thing this close acts on: a TAB
        # (ctrl+w / ctrl+F4) or a WINDOW (super+w / super+q). None for
        # anything else (a typed kill, another combo): never auto-approved,
        # never renamed.
        want = press_target_kind(cmd, self.gate)
        order = str(getattr(self.brain, "task", "") or "")

        # (f) Freefall's own console (or the user's agent console) is never a
        #     target: denied WITHOUT asking, the reason replaces the gate's
        #     so the model learns what not to touch, and the denial is
        #     printed. The verdict is mutated in place: gate.finalize turns
        #     the False into a deny with exactly this reason.
        if closing and info is not None:
            why = await self._console_denial(info)
            if why:
                verdict.reason = why
                self.out(f"confirm: {cmd.raw} refused: {why}")
                return False

        # (Task O item 2) AN ORDER IS ITS OWN APPROVAL: when the running
        # order explicitly asks for this action (a close verb + the noun
        # matching the press's kind — the user ordered closing the TAB and
        # the line is ctrl+w), the confirmation is SKIPPED and the action is
        # only ANNOUNCED in the status bar — no spoken question. A
        # destructive action the order did NOT ask for still confirms. ONLY
        # on an IDENTIFIED window (info is not None): the console denial
        # above runs exactly then, and a close on a window that could not
        # be resolved (its own console or the agent's may be the target) is
        # never auto-approved — it falls through to the spoken question.
        if closing and info is not None and want is not None and order_requests(order, want):
            brief = self._brief(lang, info, want)
            self._set_target(info, say=brief)
            self.out(f"confirm (order approval): {cmd.raw} — {brief}")
            self._tele("confirm_auto", line=cmd.as_written, kind=kind,
                       label=window_name(info) if info is not None else "",
                       reason="order approval")
            return True

        # (4) "Sí a todas" was heard for this action kind in this order: the
        #     action runs without asking — announced briefly by voice with
        #     the highlight, which clears when the announcement ends.
        if kind in self._approved:
            brief = self._brief(lang, info, want)
            self._set_target(info, say=brief)
            self.out(f"confirm (auto, approved by 'sí a todas'): {cmd.raw} — {brief}")
            self._tele("confirm_auto", line=cmd.as_written, kind=kind,
                       label=window_name(info) if info is not None else "")
            task = asyncio.ensure_future(self._speak(brief))
            task.add_done_callback(lambda _t: self._clear_target())
            return True

        # Evidence item 3: the SHORT question — position relative to the
        # screen is the primary disambiguator, the title (never a prompt or
        # a path) only when position does not tell the windows apart, the
        # ordinal as the last resort. The "sí a todas" tail rides along the
        # FIRST question of the session only (self._hinted).
        hint = not self._hinted
        self._hinted = True
        # The question BODY (no tail) is what gets compared and remembered:
        # the tail differs between the first and the later questions, and a
        # collision must be caught regardless of it.
        question = (close_question(info, lang, hint=False, want=want) if info is not None
                    else confirm_question(cmd, verdict, lang, hint=False))
        # The guarantee: the same sentence is never asked twice in a row for
        # DIFFERENT windows. An ordinal differs for every window of the
        # group, so a collision means the twin is hidden and no geometry can
        # tell them apart: "the other one" does.
        ident = ""
        if info is not None:
            ident = (str(info.get("address") or "")
                     or f"{info.get('class')}|{info.get('title')}|{info.get('at')}")
            if question == self._last_question and self._last_ident and ident != self._last_ident:
                question = close_question(info, lang, hint=False, dis=_OTHER[lang], want=want)
        self._last_question, self._last_ident = question, ident
        # The bulk-answer tail rides gate confirmations only (ask lines and
        # typed window/process kills carry their own plain yes/no tail).
        gate = info is not None or (cmd.verb != "ask"
                                    and not is_kill_reason(verdict.reason))
        if hint and gate:
            question = f"{question} {_GATE_TAIL[lang]}"
        # (Task O item 6) a spoken `ask` question is TRIMMED: cut at the
        # first "(" and capped at ASK_SPEAK_WORDS words. The bar (and the
        # log) still show the FULL text above; only the spoken form trims.
        spoken = question
        if cmd.verb == "ask":
            spoken = _speech_ask(cmd.args.get("text") or "", lang)
            spoken = f"{spoken} {_TAIL[lang]}" if spoken else _TAIL[lang]
        # The bar's answer prompt: what the user may say while the question
        # is open. The bulk answer is offered exactly when it works (the gate
        # confirmations), whether or not the voice tail names it.
        self._announce(question, prompt=(_PROMPT_ALL if gate else _PROMPT)[lang])
        self._tele("confirm_asked", line=cmd.as_written, question=question,
                   label=window_name(info) if info is not None else "")
        loop = asyncio.get_running_loop()
        asked_t = loop.time()
        # The TOTAL cap from confirm_asked, however long the question takes
        # to play (a stuck say_command cannot hold the order hostage).
        hard_deadline = asked_t + self.max_total_s

        # (d) the voice answer slot opens IMMEDIATELY at confirm_asked —
        #     before the question starts playing and before the dialog is
        #     opened: an answer heard while the question is still being
        #     spoken counts (the user reads it in the bar; with the
        #     half-duplex policy OFF on headphones the mic stays open).
        future = self.slot.open()

        # (a) speak the question — URGENT (it pre-empts any queued speech).
        #     With half-duplex ON the mic stays dropped while it plays; with
        #     it OFF (headphones) the user may answer even mid-question. The
        #     task is tracked: the answer WINDOW opens when the question
        #     FINISHES playing (+ the tail), capped at hard_deadline.
        speak_task = asyncio.ensure_future(self._speak(spoken, urgent=True))
        question_end_t: float | None = None

        # (b2) the highlight: the window the question names, in the status
        #     file while the question is open.
        if info is not None:
            self._set_target(info)

        # (c) the desktop dialog in parallel, only when the session turned it
        #     back on (hands-free is the voice question only): the same
        #     dialog desktop_confirm shows (crop included), as a process the
        #     confirmer owns so the voice channel can close it when it wins.
        dialog_wait = proc = cleanup = None
        if self.dialog and _dialog_available():
            try:
                proc, cleanup = await open_confirm_dialog(cmd, verdict, target)
                dialog_wait = asyncio.ensure_future(proc.wait())
            except Exception:
                proc = dialog_wait = None

        stop_task = None
        if self.killswitch is not None:
            stop_task = asyncio.ensure_future(self._wait_stop())
        reasked = False
        try:
            while True:
                # The answer WINDOW is counted from when the question
                # FINISHED playing (+ the half-duplex tail, the mic stays
                # dropped then), never from confirm_asked; the total is
                # capped at hard_deadline. The SLOT is open from
                # confirm_asked: while the question plays the deadline is
                # the cap, and an answer that arrives then (the user reads
                # the bar; on headphones the mic stays open) is consumed as
                # the answer.
                if question_end_t is None:
                    deadline = hard_deadline
                else:
                    deadline = min(question_end_t + self.tail_s + self.timeout_s,
                                   hard_deadline)
                wait_for = [future]
                if dialog_wait is not None:
                    wait_for.append(dialog_wait)
                if stop_task is not None:
                    wait_for.append(stop_task)
                if not speak_task.done():
                    wait_for.append(speak_task)
                done, _ = await asyncio.wait(wait_for, timeout=deadline - loop.time(),
                                             return_when=asyncio.FIRST_COMPLETED)
                if speak_task.done() and question_end_t is None:
                    # The question finished playing: the answer window opens
                    # now (timeout_s from here, capped at hard_deadline).
                    question_end_t = loop.time()
                    continue
                if stop_task is not None and stop_task in done:
                    # (e) Esc x2: No.
                    self._close_dialog(dialog_wait, proc, cleanup)
                    return False
                if future in done:
                    heard = future.result()
                    answer, rest = parse_answer(heard)
                    if answer == "?" and restates_action(
                            heard, cmd=cmd, info=info,
                            order=str(getattr(self.brain, "task", "") or "")):
                        # Evidence item 2: the answer RE-STATES the pending
                        # action (the user repeated the order or named the
                        # target with a close verb) — a YES, never unclear.
                        answer = "yes"
                    if answer in ("yes", "no", "all"):
                        self._close_dialog(dialog_wait, proc, cleanup)
                        self._tele("confirm_answer", heard=heard, result=answer)
                        if answer == "all":
                            # This question AND every later confirmation of
                            # the same action kind, for the rest of THIS
                            # order (reset_order clears it at the next one).
                            self._approved.add(kind)
                        if answer == "no" and rest:
                            # "no, la otra": the leftover words are a
                            # correction to the running task, not an order.
                            self.brain.add_utterance(" ".join(rest[:MAX_FILLER]))
                        # "sí a todas" is a yes to THIS action too.
                        return answer in ("yes", "all")
                    # (Task O item 5) a new order CANCELS the question: an
                    # utterance that is NOT a yes/no/all answer and has >= 3
                    # words is a NEW ORDER, not an unclear answer — it is NO
                    # for the question AND queued as the next order (the 7th
                    # session consumed the user's new orders as unclear
                    # answers — "No te he entendido: ¿sí o no?" — and they
                    # never ran). Only SHORT unclear utterances (< 3 words)
                    # get the one re-ask below.
                    if len(heard.split()) >= 3:
                        self._tele("confirm_answer", heard=heard,
                                   result="order_over_question")
                        hook = getattr(self.slot, "new_order_hook", None)
                        if hook is not None:
                            hook(heard)
                        self._close_dialog(dialog_wait, proc, cleanup)
                        return False
                    # (d) unclear (asked twice and still unclear counts as
                    # No, the safe default); every heard answer is on record.
                    self._tele("confirm_answer", heard=heard, result="unclear")
                    if reasked:
                        self._close_dialog(dialog_wait, proc, cleanup)
                        return False
                    reasked = True
                    say = _REASK[lang]
                    self._announce(say)
                    # The re-asked question is a new spoken prompt: the answer
                    # window opens when IT finishes playing (the total is still
                    # capped at hard_deadline from the first question).
                    speak_task = asyncio.ensure_future(self._speak(say, urgent=True))
                    question_end_t = None
                    future = self.slot.open()
                    continue
                if dialog_wait is not None and dialog_wait in done:
                    # The dialog answered first: the voice wait is cancelled
                    # and the slot closed, so a late answer is never
                    # misattributed.
                    self.slot.close()
                    return dialog_wait.result() == 0
                # (e) Nothing completed: the budget elapsed. Timeout -> No,
                # spoken; the dialog is closed rather than left answering a
                # question the session already gave up on.
                self._close_dialog(dialog_wait, proc, cleanup)
                self._tele("confirm_answer", heard="", result="timeout")
                say = _NO_SAY[lang]
                self._announce(say)
                try:
                    await asyncio.wait_for(self._speak(say, urgent=True), 5.0)
                except Exception:
                    pass  # a broken say_command must not block the No
                return False
        finally:
            if stop_task is not None:
                stop_task.cancel()
            self.slot.close()
            # The highlight and the answer prompt are cleared as soon as the
            # question is answered (or the session gave up on it): the
            # contract keeps `target` and `prompt` only while the question is
            # really open.
            self._clear_target()
            self._clear_prompt()


def _dialog_available() -> bool:
    """The same availability rule pick_confirm applies to the desktop
    dialog: a Wayland session with zenity on PATH."""
    import os

    return (sys.platform.startswith("linux") and bool(os.environ.get("WAYLAND_DISPLAY"))
            and shutil.which("zenity") is not None)


def install_voice_confirm(session, feed, out, lang: str, dialog: bool = False,
                          timeout_s: float = CONFIRM_TIMEOUT_S) -> AnswerSlot:
    """Swap the gate's confirmer for the voice one and hand back the
    pending-question slot order_loop must feed. The gate is the ask path too
    (brain._ask goes through gate.confirm), so one install covers every
    confirmation of a listen session — and in listen the terminal [y/N]
    prompt pick_confirm would pick is never used.

    `dialog` re-enables the desktop dialog racing the voice question (OFF by
    default: hands-free is the voice question only; config
    listen_confirm_dialog / CLI --confirm-dialog). `timeout_s` is how long
    the answer gets AFTER the question finished playing (config
    listen_answer_timeout_s; the slot itself opens at confirm_asked). The
    gate itself travels along so the confirmer can ask it which presses
    close a window, and the session's telemetry logs every question and
    answer."""
    slot = AnswerSlot()
    session.gate.confirm = VoiceConfirmer(brain=session.brain, feed=feed, out=out,
                                          lang=lang, slot=slot,
                                          killswitch=getattr(session, "killswitch", None),
                                          gate=session.gate, dialog=dialog,
                                          timeout_s=timeout_s,
                                          tele=getattr(session, "tele", None))
    return slot


def make_voice_confirm(brain, feed=None, out=None, lang: str = "es", slot=None,
                       killswitch=None, timeout_s: float = CONFIRM_TIMEOUT_S,
                       gate=None, dialog: bool = False, tele=None) -> VoiceConfirmer:
    """A voice_confirm(cmd, verdict, target=None) -> bool for one session,
    with the same signature as terminal_confirm/desktop_confirm."""
    return VoiceConfirmer(brain=brain, feed=feed, out=out, lang=lang, slot=slot,
                          killswitch=killswitch, timeout_s=timeout_s,
                          gate=gate, dialog=dialog, tele=tele)
