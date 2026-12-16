"""Instant commands: a small English/Spanish grammar matched before any model
call.

    open <app or folder>       -> open "<name>"        (macOS only; see below)
    scroll up|down [N]         -> scroll X Y 0 DY   (N notches of 3 lines, default 3)
    next tab | previous tab    -> press control+tab | press control+shift+tab
    zoom in | zoom out         -> press <mod>+= | press <mod>+-  (cmd on macOS, ctrl elsewhere)
    press <key chord>          -> press <chord>
    click | double click | right click   -> at the pointer
    type <text>                -> type "<text>"
    again | a little more      -> within 15 s of a scroll: the same scroll
                                  (a little more: half of it)

Spanish equivalents match with the same rules (accents and final punctuation
are ignored, case is ignored):

    baja | sube [un poco|mucho|más|N]   -> scroll down/up (notches)
    desplázate hacia abajo|arriba       -> scroll down/up
    pestaña siguiente|anterior          -> press control+tab | control+shift+tab
    nueva pestaña                       -> press control+t
    cierra la pestaña                   -> press control+w (gated like any line)
    recarga [la página]                 -> press f5
    amplía | más zoom | acerca          -> zoom in
    reduce | menos zoom | aleja         -> zoom out
    pulsa <teclas>                      -> press <chord>   ("pulsa intro" -> return)
    escribe <texto>                     -> type "<text>"
    abre <app o carpeta>                -> open "<name>"
    otra vez | un poco más              -> repeat the last scroll within 15 s

A match becomes ordinary command lines. The session (or the CLI) runs them
through the safety gate and its mode (dry-run, background, drive) exactly
like lines a model wrote. Anything else, including a phrase that only looks
like one of these ("open the settings and turn on dark mode", "type a reply
to Anna", "baja y sube"), returns None and goes to the model as before. No
model, network or key is needed for a match.

"open"/"abre" never match on Linux: the Linux client cannot open apps, so
the phrase is a real task for the model, not a keypress.
"""
from __future__ import annotations

import math
import re
from dataclasses import dataclass

from .act.keys import parse_combo
from .commands import MAX_TYPE_CHARS, quote
from .platform import is_linux, primary_modifier

REPEAT_WINDOW_S = 15.0
NOTCH_PX = 120  # one scroll notch: 3 lines of 40 px in screenshot space
DEFAULT_NOTCHES = 3
MAX_NOTCHES = 30
MAX_OPEN_CHARS = 60

# Words that make a phrase a task for the model rather than an instant command.
_TASKY = re.compile(r"\b(and|then|in|into|on|onto|to|with|for|from|at|about|after|before|until|so|that|which|if)\b|[,;:!?]", re.I)
_TASKY_ES = re.compile(
    r"\b(y|o|luego|despu[eé]s|entonces|en|sobre|con|para|por|desde|hacia|hasta|antes|mientras|que|cual|si|cuando|donde)\b|[,;:!?]",
    re.I,
)
_ARTICLE = re.compile(r"^(a|an|the|my|some|this|that|new)\b", re.I)
_ARTICLE_ES = re.compile(r"^(el|la|los|las|un|una|unos|unas)\b", re.I)
_OPEN_NAME = re.compile(r"^[\w .'&+~/-]+$")
_POLITE = re.compile(
    r"^(?:please\s+|por\s+favor\s+|hey\s+freefall[,\s]+|oye\s+freefall[,\s]+|freefall[,\s]+|can you\s+|could you\s+)+",
    re.I,
)
_SCROLL = re.compile(
    r"^scroll\s+(up|down)(?:\s+(?:by\s+)?(\d{1,3})(?:\s+(?:times|notches|steps|lines))?|\s+(a\s+(?:little\s+)?bit|a\s+little|a\s+lot|more))?$",
    re.I,
)
_ES_SCROLL = re.compile(
    r"^(?:(baja|sube)|despl(?:a|á)zate\s+hacia\s+(abajo|arriba))(?:\s+(un\s+poco|mucho|bastante|m[aá]s|\d{1,3}(?:\s+l[ií]neas)?))?$",
    re.I,
)
_TAB = re.compile(r"^(?:(?:go|switch)\s+to\s+)?(?:the\s+)?(next|previous|prev)\s+tab$", re.I)
_ES_TAB = re.compile(
    r"^(?:(?:ve|vaya|cambia|p[aá]sa)\s+(?:a|de)\s+(?:la\s+)?)?(?:pesta[nñ]a\s+(siguiente|anterior)|(siguiente|anterior)\s+pesta[nñ]a)$",
    re.I,
)
_ES_NEW_TAB = re.compile(r"^(?:nueva\s+pesta[nñ]a|pesta[nñ]a\s+nueva)$", re.I)
_ES_CLOSE_TAB = re.compile(r"^cierra\s+(?:la\s+)?pesta[nñ]a$", re.I)
_ES_RELOAD = re.compile(r"^recarga(?:\s+(?:la\s+)?p[aá]gina)?$", re.I)
_ZOOM = re.compile(r"^zoom\s+(in|out)$", re.I)
_ES_ZOOM_IN = re.compile(r"^(?:(?:ampl[ií]a|acerca)(?:\s+el\s+zoom)?|m[aá]s\s+zoom)$", re.I)
_ES_ZOOM_OUT = re.compile(r"^(?:(?:reduce|aleja)(?:\s+el\s+zoom)?|menos\s+zoom)$", re.I)
_CLICK = re.compile(r"^(double[\s-]?click|right[\s-]?click|click)(?:\s+(?:here|there|it|that))?$", re.I)
_REPEAT = re.compile(
    r"^(?:(again|once\s+more|one\s+more\s+time|keep\s+going|keep\s+scrolling|scroll\s+more|more)"
    r"|((?:a\s+)?(?:little|tiny|bit|wee)(?:\s+bit)?\s+more))$",
    re.I,
)
_ES_REPEAT = re.compile(r"^(?:(otra\s+vez|m[aá]s)|(un\s+)?poco\s+m[aá]s)$", re.I)


class InstantError(ValueError):
    """A matched command that cannot run here; the message is for the user."""


@dataclass(frozen=True)
class Intent:
    kind: str  # open | scroll | press | click | type | repeat
    text: str = ""  # open: the name; type: the text
    keys: tuple[str, ...] = ()
    dx: int = 0
    dy: int = 0
    button: str = "left"
    count: int = 1
    scale: float = 1.0  # repeat: 1 = again, 0.5 = a little more


def _clean(text: str) -> str:
    s = text.strip().replace("’", "'").replace("¡", "").replace("¿", "")
    s = _POLITE.sub("", s)
    # Trailing politeness may carry the final punctuation: "..., por favor."
    s = re.sub(r"(?:,|\s+)(?:please|por\s+favor)\s*[.!?]*$", "", s, flags=re.I)
    # Final punctuation carries no meaning here: "Recarga la página." must
    # match "recarga la página".
    return s.rstrip(" .!?,").strip()


def _quoted(s: str) -> str | None:
    s = s.strip()
    if len(s) >= 2 and s[0] == s[-1] and s[0] in "\"'“":
        return s[1:-1]
    if len(s) >= 2 and s[0] == "“" and s[-1] == "”":
        return s[1:-1]
    return None


def match(text: str, *, last_scroll: tuple[float, int, int] | None = None, now: float | None = None) -> Intent | None:
    """The instant command `text` asks for, or None (send it to the model).

    `last_scroll` is (time, dx, dy) of the last scroll that ran in this
    session; "again" and "a little more" match only within 15 s of it.
    """
    if not isinstance(text, str) or "\n" in text.strip() or len(text) > MAX_TYPE_CHARS + 16:
        return None
    s = _clean(text)
    if not s:
        return None
    low = s.lower()
    verb, _, rest = s.partition(" ")
    verb = verb.lower()
    rest = rest.strip()

    if verb in ("type", "escribe") and rest:
        q = _quoted(rest)
        if q is not None:
            body = q
        else:
            # Unquoted: literal text only when it does not read like a task
            # ("type a reply to Anna" goes to the model; quote it to type it).
            body = rest
            if (_ARTICLE.match(body) or _ARTICLE_ES.match(body)
                    or _TASKY.search(body) or _TASKY_ES.search(body)):
                return None
        if not body or len(body) > MAX_TYPE_CHARS or "\n" in body or not body.isprintable():
            return None
        return Intent("type", text=body)

    if verb in ("open", "abre") and rest:
        if is_linux():
            # The Linux client cannot open apps: "open X" is a real task for
            # the model (xdg-open and friends are its job), not a keypress.
            return None
        name = re.sub(r"^(the|my|el|la|los|las|mi|tu|su)\s+", "", rest, flags=re.I).strip()
        # Spanish names folders the other way round: "abre la carpeta X".
        name = re.sub(r"^(?:carpeta|folder)\s+(?:de\s+)?", "", name, flags=re.I).strip()
        name = re.sub(r"\s+(app|application|aplicaci[oó]n)$", "", name, flags=re.I).strip()
        name = re.sub(r"\s+(folder|carpeta)$", "", name, flags=re.I).strip()
        if (
            not name
            or len(name) > MAX_OPEN_CHARS
            or len(name.split()) > 4
            or not _OPEN_NAME.match(name)
            or _ARTICLE.match(name)
            or _ARTICLE_ES.match(name)
            or _TASKY.search(name)
            or _TASKY_ES.search(name)
            or name.lower() in {"tab", "window", "it", "this", "that", "up", "a new tab", "new tab",
                                "pestaña", "ventana", "eso", "esto", "arriba", "abajo",
                                "nueva pestaña", "una nueva pestaña"}
        ):
            return None
        return Intent("open", text=name)

    m = _SCROLL.match(low)
    if m:
        sign = 1 if m.group(1) == "down" else -1
        notches = DEFAULT_NOTCHES
        if m.group(2):
            notches = int(m.group(2))
            if not 1 <= notches <= MAX_NOTCHES:
                return None
        elif m.group(3):
            word = m.group(3)
            notches = 8 if "lot" in word else DEFAULT_NOTCHES if word == "more" else 1
        return Intent("scroll", dy=sign * notches * NOTCH_PX)

    m = _ES_SCROLL.match(low)
    if m:
        direction = (m.group(1) or m.group(2)).lower()  # baja/sube | abajo/arriba
        sign = 1 if direction in ("baja", "abajo") else -1
        notches = DEFAULT_NOTCHES
        if m.group(3):
            mod = m.group(3).lower()
            num = re.search(r"\d{1,3}", mod)
            if num:
                notches = int(num.group())
            elif "poco" in mod:
                notches = 1
            elif mod in ("mucho", "bastante"):
                notches = 8
            # "más" keeps the default, like "scroll up more".
        if not 1 <= notches <= MAX_NOTCHES:
            return None
        return Intent("scroll", dy=sign * notches * NOTCH_PX)

    m = _TAB.match(low)
    if m:
        keys = ("control", "tab") if m.group(1) == "next" else ("control", "shift", "tab")
        return Intent("press", keys=keys)

    m = _ES_TAB.match(low)
    if m:
        which = (m.group(1) or m.group(2)).lower()
        keys = ("control", "tab") if which == "siguiente" else ("control", "shift", "tab")
        return Intent("press", keys=keys)

    if _ES_NEW_TAB.match(low):
        return Intent("press", keys=("control", "t"))

    if _ES_CLOSE_TAB.match(low):
        return Intent("press", keys=("control", "w"))

    if _ES_RELOAD.match(low):
        return Intent("press", keys=("f5",))

    m = _ZOOM.match(low)
    if m:
        zoom_in = m.group(1) == "in"
    elif _ES_ZOOM_IN.match(low):
        zoom_in = True
    elif _ES_ZOOM_OUT.match(low):
        zoom_in = False
    else:
        zoom_in = None
    if zoom_in is not None:
        # The platform's own shortcut: cmd on macOS, ctrl on Windows/Linux.
        return Intent("press", keys=(primary_modifier(), "=" if zoom_in else "-"))

    if verb in ("press", "pulsa", "presiona") and rest:
        chord = re.sub(r"^(the\s+)", "", rest, flags=re.I)
        chord = re.sub(r"^(?:(?:la|el)\s+)?tecla\s+", "", chord, flags=re.I)
        chord = re.sub(r"^(?:(?:la|el)\s+)", "", chord, flags=re.I)
        chord = re.sub(r"\s+(?:key|keys|tecla|teclas)$", "", chord, flags=re.I).strip()
        words = chord.replace("+", " ").split()
        if not words or len(words) > 5:
            return None
        keys = parse_combo("+".join(words))
        if keys is None:
            return None
        return Intent("press", keys=tuple(keys))

    m = _CLICK.match(low)
    if m:
        word = m.group(1).replace("-", "").replace(" ", "")
        if word == "doubleclick":
            return Intent("click", count=2)
        if word == "rightclick":
            return Intent("click", button="right")
        return Intent("click")

    m = _REPEAT.match(low) or _ES_REPEAT.match(low)
    if m and last_scroll is not None and now is not None:
        t, dx, dy = last_scroll
        if 0 <= now - t <= REPEAT_WINDOW_S and (dx or dy):
            return Intent("repeat", dx=dx, dy=dy, scale=0.5 if m.group(2) else 1.0)
    return None


def _scaled(v: int, k: float) -> int:
    """`v` times `k`, at least one 40 px line, same direction."""
    if not v:
        return 0
    return int(math.copysign(max(40, round(abs(v) * k)), v))


def plan(intent: Intent, width: int, height: int, pointer: tuple[int, int] | None = None) -> list[str]:
    """Command lines for `intent` on a frame of `width` x `height` pixels.

    `pointer` is the user's pointer in that frame's pixels, or None when it
    is unknown or outside the frame. Scrolls land at the pointer when known
    (the pointer then does not jump), else at the frame centre. A click
    needs the pointer.
    """
    if width <= 0 or height <= 0:
        raise InstantError("no screen frame yet")
    if pointer is not None and not (0 <= pointer[0] < width and 0 <= pointer[1] < height):
        pointer = None
    x, y = pointer if pointer is not None else (width // 2, height // 2)
    k = intent.kind
    if k == "scroll":
        return [f"scroll {x} {y} {intent.dx} {intent.dy}"]
    if k == "repeat":
        return [f"scroll {x} {y} {_scaled(intent.dx, intent.scale)} {_scaled(intent.dy, intent.scale)}"]
    if k == "press":
        return ["press " + "+".join(intent.keys)]
    if k == "type":
        return ["type " + quote(intent.text)]
    if k == "open":
        return ["open " + quote(intent.text)]
    if k == "click":
        if pointer is None:
            raise InstantError("Point at what to click, then hold the talk keys and say “click”: "
                               "the pointer is not over the screen Freefall sees.")
        if intent.count == 2:
            return [f"double {x} {y}"]
        return [f"click {x} {y}" + (" right" if intent.button == "right" else "")]
    raise InstantError(f"unknown instant command {k!r}")


def pointer_in_frame(gx: float, gy: float, frame, displays: dict) -> tuple[int, int] | None:
    """Global Quartz point -> pixels of `frame`, or None when outside it.

    A cropped frame (target-app capture) carries `region` [x, y, w, h] in
    global points; a whole-display frame maps through its display's origin
    and size from `session.create`.
    """
    if not (isinstance(gx, (int, float)) and isinstance(gy, (int, float)) and math.isfinite(gx) and math.isfinite(gy)):
        return None
    region = frame.meta.get("region")
    if isinstance(region, list) and len(region) == 4 and all(isinstance(v, (int, float)) for v in region):
        ox, oy, w_pt, h_pt = region
    else:
        d = displays.get(frame.meta.get("display"))
        if not d:
            return None
        try:
            ox, oy = float(d["origin"][0]), float(d["origin"][1])
            w_pt, h_pt = float(d["width_pt"]), float(d["height_pt"])
        except (KeyError, IndexError, TypeError, ValueError):
            return None
    if not (w_pt > 0 and h_pt > 0):
        return None
    lx, ly = gx - ox, gy - oy
    if not (0 <= lx < w_pt and 0 <= ly < h_pt):
        return None
    return int(lx * frame.width / w_pt), int(ly * frame.height / h_pt)
