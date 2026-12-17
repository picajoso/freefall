"""Standing voice rules for `freefall listen` (task D).

Inspired by the OpenAI Skydive demo ("from now on, every time I snap my
fingers, hit send"): inside a listen session the user can SET rules by voice,
and later a matching phrase or a finger snap runs the rule's action as an
order — with no model call spent recognizing it.

Grammar (matched on FINAL utterances only, while idle or busy; ES and EN,
case/accent/punctuation-insensitive):

  phrase rule — trigger X -> action Y:
    "a partir de ahora, cuando diga <X>, <Y>"
    "desde ahora cuando diga <X> <Y>"
    "from now on, when(ever) I say <X>, <Y>"
    "every time I say <X>, <Y>"

  sound rule — a snap/clap fires action Y (one internal event kind "snap";
  a clap maps onto it). The wording is STT-tolerant: any word starting with
  "chasq" (chasquee, chasque, chasqueé, chasqueo, chasquear, chasquido(s),
  optionally followed by "los dedos" / "con los dedos" / "los dedos de la
  mano"), "haga/dé un chasquido", "palmada(s)" / "aplauda" / "aplauso", EN
  "snap(s)" / "snapped" ("my fingers" optional) / "clap(s)":
    "... cuando chasquee los dedos, <Y>"
    "cada vez que chasque los dedos <Y>"
    "when(ever) I snap my fingers, <Y>"
    "every time I snap my fingers, <Y>"
    "palmada" / "dé una palmada" / "clap" -> sound rule "clap"

  clear:  "olvida las reglas" / "borra las reglas" / "forget the rules"
  list:   "qué reglas hay" / "what rules"

The comma between X and Y is OPTIONAL only when X is quoted — otherwise it is
REQUIRED (the STT puts one there); without it there is no way to tell where X
ends and Y begins, so the utterance is not a rule. For SOUND rules the comma
is always optional: the sound phrase delimits the trigger from the action
(STT may drop the comma). A bare trigger with no action ("clap") is not a
rule.

Firing: a final utterance whose folded text equals a phrase-rule trigger — or
the trigger plus at most FILLER_MAX filler words ("ya", "venga", "now",
"please") — becomes the action as an order. A snap/clap detection fires the
sound rule's action. Rules live for the session only (no persistence).
"""
from __future__ import annotations

import re
import unicodedata
from collections import Counter
from dataclasses import dataclass

MAX_RULES = 10        # a session holds at most this many rules
FILLER_MAX = 2        # filler words tolerated around a trigger when firing
SOUND_EVENT = "snap"  # the one internal sound event kind (a clap maps to it)

# Filler words a user may add around a trigger when speaking it to fire a rule
# ("abre firefox, ya" / "ya, abre firefox"). At most FILLER_MAX are ignored;
# the rest of the utterance must equal the trigger exactly.
FILLERS = frozenset({
    "ya", "venga", "now", "please", "vale", "ok", "okay", "oops", "ay", "eh",
    "bueno", "claro", "anda", "hmm", "mmm", "ehhh", "oye", "hey",
})

# Quote marks normalised to a single '"' so a quoted trigger is recognised
# whatever the STT emitted («x», "x", 'x', “x”).
_QUOTE_MAP = str.maketrans({
    "'": '"', "\u00ab": '"', "\u00bb": '"', "\u2018": '"', "\u2019": '"',
    "\u201c": '"', "\u201d": '"', "\u300c": '"', "\u300d": '"', "\u300e": '"',
    "\u300f": '"',
})


def fold(text: str) -> str:
    """Case-, accent- and punctuation-insensitive form for the rule grammar.

    Lowercases, strips accents, drops punctuation that carries no meaning and
    collapses whitespace. Commas and quote marks are KEPT because they are
    structural: the comma separates the trigger from the action when the
    trigger is not quoted, and quotes mark a quoted trigger."""
    text = unicodedata.normalize("NFD", text.lower()).translate(_QUOTE_MAP)
    out = []
    for ch in text:
        if unicodedata.category(ch) == "Mn":  # a combining accent mark
            continue
        if ch in ',"':
            out.append(ch)
        elif ch.isalnum() or ch.isspace():
            out.append(ch)
        # any other punctuation (., ; : ! ? - ...) carries no meaning: dropped
    return re.sub(r"\s+", " ", "".join(out)).strip()


def _fire_tokens(text: str) -> list[str]:
    """The firing form of a text: like fold(), but commas and quotes go too —
    when the user SPEAKS a trigger they carry no meaning ("abre firefox, ya"
    fires the trigger "abre firefox")."""
    text = unicodedata.normalize("NFD", text.lower())
    chars = [ch for ch in text if unicodedata.category(ch) != "Mn" and (ch.isalnum() or ch.isspace())]
    return [t for t in re.split(r"\s+", "".join(chars)) if t]


@dataclass(frozen=True)
class Rule:
    """One standing rule: when the trigger happens, run the action as an
    order (instant.match first, then the planner — exactly like any order).

    kind "phrase": a final utterance equal to the folded trigger (fillers
    tolerated) fires it. kind "snap": a snap/clap detection fires it; every
    sound rule shares the one internal trigger SOUND_EVENT ("snap") — a clap
    maps onto it — so the newest sound rule wins (see RuleBook.add)."""
    kind: str        # "phrase" | "snap"
    trigger: str     # folded trigger text (sound rules: SOUND_EVENT)
    action: str      # the order text to run when the rule fires
    label: str       # the trigger as the user spoke it (print and say)
    family: str = ""  # sound rules only: "snap" | "clap" (for the say text)


@dataclass(frozen=True)
class Parsed:
    """What a final utterance meant to the rule grammar: a rule to set
    ("set"), a request to clear ("clear") or to list ("list") the rules."""
    kind: str
    rule: Rule | None = None


# "olvida las reglas" / "borra las reglas" (ES) and "forget the rules" (EN):
# clear every rule of the session.
_CLEAR_RE = re.compile(r"^(?:olvida|borra)\s+(?:todas\s+)?las\s+reglas\s*$")
_CLEAR_EN_RE = re.compile(r"^forget\s+(?:all\s+)?(?:the\s+)?rules\s*$")

# "qué reglas hay" / "dime qué reglas hay" (ES) and "what rules" (EN): the
# session says them.
_LIST_RE = re.compile(r"^(?:dime\s+)?(?:que|cuales)\s+reglas\s+hay\s*$")
_LIST_EN_RE = re.compile(r"^(?:dime\s+)?(?:what|which)\s+rules\s*$")

# Phrase rule, ES: "a partir de ahora, cuando diga <X>, <Y>" / "desde ahora
# cuando diga <X>, <Y>" (the intro may be omitted; the comma after "ahora" is
# optional — STT punctuation is unreliable). X is quoted or unquoted:
#   - quoted X ("..."): the comma between X and Y is OPTIONAL;
#   - unquoted X: the comma is REQUIRED (it is the only place X can end —
#     without it there is no way to tell where X ends and Y begins, so the
#     utterance is not a rule).
_PHRASE_ES = re.compile(
    r'^(?:a partir de ahora,?\s*)?(?:desde ahora\s+)?cuando diga\s+'
    r'(?:"(?P<xq>[^"]+)"\s*,?\s*|(?P<x>[^,]+),\s*)'
    r'(?P<y>.+?)\s*$')

# Phrase rule, EN: "from now on, when(ever) I say <X>, <Y>" / "every time I
# say <X>, <Y>" — the same comma rules as ES.
_PHRASE_EN = re.compile(
    r'^(?:from now on,?\s*)?(?:every time\s+|whenever\s+|when\s+)?i say\s+'
    r'(?:"(?P<xq>[^"]+)"\s*,?\s*|(?P<x>[^,]+),\s*)'
    r'(?P<y>.+?)\s*$')

# Sound rule: framing (all optional) + a trigger from the sound vocabulary.
# The local STT writes a finger snap many ways, so the vocabulary is tolerant
# (folded — accents are gone):
#   ES snap: ANY word starting with "chasq" (chasquee, chasque, chasqueé,
#            chasqueo, chasquear, chasquido, chasquidos, ...) optionally
#            followed by "los dedos" / "con los dedos" / "los dedos de la
#            mano"; also "haga un chasquido" / "dé un chasquido".
#   ES clap: "palmada" / "palmadas" / "aplauda" / "aplauso" (and the older
#            "una palmada" / "dar/de/dé una palmada" forms).
#   EN snap: "snap" / "snaps" / "snapped", "my fingers" optional.
#   EN clap: "clap" / "claps".
# The regex stops AT the sound phrase: the action is whatever follows it
# (parse_utterance strips an optional comma). Because the vocabulary is
# closed the phrase delimits trigger from action, so STT may drop the comma
# before the action. The (?![a-z]) guards stop a mid-word split ("aplaudir"
# is not "aplauda" + an action). A bare trigger with no action ("clap",
# "chasque los dedos") is not a rule (nothing to fire); every trigger maps
# to the one internal event SOUND_EVENT.
_SND_RE = re.compile(
    r'^(?:a partir de ahora,?\s*)?(?:desde ahora\s+)?(?:cada vez que\s+|cuando\s+)?'
    r'(?:from now on,?\s*)?(?:every time\s+|whenever\s+|when\s+)?(?:i\s+)?'
    r'(?P<label>(?:haga|de)\s+un\s+chasquido(?![a-z])'
    r'|chasq\w*(?:\s+(?:con\s+)?los\s+dedos(?:\s+de\s+la\s+mano)?)?(?![a-z])'
    r'|(?:dar|das|de)\s+una\s+palmadas?(?![a-z])'
    r'|una\s+palmadas?(?![a-z])'
    r'|palmadas?(?![a-z])'
    r'|aplauda(?![a-z])'
    r'|aplauso(?![a-z])'
    r'|(?:snapped|snaps?)(?:\s+my\s+fingers)?(?![a-z])'
    r'|claps?(?![a-z]))')


def parse_utterance(text: str) -> Parsed | None:
    """What a FINAL utterance means to the rule grammar, or None when it is
    not a rule utterance (then it is an ordinary order, or a trigger that
    fires a rule — RuleBook.match). Case-, accent- and punctuation-
    insensitive; both languages always match, whatever the session lang."""
    folded = fold(text)
    if _CLEAR_RE.match(folded) or _CLEAR_EN_RE.match(folded):
        return Parsed("clear")
    if _LIST_RE.match(folded) or _LIST_EN_RE.match(folded):
        return Parsed("list")
    m = _SND_RE.match(folded)
    if m:
        # Two-stage: the regex matched the SOUND PHRASE only — the action is
        # whatever follows it (the closed vocabulary delimits trigger from
        # action, so STT may drop the comma). An empty remainder is a bare
        # trigger: nothing to fire, not a rule. Matching the phrase without
        # an action requirement inside the regex also avoids the
        # backtracking that would turn a bare trigger into a rule whose
        # "action" is its own fingers phrase.
        label = m.group("label")
        rest = re.sub(r'^\s*,?\s*', '', folded[m.end():]).strip()
        if rest:
            family = "clap" if any(w in label
                                   for w in ("palmada", "aplauda", "aplauso", "clap")) else "snap"
            return Parsed("set", Rule(kind="snap", trigger=SOUND_EVENT,
                                      action=rest, label=label, family=family))
        return None
    for rx in (_PHRASE_ES, _PHRASE_EN):
        m = rx.match(folded)
        if m:
            x = (m.group("xq") or m.group("x")).strip()
            return Parsed("set", Rule(kind="phrase", trigger=fold(x),
                                      action=m.group("y").strip(), label=x))
    return None


class RuleBook:
    """The session's rules: at most MAX_RULES, the newest wins on the same
    trigger, session-only (nothing is persisted — a new session starts
    empty)."""

    def __init__(self) -> None:
        self.rules: list[Rule] = []

    def add(self, rule: Rule) -> Rule:
        """Store a rule: it replaces any older rule with the same trigger
        (newest wins) and evicts the oldest when the book overflows."""
        self.rules = [r for r in self.rules if (r.kind, r.trigger) != (rule.kind, rule.trigger)]
        self.rules.append(rule)
        if len(self.rules) > MAX_RULES:
            self.rules = self.rules[-MAX_RULES:]  # the oldest goes first
        return rule

    def clear(self) -> int:
        """Drop every rule; returns how many there were."""
        n = len(self.rules)
        self.rules = []
        return n

    def has_sound(self) -> bool:
        """True while at least one sound rule exists — the snap detector is
        only active then (no rule: zero cost, zero false triggers)."""
        return any(r.kind == "snap" for r in self.rules)

    def sound(self) -> Rule | None:
        """The sound rule (at most one: the same trigger overwrites)."""
        for r in reversed(self.rules):
            if r.kind == "snap":
                return r
        return None

    def match(self, text: str) -> Rule | None:
        """The phrase rule a final utterance fires: its folded text equals a
        trigger, or the trigger plus at most FILLER_MAX filler words. Newest
        wins; None when no phrase rule matches (fillers around a trigger are
        the ONLY slack — "envíalo todo" never fires "envía")."""
        utt = Counter(_fire_tokens(text))
        for rule in reversed(self.rules):
            if rule.kind != "phrase":
                continue
            trig = Counter(_fire_tokens(rule.trigger))
            extra = utt - trig
            if not (trig - utt) and sum(extra.values()) <= FILLER_MAX \
                    and all(t in FILLERS for t in extra):
                return rule
        return None

    def __len__(self) -> int:
        return len(self.rules)


# The folded intros that START a rule utterance. The listen loop holds back
# an INTENT (a partial transcript) that may be the beginning of a rule
# utterance: a partial must never start an order, the final decides.
_RULE_INTROS = (
    "a partir de ahora", "desde ahora", "cada vez que",
    "from now on", "every time", "whenever",
    "olvida", "borra las reglas", "forget",
    "que reglas", "what rules",
)


def might_be_rule(text: str, book: RuleBook | None = None) -> bool:
    """True when `text` could be a rule utterance: it parses as one, it fires
    a trigger of `book`, or it merely STARTS like a rule command (one of the
    folded intros above — a partial heard only halfway, like "desde ahora
    cuando", parses as nothing yet but must still be held back). The listen
    loop asks this of every INTENT: a partial a rule may claim never starts
    an order. The prefix check is deliberately conservative — an ordinary
    order that happens to start with e.g. "olvída ..." waits for its final,
    a few hundred ms, and never runs the wrong thing."""
    folded = fold(text)
    if folded.startswith(_RULE_INTROS):
        return True
    if parse_utterance(text) is not None:
        return True
    return book is not None and book.match(text) is not None


def ack_text(rule: Rule, lang: str) -> str:
    """The status `say` text that acknowledges a newly set rule (ES or EN by
    lang; the session also prints `rule: when "X" -> Y`)."""
    if rule.kind == "phrase":
        if lang == "en":
            return f"Got it: when you say {rule.label}, {rule.action}"
        return f"Vale: cuando digas {rule.label}, {rule.action}"
    if lang == "en":
        verb = "clap" if rule.family == "clap" else "snap your fingers"
        return f"Got it: every time you {verb}, {rule.action}"
    verb = "des una palmada" if rule.family == "clap" else "chasquees los dedos"
    return f"Vale: cada vez que {verb}, {rule.action}"


def list_text(rules: list[Rule], lang: str) -> str:
    """The text the session says (and prints) for "qué reglas hay"."""
    if not rules:
        if lang == "en":
            return "There are no rules. Say 'from now on, when I say X, do Y' to create one."
        return "No hay reglas. Di «a partir de ahora, cuando diga X, Y» para crear una."
    if lang == "en":
        head = "You have 1 rule:" if len(rules) == 1 else f"You have {len(rules)} rules:"
    else:
        head = "Tienes 1 regla:" if len(rules) == 1 else f"Tienes {len(rules)} reglas:"
    items = []
    for r in rules:
        if r.kind == "snap":
            items.append(f"{r.label} -> {r.action}")
        elif lang == "en":
            items.append(f'when you say "{r.label}" -> {r.action}')
        else:
            items.append(f'cuando digas "{r.label}" -> {r.action}')
    return head + " " + "; ".join(items)