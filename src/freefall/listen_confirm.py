"""Confirmations BY VOICE in hands-free mode (`freefall listen`).

The complaint this module answers: a confirmation used to appear as a
`[y/N]` prompt in the terminal the session was started from, so the user had
to walk to the terminal and type y/n. In hands-free mode Freefall must ASK
BY VOICE and the user must ANSWER BY VOICE.

`install_voice_confirm` swaps the gate's confirmer for a `VoiceConfirmer`
(the same (cmd, verdict, target=None) -> bool shape as terminal_confirm and
desktop_confirm), which for every confirmation:

  a. builds a short spoken question in the session language (the model's own
     question for `ask` lines, a natural phrase from the action and the
     reason otherwise — never coordinates, it is heard, not read);
  b. speaks it through the brain's say_command (Piper), registered on the
     brain so the half-duplex gate keeps dropping the mic while it speaks;
  c. ALSO opens the desktop dialog (the same one desktop_confirm shows, crop
     included) when one is available — FIRST answer wins (voice or click),
     the other channel is cancelled (the dialog process is killed);
  d. takes the NEXT final utterance as the answer (order_loop feeds it
     through the pending-question slot before any other handling — it is NOT
     an order, NOT a correction, NOT a rule); yes/no words are folded
     (accent- and punctuation-insensitive, a few filler words tolerated),
     an unclear answer is re-asked once, then counts as No;
  e. times out after 20 s with a spoken "Vale, no lo hago." / "OK, I won't.",
     and Esc x2 (the killswitch) is an immediate No.

Everything here is offline-testable: the question and the answer parsing are
pure functions, the voice answer arrives through the AnswerSlot, and the
dialog is a process handle the tests stand in for.
"""
from __future__ import annotations

import asyncio
import re
import shutil
import sys
import unicodedata
from typing import Callable

from .commands import Command, element_text
from .safety.gate import ConfirmTarget, Verdict, open_confirm_dialog

# How long the voice answer gets before No is spoken (the desktop dialog has
# its own 60 s timeout and races the same question).
CONFIRM_TIMEOUT_S = 20.0
# How often the killswitch is polled while a question is open (Esc x2 -> No).
_STOP_POLL_S = 0.2
# Extra words around the decisive yes/no word that are still filler
# ("sí, ciérrala" = yes; "no, la otra" = no + a correction).
MAX_FILLER = 3

_TAIL = {"es": "Di sí o no.", "en": "Say yes or no."}
_NO_SAY = {"es": "Vale, no lo hago.", "en": "OK, I won't."}
_REASK = {"es": "No te he entendido: ¿sí o no?", "en": "I didn't understand: yes or no?"}
_GENERIC_HEAD = {"es": "¿Hago la acción?", "en": "Run the action?"}

# A confirmation whose reason says the action quits or closes something: the
# spoken question names the risk in words, never the key combo.
_CLOSE_HINTS = ("quit", "close", "kill", "lock", "power", "log out", "logout",
               "logoff", "shut down", "shutdown", "cierra", "cerrar", "salir")

# The answer vocabulary, folded (case, accents and punctuation stripped).
_YES_WORDS = {"si", "vale", "venga", "adelante", "hazlo", "confirmo",
              "correcto", "claro", "ok", "okay", "yes", "yeah", "yep", "sure"}
_NO_WORDS = {"no", "nope", "cancela", "cancelar", "para", "espera", "dejalo",
             "dont", "stop", "cancel"}
_YES_PHRASES = {"go ahead", "do it"}
_NO_PHRASES = {"mejor no"}

# Punctuation dropped from every token of an answer (apostrophes too, so
# "don't" folds to "dont").
_PUNCT = ".,;:!?¡¿\"'`«»()[]{}…·-"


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

    Returns (verdict, rest): the verdict is "yes", "no" or "?" (unclear — the
    utterance carries no yes/no word at all); `rest` is the words after the
    decisive one ("no, la otra" -> ("no", ["la", "otra"])), kept as a
    correction when the verdict is no. The first decisive word wins, filler
    before or after it is tolerated."""
    tokens = _fold_tokens(text)
    i = 0
    while i < len(tokens):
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


def _spoken_target(cmd: Command) -> str:
    """The element a command acts on, as a speakable name: the quoted name of
    `button "Send"` ("Send"), or "" for pixel commands and keys."""
    match = re.search(r'"([^"]+)"', element_text(cmd))
    return match.group(1) if match else ""


def confirm_question(cmd: Command, verdict: Verdict, lang: str = "es") -> str:
    """The short spoken question for a confirmation, in the session language.

    For `ask` lines the model's own question is the question (it already
    asks Yes/No); for gate confirmations a natural phrase from the action and
    the reason — a close/quit names the risk in words, an element action
    names the element, anything else stays generic. Coordinates are never
    read aloud: the question is heard, not read."""
    lang = "es" if (lang or "es").strip().lower().startswith("es") else "en"
    if cmd.verb == "ask":
        question = " ".join((cmd.args.get("text") or "").split())
        return f"{question} {_TAIL[lang]}" if question else _TAIL[lang]
    reason = (verdict.reason or "").lower()
    if any(hint in reason for hint in _CLOSE_HINTS):
        head = ("¿Cierro la ventana o la aplicación?" if lang == "es"
                else "Close the window or quit the app?")
    else:
        target = _spoken_target(cmd)
        head = (f"¿Toco {target}?" if lang == "es" else f"Touch {target}?") if target \
            else _GENERIC_HEAD[lang]
    return f"{head} {_TAIL[lang]}"


class AnswerSlot:
    """The pending-question slot: order_loop feeds EVERY pair it receives to
    feed() before any other handling; while a voice confirmation is open the
    next FINAL utterance is the answer and is consumed here — it is never an
    order, never a correction, never a rule."""

    def __init__(self):
        self.future: asyncio.Future | None = None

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
    have. Built by install_voice_confirm; ask by voice, answer by voice, with
    the desktop dialog racing alongside when there is one."""

    def __init__(self, *, brain, feed=None, out: Callable[[str], None] | None = None,
                 lang: str = "es", slot: AnswerSlot | None = None,
                 killswitch=None, timeout_s: float = CONFIRM_TIMEOUT_S):
        self.brain = brain
        self.feed = feed
        self.out = out or (lambda msg: None)
        self.lang = lang
        self.slot = slot if slot is not None else AnswerSlot()
        self.killswitch = killswitch
        self.timeout_s = timeout_s

    # -------------------------------------------------------------- helpers
    def _lang(self) -> str:
        return "es" if (self.lang or "es").strip().lower().startswith("es") else "en"

    def _announce(self, text: str) -> None:
        """Status phase "confirming" with the question as `say`, plus the
        session log line."""
        if self.feed is not None:
            try:
                self.feed.update(phase="confirming", say=text)
            except Exception:
                pass
        self.out(f"confirm (voice): {text}")

    async def _speak(self, text: str) -> None:
        """Speak through the brain's say_command (Piper), queued after any
        speech already running and registered on the brain, so the
        half-duplex gate drops the microphone while Freefall speaks."""
        cfg = getattr(self.brain, "cfg", None)
        if not getattr(cfg, "say_command", "") or getattr(cfg, "dry_run", False):
            return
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

    # ------------------------------------------------------------ the flow
    async def __call__(self, cmd: Command, verdict: Verdict,
                      target: ConfirmTarget | None = None) -> bool:
        lang = self._lang()
        if self.killswitch is not None and self.killswitch.stopped:
            return False  # Esc x2 already landed: the order is stopping anyway
        question = confirm_question(cmd, verdict, lang)
        self._announce(question)
        loop = asyncio.get_running_loop()
        deadline = loop.time() + self.timeout_s

        # (a) speak the question; half-duplex keeps the mic dropped while it
        #     plays, so the answer is only ever the user's own voice.
        asyncio.ensure_future(self._speak(question))

        # (c) the desktop dialog in parallel, when one can be shown: the same
        #     dialog desktop_confirm shows (crop included), as a process the
        #     confirmer owns so the voice channel can close it when it wins.
        dialog_wait = proc = cleanup = None
        if _dialog_available():
            try:
                proc, cleanup = await open_confirm_dialog(cmd, verdict, target)
                dialog_wait = asyncio.ensure_future(proc.wait())
            except Exception:
                proc = dialog_wait = None

        # (d) the voice answer: the next final order_loop feeds the slot is
        #     consumed as the answer, before any other handling.
        future = self.slot.open()
        stop_task = None
        if self.killswitch is not None:
            stop_task = asyncio.ensure_future(self._wait_stop())
        reasked = False
        try:
            while True:
                wait_for = [future]
                if dialog_wait is not None:
                    wait_for.append(dialog_wait)
                if stop_task is not None:
                    wait_for.append(stop_task)
                done, _ = await asyncio.wait(wait_for, timeout=deadline - loop.time(),
                                             return_when=asyncio.FIRST_COMPLETED)
                if stop_task is not None and stop_task in done:
                    # (e) Esc x2: No.
                    self._close_dialog(dialog_wait, proc, cleanup)
                    return False
                if future in done:
                    kind, rest = parse_answer(future.result())
                    if kind in ("yes", "no"):
                        self._close_dialog(dialog_wait, proc, cleanup)
                        if kind == "no" and rest:
                            # "no, la otra": the leftover words are a
                            # correction to the running task, not an order.
                            self.brain.add_utterance(" ".join(rest[:MAX_FILLER]))
                        return kind == "yes"
                    if reasked:
                        # Asked twice and still unclear: No (the safe default).
                        self._close_dialog(dialog_wait, proc, cleanup)
                        return False
                    # (d) unclear: ask once more, within the same budget.
                    reasked = True
                    say = _REASK[lang]
                    self._announce(say)
                    asyncio.ensure_future(self._speak(say))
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
                say = _NO_SAY[lang]
                self._announce(say)
                try:
                    await asyncio.wait_for(self._speak(say), 5.0)
                except Exception:
                    pass  # a broken say_command must not block the No
                return False
        finally:
            if stop_task is not None:
                stop_task.cancel()
            self.slot.close()


def _dialog_available() -> bool:
    """The same availability rule pick_confirm applies to the desktop
    dialog: a Wayland session with zenity on PATH."""
    import os

    return (sys.platform.startswith("linux") and bool(os.environ.get("WAYLAND_DISPLAY"))
            and shutil.which("zenity") is not None)


def install_voice_confirm(session, feed, out, lang: str) -> AnswerSlot:
    """Swap the gate's confirmer for the voice one and hand back the
    pending-question slot order_loop must feed. The gate is the ask path too
    (brain._ask goes through gate.confirm), so one install covers every
    confirmation of a listen session — and in listen the terminal [y/N]
    prompt pick_confirm would pick is never used."""
    slot = AnswerSlot()
    session.gate.confirm = VoiceConfirmer(brain=session.brain, feed=feed, out=out,
                                          lang=lang, slot=slot,
                                          killswitch=session.killswitch)
    return slot


def make_voice_confirm(brain, feed=None, out=None, lang: str = "es", slot=None,
                       killswitch=None, timeout_s: float = CONFIRM_TIMEOUT_S) -> VoiceConfirmer:
    """A voice_confirm(cmd, verdict, target=None) -> bool for one session,
    with the same signature as terminal_confirm/desktop_confirm."""
    return VoiceConfirmer(brain=brain, feed=feed, out=out, lang=lang, slot=slot,
                          killswitch=killswitch, timeout_s=timeout_s)
