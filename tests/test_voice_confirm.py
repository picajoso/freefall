"""Voice confirmations in hands-free mode (Task E).

Everything offline: the spoken question and the answer parsing are pure
functions, the voice answer arrives through the AnswerSlot that order_loop
feeds, the desktop dialog is a fake process (fake popen) and the brain's
speech path is a stub. No real mic, no Piper, no zenity, no desktop."""
from __future__ import annotations

import asyncio
import os
from types import SimpleNamespace

import pytest

from freefall.commands import Command, parse_line
from freefall.listen import order_loop
from freefall.listen_confirm import (AnswerSlot, VoiceConfirmer, confirm_question,
                                     install_voice_confirm, parse_answer)
from freefall.safety.gate import SafetyGate, Verdict, terminal_confirm
from freefall.safety.killswitch import KillSwitch
from test_listen import make_session, wait_until


class NullFeed:
    """Records every status update, like tests/test_listen.py's stand-in."""

    def __init__(self):
        self.updates: list[dict] = []

    def update(self, **fields):
        self.updates.append(fields)


class StubBrain:
    """The brain's two speech faces: _speak (say_command via Piper) records
    what was spoken, add_utterance records corrections."""

    def __init__(self):
        self.spoken: list[str] = []
        self.utterances: list[str] = []
        self._speech = None
        self.cfg = SimpleNamespace(say_command="piper", dry_run=False)

    async def _speak(self, text, prev):
        if prev is not None:
            await asyncio.sleep(0)  # queued after the previous line, like Brain._speak
        self.spoken.append(text)

    def add_utterance(self, text):
        self.utterances.append(text)


@pytest.fixture(autouse=True)
def _no_desktop_dialog(monkeypatch):
    """The voice-only tests never open a dialog: no Wayland session."""
    monkeypatch.delenv("WAYLAND_DISPLAY", raising=False)


@pytest.fixture(autouse=True)
def _no_window_target(monkeypatch):
    """The questions of these tests never name a window: hyprctl is not part
    of an offline test, and the confirmer must ask the generic phrase when
    the window cannot be resolved (never on a guess). The confirm-ux tests
    replace this with a fake window on purpose."""
    from freefall.capture import displays_linux

    monkeypatch.setattr(displays_linux, "window_target", lambda point=None: None)


def make_confirmer(*, lang="es", timeout_s=20.0, killswitch=None, dialog=False):
    brain = StubBrain()
    feed = NullFeed()
    lines: list[str] = []
    slot = AnswerSlot()
    confirmer = VoiceConfirmer(brain=brain, feed=feed, out=lines.append, lang=lang,
                               slot=slot, killswitch=killswitch, timeout_s=timeout_s,
                               dialog=dialog)
    return confirmer, brain, feed, lines, slot


async def feed_answer(slot, text):
    """The session's answer: order_loop feeds the next final to the slot."""
    await wait_until(lambda: slot.future is not None, "the question never opened")
    assert slot.feed("final", text), "the answer was not consumed by the slot"


# ------------------------------------------------------------- the question

def test_the_ask_line_uses_the_models_own_question():
    cmd = parse_line('ask "¿Abro el navegador?"')
    v = Verdict("confirm", "the agent asks")
    es = confirm_question(cmd, v, "es")
    en = confirm_question(cmd, v, "en")
    assert es == '¿Abro el navegador? Di sí o no.'
    assert en == '¿Abro el navegador? Say yes or no.'


def test_a_close_confirmation_is_a_natural_phrase_not_the_key_combo():
    cmd = parse_line("press cmd+q")
    es = confirm_question(cmd, Verdict("confirm", "quits or closes: cmd+q"), "es")
    en = confirm_question(cmd, Verdict("confirm", "quits or closes: cmd+q"), "en")
    # the tail documents the "sí a todas" bulk answer the first time
    assert es == "¿Cierro la ventana o la aplicación? Di sí, no, o sí a todas."
    assert en == "Close the window or quit the app? Say yes, no, or yes to all."
    # the combo and the raw line are never read aloud
    assert "cmd" not in es and "+" not in es and "press" not in en


def test_an_element_action_names_the_element_not_the_coordinates():
    cmd = Command(verb="el_press",
                  args={"keys": ["return"],
                        "element": {"role": "AXButton", "title": "Send"}},
                  raw='el_press #3')
    es = confirm_question(cmd, Verdict("confirm", "risk 0.83 >= 0.6"), "es")
    en = confirm_question(cmd, Verdict("confirm", "risk 0.83 >= 0.6"), "en")
    assert es == '¿Toco Send? Di sí, no, o sí a todas.'
    assert en == "Touch Send? Say yes, no, or yes to all."


def test_a_pixel_click_never_reads_the_coordinates():
    cmd = parse_line("click 950 57")
    q = confirm_question(cmd, Verdict("confirm", "risk 0.83 >= 0.6"), "es")
    assert not any(c.isdigit() for c in q)
    assert "950" not in q and "57" not in q
    assert q == "¿Hago la acción? Di sí, no, o sí a todas."  # nothing speakable to say


# ---------------------------------------------------------- the answer words

@pytest.mark.parametrize("text,verdict", [
    ("sí", "yes"), ("SÍ!", "yes"), ("si", "yes"), ("¡Venga!", "yes"),
    ("vale", "yes"), ("adelante", "yes"), ("hazlo", "yes"), ("confirmo", "yes"),
    ("correcto", "yes"), ("claro", "yes"), ("ok", "yes"), ("okay", "yes"),
    ("yes", "yes"), ("yeah", "yes"), ("yep", "yes"), ("sure", "yes"),
    ("go ahead", "yes"), ("do it", "yes"),
    ("no", "no"), ("NOPE.", "no"), ("cancela", "no"), ("cancelar", "no"),
    ("para", "no"), ("espera", "no"), ("mejor no", "no"), ("déjalo", "no"),
    ("don't", "no"), ("stop", "no"), ("cancel", "no"),
])
def test_yes_and_no_words_fold(text, verdict):
    kind, rest = parse_answer(text)
    assert kind == verdict
    assert rest == []


def test_filler_words_around_the_verdict():
    # the leftover words are folded too (accents and case stripped)
    assert parse_answer("sí, ciérrala") == ("yes", ["cierrala"])
    assert parse_answer("no, la otra") == ("no", ["la", "otra"])
    assert parse_answer("eh... no.") == ("no", [])
    assert parse_answer("pues sí, la verdad") == ("yes", ["la", "verdad"])


@pytest.mark.parametrize("text", ["", "hola", "la ventana", "mmm"])
def test_an_utterance_without_a_yes_or_no_word_is_unclear(text):
    assert parse_answer(text) == ("?", [])


# ------------------------------------------------------------ the voice flow

def test_a_voice_yes_answers_the_question_by_voice():
    confirmer, brain, feed, lines, slot = make_confirmer()
    cmd = parse_line('ask "¿Cierro la ventana?"')

    async def main():
        task = asyncio.create_task(confirmer(cmd, Verdict("confirm", "the agent asks")))
        # the question is spoken through the brain's say_command and written
        # to the status as phase "confirming" with say = the question
        await wait_until(lambda: brain.spoken, "the question was never spoken")
        assert brain._speech is not None  # registered: half-duplex drops the mic
        await feed_answer(slot, "sí")
        return await asyncio.wait_for(task, 5)

    assert asyncio.run(main()) is True
    assert any("¿Cierro la ventana?" in s for s in brain.spoken)
    assert feed.updates[0]["phase"] == "confirming"
    assert feed.updates[0]["say"] == "¿Cierro la ventana? Di sí o no."
    assert brain.utterances == []  # a yes carries no correction


def test_a_voice_no_with_a_correction_passes_the_correction_to_the_task():
    # "no, la otra": No to the question AND "la otra" is a correction to the
    # running task (brain.add_utterance), never an order.
    confirmer, brain, feed, lines, slot = make_confirmer()
    cmd = parse_line('ask "¿Cierro la ventana de Firefox?"')

    async def main():
        task = asyncio.create_task(confirmer(cmd, Verdict("confirm", "the agent asks")))
        await wait_until(lambda: brain.spoken, "the question was never spoken")
        await feed_answer(slot, "no, la otra")
        return await asyncio.wait_for(task, 5)

    assert asyncio.run(main()) is False
    assert brain.utterances == ["la otra"]


def test_an_unclear_answer_is_asked_once_more_then_it_is_a_no():
    confirmer, brain, feed, lines, slot = make_confirmer()
    cmd = parse_line("press cmd+q")

    async def main():
        task = asyncio.create_task(confirmer(cmd, Verdict("confirm", "quits or closes: cmd+q")))
        await wait_until(lambda: brain.spoken, "the question was never spoken")
        await feed_answer(slot, "mmm")  # no yes/no word: unclear
        # asked once more: "No te he entendido: ¿sí o no?"
        await wait_until(lambda: any("No te he entendido" in s for s in brain.spoken),
                         "the question was never re-asked")
        await wait_until(lambda: slot.pending, "the second question never opened")
        assert slot.feed("final", "no")
        return await asyncio.wait_for(task, 5)

    assert asyncio.run(main()) is False


def test_two_unclear_answers_are_a_no_no_more_questions():
    confirmer, brain, feed, lines, slot = make_confirmer()
    cmd = parse_line("press cmd+q")

    async def main():
        task = asyncio.create_task(confirmer(cmd, Verdict("confirm", "quits or closes: cmd+q")))
        await wait_until(lambda: brain.spoken, "the question was never spoken")
        await feed_answer(slot, "mmm")
        await wait_until(lambda: slot.pending, "the second question never opened")
        assert slot.feed("final", "mmm")  # unclear again
        ok = await asyncio.wait_for(task, 5)
        await asyncio.sleep(0.05)  # no third question may open
        return ok

    assert asyncio.run(main()) is False


def test_no_answer_in_time_is_a_spoken_no():
    confirmer, brain, feed, lines, slot = make_confirmer(timeout_s=0.2)
    cmd = parse_line("press cmd+q")

    async def main():
        task = asyncio.create_task(confirmer(cmd, Verdict("confirm", "quits or closes: cmd+q")))
        return await asyncio.wait_for(task, 5)

    assert asyncio.run(main()) is False
    assert any("Vale, no lo hago." in s for s in brain.spoken)


def test_the_timeout_no_is_english_in_an_english_session():
    confirmer, brain, feed, lines, slot = make_confirmer(lang="en", timeout_s=0.2)
    cmd = parse_line("press cmd+q")

    async def main():
        task = asyncio.create_task(confirmer(cmd, Verdict("confirm", "quits or closes: cmd+q")))
        return await asyncio.wait_for(task, 5)

    assert asyncio.run(main()) is False
    assert any("OK, I won't." in s for s in brain.spoken)


def test_escalation_during_a_question_is_a_no():
    # Esc x2 (the killswitch) while the question is open: No, immediately.
    ks = KillSwitch()
    confirmer, brain, feed, lines, slot = make_confirmer(killswitch=ks)
    cmd = parse_line("press cmd+q")

    async def main():
        task = asyncio.create_task(confirmer(cmd, Verdict("confirm", "quits or closes: cmd+q")))
        await wait_until(lambda: slot.pending, "the question never opened")
        ks.trigger("Esc x2")
        return await asyncio.wait_for(task, 5)

    assert asyncio.run(main()) is False


def test_a_stopped_killswitch_never_asks():
    ks = KillSwitch()
    ks.trigger("Esc x2")
    confirmer, brain, feed, lines, slot = make_confirmer(killswitch=ks)
    cmd = parse_line("press cmd+q")

    async def main():
        return await asyncio.wait_for(
            confirmer(cmd, Verdict("confirm", "quits or closes: cmd+q")), 2)

    assert asyncio.run(main()) is False
    assert not slot.pending  # no question was opened at all
    assert brain.spoken == []


# ------------------------------------------------- the desktop dialog race

class FakeProc:
    """A fake popen stand-in for the dialog process: it stays open until
    answered or killed, exactly like zenity under the confirmer."""

    def __init__(self):
        self.argv = None
        self.returncode = None
        self.killed = False
        self._answered = asyncio.Event()

    async def wait(self):
        await self._answered.wait()
        return self.returncode

    def kill(self):
        self.killed = True
        self.returncode = -9
        self._answered.set()

    def answer(self, rc=0):
        self.returncode = rc
        self._answered.set()


@pytest.fixture
def desktop(monkeypatch, tmp_path):
    """A Wayland session with a zenity on PATH and the GTK script missing:
    open_confirm_dialog goes straight to zenity, as fake processes."""
    bindir = tmp_path / "bin"
    bindir.mkdir()
    zenity = bindir / "zenity"
    zenity.write_text("#!/bin/sh\nexit 0\n")
    zenity.chmod(0o755)
    monkeypatch.setenv("PATH", f"{bindir}:{os.environ.get('PATH', '')}")
    monkeypatch.setenv("WAYLAND_DISPLAY", "wayland-0")
    monkeypatch.setenv("FREEFALL_CONFIRM_DIALOG", str(tmp_path / "missing.py"))
    procs: list[FakeProc] = []

    async def fake_exec(*cmd, **kw):
        proc = FakeProc()
        proc.argv = cmd
        procs.append(proc)
        return proc

    monkeypatch.setattr(asyncio, "create_subprocess_exec", fake_exec)
    return procs


def test_the_dialog_answering_first_cancels_the_voice_wait(desktop):
    # The dialog races the voice only when the session turned it back on
    # (--confirm-dialog): OFF by default in listen, hands-free is voice only.
    confirmer, brain, feed, lines, slot = make_confirmer(dialog=True)
    cmd = parse_line("click 640 360")

    async def main():
        task = asyncio.create_task(confirmer(cmd, Verdict("confirm", "risk 0.90")))
        await wait_until(lambda: desktop, "the dialog never opened")
        assert desktop[0].argv[0] == "zenity"  # the same dialog desktop_confirm shows
        desktop[0].answer(0)  # the click answers first: yes
        return await asyncio.wait_for(task, 5)

    assert asyncio.run(main()) is True
    assert not slot.pending  # the voice wait was closed, a late answer is never read


def test_a_dialog_no_answers_first_too(desktop):
    confirmer, brain, feed, lines, slot = make_confirmer(dialog=True)
    cmd = parse_line("click 640 360")

    async def main():
        task = asyncio.create_task(confirmer(cmd, Verdict("confirm", "risk 0.90")))
        await wait_until(lambda: desktop, "the dialog never opened")
        desktop[0].answer(1)  # the click cancels: no
        return await asyncio.wait_for(task, 5)

    assert asyncio.run(main()) is False


def test_a_voice_answer_kills_the_open_dialog(desktop):
    # First answer wins: the voice answer closes the dialog (the process is
    # killed), it never stays open on a question already answered.
    confirmer, brain, feed, lines, slot = make_confirmer(dialog=True)
    cmd = parse_line("click 640 360")

    async def main():
        task = asyncio.create_task(confirmer(cmd, Verdict("confirm", "risk 0.90")))
        await wait_until(lambda: desktop, "the dialog never opened")
        await feed_answer(slot, "sí")
        return await asyncio.wait_for(task, 5)

    assert asyncio.run(main()) is True
    assert desktop[0].killed  # the zenity process was closed


# --------------------------------------------- order_loop: the answer is not an order

def test_the_answer_is_consumed_and_never_starts_an_order(tmp_path):
    # order_loop feeds every final to the slot BEFORE any other handling:
    # while a question is open the answer is not an order (no second task,
    # no model call) and not a correction either.
    session = make_session(tmp_path, 'done "ok"\n')
    orders: asyncio.Queue = asyncio.Queue()
    orders.put_nowait(("final", "cierra firefox"))
    feed = NullFeed()
    lines: list[str] = []
    slot = AnswerSlot()
    started = asyncio.Event()
    release = asyncio.Event()
    real_run = session.brain.run

    async def blocking_run(text):
        started.set()
        await release.wait()
        return await real_run(text)

    session.brain.run = blocking_run

    async def main():
        loop_task = asyncio.create_task(
            order_loop(session, orders, wake="", feed=feed, out=lines.append, answers=slot))
        await started.wait()
        slot.open()  # a voice confirmation is open inside the running order
        orders.put_nowait(("final", "sí"))  # the user answers
        await wait_until(lambda: not slot.pending, "the answer was never consumed")
        orders.put_nowait(("final", "esto sería una corrección"))
        await wait_until(lambda: "esto sería una corrección" in session.brain.transcript,
                         "the correction never reached the brain")
        release.set()
        await wait_until(lambda: any(f.get("result") for f in feed.updates), "the order never finished")
        orders.put_nowait(("stop", ""))
        return await loop_task

    code = asyncio.run(main())
    assert code == 0
    # ff/listen-robust logs every heard event ("heard order: ...", "heard
    # correction: ..."); this check is about orders, so only the lines that
    # start with "order:" are compared — and none may carry the answer text.
    order_lines = [ln for ln in lines if ln.startswith("order:")]
    assert order_lines == ["order: cierra firefox"]  # the answer never started an order
    assert not any("sí" in ln for ln in order_lines)  # the answer text is in no order line
    assert len(session.provider.calls) == 1  # the model ran once
    # the answer was consumed: it is not in the transcript as a correction;
    # the utterance heard with NO question open still is
    assert "sí" not in session.brain.transcript
    assert session.brain.transcript == ["esto sería una corrección"]


def test_an_answer_with_no_question_open_is_untouched(tmp_path):
    # With no pending question the slot consumes nothing: the usual busy
    # rules apply (a final while busy is a correction).
    session = make_session(tmp_path, 'done "ok"\n')
    orders: asyncio.Queue = asyncio.Queue()
    orders.put_nowait(("final", "cuenta un chiste"))
    feed = NullFeed()
    slot = AnswerSlot()
    started = asyncio.Event()
    release = asyncio.Event()
    real_run = session.brain.run

    async def blocking_run(text):
        started.set()
        await release.wait()
        return await real_run(text)

    session.brain.run = blocking_run

    async def main():
        loop_task = asyncio.create_task(
            order_loop(session, orders, wake="", feed=feed, out=lambda m: None, answers=slot))
        await started.wait()  # the order runs: the utterance below is heard busy
        orders.put_nowait(("final", "y más despacio"))
        await wait_until(lambda: "y más despacio" in session.brain.transcript,
                         "the correction never reached the brain")
        release.set()
        await wait_until(lambda: any(f.get("result") for f in feed.updates), "the order never finished")
        orders.put_nowait(("stop", ""))
        return await loop_task

    assert asyncio.run(main()) == 0
    assert "y más despacio" in session.brain.transcript


# ------------------------------------------------- never the terminal prompt

def test_listen_installs_the_voice_confirmer_not_the_terminal_prompt():
    # The complaint: every confirmation appeared as a [y/N] prompt the user
    # had to walk to the terminal to answer. install_voice_confirm swaps the
    # gate's confirmer for the voice one; terminal_confirm is never used in
    # a listen session.
    gate = SafetyGate(None, live=True)
    assert gate.confirm is None
    session = SimpleNamespace(gate=gate, brain=StubBrain(), killswitch=KillSwitch())
    feed, lines = NullFeed(), []
    slot = install_voice_confirm(session, feed, lambda m: None, "es")
    assert isinstance(session.gate.confirm, VoiceConfirmer)
    assert session.gate.confirm is not terminal_confirm
    assert isinstance(slot, AnswerSlot)
    # the ask path goes through the same gate.confirm: one install covers both
    assert session.gate.confirm.__call__ is not None
