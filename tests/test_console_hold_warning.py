"""When the protected console holds every keypress, the USER is told — out loud.

The 2026-12-20 16:00 session was silent paralysis: the listen terminal kept
the focus, the guards rightly HELD every line (they must never land on
Freefall's own shell), and the user watched nothing happen for ten turns
without ever being told why. After CONSOLE_HOLD_WARN_AFTER held lines in one
order, the warning is spoken (the brain's say queue), shown (bar + terminal)
and recorded (own_console_warn), once per order; a fresh order warns again.
Offline like tests/test_listen.py: make_session's fakes, no audio, no model.
"""
import asyncio
from types import SimpleNamespace

from freefall.listen import (CONSOLE_HOLD_WARN, CONSOLE_HOLD_WARN_AFTER,
                             _process_order)
from test_listen import NullFeed, RecordingTele, make_session


def _holding_brain_run(session, holds):
    """A stand-in run that only records guard-held lines, like the real
    session's brain did when the console kept the focus. The events go
    through whatever _log is installed AT CALL TIME (the wrapper)."""

    async def run(text):
        for _ in range(holds):
            session.brain._log("own_console", line="press super+shift+b")
        return SimpleNamespace(status="done")

    return run


def test_sustained_holds_warn_the_user_once(tmp_path):
    session = make_session(tmp_path, ['done "x"\n'])
    tele = RecordingTele()
    session.tele = tele
    session.brain.run = _holding_brain_run(session, CONSOLE_HOLD_WARN_AFTER + 2)
    feed = NullFeed()
    lines: list[str] = []

    status = asyncio.run(_process_order(session, "abre Firefox", False, feed,
                                        lines.append, lang="es"))
    assert status == "done"
    txt = CONSOLE_HOLD_WARN[0]
    assert txt in lines  # the terminal shows it
    assert any(f.get("phase") == "speaking" and f.get("say") == txt
               for f in feed.updates), "the bar never showed the warning"
    warns = [e for e in tele.events if e.get("type") == "own_console_warn"]
    assert len(warns) == 1  # ONCE per order, however many holds follow
    assert warns[0]["say"] == txt


def test_the_wrapper_is_unwrapped_after_the_order(tmp_path):
    session = make_session(tmp_path, ['done "x"\n'])
    session.tele = RecordingTele()
    session.brain.run = _holding_brain_run(session, 1)
    real_log_before = session.brain._log
    asyncio.run(_process_order(session, "abre Firefox", False, NullFeed(),
                               lambda _l: None, lang="es"))
    # No wrapper left on the shared brain (bound methods recreate per access,
    # so compare equal, not identical), and nothing stacked over it.
    assert getattr(session.brain._log, "__wrapped__", None) is None
    assert session.brain._log == real_log_before


def test_a_few_holds_stay_silent_and_the_next_order_warns_again(tmp_path):
    session = make_session(tmp_path, ['done "x"\n'])
    tele = RecordingTele()
    session.tele = tele
    session.brain.run = _holding_brain_run(session, CONSOLE_HOLD_WARN_AFTER - 1)
    lines: list[str] = []
    asyncio.run(_process_order(session, "abre Firefox", False, NullFeed(),
                               lines.append, lang="es"))
    assert not any(e.get("type") == "own_console_warn" for e in tele.events)
    assert not any("No puedo actuar" in l for l in lines)

    # The next order starts from zero: 3 holds there warn again.
    session.brain.run = _holding_brain_run(session, CONSOLE_HOLD_WARN_AFTER)
    asyncio.run(_process_order(session, "abre Firefox otra vez", False, NullFeed(),
                               lines.append, lang="es"))
    assert any(e.get("type") == "own_console_warn" for e in tele.events)


def test_english_session_gets_the_english_warning(tmp_path):
    session = make_session(tmp_path, ['done "x"\n'])
    session.tele = RecordingTele()
    session.brain.run = _holding_brain_run(session, CONSOLE_HOLD_WARN_AFTER)
    lines: list[str] = []
    asyncio.run(_process_order(session, "open Firefox", False, NullFeed(),
                               lines.append, lang="en"))
    assert CONSOLE_HOLD_WARN[1] in lines
