"""Unrecognized lines and stale effect failures come back as feedback.

The 2026-12-20 18:56 session (English) had both failures in one order:
the model wrote bare "ctrl+t" (no press verb) — the parser sent it to
prose and the model was never told the keystroke never ran; the expect
then failed (p=0.05) and TEN turns later a done with NO expect of its
own passed step_done at 0.95 claiming "Gmail is already open in a tab".
Now: command-looking prose is named back to the model, and a done whose
last effect check came back NOT observed is rejected once (the honest
"could not ..." retry passes the escape).
Offline like the other brain tests: fake provider/decider, dry backend.
"""
import asyncio

from freefall.decide.base import Answer
from freefall.decide.fake import FakeDecider

from test_os_evidence import make  # the shared brain harness (dry backend)


def _ans(name: str, p: float) -> Answer:
    return Answer(name=name, kind="predicate", probability=p)


# --- Fix A: unrecognized command lines are named back -------------------

def test_bare_ctrl_t_comes_back_as_feedback_not_silence():
    # The exact 18:56 shape: ctrl+t (invalid) + type (valid) in one turn.
    # The keystroke never runs; the feedback names the dropped line.
    brain, provider, backend, _ = make('ctrl+t\ntype "gmail.com"\n', max_turns=1,
                                       dry_run=False, early_done_threshold=None)
    asyncio.run(brain.run("Open a tab with Gmail in Firefox"))
    assert not any(e.kind == "key_down" for e in backend.posted), "ctrl+t ran"
    fb = " | ".join(brain.feedback)
    assert "Not recognized as commands" in fb and "ctrl+t" in fb


def test_combo_recognition_helper():
    from freefall.commands import looks_like_command
    assert looks_like_command("ctrl+t")
    assert looks_like_command("ctrl + t")
    assert looks_like_command("super + shift + b")
    assert looks_like_command("press escape to close")  # verb-first
    assert not looks_like_command("the user wants to open the menu")
    assert not looks_like_command("I will click the compose button now")
    assert not looks_like_command("")


def test_plain_prose_triggers_nothing():
    # Genuine talk about the plan must NOT produce the command feedback.
    brain, provider, backend, _ = make('type "hola"\nthe user wants a new tab\n',
                                       max_turns=1, dry_run=False, early_done_threshold=None)
    asyncio.run(brain.run("escribe hola"))
    fb = " | ".join(brain.feedback)
    assert "Not recognized as commands" not in fb


# --- Fix B: a done over a failed effect check is rejected once ----------

def _no_family(monkeypatch):
    """No window family claimed anywhere: the decider answers the effect,
    never the OS (the veto stays out of these tests)."""
    import freefall.brain.loop as loop

    async def windows():
        return []

    monkeypatch.setattr(loop, "_window_snapshot", windows)


def test_done_after_a_failed_effect_check_is_rejected_once(monkeypatch):
    # T1 acts and expects; the check says NOT observed (decider p=0.05).
    # T2 writes done with NO expect: rejected once, naming the failed
    # expect. T3 repeats done: the one-rejection escape lets it through
    # instead of looping.
    _no_family(monkeypatch)
    decider = FakeDecider({"risk": 0, "step_done": 0.95, "effect": 0.05})
    events = []
    scripts = [
        'click 10 10\nexpect "the page content has scrolled down"\n',
        'done "finished"\n',
        'done "finished"\n',
    ]
    brain, provider, backend, _ = make(scripts, decider=decider, dry_run=False,
                                       max_turns=3, early_done_threshold=None,
                                       app_response_timeout_s=0.01)
    brain._log = lambda type_, **fields: events.append((type_, fields))
    result = asyncio.run(brain.run("baja en la pagina"))

    assert any(t == "effect_check" and f.get("observed") is False for t, f in events), \
        "the effect check never ran"
    assert result.status == "done", result.status  # the escape, not max_turns
    # The rejection reaches the model through the NEXT turn's context (the
    # feedback list is consumed and cleared at every turn start).
    contexts = [f.get("context", "") for t, f in events if t == "turn"]
    named = [c for c in contexts if "was NOT observed" in c and "the page content has scrolled down" in c]
    assert named, "the rejection never named the failed expect to the model"
    assert sum("Verifier thinks the task is not done yet" in c for c in contexts) == 1, \
        "rejected more than once"


def test_a_fresh_expect_that_passes_clears_the_stale_failure(monkeypatch):
    # The expect fails once (p=0.05), then the model fixes the action and a
    # NEW expect passes: the stale flag is gone and the next done is not
    # rejected over an effect that is now observed.
    _no_family(monkeypatch)

    class TwoPhase(FakeDecider):
        """effect answers: fail the first question, pass every later one."""

        def __init__(self):
            super().__init__({"risk": 0, "step_done": 0.95})
            self.effect_calls = 0

        async def decide(self, questions, *, text="", images=(), state=None):
            answers = []
            for q in questions:
                if q.name == "effect":
                    self.effect_calls += 1
                    answers.append(_ans("effect", 0.05 if self.effect_calls == 1 else 0.95))
                else:
                    answers.append(_ans(q.name, 0.95))
            return answers

    brain, provider, backend, _ = make(
        ['click 10 10\nexpect "the page content has scrolled down"\n',
         'click 10 10\nexpect "the page content has scrolled down"\n',
         'done "finished"\n'],
        decider=TwoPhase(), dry_run=False, max_turns=3,
        early_done_threshold=None, app_response_timeout_s=0.01)
    result = asyncio.run(brain.run("baja en la pagina"))
    assert result.status == "done"
    assert "was NOT observed" not in " | ".join(brain.feedback)