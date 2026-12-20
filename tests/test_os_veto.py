"""The OS veto: a presence expect over an absent family is a hard negative.

The 2026-12-20 16:00 session (20261220-160014-33a9d7) was the failure this
guards: every line was HELD (Freefall's own console had the focus), the
screen froze, and the decider still answered effect observed p=0.95 — the
run ended done with "Firefox ya está abierto" over a desktop where no
Firefox window existed. OS evidence could always GRANT a positive; it now
also vetoes a model positive when the expect claims a family window and no
window of that family exists anywhere. Absence-claiming expects (closed /
gone) are never vetoes: there the empty desktop IS the effect.
Offline like tests/test_os_evidence.py: monkeypatched Hyprland, no desktop.
"""
import asyncio

from freefall.decide.base import Answer
from freefall.decide.fake import FakeDecider
from freefall.types import Frame

from test_os_evidence import make, spy_effects


def _fake_windows(wins, focus):
    async def windows():
        return list(wins)

    async def focused():
        return focus

    return windows, focused


def test_a_presence_expect_over_an_absent_family_vetoes(monkeypatch):
    # The exact shape of the real 16:00 session, end to end: the acting turn
    # fires, the screen never shows Firefox, the model writes expect + done
    # — its p=0.95 "observed" is overridden by the OS veto, the done is
    # REJECTED (no turns left to continue: unverified), never a false done.
    import freefall.brain.loop as loop

    windows, focus = _fake_windows(
        [{"address": "0xaaa", "class": "foot", "title": "javipas@omarchy:~/freefall"}],
        'foot "javipas@omarchy:~/freefall"')
    monkeypatch.setattr(loop, "_window_snapshot", windows)
    monkeypatch.setattr(loop, "_focused_window", focus)

    decider = FakeDecider({"risk": 0, "step_done": 0.95, "effect": 0.95})
    asked = spy_effects(decider)
    events = []
    scripts = [
        'click 10 10\nexpect "a Firefox browser window opens"\n',
        'done "Firefox ya está abierto"\n',
    ]
    brain, provider, backend, _ = make(scripts, decider=decider, dry_run=False,
                                       max_turns=2, early_done_threshold=None,
                                       app_response_timeout_s=0.01)
    brain._log = lambda type_, **fields: events.append((type_, fields))
    result = asyncio.run(brain.run("abre una pestaña en Firefox"))

    assert any(t == "effect_check" and f.get("source") == "os" and f.get("observed") is False
               for t, f in events), "the OS veto never fired"
    assert any("no window matching" in str(f.get("reason")) for t, f in events)
    assert result.status == "unverified"  # the lie is dead: not a false "done"
    assert "OS does not see the claimed effect" in (result.error or "")
    # The decider was never asked about an effect it would rubber-stamp:
    assert not any("Firefox browser window opens" in t for t in asked)


def test_an_honest_second_done_after_the_veto_is_accepted(monkeypatch):
    # The escape: the veto rejects the claiming done ONCE; the model's next
    # done — the honest "could not ..." — goes through instead of looping
    # to max_turns.
    import freefall.brain.loop as loop

    windows, focus = _fake_windows(
        [{"address": "0xaaa", "class": "foot", "title": "javipas@omarchy:~/freefall"}],
        'foot "javipas@omarchy:~/freefall"')
    monkeypatch.setattr(loop, "_window_snapshot", windows)
    monkeypatch.setattr(loop, "_focused_window", focus)

    decider = FakeDecider({"risk": 0, "step_done": 0.95, "effect": 0.95})
    scripts = [
        'click 10 10\nexpect "a Firefox browser window opens"\n',
        'done "Firefox ya está abierto"\n',
        'done "could not open Firefox: the shortcut never fired"\n',
    ]
    brain, provider, backend, _ = make(scripts, decider=decider, dry_run=False,
                                       max_turns=3, early_done_threshold=None,
                                       app_response_timeout_s=0.01)
    brain._log = lambda type_, **fields: None
    result = asyncio.run(brain.run("abre una pestaña en Firefox"))

    assert result.status == "done"
    assert "could not open Firefox" in result.summary


def test_an_absence_expect_is_never_vetoed(monkeypatch):
    # "the Firefox window is closed" over a desktop without Firefox IS
    # success: the veto must not fire, the decider still judges the effect.
    import freefall.brain.loop as loop

    windows, focus = _fake_windows(
        [{"address": "0xaaa", "class": "foot", "title": "term"}], 'foot "term"')
    monkeypatch.setattr(loop, "_window_snapshot", windows)
    monkeypatch.setattr(loop, "_focused_window", focus)

    decider = FakeDecider({"risk": 0, "step_done": 0.9, "effect": 0.9})
    asked = spy_effects(decider)
    scripts = [
        'click 10 10\nexpect "the Firefox window is closed"\n',
        'done "cerrada"\n',
    ]
    brain, provider, backend, _ = make(scripts, decider=decider, dry_run=False,
                                       early_done_threshold=None,
                                       app_response_timeout_s=0.01)
    brain._log = lambda type_, **fields: None
    asyncio.run(brain.run("cierra Firefox"))

    assert any("the Firefox window is closed" in t for t in asked), \
        "an absence-claiming expect was vetoed instead of judged"


def test_the_early_effect_answer_cannot_survive_the_veto(monkeypatch):
    # Unit-level: the early path used to trust the decider's probability
    # alone (that is exactly how the 16:00 session passed). A p=0.95 early
    # answer under an OS absent verdict is downgraded to NOT observed and
    # the next turn thinks.
    import freefall.brain.loop as loop
    from types import SimpleNamespace

    brain, provider, backend, decider = make(['done "x"\n'], dry_run=False)
    brain.task = "abre una pestaña en Firefox"
    brain._expect = "a Firefox browser window opens"

    async def fake_evidence(frame, expect):
        return "", None, 'no window matching "firefox" exists'

    brain._os_evidence = fake_evidence
    feedback_before = len(brain.feedback)

    async def early():
        return [SimpleNamespace(name="effect", probability=0.95)]

    async def main():
        early_task = asyncio.ensure_future(early())
        await brain._check_expect_effect(frame, early=early_task)

    frame = brain.ring.newest() or Frame(jpeg(), 1280, 831, 0.0, display=None)
    asyncio.run(main())

    assert any("NOT observed" in fb and "no window matching" in fb
               for fb in brain.feedback[feedback_before:])
    assert brain._trouble is True  # the next turn thinks


def test_verify_done_forces_effect_p_to_zero_on_the_veto():
    brain, provider, backend, decider = make(['done "x"\n'], dry_run=False,
                                             early_done_threshold=None)
    brain.task = "abre una pestaña en Firefox"
    brain._expect = "a Firefox browser window opens"

    async def fake_evidence(frame, expect):
        return "", None, 'no window matching "firefox" exists'

    brain._os_evidence = fake_evidence
    questions_seen = []

    async def spy(questions, **kw):
        questions_seen.extend(q.name for q in questions)
        return [Answer(name=q.name, kind="predicate", probability=0.95, latency_ms=1)
                for q in questions]

    decider.decide = spy
    stop_p, effect_p, _veto = asyncio.run(brain._verify_done("Firefox ya está abierto"))

    assert effect_p == 0.0  # the OS veto, not the decider's 0.95
    assert "effect" not in questions_seen  # never even asked
    assert stop_p == 0.95  # step_done still judges the whole task
