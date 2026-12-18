"""One question per order (Task O item 4; 7th session, evidence item 3),
plus the short spoken ask (item 6).

After the user answered NO to the confirmation, the model kept asking
variations through `ask` — FOUR questions for one order. Now the model's
`ask` is allowed at most ONCE per order and never after the user answered
NO in that order (a second ask is DENIED with feedback — the model must
stop), and after a NO to a confirmation the order ends: the run stops as
done, "cancelado por el usuario". A spoken `ask` question is trimmed at
the first "(" and capped at 15 words (the bar shows the full text).
Offline: fake provider/decider, dry-run backend, no real input, no model."""
from __future__ import annotations

import asyncio

from freefall.act.executor import Executor
from freefall.act.quartz import DryRunBackend
from freefall.brain import Brain, BrainConfig
from freefall.brain.loop import ASK_AGAIN_FEEDBACK, CANCELLED_BY_USER
from freefall.capture.ring import FrameRing
from freefall.clock import ActionTiming, SessionClock
from freefall.commands import parse_line
from freefall.decide.fake import FakeDecider
from freefall.listen_confirm import AnswerSlot, VoiceConfirmer, _speech_ask
from freefall.providers.fake import FakeProvider
from freefall.safety.gate import SafetyGate, Verdict
from freefall.safety.killswitch import KillSwitch
from freefall.types import DisplayGeometry, Frame
from test_voice_confirm import NullFeed, StubBrain

DISPLAY = DisplayGeometry(1, 0, 0, 1512, 982, 2.0)


def build(answer, script='done "x"\n', max_turns=2):
    """A brain whose gate asks for real (live, dry_run off: an ask with no
    one to ask would never reach the budget guard)."""
    clock = SessionClock()
    ring = FrameRing()
    ring.push(Frame(b"\xff\xd8jpeg", 1280, 831, clock.now(), display=DISPLAY))
    ks = KillSwitch()
    decider = FakeDecider({"risk": 0, "step_done": 0.9})
    asked: list[str] = []

    async def confirm(cmd, verdict, target=None):
        asked.append(cmd.raw)
        return answer

    brain = Brain(
        provider=FakeProvider(script=script), decider=decider, ring=ring,
        executor=Executor(DryRunBackend(), clock, ks),
        gate=SafetyGate(decider, live=True, confirm=confirm),
        clock=clock, killswitch=ks,
        config=BrainConfig(max_turns=max_turns, dry_run=False),
        printer=lambda msg: None)
    brain.task = "test task"
    return brain, asked


def dispatch(brain, line):
    cmd = parse_line(line)
    frame = brain.ring.newest()
    t = ActionTiming(turn=1, index=1, command=cmd.raw, frame_t=frame.t)
    asyncio.run(brain._dispatch(cmd, t, frame))


def test_the_order_asks_at_most_once():
    brain, asked = build(answer=True)
    dispatch(brain, 'ask "¿Sigo?"')
    dispatch(brain, 'ask "¿Y el vídeo de Skydive?"')  # the second ask: DENIED
    assert asked == ['ask "¿Sigo?"']  # the user was asked ONCE
    assert any(f == ASK_AGAIN_FEEDBACK for f in brain.feedback)
    assert brain._asks_used == 1


def test_after_a_user_no_there_is_never_another_question():
    brain, asked = build(answer=False)  # the user says NO to everything
    dispatch(brain, "press cmd+q")  # a confirmation: NO
    dispatch(brain, 'ask "¿Sigo?"')  # an ask after the NO: DENIED
    assert asked == ["press cmd+q"]  # the ask never reached the user
    assert any(f == ASK_AGAIN_FEEDBACK for f in brain.feedback)
    assert brain._user_no is True


def test_after_a_no_the_order_ends_cancelled_by_the_user():
    # The live failure: four questions for one order. Now the NO ends it:
    # the run stops as done, "cancelado por el usuario".
    brain, asked = build(answer=False, script='ask "¿Sigo?"\ndone "x"\n')
    result = asyncio.run(brain.run("test"))
    assert result.status == "done"
    assert result.summary == CANCELLED_BY_USER
    assert asked == ['ask "¿Sigo?"']  # the NO ended the order: no more asks


def test_reset_clears_the_budget_for_the_next_order():
    brain, asked = build(answer=False)
    dispatch(brain, 'ask "¿Sigo?"')
    assert brain._asks_used == 1 and brain._user_no
    brain.reset()  # a NEW order starts
    assert brain._asks_used == 0 and not brain._user_no
    assert brain._cancel_summary is None


def test_the_spoken_ask_is_trimmed_the_bar_keeps_the_full_text():
    full = ("¿Sigo? (el usuario quiere saber si la demo de OpenAI Skydive "
            "termina pronto y hay que esperar)")
    brain, feed = StubBrain(), NullFeed()
    slot = AnswerSlot()
    confirmer = VoiceConfirmer(brain=brain, feed=feed, out=lambda m: None,
                               lang="es", slot=slot, timeout_s=0.2)
    cmd = parse_line(f'ask "{full}"')

    async def main():
        return await asyncio.wait_for(
            confirmer(cmd, Verdict("confirm", "the agent asks")), 5)

    assert asyncio.run(main()) is False  # no answer in time: the safe No
    spoken = brain.spoken[0]
    assert "¿Sigo?" in spoken and "(" not in spoken  # trimmed at the "("
    # the bar shows the FULL text, never coordinates-free but complete
    assert any(full in (u.get("say") or "") for u in feed.updates)


def test_the_speech_cap_is_fifteen_words():
    long = " ".join(f"palabra{i}" for i in range(30))
    spoken = _speech_ask(long, "es")
    assert len(spoken.split()) == 15
    assert "palabra20" not in spoken
