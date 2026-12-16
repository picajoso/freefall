"""Bursts: how many command lines a turn may run in fast mode.

MiniSkydive-style bursts: a fast turn chains up to BrainConfig.fast_burst_max
predictable steps with one capture at the end (enforced in code in _turn), a
think turn keeps the prompt's 6 (THINK_BURST, also enforced now), and with
fast_mode off there is no code-side cut at all — the prompt alone, exactly as
before. The tests drive the loop with FakeProvider/FakeDecider like
test_brain.py and test_fast_mode.py and check the "over_burst"/
"held_after_click" telemetry events, the feedback the next turn's context
carries and the system prompt each turn sent. No real desktop."""
import asyncio

from freefall.act.executor import Executor
from freefall.act.quartz import DryRunBackend
from freefall.brain import Brain, BrainConfig
from freefall.capture.ring import FrameRing
from freefall.clock import SessionClock
from freefall.decide.fake import FakeDecider
from freefall.providers.fake import FakeProvider
from freefall.safety.gate import SafetyGate
from freefall.safety.killswitch import KillSwitch
from freefall.types import DisplayGeometry, Frame

DISPLAY = DisplayGeometry(1, 0, 0, 1512, 982, 2.0)

PLANNER = {"reasoning_effort": "low"}
FAST = {"reasoning_effort": "none"}


class RecordingTelemetry:
    """Captures the brain's events without writing a run file."""

    def __init__(self):
        self.events = []

    def event(self, type_, **fields):
        self.events.append((type_, fields))


def make(script, decider=None, tele=None, printer=None, backend=None, **cfg):
    """script: one reply per turn (a list of strings, like test_fast_mode);
    the last one repeats if the run needs more turns."""
    clock = SessionClock()
    ring = FrameRing()
    ring.push(Frame(b"\xff\xd8jpeg", 1280, 831, clock.now(), display=DISPLAY))
    backend = backend or DryRunBackend()
    ks = KillSwitch()
    provider = FakeProvider(script=script, chunk=5, delay_s=0.0)
    decider = decider or FakeDecider({"risk": 0, "step_done": 0.9})
    brain = Brain(
        provider=provider,
        decider=decider,
        ring=ring,
        executor=Executor(backend, clock, ks),
        gate=SafetyGate(decider),
        clock=clock,
        killswitch=ks,
        telemetry=tele,
        config=BrainConfig(**{"max_turns": 3, "planner_extra_body": PLANNER, **cfg}),
        printer=printer or (lambda msg: None),
    )
    return brain, provider, backend, decider


def bodies(provider):
    """The extra_body provider.stream received on each call, in order."""
    return [c.get("extra_body") for c in provider.calls]


def turn1_commands(result):
    """The commands that ran in turn 1 (the cut lines never create a timing)."""
    return [t.command for t in result.timings if t.turn == 1]


# ------------------------------------------------------------- the config default


def test_the_burst_cap_defaults_to_12():
    assert BrainConfig().fast_burst_max == 12


# ------------------------------------------------------- fast turn: cap of 12


def test_a_fast_turn_runs_12_and_cuts_the_13th_with_feedback():
    tele = RecordingTelemetry()
    # wait, expect, note and say are lines the model writes: all four count
    # towards the burst like any other command. The 12 run; the two extra
    # waits are past the cap and never queue.
    burst = ("wait 5\n" * 9 + 'expect "nothing changes"\n' + 'note "memoria"\n' + 'say "hola"\n'
             + "wait 7\n" * 2)
    brain, provider, backend, _ = make(
        [burst, 'done "x"\n'], tele=tele, fast_mode=True, max_turns=2,
        decider=FakeDecider({"risk": 0, "step_done": 0.9, "effect": 0.9}))
    result = asyncio.run(brain.run("t"))
    assert result.status == "done" and result.turns == 2
    assert bodies(provider)[0] == FAST  # a fast turn: no reasoning
    # The fast turn's prompt carries the real cap and the chaining hint.
    sys1 = provider.calls[0]["messages"][0].content
    assert "(at most 12)" in sys1
    assert "Chain predictable steps in one reply" in sys1
    # The cap holds in code: 12 queued, the 13th and 14th never ran.
    ran = turn1_commands(result)
    assert len(ran) == 12
    assert not any("wait 7" in c for c in ran)
    # The skipped lines are logged one by one ("over_burst") ...
    assert [f["raw"] for type_, f in tele.events if type_ == "over_burst"] == ["wait 7", "wait 7"]
    # ... and reported to the model as one count in the next turn's context.
    assert "2 lines beyond the limit of this turn were not run." in provider.calls[1]["messages"][1].content
    # The 12 that ran did run: the say reached the user, expect and note too.
    assert brain.said == ["hola"]
    assert any(c.startswith('expect "nothing changes"') for c in brain.confirmed)
    assert any(c.startswith('note "memoria"') for c in brain.confirmed)


def test_rejected_lines_do_not_consume_the_burst():
    # A parser-rejected line never queues, so it must not eat into the cap:
    # the 12 waits after it all run (with the cap counting rejects, only 11
    # would run and the last one would feed back as over-burst).
    burst = "click 99999 1\n" + "wait 5\n" * 12
    brain, provider, backend, _ = make([burst, 'done "x"\n'], fast_mode=True, max_turns=2)
    result = asyncio.run(brain.run("t"))
    assert result.status == "done" and result.turns == 2
    assert len(turn1_commands(result)) == 12
    assert all("beyond the limit" not in c["messages"][1].content for c in provider.calls)
    # The rejection itself is reported, as always.
    assert "rejected 'click 99999 1'" in provider.calls[1]["messages"][1].content


# ------------------------------------------------------- think turn: cap of 6


def test_a_think_turn_cuts_the_7th():
    # fast_mode on, but a trouble signal makes the first turn think: the think
    # cap is the prompt's 6, now enforced in code too.
    brain, provider, backend, _ = make(["wait 5\n" * 7, 'done "x"\n'], fast_mode=True, max_turns=2)
    brain._trouble = True  # the signal _pick_reasoning consumes: turn 1 thinks
    result = asyncio.run(brain.run("t"))
    assert result.status == "done" and result.turns == 2
    assert bodies(provider)[0] == PLANNER  # the turn thought (planner body)
    # The think turn's prompt keeps today's text: cap 6, no chaining hint.
    sys1 = provider.calls[0]["messages"][0].content
    assert "(at most 6)" in sys1
    assert "Chain predictable steps" not in sys1
    # 6 ran, the 7th was cut and the model got the count back.
    assert len(turn1_commands(result)) == 6
    assert "1 line beyond the limit of this turn was not run." in provider.calls[1]["messages"][1].content


# --------------------------------------------- fast_mode off: no code-side cut


def test_fast_mode_off_keeps_running_every_line():
    # Today there is no code-side cut for 6, only the prompt. With fast mode
    # off the behavior stays intact: 8 waits all run, no burst feedback.
    brain, provider, backend, _ = make(["wait 5\n" * 8, 'done "x"\n'], fast_mode=False, max_turns=2)
    result = asyncio.run(brain.run("t"))
    assert result.status == "done" and result.turns == 2
    assert len(turn1_commands(result)) == 8
    assert bodies(provider) == [PLANNER, PLANNER]  # every turn thinks
    sys1 = provider.calls[0]["messages"][0].content
    assert "(at most 6)" in sys1
    assert "Chain predictable steps" not in sys1
    assert all("beyond the limit" not in c["messages"][1].content for c in provider.calls)


# ------------------------------------------------------ held lines and the cap


def test_held_lines_do_not_consume_the_burst():
    # Live: a pixel click holds the typing written after it in the same reply
    # (held_after_click). The held lines never queue, so they must not eat
    # into the cap either: click + 10 waits = 11 queued, under the fast cap of
    # 12 (counting the 2 held lines would cut the last wait).
    burst = 'click 100 200\n' + 'type "hola"\n' + "press return\n" + "wait 5\n" * 10
    brain, provider, backend, _ = make([burst, 'done "x"\n'], fast_mode=True, max_turns=2,
                                       dry_run=False, early_done_threshold=None, app_response_timeout_s=0.01)
    result = asyncio.run(brain.run("t"))
    assert result.status == "done"
    assert len(turn1_commands(result)) == 11  # the click and the 10 waits ran
    assert all("beyond the limit" not in c["messages"][1].content for c in provider.calls)
    # The held lines are reported as "Not run" after the click, as always.
    assert 'Not run: type "hola"; press return.' in provider.calls[1]["messages"][1].content


def test_held_after_click_holds_a_10_line_burst():
    # The existing brake, demonstrated on a burst of 10 orders (the logic is
    # unchanged): after a pixel click the model cannot know where the focus
    # landed, so every type and bare Enter written later in the same reply is
    # held until the next screenshot — the rest of the burst that depends on
    # the click never runs blind.
    tele = RecordingTelemetry()
    burst = ('click 100 200\n' + 'type "hola"\n' + "press return\n" + "wait 5\n"
             + 'type "otro"\n' + "press return\n" + "wait 5\n" * 4)
    brain, provider, backend, _ = make([burst, 'done "x"\n'], tele=tele, fast_mode=True, max_turns=2,
                                       dry_run=False, early_done_threshold=None, app_response_timeout_s=0.01)
    result = asyncio.run(brain.run("t"))
    assert result.status == "done"
    # The click and the 5 waits queued; the 4 type/Enter lines were held.
    held = [f["raw"] for type_, f in tele.events if type_ == "held_after_click"]
    assert held == ['type "hola"', "press return", 'type "otro"', "press return"]
    assert len(turn1_commands(result)) == 6
    # The model is told exactly what did not run and why.
    assert ('Not run: type "hola"; press return; type "otro"; press return. '
            "After a click, look at the new screenshot") in provider.calls[1]["messages"][1].content
    # Nothing typed or pressed reached the backend: the held lines never ran.
    assert not any(e.kind == "unicode" for e in backend.posted)
    assert not any(e.kind in ("key_down", "key_up") and e.key == "return" for e in backend.posted)
    assert any("click 100 200" in c for c in brain.confirmed)


# ------------------------------------------------------------- the prompt text


def test_the_prompt_cap_follows_the_burst_parameter():
    from freefall.brain.prompt import system_prompt

    base = system_prompt()
    # The default (think turns, fast_mode off) leaves the text byte-identical.
    assert base == system_prompt(burst=6)
    assert "(at most 6)" in base
    assert "Chain predictable steps" not in base
    # A bigger burst swaps the number and adds the chaining hint.
    burst = system_prompt(burst=12)
    assert "(at most 12)" in burst
    assert "Chain predictable steps in one reply" in burst
    assert "wait 2000" in burst and 'expect "..."' in burst
    # Guide mode ignores the burst: its text has no cap sentence at all.
    assert system_prompt(guide=True, burst=12) == system_prompt(guide=True)
