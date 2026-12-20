"""Fast mode: the planner answers without reasoning by default and thinks
(planner_extra_body as-is) right after a problem signal of the previous turn.

MiniSkydive-style escalation (fast executor, think on trouble). The tests
drive the loop with FakeProvider/FakeDecider like test_brain.py and check the
extra_body provider.stream receives on every call, the "reasoning" field of
the "turn" telemetry event and the "[fast]"/"[think]" print tag. No real
desktop: conftest neutralizes hyprctl and the tests that need a focused
window patch it themselves."""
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

# The user's live planner config and the default fast body, merged the way a
# fast turn merges them: the fast reasoning_effort wins over "low".
PLANNER = {"reasoning_effort": "low"}
FAST = {"reasoning_effort": "none"}


class RecordingTelemetry:
    """Captures the brain's events without writing a run file."""

    def __init__(self):
        self.events = []

    def event(self, type_, **fields):
        self.events.append((type_, fields))

    def turns(self):
        return [fields for type_, fields in self.events if type_ == "turn"]


def make(script, decider=None, tele=None, printer=None, backend=None, **cfg):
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


# ------------------------------------------------------------- defaults / config


def test_the_fast_bodies_are_internal_defaults():
    cfg = BrainConfig()
    assert cfg.fast_mode is False  # off unless opted in: today's behavior holds
    assert cfg.fast_extra_body == {"reasoning_effort": "none"}


def test_fast_mode_is_settable_from_the_working_directory_config(monkeypatch, tmp_path):
    # Innocuous: ./freefall.toml may set it (not in CWD_CONFIG_UNTRUSTED), and
    # the fast request body itself is not a config key at all, so fast mode
    # opens no new request-body channel.
    import freefall.config as config

    monkeypatch.setattr(config, "CONFIG_PATHS", [tmp_path / "absent.toml", config.CWD_CONFIG])
    monkeypatch.chdir(tmp_path)
    (tmp_path / "freefall.toml").write_text("fast_mode = true\n", encoding="utf-8")
    cfg = config.load_config()
    assert cfg.fast_mode is True
    assert not hasattr(cfg, "fast_extra_body")


# --------------------------------------------------------------- the escalation


def test_first_turn_is_fast_and_a_clean_run_stays_fast():
    tele = RecordingTelemetry()
    brain, provider, backend, _ = make(["wait 10\n", 'done "ok"\n'], tele=tele, fast_mode=True)
    result = asyncio.run(brain.run("t"))
    assert result.status == "done" and result.turns == 2
    # The first turn of a run is fast, and a turn without problems stays fast.
    assert bodies(provider) == [FAST, FAST]
    assert [f["reasoning"] for f in tele.turns()] == ["fast", "fast"]


def test_a_held_line_makes_the_next_turn_think(monkeypatch):
    # Live: the task names Firefox but a terminal has the focus, so turn 1's
    # typing is held (wrong_focus). The signal makes turn 2 think.
    import freefall.brain.loop as loop

    async def terminal_focused():
        return 'foot "omarchy: freefall"'

    monkeypatch.setattr(loop, "_focused_window", terminal_focused)
    brain, provider, backend, _ = make(['type "nytimes.com"\n', 'done "x"\n'],
                                       fast_mode=True, max_turns=2, dry_run=False,
                                       early_done_threshold=None)
    result = asyncio.run(brain.run("Abre una pestaña nueva en Firefox"))
    assert result.status == "done"
    assert any("(held: wrong window focused)" in c for c in brain.confirmed)
    assert bodies(provider) == [FAST, PLANNER]


def test_after_a_clean_think_turn_it_is_fast_again():
    # Turn 1 wrote a parser-rejected line (the signal); turn 2 thinks and is
    # clean; turn 3 is fast again.
    brain, provider, backend, _ = make(["click 99999 1\n", "wait 10\n", 'done "x"\n'],
                                       fast_mode=True)
    result = asyncio.run(brain.run("t"))
    assert result.status == "done" and result.turns == 3
    assert bodies(provider) == [FAST, PLANNER, FAST]


def test_a_turn_without_valid_lines_makes_the_next_turn_think():
    brain, provider, backend, _ = make(["I think I should click.\n", 'done "ok"\n'],
                                       fast_mode=True)
    asyncio.run(brain.run("t"))
    assert "no valid command lines" in provider.calls[1]["messages"][1].content
    assert bodies(provider) == [FAST, PLANNER]


def test_a_denied_line_makes_the_next_turn_think():
    # "sudo ..." is a hard deny rule of the gate, in every mode: the denial
    # (a denied confirmation lands here too) marks the turn.
    brain, provider, backend, _ = make(['type "sudo rm -rf /"\n', 'done "x"\n'],
                                       fast_mode=True)
    result = asyncio.run(brain.run("t"))
    assert result.status == "done"
    assert any("(denied: dangerous shell text)" in c for c in brain.confirmed)
    assert bodies(provider) == [FAST, PLANNER]


def test_a_done_rejected_by_the_verifier_makes_the_next_turn_think():
    scripts = ['done "too early"\n', 'done "really done"\n']
    brain, provider, backend, _ = make(scripts, decider=FakeDecider({"risk": 0, "step_done": 0.1}),
                                       max_turns=2, fast_mode=True, dry_run=False,
                                       early_done_threshold=None)
    result = asyncio.run(brain.run("t"))
    assert "not done yet" in provider.calls[1]["messages"][1].content
    assert bodies(provider) == [FAST, PLANNER]
    assert result.status == "unverified" and "no turns left" in result.error


def test_a_turn_with_no_visible_effect_makes_the_next_turn_think():
    # Live, the screen never reacts to turn 1's press: the no-effect signal
    # fires at the START of turn 2 (before its stream call), so turn 2 itself
    # — the one that receives the feedback — thinks.
    scripts = ["press super+shift+t\n", 'done "x"\n']
    brain, provider, backend, _ = make(scripts, max_turns=2, fast_mode=True, dry_run=False,
                                       early_done_threshold=None, app_response_timeout_s=0.01)
    result = asyncio.run(brain.run("open the terminal"))
    assert result.status == "done" and result.turns == 2
    assert "No visible change after: press super+shift+t" in provider.calls[1]["messages"][1].content
    assert bodies(provider) == [FAST, PLANNER]


def test_an_unobserved_expect_makes_the_next_turn_think():
    # Live: turn 1 claims an effect; at the start of turn 2 the decider says
    # it is NOT on the screen, and turn 2 thinks. Turn 2's done (no expect of
    # its own) is then rejected ONCE over the failed check — a done may not
    # claim success over an effect the verifier never saw (the 2026-12-20
    # 18:56 hole). Turn 3 retries and the one-rejection escape lets it pass.
    scripts = ['click 10 10\nexpect "the button is highlighted"\n', 'done "x"\n', 'done "y"\n']
    decider = FakeDecider({"risk": 0, "step_done": 0.9, "effect": 0.1})
    brain, provider, backend, _ = make(scripts, decider=decider, max_turns=3, fast_mode=True,
                                       dry_run=False, early_done_threshold=None)
    result = asyncio.run(brain.run("t"))
    ctx2 = provider.calls[1]["messages"][1].content
    assert 'Expected effect "the button is highlighted": NOT observed (p=0.10)' in ctx2
    assert bodies(provider) == [FAST, PLANNER, PLANNER]
    ctx3 = provider.calls[2]["messages"][1].content
    assert "was NOT observed" in ctx3 and "the button is highlighted" in ctx3
    assert result.status == "done" and result.summary == "y"


def test_a_cursor_landing_error_makes_the_next_turn_think():
    # The backend refused the press: the cursor never reached the target. The
    # failed command feeds back to the model and marks the turn.
    from freefall.act.errors import CursorLandingError

    class Missing(DryRunBackend):
        def post(self, event):
            if event.kind == "mouse_down":
                raise CursorLandingError("cursor did not reach the target; observe before retrying (target 12, 12)")
            super().post(event)

    brain, provider, backend, _ = make(['click 10 10\n', 'done "x"\n'], backend=Missing(),
                                       fast_mode=True, dry_run=False, early_done_threshold=None,
                                       app_response_timeout_s=0.01)
    result = asyncio.run(brain.run("t"))
    assert result.status == "done"
    assert any("cursor did not reach the target; observe before retrying" in c for c in brain.confirmed)
    assert bodies(provider) == [FAST, PLANNER]


# ------------------------------------------------------ off, retry, and logs


def test_fast_mode_off_keeps_the_planner_body_on_every_turn():
    # The current behavior, intact: even after a problem signal every turn
    # sends planner_extra_body as-is, and the log labels them "think".
    tele = RecordingTelemetry()
    brain, provider, backend, _ = make(["click 99999 1\n", "wait 10\n", 'done "x"\n'],
                                       tele=tele, fast_mode=False)
    result = asyncio.run(brain.run("t"))
    assert result.status == "done"
    assert bodies(provider) == [PLANNER, PLANNER, PLANNER]
    assert [f["reasoning"] for f in tele.turns()] == ["think", "think", "think"]


def test_the_max_tokens_retry_still_forces_reasoning_none():
    from freefall.providers.base import ProviderError

    # A custom fast body so the retry's forced "none" is distinguishable from
    # the fast policy's body: the retry keeps forcing "none" over the planner
    # body even in fast mode.
    tele = RecordingTelemetry()
    brain, provider, backend, _ = make(['done "ok"\n'], max_turns=3, dry_run=False,
                                       early_done_threshold=None, fast_mode=True,
                                       fast_extra_body={"reasoning_effort": "minimal"},
                                       tele=tele)
    real_stream = provider.stream
    calls = {"n": 0}

    def stream(messages, **kw):
        calls["n"] += 1
        calls.setdefault("bodies", []).append(kw.get("extra_body"))
        if calls["n"] == 1:
            async def boom():
                raise ProviderError("the model used its whole max_tokens budget (8000) before answering")
                yield ""
            return boom()
        return real_stream(messages, **kw)

    provider.stream = stream
    result = asyncio.run(brain.run("t"))
    assert result.status == "done"
    # Turn 1 asked fast with the custom body; the retry forces "none".
    assert calls["bodies"][0] == {**PLANNER, "reasoning_effort": "minimal"}
    assert calls["bodies"][1] == {**PLANNER, "reasoning_effort": "none"}
    # The retry is the planner turn retried, labelled "think".
    assert [f["reasoning"] for f in tele.turns()] == ["fast", "think"]


def test_the_turn_log_and_print_line_carry_the_reasoning_mode():
    tele = RecordingTelemetry()
    lines = []
    brain, provider, backend, _ = make(["wait 10\n", "click 99999 1\n", 'done "x"\n'],
                                       tele=tele, printer=lines.append, fast_mode=True)
    asyncio.run(brain.run("t"))
    # Turn 1 fast, turn 2 (rejected line) fast, turn 3 thinks after the signal.
    assert [f["reasoning"] for f in tele.turns()] == ["fast", "fast", "think"]
    assert bodies(provider) == [FAST, FAST, PLANNER]
    assert any(line.startswith("turn 1:") and line.endswith("[fast]") for line in lines)
    assert any(line.startswith("turn 3:") and line.endswith("[think]") for line in lines)