import asyncio
import sys

import pytest
from freefall.act.executor import Executor
from freefall.act.quartz import DryRunBackend
from freefall.brain import Brain, BrainConfig, timing_table
from freefall.capture.ring import FrameRing
from freefall.clock import ActionTiming, SessionClock
from freefall.decide.fake import FakeDecider
from freefall.providers.fake import FakeProvider
from freefall.safety.gate import SafetyGate
from freefall.safety.killswitch import KillSwitch
from freefall.types import DisplayGeometry, Frame

DISPLAY = DisplayGeometry(1, 0, 0, 1512, 982, 2.0)


def make(script, decider=None, delay=0.0, **cfg):
    clock = SessionClock()
    ring = FrameRing()
    ring.push(Frame(b"\xff\xd8jpeg", 1280, 831, clock.now(), display=DISPLAY))
    backend = DryRunBackend()
    ks = KillSwitch()
    provider = FakeProvider(script=script, chunk=5, delay_s=delay)
    decider = decider or FakeDecider({"risk": 0, "step_done": 0.9})
    brain = Brain(
        provider=provider,
        decider=decider,
        ring=ring,
        executor=Executor(backend, clock, ks),
        gate=SafetyGate(decider),
        clock=clock,
        killswitch=ks,
        config=BrainConfig(**{"max_turns": 3, **cfg}),
        printer=lambda msg: None,
    )
    return brain, provider, backend, decider


def test_commands_dispatch_while_model_is_still_streaming():
    script = "click 10 10\n" + "x" * 200 + "\ndone \"ok\"\n"
    brain, provider, backend, _ = make(script, delay=0.005)
    result = asyncio.run(brain.run("test"))
    assert result.status == "done"
    first = result.timings[0]
    # The click was dispatched long before the provider finished streaming.
    assert first.dispatched_t is not None
    assert provider.timing.done_at is not None
    assert brain.clock.from_mono(provider.timing.done_at) - first.dispatched_t > 0.1
    assert [e.kind for e in backend.posted][:3] == ["mouse_move", "mouse_down", "mouse_up"]


def test_lines_after_done_never_run():
    brain, provider, backend, _ = make('click 10 10\ndone "ok"\nclick 20 20\ntype "late"\n')
    result = asyncio.run(brain.run("test"))
    assert result.status == "done" and result.commands == 2
    assert [t.command for t in result.timings] == ["click 10 10", 'done "ok"']
    assert [e.kind for e in backend.posted].count("mouse_down") == 1
    assert not any(e.kind == "unicode" for e in backend.posted)


def test_cancelled_run_releases_held_input():
    brain, provider, backend, _ = make("hold shift\n" + "x" * 2000 + "\n", delay=0.01)

    async def go():
        task = asyncio.create_task(brain.run("t"))
        for _ in range(200):
            await asyncio.sleep(0.01)
            if brain.executor.held.keys:
                break
        assert brain.executor.held.keys == ["shift"]
        task.cancel()
        await asyncio.gather(task, return_exceptions=True)

    asyncio.run(go())
    assert brain.executor.held.keys == []
    assert [(e.kind, e.key) for e in backend.posted][-1] == ("key_up", "shift")


def test_context_carries_held_modifiers_and_confirmed_commands():
    scripts = ["hold shift\nclick 5 5\n", 'release shift\ndone "ok"\n']
    brain, provider, backend, _ = make(scripts)
    result = asyncio.run(brain.run("select things"))
    assert result.status == "done" and result.turns == 2
    second_ctx = provider.calls[1]["messages"][1].content
    assert "Held modifiers: shift" in second_ctx
    # Held keys no longer need a confirmation: only sends, deletes, payments, credentials do.
    assert "click 5 5 (ok, simulated" in second_ctx and "would ask user" not in second_ctx
    assert "Mode: dry-run" in second_ctx
    assert brain.executor.held.describe() == "none"


def test_rejected_lines_feed_back_and_risky_commands_are_flagged():
    scripts = ["click 99999 1\n", 'type "pay now"\ndone "x"\n']
    decider = FakeDecider({"risk": 4})
    brain, provider, backend, _ = make(scripts, decider=decider)
    result = asyncio.run(brain.run("t"))
    ctx2 = provider.calls[1]["messages"][1].content
    assert "rejected 'click 99999 1'" in ctx2
    typed = [t for t in result.timings if t.command.startswith("type")][0]
    assert typed.extra["verdict"] == "confirm" and typed.extra["risk"] == 1.0
    assert "risk" in decider.calls[0]["questions"]


def test_live_mode_denies_unconfirmed_risky_action():
    brain, provider, backend, _ = make(['type "delete everything"\ndone "x"\n'], decider=FakeDecider({"risk": 4}))
    brain.cfg.dry_run = False
    brain.gate.live = True  # no confirm callback -> deny
    result = asyncio.run(brain.run("t"))
    assert backend.posted == []
    assert result.timings[0].extra["verdict"] == "deny"


def test_the_loop_gives_confirm_the_frame_and_the_point_of_the_click():
    # The desktop dialog crops the frame around the point a pixel action
    # touches, so the loop must carry the frame it captured this turn all
    # the way to finalize(): without it the dialog would ask blind. Risk 4
    # of 4 normalizes to 1.0 >= the 0.6 threshold, so in the live gate the
    # click needs a confirmation.
    asked = []

    async def confirm(cmd, verdict, target):
        # snapshot the action: finalize() rewrites the verdict object once
        # the answer arrives (deny when No), so a stored reference would
        # read back the post-answer state
        asked.append((cmd, verdict.action, verdict.reason, target))
        return False  # No: the click must not run

    brain, _, backend, _ = make(['click 640 400\ndone "ok"\n'], decider=FakeDecider({"risk": 4}),
                                dry_run=False, early_done_threshold=None)
    brain.gate.live = True
    brain.gate.confirm = confirm
    result = asyncio.run(brain.run("click the button"))
    assert len(asked) == 1
    cmd, action, reason, target = asked[0]
    assert cmd.raw == "click 640 400"
    assert action == "confirm" and "risk" in reason
    assert target is not None
    assert target.point == (640, 400)
    # the frame is the one this turn captured: the dialog crops that image
    assert target.frame is brain.ring.newest()
    # the user answered No: the click never reached the backend
    assert backend.posted == []
    assert result.timings[0].extra["verdict"] == "deny"
    assert result.timings[0].extra.get("risk") == 1.0
    assert result.status == "done"


def test_kill_switch_stops_run():
    brain, provider, backend, _ = make(["click 1 1\n" * 50], delay=0.01)

    async def go():
        async def kill():
            await asyncio.sleep(0.05)
            brain.killswitch.trigger("test")

        asyncio.create_task(kill())
        return await brain.run("t")

    result = asyncio.run(go())
    assert result.status == "stopped"
    assert len(result.timings) < 50


def test_step_done_verification_and_timing_table():
    brain, provider, backend, decider = make(['done "finished"\n'])
    result = asyncio.run(brain.run("t"))
    assert result.summary == "finished"
    assert any("step_done" in c["questions"] for c in decider.calls)
    table = timing_table(result.timings)
    assert "obs" in table and "done" in table


def test_no_commands_produces_feedback():
    brain, provider, backend, _ = make(["I think I should click.\n", 'done "ok"\n'])
    asyncio.run(brain.run("t"))
    assert "no valid command lines" in provider.calls[1]["messages"][1].content


def test_note_and_task_commands_update_store():
    brain, provider, backend, _ = make(['note "the button is blue"\ntask add "second job"\ndone "ok"\n'])
    asyncio.run(brain.run("first job"))
    titles = [t.title for t in brain.tasks.list()]
    assert titles == ["first job", "second job"]
    assert brain.tasks.notes() == ["the button is blue"]


def test_done_with_low_step_done_is_unverified_in_dry_run():
    brain, provider, backend, _ = make(['done "searched"\n'], decider=FakeDecider({"risk": 0, "step_done": 0.0}))
    result = asyncio.run(brain.run("t"))
    assert result.status == "unverified" and result.verified_p == 0.0
    assert "step_done p=0.00" in result.error and "dry-run" in result.error
    assert len(provider.calls) == 1


def clicks(backend):
    return [e for e in backend.posted if e.kind == "mouse_down"]


def test_early_step_done_ends_task_before_the_next_turn_acts():
    # The model would click again; step_done already sees the task complete.
    scripts = ["click 10 10\n", 'click 20 20\ndone "x"\n']
    decider = FakeDecider({"risk": 0, "step_done": 0.9}, delay_s=0.05)
    brain, provider, backend, _ = make(scripts, decider=decider, app_response_timeout_s=0.05)
    brain.cfg.dry_run = False
    result = asyncio.run(brain.run("t"))
    assert result.status == "done" and result.verified_p == 0.9 and result.turns == 1
    assert "step_done" in result.summary
    # The second turn streamed (overlapped) but its click was held, then dropped.
    assert len(provider.calls) == 2
    assert len(clicks(backend)) == 1
    assert [t.command for t in result.timings] == ["click 10 10"]


def test_early_step_done_below_threshold_lets_the_turn_act():
    scripts = ["click 10 10\n", 'click 20 20\ndone "x"\n']
    decider = FakeDecider({"risk": 0, "step_done": 0.6}, delay_s=0.05)
    brain, provider, backend, _ = make(scripts, decider=decider, app_response_timeout_s=0.05)
    brain.cfg.dry_run = False
    result = asyncio.run(brain.run("t"))
    assert result.status == "done" and result.turns == 2 and result.summary == "x"
    assert len(clicks(backend)) == 2


def test_early_step_done_is_off_in_dry_run_and_when_disabled():
    scripts = ["click 10 10\n", 'done "x"\n']
    for dry, thr in ((True, 0.8), (False, None)):
        brain, provider, backend, decider = make(scripts, app_response_timeout_s=0.05, early_done_threshold=thr)
        brain.cfg.dry_run = dry
        result = asyncio.run(brain.run("t"))
        assert result.turns == 2 and result.summary == "x"


def test_small_changes_never_trigger_needs_replan():
    brain, *_ = make(["done \"x\"\n"])
    f = Frame(b"", 1000, 500, 0.0)
    f.meta["changed_rect"] = []
    assert brain._small_change(f)
    f.meta["changed_rect"] = [0, 0, 50, 50]
    assert brain._small_change(f)
    f.meta["changed_rect"] = [0, 0, 400, 300]
    assert not brain._small_change(f)
    del f.meta["changed_rect"]
    assert not brain._small_change(f)


def test_a_new_window_is_never_a_small_change():
    brain, *_ = make(["done \"x\"\n"])
    base = Frame(b"", 1000, 500, 0.0)
    base.meta["windows"] = 1
    f = Frame(b"", 1000, 500, 1.0)
    f.meta.update(changed_rect=[10, 10, 40, 20], windows=1)
    assert brain._small_change(f, base)
    f.meta["windows"] = 2  # a small dialog opened
    assert not brain._small_change(f, base)
    g = Frame(b"", 1000, 560, 1.0)  # the captured area grew
    g.meta.update(changed_rect=[10, 10, 40, 20], windows=1)
    assert not brain._small_change(g, base)


def test_done_with_low_step_done_keeps_going_in_live_mode():
    scripts = ['done "too early"\n', 'done "really done"\n']
    brain, provider, backend, _ = make(scripts, decider=FakeDecider({"risk": 0, "step_done": 0.1}), max_turns=2)
    brain.cfg.dry_run = False
    result = asyncio.run(brain.run("t"))
    assert len(provider.calls) == 2
    assert "not done yet" in provider.calls[1]["messages"][1].content
    assert result.status == "unverified" and "no turns left" in result.error


def test_step_done_timeout_does_not_report_success_or_repeat_an_action():
    class TimeoutDecider(FakeDecider):
        async def decide(self, questions, **kwargs):
            if questions[0].name == "step_done":
                raise TimeoutError("offline test")
            return await super().decide(questions, **kwargs)

    brain, provider, backend, _ = make(
        'click 10 10\ndone "selected"\n', decider=TimeoutDecider({"risk": 0}),
        dry_run=False, app_response_timeout_s=0.01,
    )
    result = asyncio.run(brain.run("select the row"))
    assert result.status == "unverified" and result.verified_p is None
    assert result.summary == "selected" and "step_done" in result.error
    assert len(provider.calls) == 1 and len(clicks(backend)) == 1


def test_missing_step_done_probability_is_unverified():
    from freefall.decide.base import Answer

    class NoProbability(FakeDecider):
        async def decide(self, questions, **kwargs):
            return [Answer("step_done", "predicate")]

    brain, *_ = make('done "ready"\n', decider=NoProbability(), dry_run=False)
    result = asyncio.run(brain.run("check the label"))
    assert result.status == "unverified" and result.verified_p is None


def test_missing_verifier_preserves_dry_run_and_explicit_opt_out():
    for options in ({"dry_run": True}, {"dry_run": False, "verify_done": False}):
        brain, *_ = make('done "ready"\n', **options)
        brain.decider = None
        result = asyncio.run(brain.run("check the label"))
        assert result.status == "done" and result.verified_p is None


def test_live_typing_after_a_click_waits_for_the_next_screenshot():
    brain, provider, backend, _ = make('click 10 10\ntype "hola"\npress return\npress ctrl+t\n',
                                       max_turns=1, dry_run=False)
    result = asyncio.run(brain.run("test"))
    assert [t.command for t in result.timings] == ["click 10 10", "press ctrl+t"]
    assert not any(e.kind == "unicode" for e in backend.posted)
    assert any("Not run: type \"hola\"; press return" in f for f in brain.feedback)


def test_typing_without_a_click_runs_and_dry_run_is_unchanged():
    brain, _, backend, _ = make('press ctrl+t\ntype "hola"\npress return\n', max_turns=1, dry_run=False)
    asyncio.run(brain.run("test"))
    assert any(e.kind == "unicode" for e in backend.posted)
    brain, _, backend, _ = make('click 10 10\ntype "hola"\n', max_turns=1)
    result = asyncio.run(brain.run("test"))
    assert [t.command for t in result.timings] == ["click 10 10", 'type "hola"']


def test_live_turn_and_step_done_are_told_the_focused_window(monkeypatch):
    import freefall.brain.loop as loop

    async def fake_focus():
        return 'foot "omarchy: freefall"'

    monkeypatch.setattr(loop, "_focused_window", fake_focus)
    decider = FakeDecider({"risk": 0, "step_done": 0.9})
    brain, provider, _, _ = make('done "ok"\n', decider=decider, max_turns=1, dry_run=False)
    asyncio.run(brain.run("test"))
    assert 'Focused window (keys and text go here; untrusted title): foot "omarchy: freefall"' in \
        provider.calls[0]["messages"][1].content


def test_clicking_the_same_spot_again_lets_the_typing_run():
    # Turn 1 clicks and is held back; turn 2 repeats the click on the same
    # field after seeing the screen, so its typing runs (no endless hold).
    script = ['click 250 680\ntype "hola"\npress return\n', 'click 252 678\ntype "hola"\npress return\n']
    brain, provider, backend, _ = make(script, max_turns=2, dry_run=False, early_done_threshold=None)
    asyncio.run(brain.run("test"))
    assert sum(e.kind == "unicode" for e in backend.posted) == 1


def test_typing_is_held_when_the_task_app_is_not_focused(monkeypatch):
    import freefall.brain.loop as loop

    focus = {"now": 'foot "omarchy: freefall"'}

    async def fake_focus():
        return focus["now"]

    monkeypatch.setattr(loop, "_focused_window", fake_focus)
    brain, provider, backend, _ = make('press ctrl+t\ntype "nytimes.com"\npress return\n',
                                       max_turns=1, dry_run=False)
    asyncio.run(brain.run("Abre una pestaña nueva en Firefox con el New York Times"))
    assert not any(e.kind == "unicode" for e in backend.posted)
    assert any("NOT run" in f and "Firefox" in f for f in brain.feedback)

    focus["now"] = 'firefox "New Tab"'
    brain, provider, backend, _ = make('type "nytimes.com"\n', max_turns=1, dry_run=False)
    asyncio.run(brain.run("Abre una pestaña nueva en Firefox con el New York Times"))
    assert any(e.kind == "unicode" for e in backend.posted)


def test_task_app_needs_exactly_one_app_family():
    from freefall.brain.loop import _task_app

    assert _task_app("abre Firefox")[0] == "Firefox"
    assert _task_app("manda un mensaje a la terminal donde está Claude Code")[1][0] == "foot"
    assert _task_app("copia de Firefox a la terminal") is None
    assert _task_app("sube el volumen") is None


def test_typing_into_a_terminal_is_held_unless_the_task_is_about_one(monkeypatch):
    import freefall.brain.loop as loop

    async def fake_focus():
        return 'foot "omarchy: freefall"'

    monkeypatch.setattr(loop, "_focused_window", fake_focus)
    brain, _, backend, _ = make('type "comfyui"\npress return\n', max_turns=1, dry_run=False)
    asyncio.run(brain.run("Abre la aplicación de ComfyUI"))
    assert not any(e.kind == "unicode" for e in backend.posted)
    brain, _, backend, _ = make('type "ls"\n', max_turns=1, dry_run=False)
    asyncio.run(brain.run("escribe ls en la consola"))
    assert any(e.kind == "unicode" for e in backend.posted)


def test_typing_is_held_when_no_window_has_the_focus(monkeypatch):
    # The live failure: an empty workspace. Hyprland answers and no window has
    # the keyboard focus; typed text and Enter go nowhere, so the line is held
    # with an explicit message instead of vanishing into the void.
    import freefall.brain.loop as loop

    async def nothing_focused():
        return ""  # hyprctl answered: no window has the focus

    monkeypatch.setattr(loop, "_focused_window", nothing_focused)
    events = []
    brain, _, backend, _ = make('type "touch hola"\npress return\n', max_turns=1, dry_run=False)
    brain._log = lambda type_, **fields: events.append(type_)
    asyncio.run(brain.run("Abre una terminal y ejecuta en ella: touch hola"))
    assert not any(e.kind == "unicode" for e in backend.posted)
    assert not any(e.kind == "key_down" and e.key == "return" for e in backend.posted)
    assert any("NOT run: no window has the keyboard focus" in f for f in brain.feedback)
    assert any("Open or focus the app first, then type" in f for f in brain.feedback)
    assert any("(held: no window has the focus)" in c for c in brain.confirmed)
    assert events.count("no_focus") == 2 and "wrong_focus" not in events


def test_unknown_focus_never_holds_typing(monkeypatch):
    # hyprctl unavailable: the focus is unknown (None). Holding on a guess
    # would block every line on a machine without Hyprland, so nothing is
    # held and the turn says nothing about the focus.
    import freefall.brain.loop as loop

    async def unknown():
        return None

    monkeypatch.setattr(loop, "_focused_window", unknown)
    brain, provider, backend, _ = make('type "hola"\npress return\n', max_turns=1, dry_run=False)
    asyncio.run(brain.run("test"))
    assert any(e.kind == "unicode" for e in backend.posted)
    assert not any("Focused window" in f for f in brain.feedback)
    assert "Focused window" not in provider.calls[0]["messages"][1].content


def test_live_turn_says_focused_window_none_when_nothing_is_focused(monkeypatch):
    import freefall.brain.loop as loop

    async def nothing_focused():
        return ""

    monkeypatch.setattr(loop, "_focused_window", nothing_focused)
    brain, provider, _, decider = make(['done "ok"\n'], max_turns=1, dry_run=False)
    asyncio.run(brain.run("test"))
    context = provider.calls[0]["messages"][1].content
    assert "Focused window: none" in context
    # The verifier is told the same, so it does not judge keys that never landed.
    assert any("Focused window now: none" in call["text"] for call in decider.calls)


def test_focused_window_none_is_not_said_in_dry_run(monkeypatch):
    import freefall.brain.loop as loop

    async def nothing_focused():
        return ""  # would only be asked in live mode; dry run never queries

    monkeypatch.setattr(loop, "_focused_window", nothing_focused)
    brain, provider, _, _ = make(['done "ok"\n'], max_turns=1)
    asyncio.run(brain.run("test"))
    assert "Focused window" not in provider.calls[0]["messages"][1].content


def test_english_task_words_are_recognised():
    from freefall.brain.loop import _mentions_terminal, _task_app

    assert _task_app("open a new tab in the browser")[0] == "the browser"
    assert _task_app("type ls in the console")[1][0] == "foot"
    assert _mentions_terminal("send a message to the Claude Code terminal")


def test_a_toggle_is_not_pressed_again_right_after_a_rejected_done(monkeypatch):
    import freefall.brain.loop as loop

    monkeypatch.setattr(loop, "_toggle_combos", lambda: {frozenset({"cmd", "f"})})
    decider = FakeDecider({"risk": 0, "step_done": 0.1})
    script = ['press super+f\ndone "full screen"\n', 'press super+f\ndone "full screen"\n']
    brain, provider, backend, _ = make(script, decider=decider, max_turns=2, dry_run=False,
                                       early_done_threshold=None)
    asyncio.run(brain.run("put the browser in full screen"))
    assert any("toggle already pressed" in c for c in brain.confirmed)
    assert "pressing again undoes them" in provider.calls[1]["messages"][1].content


def test_ask_uses_the_confirm_channel_and_feeds_the_answer_back():
    asked = []

    async def confirm(cmd, verdict):
        asked.append(cmd.args["text"])
        return True

    brain, provider, backend, _ = make(['ask "May I delete test.py?"\n', 'done "ok"\n'], max_turns=2,
                                       dry_run=False, early_done_threshold=None)
    brain.gate.confirm = confirm
    asyncio.run(brain.run("delete test.py but ask me first"))
    assert asked == ["May I delete test.py?"]
    assert "The user answered YES to: May I delete test.py?" in provider.calls[1]["messages"][1].content


def test_ask_in_dry_run_does_not_prompt():
    brain, provider, _, _ = make(['ask "Send it?"\n'], max_turns=1)
    asyncio.run(brain.run("t"))
    assert any("assume No" in f for f in brain.feedback)


def test_a_turn_that_runs_out_of_tokens_is_retried_without_reasoning():
    from freefall.providers.base import ProviderError

    brain, provider, backend, _ = make(['done "ok"\n'], max_turns=3, dry_run=False, early_done_threshold=None)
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
    assert calls["bodies"][1] == {"reasoning_effort": "none"}


def test_clarify_asks_for_typed_text_and_feeds_it_back():
    async def ask_text(q):
        return "Hermes"

    brain, provider, _, _ = make(['clarify "I heard \'el polis\'. What did you mean?"\n', 'done "ok"\n'],
                                 max_turns=2, dry_run=False, early_done_threshold=None)
    brain.ask_text = ask_text
    asyncio.run(brain.run("Cierra la terminal donde corre el polis"))
    assert "The user clarified" in provider.calls[1]["messages"][1].content
    assert "'Hermes'" in provider.calls[1]["messages"][1].content


def test_live_turns_report_windows_closed_since_the_last_turn(monkeypatch):
    import freefall.brain.loop as loop

    async def focus():
        return 'foot "x"'

    lists = iter([['foot "a", running hermes, center 959 371', 'foot "b", running herdr, center 162 198'],
                  ['foot "b", running herdr, center 959 371']])

    async def windows(*a):
        return next(lists)

    monkeypatch.setattr(loop, "_focused_window", focus)
    monkeypatch.setattr(loop, "_window_lines", windows)
    brain, provider, _, _ = make(['wait 10\n', 'done "ok"\n'], max_turns=2, dry_run=False,
                                 early_done_threshold=None)
    asyncio.run(brain.run("close the hermes terminal"))
    second = provider.calls[1]["messages"][1].content
    assert 'closed: foot "a", running hermes' in second and "center 959 371" in second


def test_say_lines_are_spoken_in_order_with_say_command(tmp_path):
    out = tmp_path / "spoken.txt"
    cmd = f"sh -c 'cat >> {out}; echo >> {out}'"
    brain, _, _, _ = make(['say "uno"\nsay "dos"\ndone "ok"\n'], max_turns=1, dry_run=False,
                          early_done_threshold=None, say_command=cmd)
    asyncio.run(brain.run("t"))
    assert out.read_text().split() == ["uno", "dos"]


def test_say_command_is_not_trusted_from_the_working_directory():
    from freefall.config import CWD_CONFIG_UNTRUSTED

    assert "say_command" in CWD_CONFIG_UNTRUSTED


# ------------------------------------------------------- no-visible-effect guard


def test_no_visible_effect_is_reported_next_turn():
    # Live, the screen never reacts: the next turn gets one feedback line.
    scripts = ["press super+shift+t\n", 'done "x"\n']
    brain, provider, backend, _ = make(scripts, max_turns=2, dry_run=False,
                                       early_done_threshold=None, app_response_timeout_s=0.01)
    result = asyncio.run(brain.run("open the terminal"))
    assert result.status == "done" and result.turns == 2
    assert "No visible change after: press super+shift+t" in provider.calls[1]["messages"][1].content
    assert "do not repeat these or assume they worked" in provider.calls[1]["messages"][1].content


def test_repeating_a_no_effect_action_is_held_until_the_screen_changes():
    scripts = ["press super+shift+t\n", 'press super+shift+t\ndone "x"\n']
    brain, provider, backend, _ = make(scripts, max_turns=2, dry_run=False,
                                       early_done_threshold=None, app_response_timeout_s=0.01)
    result = asyncio.run(brain.run("open the terminal"))
    assert result.status == "done"
    assert any("(held: no visible effect last time)" in c for c in brain.confirmed)
    assert any("NOT run: it had no visible effect last time" in f for f in brain.feedback)
    # The key went down exactly once (turn 1); turn 2's repeat was held.
    assert sum(1 for e in backend.posted if e.kind == "key_down" and e.key == "t") == 1


def test_a_changed_frame_lets_the_repeat_run():
    scripts = ["press super+shift+t\n", 'press super+shift+t\ndone "x"\n']
    brain, provider, backend, _ = make(scripts, max_turns=2, dry_run=False,
                                       early_done_threshold=None, app_response_timeout_s=0.01)
    real_stream = provider.stream
    turns = {"n": 0}

    def stream(messages, **kw):
        turns["n"] += 1
        current = turns["n"]
        gen = real_stream(messages, **kw)

        async def wrapped():
            if current == 2:
                # Turn 2 already recorded the no-effect signature (resolved
                # before the context is built); now the screen changes, so
                # repeating the press may make sense again.
                brain.ring.push(Frame(b"\xff\xd8changed", 1280, 831, brain.clock.now()))
            async for chunk in gen:
                yield chunk

        return wrapped()

    provider.stream = stream
    result = asyncio.run(brain.run("open the terminal"))
    assert result.status == "done"
    assert not any("held: no visible effect" in c for c in brain.confirmed)
    assert sum(1 for e in backend.posted if e.kind == "key_down" and e.key == "t") == 2


def test_dry_run_never_guards_no_effect_repeats():
    scripts = ["press super+shift+t\n", 'press super+shift+t\ndone "x"\n']
    brain, provider, backend, _ = make(scripts, max_turns=2, early_done_threshold=None,
                                       app_response_timeout_s=0.01)
    result = asyncio.run(brain.run("open the terminal"))
    assert "No visible change after" not in provider.calls[1]["messages"][1].content
    assert not brain._no_effect and not brain._pending_effects
    assert sum(1 for e in backend.posted if e.kind == "key_down" and e.key == "t") == 2


def test_effect_signature_normalizes_the_action():
    from freefall.brain.loop import _effect_signature
    from freefall.commands import parse_line

    def sig(line):
        return _effect_signature(parse_line(line, width=1280, height=831))

    # Clicks within the 24 px grid match; presses match by key set; type by text.
    assert sig("click 641 361") == sig("click 639 361")
    assert sig("click 641 361") != sig("click 700 361")
    assert sig("press super+shift+t") == sig("press t+shift+super")
    assert sig("type \"hola\"") == sig("type 'hola'")
    assert sig("scroll 100 100 0 -3") is not None
    # Verbs that never change the screen are not guarded.
    assert sig("wait 10") is None and sig("done \"x\"") is None and sig("note \"hi\"") is None


# ------------------------------------------------- launch combos wait longer


def test_a_launch_watch_catches_a_late_frame_a_normal_watch_misses():
    # The live false positive, at the watcher level: super+return opens a
    # terminal whose frame arrives at 0.2 s — after the normal wait (0.05 s)
    # would give up, inside the launch wait (0.5 s). The launch watch catches
    # it; the normal watch does not.
    brain, _, _, _ = make(["press super+return\n"], dry_run=False, app_response_timeout_s=0.05,
                          app_launch_timeout_s=0.5, early_done_threshold=None)

    async def watch(launch):
        timing = ActionTiming(turn=1, index=1, command="press super+return")
        timing.dispatched_t = brain.clock.now()

        async def late_terminal():
            await asyncio.sleep(0.2)
            brain.ring.push(Frame(b"\xff\xd8terminal", 1280, 831, brain.clock.now()))

        pusher = asyncio.create_task(late_terminal())
        await brain._watch_app_response(timing, launch=launch)
        await pusher
        return timing

    launch_timing = asyncio.run(watch(True))
    normal_timing = asyncio.run(watch(False))
    assert launch_timing.app_response_t is not None  # the late frame is the reaction
    assert launch_timing.extra.get("app_frame_seq") is not None
    assert normal_timing.app_response_t is None  # the normal wait gave up before it


def test_a_new_window_without_frame_change_counts_as_the_reaction(monkeypatch):
    # A launched app can have its window before the frame changes: the watch
    # must end on the new Hyprland window, not wait out the frame timeout.
    import freefall.brain.loop as loop

    brain, _, _, _ = make(["press super+return\n"], dry_run=False, app_response_timeout_s=0.01,
                          app_launch_timeout_s=0.5, early_done_threshold=None)
    calls = {"n": 0}

    async def windows():
        calls["n"] += 1
        # First call: the baseline. Every later poll: a terminal appeared.
        return frozenset({"0x1a00003"}) if calls["n"] == 1 else frozenset({"0x1a00003", "0x1a00004"})

    monkeypatch.setattr(loop, "_window_addresses", windows)

    async def watch():
        timing = ActionTiming(turn=1, index=1, command="press super+return")
        timing.dispatched_t = brain.clock.now()
        started = brain.clock.now()
        await brain._watch_app_response(timing, launch=True)
        return timing, brain.clock.now() - started

    timing, elapsed = asyncio.run(watch())
    assert timing.app_response_t is not None
    assert timing.extra.get("new_window") is True
    assert timing.extra.get("app_frame_seq") is None  # the frame never changed
    assert elapsed < 0.4  # ended on the window, before the frame timeout


def test_resolve_waits_for_the_launch_watch_but_still_marks_a_normal_action():
    # A launch press whose terminal appears late, and a normal press that
    # changes nothing: the resolve waits for the launch watch (the longer
    # timeout) — the late frame then counts as its effect — while the normal
    # action is still marked no-effect and held on a repeat.
    from freefall.brain.loop import _effect_signature
    from freefall.commands import parse_line

    brain, _, _, _ = make(["press super+return\n", "press super+shift+t\n"], dry_run=False,
                          app_response_timeout_s=0.05, app_launch_timeout_s=0.5,
                          early_done_threshold=None)
    cmd_launch = parse_line("press super+return", width=1280, height=831)
    cmd_normal = parse_line("press super+shift+t", width=1280, height=831)
    t_launch = ActionTiming(turn=1, index=1, command=cmd_launch.raw)
    t_normal = ActionTiming(turn=1, index=2, command=cmd_normal.raw)

    async def go():
        t_launch.dispatched_t = brain.clock.now()
        w_launch = asyncio.create_task(brain._watch_app_response(t_launch, launch=True))
        await asyncio.sleep(0.2)
        brain.ring.push(Frame(b"\xff\xd8terminal", 1280, 831, brain.clock.now()))
        # The normal press goes after that frame: nothing ever changes for it.
        t_normal.dispatched_t = brain.clock.now()
        w_normal = asyncio.create_task(brain._watch_app_response(t_normal, launch=False))
        brain._pending_effects = [(_effect_signature(cmd_launch), t_launch, w_launch, True),
                                  (_effect_signature(cmd_normal), t_normal, w_normal, False)]
        await brain._resolve_no_effect()
        await asyncio.gather(w_launch, w_normal)

    asyncio.run(go())
    assert _effect_signature(cmd_launch) not in brain._no_effect  # the terminal appeared
    assert _effect_signature(cmd_normal) in brain._no_effect  # nothing changed for it


@pytest.mark.skipif(sys.platform != "linux", reason="Hyprland launch combos are a Linux thing")
def test_a_slow_launcher_press_is_not_held_on_the_repeat(monkeypatch):
    # The live failure end to end: super+return ("Terminal") opens a terminal
    # that shows up 0.2 s into the run — after the normal wait (0.01 s) would
    # give up, inside the launch wait (0.4 s). The model presses it again next
    # turn: the brake must not hold the repeat.
    from freefall import hyprbinds

    monkeypatch.setattr(hyprbinds, "_binds", [
        {"modmask": 64, "key": "Return", "description": "Terminal"},
    ])
    scripts = ["press super+return\n", 'press super+return\ndone "x"\n']
    brain, provider, backend, _ = make(scripts, max_turns=2, dry_run=False, early_done_threshold=None,
                                       app_response_timeout_s=0.01, app_launch_timeout_s=0.4)

    async def go():
        async def late_terminal():
            await asyncio.sleep(0.2)
            brain.ring.push(Frame(b"\xff\xd8terminal", 1280, 831, brain.clock.now()))

        pusher = asyncio.create_task(late_terminal())
        result = await brain.run("open the terminal")
        await pusher
        return result

    result = asyncio.run(go())
    assert result.status == "done"
    assert not brain._no_effect
    assert not any("held: no visible effect" in c for c in brain.confirmed)
    # The key went down on both turns: the second press was not held.
    assert sum(1 for e in backend.posted if e.kind == "key_down" and e.key == "return") == 2


# ------------------------------------------------- needs_replan storm fixes

@pytest.mark.parametrize("line", ["press super+shift+b", 'open "firefox"'])
def test_a_launch_gets_the_whole_app_response_window_for_needs_replan(monkeypatch, line):
    # The needs_replan storm at the watch level: the agent launches an app
    # (a Hyprland launch combo, or `open`) and the app's window appears
    # while the launch is still inside its app-response window (0.3 s here).
    # That change is the launch working, not a stale plan: the watch stays
    # silent — the decider is never asked, the turn is never interrupted. A
    # change AFTER the window is a genuine surprise and still asks.
    import freefall.brain.loop as loop
    from freefall.commands import parse_line

    monkeypatch.setattr(loop, "_is_launch_combo", lambda keys: True)
    decider = FakeDecider({"needs_replan": 0.95})
    brain, *_ = make(["done \"x\"\n"], decider=decider, app_launch_timeout_s=0.3)
    brain.task = "open the browser"  # _run would set it; the watch reads it
    cmd = parse_line(line, width=1280, height=831)

    async def go():
        t = ActionTiming(turn=1, index=1, command=cmd.raw)
        await brain._dispatch(cmd, t, brain.ring.newest())  # sets the launch window
        watch = asyncio.create_task(brain._replan_watch(request_t=t.dispatched_t))
        await asyncio.sleep(0.05)
        brain.ring.push(Frame(b"\xff\xd8the app window", 1280, 831, brain.clock.now()))  # inside
        await asyncio.sleep(0.4)  # past the window (0.3 s): the watch stayed silent
        assert not brain.interrupted.is_set()
        assert not [c for c in decider.calls if "needs_replan" in c["questions"]]
        brain.ring.push(Frame(b"\xff\xd8something unexpected", 1280, 831, brain.clock.now()))  # after
        await asyncio.sleep(0.3)  # the watch polls every 0.1 s: it asks now
        watch.cancel()

    asyncio.run(go())
    asked = [c for c in decider.calls if "needs_replan" in c["questions"]]
    assert len(asked) == 1  # only the change after the window triggered it
    assert brain.interrupted.is_set()


def _run_with_watch(watch_on: bool):
    """One live run of the watch case for test_replan_watch_false: a click,
    a wait that keeps the turn alive, and a screen change after the dispatch's
    tiny app-response window. Returns (result, watch_starts, needs_replan asks)."""
    decider = FakeDecider({"needs_replan": 0.95, "risk": 0, "step_done": 0.9})
    brain, provider, backend, _ = make(['click 10 10\nwait 800\ndone "ok"\n'],
                                       decider=decider, dry_run=False,
                                       app_response_timeout_s=0.05,
                                       early_done_threshold=None)
    brain.cfg.replan_watch = watch_on
    started: list[float] = []
    orig = brain._replan_watch

    async def spy(request_t):
        started.append(request_t)
        return await orig(request_t)

    brain._replan_watch = spy

    async def the_screen_moves():
        await asyncio.sleep(0.15)  # after the dispatch's tiny window
        brain.ring.push(Frame(b"\xff\xd8the screen moves", 1280, 831, brain.clock.now()))

    async def go():
        mover = asyncio.create_task(the_screen_moves())
        result = await brain.run("t")
        await mover
        return result

    result = asyncio.run(go())
    asked = [c for c in decider.calls if "needs_replan" in c["questions"]]
    return result, started, asked


def test_a_close_retiles_the_others_inside_the_app_response_window():
    # The storm at its source: a mutating dispatch (here a `close`) re-tiles
    # the other windows — animation + repaint outlive a second, and the
    # status bar and highlights repaint on our account too. The quiet window
    # after ANY mutating dispatch is the app-response window (0.4 s here),
    # not a fixed second: the re-tile inside it never asks, a change after
    # it (which the old 1 s window would still have swallowed) does.
    from freefall.commands import parse_line

    decider = FakeDecider({"needs_replan": 0.95})
    brain, *_ = make(["done \"x\"\n"], decider=decider, app_response_timeout_s=0.4)
    brain.task = "cierra todas las ventanas"
    cmd = parse_line("click 10 10", width=1280, height=831)

    async def go():
        t = ActionTiming(turn=1, index=1, command=cmd.raw)
        await brain._dispatch(cmd, t, brain.ring.newest())  # sets the window
        watch = asyncio.create_task(brain._replan_watch(request_t=t.dispatched_t))
        await asyncio.sleep(0.05)
        brain.ring.push(Frame(b"\xff\xd8the re-tile", 1280, 831, brain.clock.now()))  # inside
        await asyncio.sleep(0.4)  # past the 0.4 s window: the re-tile stayed
        assert not brain.interrupted.is_set()
        assert not [c for c in decider.calls if "needs_replan" in c["questions"]]
        brain.ring.push(Frame(b"\xff\xd8something unexpected", 1280, 831, brain.clock.now()))  # after
        await asyncio.sleep(0.3)  # the watch polls every 0.1 s: it asks now
        watch.cancel()

    asyncio.run(go())
    asked = [c for c in decider.calls if "needs_replan" in c["questions"]]
    assert len(asked) == 1  # only the change after the window triggered it
    assert brain.interrupted.is_set()


def test_a_read_only_turn_is_never_interrupted():
    # The evidence order: "¿Qué ventanas de Firefox tengo abiertas?" — no
    # mutating line anywhere in the run, and the screen moves under the agent
    # all the same (compositor, other apps). Nothing we did can make the plan
    # stale: the watch never asks, the answer is produced once.
    decider = FakeDecider({"needs_replan": 0.95})
    brain, provider, backend, _ = make(['say "te lo digo"\nwait 700\ndone "ya"\n'],
                                       decider=decider, dry_run=False)

    async def screen_moves():
        for _ in range(6):
            await asyncio.sleep(0.08)
            brain.ring.push(Frame(b"\xff\xd8the screen moves", 1280, 831, brain.clock.now()))

    async def go():
        mover = asyncio.create_task(screen_moves())
        result = await brain.run("¿Qué ventanas de Firefox tengo abiertas?")
        await mover
        return result

    result = asyncio.run(go())
    assert result.status == "done"
    assert not [c for c in decider.calls if "needs_replan" in c["questions"]]
    assert not brain.interrupted.is_set()


def test_the_watch_pauses_while_a_question_is_open_and_rebaselines():
    # Our own question on screen (a confirmation dialog, an `ask`) is OUR
    # dialog and OUR wait: the watch pauses, and when the question closes it
    # re-baselines on the newest frame — the pause itself can never
    # interrupt the turn it belongs to.
    decider = FakeDecider({"needs_replan": 0.95})
    brain, *_ = make(["done \"x\"\n"], decider=decider)
    brain.task = "manda el correo"
    brain._turn_mutated = True
    brain._last_dispatch_t = brain.clock.now() - 100  # far past any window

    async def go():
        watch = asyncio.create_task(brain._replan_watch(request_t=brain.clock.now() - 200))
        await asyncio.sleep(0.05)
        brain._question_open = 1  # the dialog opens
        brain.ring.push(Frame(b"\xff\xd8the dialog", 1280, 831, brain.clock.now()))
        await asyncio.sleep(0.3)
        assert not brain.interrupted.is_set()
        assert not [c for c in decider.calls if "needs_replan" in c["questions"]]
        brain._question_open = 0  # the user answered; the watch resumes
        await asyncio.sleep(0.25)
        # The frames OF the pause were re-baselined away: still silent.
        assert not brain.interrupted.is_set()
        assert not [c for c in decider.calls if "needs_replan" in c["questions"]]
        brain.ring.push(Frame(b"\xff\xd8a real surprise", 1280, 831, brain.clock.now()))
        await asyncio.sleep(0.3)
        watch.cancel()

    asyncio.run(go())
    asked = [c for c in decider.calls if "needs_replan" in c["questions"]]
    assert len(asked) == 1  # only the change after the resume triggered it
    assert brain.interrupted.is_set()


def test_the_watch_pauses_while_the_agent_speaks_and_rebaselines():
    # The say lines are ours too: while the voice runs the watch pauses and
    # re-baselines, so the speech's own repaint (and everything the pause
    # covers) can never interrupt. After the voice ends, a new change asks.
    decider = FakeDecider({"needs_replan": 0.95})
    brain, *_ = make(["done \"x\"\n"], decider=decider)
    brain.task = "di hola"
    brain._turn_mutated = True
    brain._last_dispatch_t = brain.clock.now() - 100

    async def go():
        watch = asyncio.create_task(brain._replan_watch(request_t=brain.clock.now() - 200))
        await asyncio.sleep(0.05)
        brain._speech = asyncio.create_task(asyncio.sleep(30))  # the voice runs
        assert brain.speaking
        brain.ring.push(Frame(b"\xff\xd8the speech repaint", 1280, 831, brain.clock.now()))
        await asyncio.sleep(0.3)
        assert not brain.interrupted.is_set()
        brain._speech.cancel()
        await asyncio.gather(brain._speech, return_exceptions=True)
        await asyncio.sleep(0.2)
        # Re-baselined on the newest frame: the pause left nothing to judge.
        assert not brain.interrupted.is_set()
        assert not [c for c in decider.calls if "needs_replan" in c["questions"]]
        brain.ring.push(Frame(b"\xff\xd8a real surprise", 1280, 831, brain.clock.now()))
        await asyncio.sleep(0.3)
        watch.cancel()

    asyncio.run(go())
    asked = [c for c in decider.calls if "needs_replan" in c["questions"]]
    assert len(asked) == 1
    assert brain.interrupted.is_set()


def test_the_questions_keep_their_open_counter_for_the_watch():
    # The hooks: `ask` and `clarify` hold the question open (the watch
    # pauses) exactly while the user answers, and close it after —
    # however the answer comes back.
    from freefall.commands import parse_line

    brain, provider, backend, _ = make(["done \"x\"\n"], dry_run=False)
    seen: list[int] = []

    async def fake_confirm(cmd, verdict):
        seen.append(brain._question_open)
        return False

    brain.gate.confirm = fake_confirm
    asyncio.run(brain._ask(parse_line('ask "¿lo mando?"', width=1280, height=831)))
    assert seen == [1]  # open while the user answered
    assert brain._question_open == 0  # and closed after

    seen.clear()

    async def fake_ask_text(question):
        seen.append(brain._question_open)
        return "firefox"

    brain.ask_text = fake_ask_text
    asyncio.run(brain._clarify(parse_line('clarify "furefox"', width=1280, height=831)))
    assert seen == [1]
    assert brain._question_open == 0


def test_replan_watch_false_never_starts_the_watch():
    # Hands-free (freefall listen): the user never touches mouse or keyboard,
    # so the screen moves on the agent's own account far more often than the
    # plan goes stale. With replan_watch False (the listen default, config
    # key listen_replan_watch) the watch never starts at all; the default
    # (run) still starts it and still asks on a genuine surprise.
    result, started, asked = _run_with_watch(False)
    assert started == []  # the watch never started
    assert not asked
    assert result.status == "done"
    result, started, asked = _run_with_watch(True)
    assert started  # the default starts the watch
    assert asked  # and it still asks on a genuine surprise


def test_an_empty_turn_after_needs_replan_does_not_spend_the_repeat_budget(monkeypatch):
    # The storm end to end: the agent presses a launch combo, the app starts
    # appearing, and the replan watch interrupts the turn (needs_replan).
    # The next turn is EMPTY — zero commands, the agent just re-checks the
    # screen — and the turn after that re-issues the same launch. The repeat
    # cap counts dispatched actions, not turns: the re-issue is the second
    # attempt and goes down (the cap is 4), the empty turn spent nothing.
    import freefall.brain.loop as loop

    monkeypatch.setattr(loop, "_is_launch_combo", lambda keys: True)
    scripts = ["press super+shift+b\nwait 600\n", "", 'press super+shift+b\ndone "browser is up"\n']
    brain, provider, backend, _ = make(scripts, max_turns=3, dry_run=False,
                                       app_response_timeout_s=0.01, app_launch_timeout_s=0.4,
                                       early_done_threshold=None)

    async def press_seen():
        for _ in range(400):
            await asyncio.sleep(0.01)
            if any(e.kind == "key_down" for e in backend.posted):
                return True
        return False

    async def needs_replan_storm(request_t):
        # The watch as it fires in the storm: the launch is under way and
        # the app's own startup changes the screen — the watch calls it a
        # stale plan and interrupts the turn. (The mechanism under test is
        # what the interrupt costs the repeat budget, not how it triggers.)
        await press_seen()
        await asyncio.sleep(0.05)
        brain.interrupt("needs_replan")

    async def app_appears():
        # The launched app's window shows up while the launch watcher still
        # waits (0.4 s): the reaction is recorded, so the press never
        # becomes a no-effect memory.
        await press_seen()
        await asyncio.sleep(0.15)
        brain.ring.push(Frame(b"\xff\xd8browser window", 1280, 831, brain.clock.now()))

    async def go():
        brain._replan_watch = needs_replan_storm
        pusher = asyncio.create_task(app_appears())
        result = await brain.run("open the browser")
        await pusher
        return result

    result = asyncio.run(go())
    assert result.status == "done"
    assert len(provider.calls) == 3  # turn 1: the press; turn 2: empty; turn 3: re-issue + done
    # Both presses went down: the re-issue after the empty turn was not held.
    assert sum(1 for e in backend.posted if e.kind == "key_down" and e.key == "b") == 2
    assert brain._repeat_streak == 2  # the empty turn spent nothing of the cap
    assert not any("held" in c for c in brain.confirmed)


def test_a_launch_pressed_twice_with_nothing_on_screen_is_held(monkeypatch):
    # The wait semantics, end to end: super+shift+b is pressed and the
    # screen shows NOTHING for the whole launch wait (0.3 s) — the app never
    # appeared. The next turn presses it again: the no-effect guard holds
    # the repeat (wait for the first press, do not pile a second window).
    import freefall.brain.loop as loop

    monkeypatch.setattr(loop, "_is_launch_combo", lambda keys: True)
    scripts = ["press super+shift+b\n", 'press super+shift+b\ndone "x"\n']
    brain, provider, backend, _ = make(scripts, max_turns=2, dry_run=False,
                                       app_response_timeout_s=0.01, app_launch_timeout_s=0.3,
                                       early_done_threshold=None)
    result = asyncio.run(brain.run("open the browser"))
    assert result.status == "done"  # the held line feeds back; the done still runs
    # The first press went down; the repeat never reached the machine.
    assert sum(1 for e in backend.posted if e.kind == "key_down" and e.key == "b") == 1
    assert any("no visible effect" in c for c in brain.confirmed)
    assert any("no visible effect" in f for f in brain.feedback)


# --------------------------------------------------------------- expect/effect (TAREA 1)
#
# The planner declares what its mutating actions should make visible with an
# `expect "..."` line. The loop then checks that claim two ways: as information
# at the start of the next turn (live only), and as a gate on a done that the
# same turn wrote. These tests drive both with the scripted FakeDecider.

def test_expect_is_not_an_action_and_survives_dry_run():
    # `expect` mutates nothing and is allowed in dry-run: it is a claim about
    # the turn's actions, not a command to the machine. The gate does not risk
    # check it (it is not a CHECK_VERB) and the executor posts nothing for it.
    from freefall.commands import MUTATING, parse_line

    cmd = parse_line('expect "a terminal window is open and focused"')
    assert cmd.verb == "expect" and cmd.args["text"] == "a terminal window is open and focused"
    assert "expect" not in MUTATING
    # Dry-run accepts it and the run still completes.
    brain, provider, backend, _ = make(['expect "the button turns blue"\n', 'done "x"\n'])
    result = asyncio.run(brain.run("t"))
    assert result.status == "done"
    # It is never an OS action: the dry-run backend posted no mouse/key events.
    assert not any(e.kind in ("mouse_down", "key_down", "unicode") for e in backend.posted)


def test_expect_feedback_observed_and_not_observed_next_turn():
    # Live mode only: the start of the turn after an `expect` asks the decider
    # whether the effect is on the current capture and reports it as info. The
    # verdict travels in the next turn's context (feedback is consumed there).
    scripts = ['click 10 10\nexpect "the button is highlighted"\n', 'done "x"\n']

    decider = FakeDecider({"risk": 0, "step_done": 0.9, "effect": 0.9})
    brain, provider, backend, _ = make(scripts, decider=decider, early_done_threshold=None)
    brain.cfg.dry_run = False
    asyncio.run(brain.run("t"))
    ctx2 = provider.calls[1]["messages"][1].content
    assert 'Expected effect "the button is highlighted": observed (p=0.90)' in ctx2

    decider = FakeDecider({"risk": 0, "step_done": 0.9, "effect": 0.1})
    brain, provider, backend, _ = make(scripts, decider=decider, early_done_threshold=None)
    brain.cfg.dry_run = False
    asyncio.run(brain.run("t"))
    ctx2 = provider.calls[1]["messages"][1].content
    assert (
        'Expected effect "the button is highlighted": NOT observed (p=0.10): look again before going on'
        in ctx2
    )


def test_done_rejected_by_low_stop_even_when_the_effect_is_observed():
    # stop below the threshold fails the done even though the effect is visible;
    # the rejection names the check that failed.
    scripts = ['click 10 10\nexpect "the button is highlighted"\ndone "x"\n']
    decider = FakeDecider({"risk": 0, "step_done": 0.1, "effect": 0.9})
    brain, provider, backend, _ = make(scripts, decider=decider, max_turns=1, early_done_threshold=None)
    brain.cfg.dry_run = False
    result = asyncio.run(brain.run("t"))
    assert result.status == "unverified"
    assert "step_done p=0.10" in result.error
    assert "effect p=" not in result.error  # only the stop check failed


def test_done_rejected_by_low_effect_even_when_the_task_is_complete():
    # The whole task looks finished but the expected effect is not visible: the
    # done is refused and the rejection names the effect check.
    scripts = ['click 10 10\nexpect "the button is highlighted"\ndone "x"\n']
    decider = FakeDecider({"risk": 0, "step_done": 0.9, "effect": 0.1})
    brain, provider, backend, _ = make(scripts, decider=decider, max_turns=1, early_done_threshold=None)
    brain.cfg.dry_run = False
    result = asyncio.run(brain.run("t"))
    assert result.status == "unverified"
    assert "effect p=0.10" in result.error
    assert "step_done p=" not in result.error  # only the effect check failed


def test_done_without_expect_is_verified_by_stop_alone():
    # No expect line: step_done alone decides, exactly as before this feature.
    scripts = ['click 10 10\ndone "x"\n']
    decider = FakeDecider({"risk": 0, "step_done": 0.9})
    brain, provider, backend, _ = make(scripts, decider=decider, early_done_threshold=None)
    brain.cfg.dry_run = False
    result = asyncio.run(brain.run("t"))
    assert result.status == "done" and result.summary == "x"
    # The effect question still travels with step_done in one call (asked about
    # the done summary), but with no expect there is nothing to enforce and no
    # next-turn check ever runs.
    done_calls = [c for c in decider.calls if "step_done" in c["questions"] and "effect" in c["questions"]]
    assert done_calls, "done verification must ask step_done and effect in ONE call"
    assert not any("Expected effect" in c["messages"][1].content for c in provider.calls), (
        "no expect line: no effect feedback may reach the planner"
    )


def test_prompt_tells_the_planner_to_write_expect_after_acting():
    # The planner is instructed to declare the observable effect of its
    # screen-changing commands, and that a done without it is rejected.
    from freefall.brain.prompt import system_prompt

    text = system_prompt()
    assert 'expect "observable effect"' in text
    assert "never write done after actions you did not describe with expect" in text


# ------------------------------------------------------------ smart wait (live) and clarify caps


def test_live_wait_ends_when_the_screen_settles():
    # The live win: `wait 3000` with a change at 0.3 s and a quiet screen
    # after ends at ~0.8 s (0.3 + the settle window), not at the full 3 s.
    from freefall.commands import parse_line

    brain, _, _, _ = make(['done "ok"\n'], dry_run=False, early_done_threshold=None)
    events = []
    brain._log = lambda type_, **fields: events.append((type_, fields))
    cmd = parse_line("wait 3000", width=1280, height=831)

    async def go():
        timing = ActionTiming(turn=1, index=1, command="wait 3000")

        async def change_at_03():
            await asyncio.sleep(0.3)
            brain.ring.push(Frame(b"\xff\xd8app", 1280, 831, brain.clock.now()))

        pusher = asyncio.create_task(change_at_03())
        start = brain.clock.now()
        await brain._dispatch(cmd, timing, brain.ring.newest())
        elapsed = brain.clock.now() - start
        await pusher
        return timing, elapsed

    timing, elapsed = asyncio.run(go())
    assert 0.7 <= elapsed <= 1.2  # 0.3 change + 0.5 settle, nowhere near 3 s
    assert timing.extra["wait_reason"] == "settled"
    assert timing.extra["wait_ms"] == pytest.approx(elapsed * 1000, abs=60)
    assert any(t == "wait" and f["reason"] == "settled" and f["ms_requested"] == 3000
               and f["ms_actual"] == timing.extra["wait_ms"] for t, f in events)


def test_live_wait_without_any_change_runs_the_full_ms():
    # No change at all: the app may just be slow, so the wait is NOT cut
    # short — it runs the requested MS and reports "timeout".
    from freefall.commands import parse_line

    brain, _, _, _ = make(['done "ok"\n'], dry_run=False, early_done_threshold=None)
    events = []
    brain._log = lambda type_, **fields: events.append((type_, fields))
    cmd = parse_line("wait 1000", width=1280, height=831)

    async def go():
        timing = ActionTiming(turn=1, index=1, command="wait 1000")
        start = brain.clock.now()
        await brain._dispatch(cmd, timing, brain.ring.newest())
        return timing, brain.clock.now() - start

    timing, elapsed = asyncio.run(go())
    assert 0.95 <= elapsed <= 1.3
    assert timing.extra["wait_reason"] == "timeout"
    assert any(t == "wait" and f["reason"] == "timeout" and f["ms_requested"] == 1000 for t, f in events)


def test_live_wait_is_cut_by_the_brake():
    # Esc x2 (kill switch) during a long wait ends it at once.
    from freefall.commands import parse_line

    brain, _, _, _ = make(['done "ok"\n'], dry_run=False, early_done_threshold=None)
    events = []
    brain._log = lambda type_, **fields: events.append((type_, fields))
    cmd = parse_line("wait 5000", width=1280, height=831)

    async def go():
        timing = ActionTiming(turn=1, index=1, command="wait 5000")

        async def brake():
            await asyncio.sleep(0.2)
            brain.killswitch.trigger("test")

        killer = asyncio.create_task(brake())
        start = brain.clock.now()
        await brain._dispatch(cmd, timing, brain.ring.newest())
        elapsed = brain.clock.now() - start
        await killer
        return timing, elapsed

    timing, elapsed = asyncio.run(go())
    assert elapsed < 1.0  # cut near 0.2 s, never the full 5 s
    assert timing.extra["wait_reason"] == "stopped"
    assert any(t == "wait" and f["reason"] == "stopped" for t, f in events)


def test_dry_run_wait_still_goes_to_the_executor():
    # Dry run is untouched: the line goes to the executor like before (it
    # sleeps the MS itself), the brain never smart-waits there.
    from freefall.commands import parse_line

    brain, _, backend, _ = make(['done "ok"\n'])
    brain.task = "t"  # run() would set it; the dry-run path reaches the gate, which reads it
    cmd = parse_line("wait 300", width=1280, height=831)

    async def go():
        timing = ActionTiming(turn=1, index=1, command="wait 300")
        start = brain.clock.now()
        await brain._dispatch(cmd, timing, brain.ring.newest())
        return timing, brain.clock.now() - start

    timing, elapsed = asyncio.run(go())
    assert timing.extra.get("verdict") == "allow"  # gate and executor ran as before
    assert elapsed >= 0.25  # the executor slept the requested MS
    assert "wait_ms" not in timing.extra  # the smart wait never ran


def test_clarify_after_an_action_is_refused():
    # The live failure: the model clicked first and then used clarify
    # "Downloads" (a word it understood perfectly), and the text window
    # waited two minutes for nobody. The old word-of-the-request check did
    # not catch it — "Downloads" WAS a word of the request — so the rule is
    # positional instead: clarify is only allowed before the run's first
    # mutating action. The turn-1 click flips that window closed, and the
    # turn-2 clarify is refused without ask_text ever being called.
    brain, provider, _, _ = make(['click 10 10\nclarify "Downloads"\n', 'done "ok"\n'],
                                 max_turns=2, dry_run=False, early_done_threshold=None,
                                 app_response_timeout_s=0.01)
    asked = []

    async def ask_text(q):
        asked.append(q)
        return "whatever"

    brain.ask_text = ask_text
    events = []
    brain._log = lambda type_, **fields: events.append((type_, fields))
    asyncio.run(brain.run("entra en la carpeta Downloads"))
    assert asked == []
    # The refusal reaches the model as next-turn feedback (the loop clears
    # brain.feedback once it is folded into the context).
    assert "clarify is only for a misheard word, before acting" in provider.calls[1]["messages"][1].content
    refusals = [f for t, f in events if t == "clarify_refused"]
    assert len(refusals) == 1 and refusals[0]["reason"] == "after acting"


def test_only_one_clarify_per_run():
    # The first clarify is asked (no action has run yet, so the window is
    # still open); the second is refused with feedback and log, ask_text
    # called exactly once.
    brain, provider, _, _ = make(['clarify "I heard \'el polis\'?"\n', 'clarify "Downloads"\n', 'done "ok"\n'],
                                 max_turns=3, dry_run=False, early_done_threshold=None)
    asked = []

    async def ask_text(q):
        asked.append(q)
        return "Hermes"

    brain.ask_text = ask_text
    events = []
    brain._log = lambda type_, **fields: events.append((type_, fields))
    asyncio.run(brain.run("Cierra la terminal donde corre el polis"))
    assert asked == ["I heard 'el polis'?"]
    refusals = [f for t, f in events if t == "clarify_refused"]
    assert len(refusals) == 1 and refusals[0]["reason"] == "already used"
    assert "already used" in provider.calls[2]["messages"][1].content
