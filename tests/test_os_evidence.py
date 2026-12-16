"""OS evidence for the expected-effect check (TAREA 3).

The loop records a cheap OS "before" (focus, window list, last action's
point) when a live turn acted, and builds evidence text from it when the next
turn checks the `expect` claim: a clear positive (a window the expect text
names appeared or gained focus) is granted without the model; anything else
travels with the question so the decider judges with context — and OS
evidence never concludes "not observed" on its own. No real desktop here:
the loop-level helpers are monkeypatched (tests/conftest.py already keeps
the suite away from hyprctl by default)."""
import asyncio
from io import BytesIO

from PIL import Image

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


def jpeg(w=1280, h=831, color="black"):
    b = BytesIO()
    Image.new("RGB", (w, h), color).save(b, "JPEG")
    return b.getvalue()


def make(script, decider=None, **cfg):
    clock = SessionClock()
    ring = FrameRing()
    ring.push(Frame(jpeg(), 1280, 831, clock.now(), display=DISPLAY))
    backend = DryRunBackend()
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
        config=BrainConfig(**{"max_turns": 3, **cfg}),
        printer=lambda msg: None,
    )
    return brain, provider, backend, decider


def spy_effects(decider):
    """Record the instructions of every `effect` question the decider sees."""
    asked: list[str] = []
    real = decider.decide

    async def spy(questions, **kw):
        asked.extend(q.instructions for q in questions if q.name == "effect")
        return await real(questions, **kw)

    decider.decide = spy
    return asked


# ------------------------------------------------------- the clear positive


def test_a_new_terminal_window_grants_the_effect_without_the_decider(monkeypatch):
    # The deterministic shortcut end to end: the acting turn ends with one
    # window in the list, the next turn's check sees a NEW foot window and
    # the expect names "terminal" — the effect is observed without a single
    # effect question about it reaching the decider (source "os").
    import freefall.brain.loop as loop

    before = [{"address": "0xaaa", "class": "foot", "title": "before"}]
    after = before + [{"address": "0xbbb", "class": "foot", "title": "~/proj"}]
    snaps = {"n": 0}

    async def windows():
        snaps["n"] += 1
        return before if snaps["n"] == 1 else after

    async def focus():
        return 'foot "before"'  # the same window keeps the focus: no focus gain

    monkeypatch.setattr(loop, "_window_snapshot", windows)
    monkeypatch.setattr(loop, "_focused_window", focus)

    decider = FakeDecider({"risk": 0, "step_done": 0.9})
    asked = spy_effects(decider)
    events = []
    scripts = ['click 10 10\nexpect "a terminal is open"\n', 'done "x"\n']
    brain, provider, backend, _ = make(scripts, decider=decider, dry_run=False,
                                       early_done_threshold=None, app_response_timeout_s=0.01)
    brain._log = lambda type_, **fields: events.append((type_, fields))
    result = asyncio.run(brain.run("open a terminal"))

    assert result.status == "done" and result.turns == 2
    ctx2 = provider.calls[1]["messages"][1].content
    assert 'Expected effect "a terminal is open": observed (OS positive' in ctx2
    assert any(t == "effect_check" and f.get("source") == "os" for t, f in events)
    # The expect's effect was never asked; the done summary's effect still is.
    assert not any("a terminal is open" in t for t in asked)


def test_a_window_that_gained_focus_grants_the_effect(monkeypatch):
    # No new window, but the keyboard focus moved from firefox to a foot
    # window (present in both snapshots) and the expect names "terminal":
    # the window that gained the focus counts, too.
    import freefall.brain.loop as loop

    wins = [{"address": "0xaaa", "class": "firefox", "title": "Docs"},
            {"address": "0xbbb", "class": "foot", "title": "~/proj"}]
    focuses = {"n": 0}

    async def snapshot():
        return wins

    async def focus():
        focuses["n"] += 1
        # The snapshot at the end of turn 1 (call 2) still sees firefox in
        # focus; from the next turn's check on, foot holds the focus.
        return 'firefox "Docs"' if focuses["n"] <= 2 else 'foot "~/proj"'

    monkeypatch.setattr(loop, "_window_snapshot", snapshot)
    monkeypatch.setattr(loop, "_focused_window", focus)

    decider = FakeDecider({"risk": 0, "step_done": 0.9})
    asked = spy_effects(decider)
    scripts = ['click 10 10\nexpect "a terminal is open"\n', 'done "x"\n']
    brain, provider, _, _ = make(scripts, decider=decider, dry_run=False,
                                 early_done_threshold=None, app_response_timeout_s=0.01)
    result = asyncio.run(brain.run("open a terminal"))

    assert result.status == "done"
    ctx2 = provider.calls[1]["messages"][1].content
    assert 'Expected effect "a terminal is open": observed (OS positive' in ctx2
    assert not any("a terminal is open" in t for t in asked)


def test_done_grants_the_effect_from_os_and_still_verifies_the_stop(monkeypatch):
    # The done turn claimed its effect with `expect` and a matching window
    # appeared: the effect is granted (source "os", no effect question at
    # all) while step_done still travels in the one verification call.
    import freefall.brain.loop as loop

    before = [{"address": "0xaaa", "class": "foot", "title": "before"}]
    after = before + [{"address": "0xbbb", "class": "foot", "title": "~/proj"}]
    snaps = {"n": 0}

    async def windows():
        snaps["n"] += 1
        return before if snaps["n"] == 1 else after

    async def focus():
        return 'foot "before"'

    monkeypatch.setattr(loop, "_window_snapshot", windows)
    monkeypatch.setattr(loop, "_focused_window", focus)

    decider = FakeDecider({"risk": 0, "step_done": 0.9})
    asked = spy_effects(decider)
    events = []
    brain, provider, backend, _ = make(['click 10 10\nexpect "a terminal is open"\ndone "x"\n'],
                                       decider=decider, dry_run=False, early_done_threshold=None,
                                       app_response_timeout_s=0.01)
    brain._log = lambda type_, **fields: events.append((type_, fields))
    result = asyncio.run(brain.run("open a terminal"))

    assert result.status == "done" and result.turns == 1
    # No effect question was ever asked: the OS granted it.
    assert not any("effect" in c["questions"] for c in decider.calls)
    assert asked == []
    assert any("step_done" in c["questions"] for c in decider.calls)
    assert any(t == "effect_check" and f.get("source") == "os" for t, f in events)


# ------------------------------------------------- no shortcut, evidence only


def test_expect_without_a_match_asks_the_decider_with_the_evidence(monkeypatch):
    # The expect names no app family the OS could confirm: the decider is
    # asked, and its question text carries the OS evidence.
    import freefall.brain.loop as loop

    before = [{"address": "0xaaa", "class": "foot", "title": "before"}]
    after = before + [{"address": "0xbbb", "class": "firefox", "title": "Docs"}]
    snaps = {"n": 0}

    async def windows():
        snaps["n"] += 1
        return before if snaps["n"] == 1 else after

    async def focus():
        return 'foot "before"'

    monkeypatch.setattr(loop, "_window_snapshot", windows)
    monkeypatch.setattr(loop, "_focused_window", focus)

    decider = FakeDecider({"risk": 0, "step_done": 0.9, "effect": 0.9})
    scripts = ['click 10 10\nexpect "the button turns blue"\n', 'done "x"\n']
    brain, provider, backend, _ = make(scripts, decider=decider, dry_run=False,
                                       early_done_threshold=None, app_response_timeout_s=0.01)
    result = asyncio.run(brain.run("click the button"))

    assert result.status == "done"
    ctx2 = provider.calls[1]["messages"][1].content
    assert 'Expected effect "the button turns blue": observed (p=0.90)' in ctx2
    effect_calls = [c for c in decider.calls if "effect" in c["questions"]]
    assert effect_calls, "the decider must judge the effect when the OS has no clear positive"
    assert any("OS evidence" in c["text"] and "focus unchanged" in c["text"]
               and "new windows: firefox" in c["text"] for c in effect_calls)


def test_unchanged_region_and_no_new_windows_still_ask_the_decider(monkeypatch):
    # No new window, no focus gain, and the crop around the last point did
    # not change: the local evidence says nothing conclusive, so the decider
    # is still the one who judges — a positive verdict from it is NOT
    # overridden by a local "not observed".
    import freefall.brain.loop as loop

    wins = [{"address": "0xaaa", "class": "foot", "title": "before"}]

    async def windows():
        return wins  # the same window in both snapshots: nothing new

    async def focus():
        return 'foot "before"'  # the same window keeps the focus

    monkeypatch.setattr(loop, "_window_snapshot", windows)
    monkeypatch.setattr(loop, "_focused_window", focus)

    decider = FakeDecider({"risk": 0, "step_done": 0.9, "effect": 0.9})
    scripts = ['click 10 10\nexpect "a terminal is open"\n', 'done "x"\n']
    brain, provider, backend, _ = make(scripts, decider=decider, dry_run=False,
                                       early_done_threshold=None, app_response_timeout_s=0.01)
    result = asyncio.run(brain.run("open a terminal"))

    assert result.status == "done"
    ctx2 = provider.calls[1]["messages"][1].content
    # The foot window existed before and never gained the focus, so no local
    # positive fires even though the expect names "terminal"...
    assert "OS positive" not in ctx2
    # ...and the decider is asked with the evidence: nothing new, region
    # unchanged. Its verdict (observed here) stands.
    assert 'Expected effect "a terminal is open": observed (p=0.90)' in ctx2
    effect_calls = [c for c in decider.calls if "effect" in c["questions"]]
    assert any("new windows: none" in c["text"] and "unchanged" in c["text"] for c in effect_calls)


# --------------------------------------------- dry run and no Hyprland stay


def test_dry_run_records_no_os_evidence(monkeypatch):
    # Dry run never asks the OS and never builds evidence: the "before" is
    # not recorded and no evidence text reaches anyone.
    import freefall.brain.loop as loop

    asked = []

    async def windows():
        asked.append("snapshot")
        return []

    monkeypatch.setattr(loop, "_window_snapshot", windows)
    decider = FakeDecider({"risk": 0, "step_done": 0.9})
    scripts = ['click 10 10\nexpect "a terminal is open"\n', 'done "x"\n']
    brain, provider, backend, _ = make(scripts, decider=decider)  # dry run
    result = asyncio.run(brain.run("open a terminal"))

    assert result.status == "done"
    assert brain._os_before is None
    assert asked == []  # the OS was never queried
    assert not any("OS evidence" in c["messages"][1].content for c in provider.calls)


def test_without_hyprland_the_effect_check_falls_back_to_the_decider(monkeypatch):
    # Live, but the OS answers nothing (focus and snapshot unknown): no
    # snapshot is kept and the effect question travels exactly as before.
    import freefall.brain.loop as loop

    async def no_snapshot():
        return None

    async def unknown_focus():
        return None

    monkeypatch.setattr(loop, "_window_snapshot", no_snapshot)
    monkeypatch.setattr(loop, "_focused_window", unknown_focus)
    decider = FakeDecider({"risk": 0, "step_done": 0.9, "effect": 0.9})
    scripts = ['click 10 10\nexpect "a terminal is open"\n', 'done "x"\n']
    brain, provider, backend, _ = make(scripts, decider=decider, dry_run=False,
                                       early_done_threshold=None, app_response_timeout_s=0.01)
    asyncio.run(brain.run("open a terminal"))

    assert brain._os_before is None
    effect_calls = [c for c in decider.calls if "effect" in c["questions"]]
    assert effect_calls and all("OS evidence" not in c["text"] for c in effect_calls)
    ctx2 = provider.calls[1]["messages"][1].content
    assert 'Expected effect "a terminal is open": observed (p=0.90)' in ctx2


# ------------------------------------------------------------------- helpers


def test_norm_and_expect_families():
    from freefall.brain.loop import _expect_families, _norm

    assert _norm("Navegador") == "navegador"
    assert _norm("TERMINAL") == "terminal"
    assert _norm("Consola con ñ") == "consola con n"
    assert [w for w, _ in _expect_families("abre una terminal")] == ["terminal"]
    assert [w for w, _ in _expect_families("the browser is open")] == ["browser"]
    assert [w for w, _ in _expect_families("firefox shows the page")] == ["firefox"]
    # Two families claimed: a positive needs both to match.
    assert [w for w, _ in _expect_families("a terminal and a browser are open")] == \
        ["terminal", "browser"]
    # Word boundaries and no claim: these name no family.
    assert _expect_families("the button turns blue") == []
    assert _expect_families("the browsers list") == []


def test_region_mean_diff_sees_real_changes_and_not_noise():
    from freefall.brain.loop import REGION_DIFF_THRESHOLD, _region_mean_diff

    black = Frame(jpeg(240, 240, "black"), 240, 240, 0.0)
    same = Frame(jpeg(240, 240, "black"), 240, 240, 1.0)
    white_block = BytesIO()
    img = Image.new("RGB", (240, 240), "black")
    img.paste("white", (90, 90, 150, 150))  # inside the region around (120, 120)
    img.save(white_block, "JPEG")
    changed = Frame(white_block.getvalue(), 240, 240, 2.0)

    assert _region_mean_diff(black, same, 120, 120) == 0.0
    assert _region_mean_diff(black, changed, 120, 120) > REGION_DIFF_THRESHOLD  # a real change
    # Undecodable images and different sizes are "unknown", never a verdict.
    junk = Frame(b"\xff\xd8notjpeg", 240, 240, 3.0)
    assert _region_mean_diff(junk, same, 120, 120) is None
    assert _region_mean_diff(black, Frame(jpeg(100, 100), 100, 100, 3.0), 50, 50) is None


def test_the_region_helper_is_the_one_the_confirm_recheck_uses():
    # One shared helper: the confirm re-check and the OS evidence judge the
    # same pixels the same way (the gate's action_point maps a verb to the
    # point both center on — tested in test_confirm_dialog.py).
    from freefall.brain.loop import _region_mean_diff
    from freefall.safety.gate import action_point
    from freefall.commands import parse_line

    assert action_point(parse_line("click 10 10", width=1280, height=831)) == (10, 10)
    base = Frame(jpeg(240, 240, "black"), 240, 240, 0.0)
    moved = Frame(jpeg(240, 240, "white"), 240, 240, 1.0)
    x, y = action_point(parse_line("click 10 10", width=1280, height=831))
    assert _region_mean_diff(base, moved, x, y) > 0.0
