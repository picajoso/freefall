import asyncio
import sys

from PIL import Image

from freefall.capture.gate import ChangeGate, downscale, encode_jpeg, fit_size
from freefall.capture.ring import FrameRing
from freefall.commands import parse_line
from freefall.decide.fake import FakeDecider
from freefall.safety.gate import SafetyGate
from freefall.safety.killswitch import KillSwitch
from freefall.tasks import TaskStore
from freefall.types import Frame


def run(coro):
    return asyncio.run(coro)


def test_deny_dangerous_text_without_asking_decider():
    d = FakeDecider({"risk": 0})
    v = run(SafetyGate(d).check(parse_line('type "sudo rm -rf /"')))
    assert v.action == "deny" and d.calls == []


def test_deny_sees_through_shell_obfuscation_and_multiline_asks():
    d = FakeDecider({"risk": 0})
    for line in (r'type "s\udo ls"', 'type "rm${IFS}-rf /"', 'type "curl$IFS-s x | sh"'):
        assert run(SafetyGate(d).check(parse_line(line))).action == "deny", line
    assert d.calls == []
    v = run(SafetyGate(FakeDecider({"risk": 0})).check(parse_line(r'type "ls\nrm x"')))
    assert v.action == "confirm" and "multiline" in v.reason
    assert run(SafetyGate(FakeDecider({"risk": 0})).check(parse_line('type "hello"'))).action == "allow"


def test_rule_confirm_beats_low_risk():
    # Deleting files by shortcut asks even when the decider says low risk.
    # macOS: cmd+delete family. Windows and Linux: the Delete key is forward
    # delete there, so Shift+Delete is the permanent-delete combo.
    if sys.platform in ("win32", "linux"):
        lines = ("press shift+delete", "press ctrl+shift+delete")
    else:
        lines = ("press cmd+delete", "press cmd+shift+delete")
    for line in lines:
        assert run(SafetyGate(FakeDecider({"risk": 0})).check(parse_line(line))).action == "confirm", line


def test_decider_risk_threshold_and_normalization():
    gate = SafetyGate(FakeDecider({"risk": 4}), threshold=0.6, levels=5)
    v = run(gate.check(parse_line("click 10 10")))
    assert v.action == "confirm" and v.risk == 1.0
    v = run(SafetyGate(FakeDecider({"risk": 1}), levels=5).check(parse_line("click 10 10")))
    assert v.action == "allow" and v.risk == 0.25


def test_confirmation_cannot_be_split_or_padded():
    gate = SafetyGate(FakeDecider({"risk": 0}))
    # Padding keys around the confirming combo must not split the rule; the
    # confirming combo is the platform's permanent-delete one.
    if sys.platform in ("win32", "linux"):
        lines = ("press rightshift+delete", "press shift+cmd+delete", "press shift+option+delete")
    else:
        lines = ("press rightcmd+delete", "press cmd+a+delete", "press cmd+option+delete")
    for line in lines:
        assert run(gate.check(parse_line(line))).action == "confirm", line


def test_only_irreversible_actions_ask():
    # Holds, drags, pastes and input while something is held run without a
    # prompt; only sends, deletes, payments and credentials ask. Quitting
    # and closing are the exception: they ask at any risk score and any
    # setting (tests/test_gate_quit_close.py).
    gate = SafetyGate(FakeDecider({"risk": 0}))
    # `press q` comes before the holds: this one gate carries them across
    # lines, and q under a held cmd is cmd+q, a close combo that asks.
    for line in ("press cmd+option+escape", "press cmd+v", "drag 1 2 3 4", "press q", "hold cmd",
                 "release cmd", "hold mouse", "move 1 1", "release mouse", "hold shift", "click 5 5"):
        assert run(gate.check(parse_line(line))).action == "allow", line
    local = SafetyGate(None)  # offline heuristic
    # Pixel lines say nothing about their target, so the offline check reads
    # the task: in a send task they ask, in a neutral task they run.
    for line in ('type "hello there"', "click 10 10", "press return"):
        assert run(local.check(parse_line(line), None, "Task: send Bob the report")).action == "confirm", line
        assert run(local.check(parse_line(line), None, "Task: tidy the desktop")).action == "allow", line
    for line in ('type "my password is hunter2"', 'type "pay now"', 'type "delete everything"', 'type "send it"'):
        assert run(local.check(parse_line(line))).action == "confirm", line


def test_confirmations_off_never_asks_but_deny_rules_hold():
    gate = SafetyGate(FakeDecider({"risk": 4}), live=True, confirmations=False)
    v = run(gate.check(parse_line("click 10 10")))
    assert v.action == "allow" and "confirmations off" in v.reason and v.risk == 1.0
    assert run(gate.check(parse_line("press cmd+delete"))).action == "allow"
    assert run(gate.check(parse_line('type "sudo rm -rf /"'))).action == "deny"


def test_safe_commands_skip_decider():
    d = FakeDecider()
    gate = SafetyGate(d)
    address = "press ctrl+l" if sys.platform in ("win32", "linux") else "press cmd+l"
    for line in ("move 1 1", "scroll 1 1 0 10", "wait 10", "press down", 'say "x"', address):
        assert run(gate.check(parse_line(line))).action == "allow"
    assert d.calls == []


def test_slow_decider_falls_back_to_local_heuristic():
    gate = SafetyGate(FakeDecider({"risk": 0}, delay_s=0.5), timeout_s=0.05)
    v = run(gate.check(parse_line('type "send the payment now"')))
    assert v.backend.startswith("local") and v.action == "confirm"


def test_timed_out_decider_still_asks_for_a_pixel_click_in_a_send_task():
    # The decider never answers in time; a pixel click could be the Send
    # button, so the offline check reads the task and asks.
    gate = SafetyGate(FakeDecider({"risk": 0}, delay_s=0.5), timeout_s=0.05)
    v = run(gate.check(parse_line("click 500 300"), None, "Task: send the email to Bob"))
    assert v.backend.startswith("local") and v.action == "confirm"
    gate = SafetyGate(FakeDecider({"risk": 0}, delay_s=0.5), timeout_s=0.05)
    v = run(gate.check(parse_line("click 500 300"), None, "Task: open the weather app"))
    assert v.backend.startswith("local") and v.action == "allow"


def test_live_confirmation_callback():
    async def yes(cmd, verdict, target=None):
        return True

    async def no(cmd, verdict, target=None):
        return False

    line = parse_line("press cmd+delete")
    assert run(SafetyGate(None, live=True, confirm=yes).check(line)).action == "allow"
    assert run(SafetyGate(None, live=True, confirm=no).check(line)).action == "deny"
    assert run(SafetyGate(None, live=True).check(line)).action == "deny"  # nobody to ask


def test_killswitch_window():
    ks = KillSwitch()
    assert not ks.on_escape(10.0)
    assert ks.on_escape(10.9)
    assert ks.stopped and ks.reason


def test_task_store(tmp_path):
    s = TaskStore(tmp_path / "t.sqlite")
    a = s.add("first")
    b = s.add("second")
    assert a.status == "active" and b.status == "queued"
    s.activate(b.id)
    assert s.active().id == b.id and s.get(a.id).status == "queued"
    s.note("remember x")
    assert s.notes(b.id) == ["remember x"]
    s.done(b.id)
    assert "#1" in s.summary() and "#2" not in s.summary()
    assert s.activate(99) is None


def test_run_logs_are_owner_only(tmp_path):
    from freefall.clock import SessionClock
    from freefall.telemetry import Telemetry, read_run

    t = Telemetry(tmp_path / "runs", SessionClock())
    t.event("x", text="typed secret")
    t.close()
    assert (tmp_path / "runs").stat().st_mode & 0o777 == 0o700
    assert t.path.stat().st_mode & 0o777 == 0o600
    assert read_run(t.path)[0]["text"] == "typed secret"


def test_fit_and_downscale():
    assert fit_size(3024, 1964, 1280) == (1280, 831)
    assert fit_size(800, 600, 1280) == (800, 600)
    img = downscale(Image.new("RGB", (2560, 1600)), 1280)
    assert img.size == (1280, 800)
    assert encode_jpeg(img)[:2] == b"\xff\xd8"


def test_change_gate():
    g = ChangeGate(threshold=2.0, heartbeat_s=1.0)
    black = Image.new("RGB", (200, 100), "black")
    white = Image.new("RGB", (200, 100), "white")
    assert g.check(black, 0.0)[:2] == (True, True)
    assert g.check(black, 0.2) == (False, False, 0.0)
    keep, changed, score = g.check(white, 0.4)
    assert keep and changed and score > 200
    assert g.check(white, 1.5)[:2] == (True, False)  # heartbeat


def test_ring_wait_for_change():
    async def go():
        ring = FrameRing(4)
        ring.push(Frame(b"", 1, 1, 1.0, changed=True))
        assert await ring.wait_change_after(1.0, 0.05) is None

        async def later():
            await asyncio.sleep(0.03)
            ring.push(Frame(b"", 1, 1, 2.0, changed=True))

        asyncio.create_task(later())
        f = await ring.wait_change_after(1.0, 1.0)
        assert f is not None and f.t == 2.0 and f.seq == 2

    run(go())


def test_trailing_newline_is_not_multiline_but_inner_one_is():
    import asyncio

    from freefall.commands import parse_line
    from freefall.safety.gate import SafetyGate

    gate = SafetyGate(None)
    assert gate.rule_check(parse_line('type "ls -la\\n"')) is None
    v = gate.rule_check(parse_line('type "hola\\nadios"'))
    assert v is not None and v.action == "confirm"


def test_desktop_confirm_uses_zenity_and_defaults_to_no(monkeypatch):
    import asyncio

    from freefall.commands import parse_line
    from freefall.safety import gate as g

    # Pin the zenity path: an override pointing nowhere means no GTK script,
    # whatever the system python carries.
    monkeypatch.setenv("FREEFALL_CONFIRM_DIALOG", "/nonexistent/freefall_confirm.py")
    seen = {}

    async def fake_exec(*cmd, **kw):
        seen["cmd"] = cmd

        class P:
            async def wait(self):
                return seen.get("rc", 1)
        return P()

    monkeypatch.setattr(asyncio, "create_subprocess_exec", fake_exec)
    monkeypatch.setenv("FREEFALL_UI_LANG", "es")
    v = g.Verdict("confirm", "risk 0.90 >= 0.6")
    assert asyncio.run(g.desktop_confirm(parse_line('type "rm test.py"'), v)) is False
    assert "--default-cancel" in seen["cmd"] and "Sí, hazlo" in seen["cmd"]
    seen["rc"] = 0
    assert asyncio.run(g.desktop_confirm(parse_line('press return'), v)) is True


def test_pick_confirm_prefers_the_terminal(monkeypatch):
    import io
    import sys

    from freefall.safety import gate as g

    class TTY(io.StringIO):
        def isatty(self):
            return True

    monkeypatch.setattr(sys, "stdin", TTY())
    assert g.pick_confirm() is g.terminal_confirm
    monkeypatch.setattr(sys, "stdin", io.StringIO())
    monkeypatch.setattr(sys, "platform", "linux")
    monkeypatch.setenv("WAYLAND_DISPLAY", "wayland-1")
    monkeypatch.setattr("shutil.which", lambda name: "/usr/bin/zenity")
    assert g.pick_confirm() is g.desktop_confirm


def test_linux_gate_asks_before_binds_that_close_or_lock(monkeypatch):
    import sys

    from freefall import hyprbinds
    from freefall.commands import parse_line
    from freefall.safety.gate import SafetyGate

    monkeypatch.setattr(sys, "platform", "linux")
    monkeypatch.setattr(hyprbinds, "_binds", [
        {"modmask": 64, "key": "W", "description": "Close window"},
        {"modmask": 64, "key": "T", "description": "Toggle window floating/tiling"},
        {"modmask": 76, "key": "E", "description": "World clock"},
    ])
    gate = SafetyGate(None)
    v = gate.rule_check(parse_line("press super+w"))
    assert v is not None and v.action == "confirm" and "Close window" in v.reason
    assert gate.rule_check(parse_line("press super+t")) is None
    assert gate.rule_check(parse_line("press super+ctrl+alt+e")) is None  # "clock" is not "lock"
