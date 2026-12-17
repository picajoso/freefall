"""Linux platform awareness: prompts, Gemini keys, combo rules and the doctor.

Every test monkeypatches sys.platform (or the tools the checks call) so the
behaviour is pinned on any machine.
"""
import os
import shutil
import sys
import types

from freefall import platform as ffplatform


def _as_linux(monkeypatch):
    monkeypatch.setattr(sys, "platform", "linux")


def _fake_linux_env(monkeypatch, pw_record=True, *, wayland=True, hyprland=True, grim=True, hyprctl=True,
                    uinput_writable=True):
    """Control the env, tool lookups and /dev/uinput the doctor checks read."""
    for var in ("XDG_SESSION_TYPE", "WAYLAND_DISPLAY", "HYPRLAND_INSTANCE_SIGNATURE"):
        monkeypatch.delenv(var, raising=False)
    if wayland:
        monkeypatch.setenv("XDG_SESSION_TYPE", "wayland")
        monkeypatch.setenv("WAYLAND_DISPLAY", "wayland-0")
    if hyprland:
        monkeypatch.setenv("HYPRLAND_INSTANCE_SIGNATURE", "sig123")
    real_which = shutil.which
    found = {"hyprctl": hyprctl, "grim": grim, "pw-record": pw_record}

    def fake_which(name, *args, **kwargs):
        if name in found:
            return f"/usr/bin/{name}" if found[name] else None
        return real_which(name, *args, **kwargs)

    monkeypatch.setattr(shutil, "which", fake_which)
    real_exists = os.path.exists
    real_access = os.access
    monkeypatch.setattr(os.path, "exists", lambda p: True if p == "/dev/uinput" else real_exists(p))
    monkeypatch.setattr(os, "access", lambda p, mode: uinput_writable if p == "/dev/uinput" else real_access(p, mode))


# --------------------------------------------------------------- platform module
def test_platform_helpers_follow_sys_platform(monkeypatch):
    _as_linux(monkeypatch)
    assert ffplatform.is_linux() and not ffplatform.is_windows() and not ffplatform.is_mac()
    assert ffplatform.os_name() == "Linux"
    assert ffplatform.primary_modifier() == "ctrl"

    monkeypatch.setattr(sys, "platform", "darwin")
    assert ffplatform.is_mac() and not ffplatform.is_linux()
    assert ffplatform.os_name() == "macOS"
    assert ffplatform.primary_modifier() == "cmd"

    monkeypatch.setattr(sys, "platform", "win32")
    assert ffplatform.is_windows() and not ffplatform.is_linux()
    assert ffplatform.os_name() == "Windows"
    assert ffplatform.primary_modifier() == "ctrl"


# ---------------------------------------------------------------- planner prompt
def test_linux_prompt_says_linux_and_ctrl(monkeypatch):
    _as_linux(monkeypatch)
    from freefall.brain.prompt import system_prompt

    text = system_prompt()
    assert "Linux (Omarchy, Hyprland)" in text
    assert "ctrl+l" in text and "ctrl+t" in text
    assert "super+space" in text and "super+return" in text and "super+w" in text
    assert "ctrl+shift+c" in text and "ctrl+shift+v" in text  # clipboard in a terminal
    # The Windows delete-semantics sentence, in the Linux prompt too.
    assert "Delete removes the next character, backspace the previous one." in text
    assert "alt+tab is NOT reliable" in text
    # "open X" once: launching a second window is never the answer.
    assert '"open X" means bring X up ONCE' in text
    assert "cmd" not in text and "Mac" not in text and "macOS" not in text


def test_linux_prompt_is_selected_only_on_linux(monkeypatch):
    from freefall.brain.prompt import _platform_prompt

    _as_linux(monkeypatch)
    assert "Linux (Omarchy, Hyprland)" in _platform_prompt()
    monkeypatch.setattr(sys, "platform", "darwin")
    mac = _platform_prompt()
    assert "macOS" in mac and "Linux" not in mac
    assert '"open X" means bring X up ONCE' not in mac  # the rule is Linux-only


def test_build_context_reports_px_on_linux_and_pt_on_mac(monkeypatch):
    from freefall.brain.prompt import build_context
    from freefall.types import DisplayGeometry, Frame

    frame = Frame(b"x", 1280, 800, 0.5, display=DisplayGeometry(1, 0, 0, 2560, 1440))

    def context():
        return build_context(task="t", frame=frame, turn=1, max_turns=3, held="", confirmed=[], feedback=[])

    _as_linux(monkeypatch)
    assert "2560x1440 px" in context()
    monkeypatch.setattr(sys, "platform", "darwin")
    assert "2560x1440 pt" in context()


# ------------------------------------------------------------- live agent prompt
def test_live_prompt_says_linux_and_ctrl_on_linux(monkeypatch):
    _as_linux(monkeypatch)
    from freefall.live.agent import live_prompt

    text = live_prompt()
    assert "Linux machine" in text
    assert "press ctrl+a" in text
    assert "Mac" not in text and "cmd" not in text

    monkeypatch.setattr(sys, "platform", "darwin")
    mac = live_prompt()
    assert "Mac" in mac and "press cmd+a" in mac and "Linux" not in mac


# -------------------------------------------------------- gemini computer use
def test_gemini_select_all_is_ctrl_a_on_linux(monkeypatch):
    _as_linux(monkeypatch)
    from freefall.providers.gemini_computer_use import action_to_lines

    lines = action_to_lines("type", {"text": "hi", "clear_before_typing": True}, width=1280, height=800)
    assert lines == ["press ctrl+a", "press delete", 'type "hi"']


def test_gemini_backspace_maps_to_backspace_on_linux(monkeypatch):
    # Linux keyboards match Windows: Delete is forward delete, BackSpace the
    # backspace key. The adapter keeps "backspace" so the emitted line does
    # not re-normalize to forward delete.
    _as_linux(monkeypatch)
    from freefall.providers.gemini_computer_use import normalize_gemini_key

    assert normalize_gemini_key("BackSpace") == "backspace"
    assert normalize_gemini_key("Delete") == "forwarddelete"


# ------------------------------------------------------------- combo rules
def test_linux_uses_the_windows_combo_lists(monkeypatch):
    _as_linux(monkeypatch)
    from freefall.commands import parse_line
    from freefall.safety import gate

    g = gate.SafetyGate()
    # Ctrl-based navigation like Windows: no risk check.
    assert not g.needs_risk_check(parse_line("press ctrl+t"))
    assert not g.needs_risk_check(parse_line("press ctrl+shift+c"))  # terminal copy
    # The launcher super+space normalizes to the canonical {"cmd", "space"}.
    assert not g.needs_risk_check(parse_line("press super+space"))
    # Shift+Delete is the permanent delete: the rule confirms before any decider.
    assert g.rule_check(parse_line("press shift+delete")).action == "confirm"
    # ctrl+return is no navigation key: it is risk-checked like any press.
    assert g.needs_risk_check(parse_line("press ctrl+return"))
    # The Windows shell deny check stays Windows-only.
    assert g.rule_check(parse_line('type "del file.txt"')) is None


# ------------------------------------------------------------- capture backend
def test_capture_backend_accepts_grim():
    # The Linux Wayland backend exists in capture/backends.py; the CLI must
    # let it be selected explicitly.
    from freefall.cli import build_parser

    args = build_parser().parse_args(["run", "--capture-backend", "grim"])
    assert args.capture_backend == "grim"


# ------------------------------------------------------------------ doctor checks
def test_perm_checks_linux_all_ok(monkeypatch):
    _as_linux(monkeypatch)
    from freefall import cli

    _fake_linux_env(monkeypatch, wayland=True, hyprland=True, grim=True, hyprctl=True, uinput_writable=True)
    monkeypatch.setitem(sys.modules, "sounddevice", types.ModuleType("sounddevice"))
    rows = {name: status for name, status, _ in cli._perm_checks_linux()}
    assert rows == {"Wayland session": "ok", "Hyprland": "ok", "Screen capture": "ok",
                    "Input injection": "ok", "Microphone": "ok"}


def test_perm_checks_linux_reports_missing(monkeypatch):
    _as_linux(monkeypatch)
    from freefall import cli

    _fake_linux_env(monkeypatch, wayland=False, hyprland=False, grim=False, hyprctl=False, uinput_writable=False,
                    pw_record=False)
    monkeypatch.setitem(sys.modules, "sounddevice", None)  # the import must fail
    rows = {name: (status, why) for name, status, why in cli._perm_checks_linux()}
    assert rows["Wayland session"][0] == "MISSING"
    assert rows["Hyprland"][0] == "MISSING"
    assert rows["Screen capture"][0] == "MISSING"
    assert rows["Input injection"][0] == "MISSING"
    assert rows["Microphone"] == ("not checked", "--voice needs pw-record or pip install 'freefall[voice]'")


def test_perm_checks_dispatches_to_linux(monkeypatch):
    _as_linux(monkeypatch)
    from freefall import cli

    monkeypatch.setattr(cli, "_perm_checks_linux", lambda: [("Wayland session", "ok", "test")])
    assert cli._perm_checks() == [("Wayland session", "ok", "test")]


def test_doctor_fixes_linux_gives_linux_advice_and_no_system_settings(monkeypatch):
    _as_linux(monkeypatch)
    from freefall import cli
    from freefall.config import Config

    _fake_linux_env(monkeypatch, wayland=False, hyprland=False, grim=False, hyprctl=False, uinput_writable=False)
    fixes = cli.doctor_fixes(cli._perm_checks_linux(), set(), set(), Config())
    text = "\n".join(fixes)
    assert "System Settings" not in text
    assert "sudo pacman -S grim" in text
    assert "Wayland" in text


def test_doctor_fixes_macos_keeps_system_settings(monkeypatch):
    monkeypatch.setattr(sys, "platform", "darwin")
    from freefall import cli
    from freefall.config import Config

    fixes = cli.doctor_fixes([("Accessibility", "MISSING", "AX inspect")], set(), set(), Config())
    assert any("System Settings" in f for f in fixes)


def test_doctor_output_on_linux_has_no_mac_advice(monkeypatch, capsys):
    _as_linux(monkeypatch)
    from freefall import cli

    _fake_linux_env(monkeypatch, wayland=True, hyprland=True, grim=False, hyprctl=True, uinput_writable=True)
    monkeypatch.setitem(sys.modules, "freefall.capture.displays", None)  # hermetic: skip the display probe
    monkeypatch.setattr(cli, "_port_open", lambda host, port: False)
    monkeypatch.setattr(cli, "pointer_check", lambda cfg: ("off (optional)", None))
    monkeypatch.setattr(cli, "chatgpt_plan_check", lambda cfg: ("Codex CLI not found (test)", None))

    async def no_local_servers(cfg, transport=None):
        return []

    monkeypatch.setattr(cli, "_local_servers", no_local_servers)
    rc = cli.cmd_doctor(cli.build_parser().parse_args(["doctor"]))
    out = capsys.readouterr().out
    assert rc == 0
    assert "System Settings" not in out
    assert "Freefall.app starts one by itself" not in out
    assert "sudo pacman -S grim" in out
    assert "Wayland session" in out and "Hyprland" in out
    assert "start with freefall serve" in out


def test_perm_checks_linux_mic_via_pipewire(monkeypatch):
    _as_linux(monkeypatch)
    from freefall import cli

    _fake_linux_env(monkeypatch, wayland=True, hyprland=True, grim=True, hyprctl=True, uinput_writable=True)
    monkeypatch.setitem(sys.modules, "sounddevice", None)
    rows = {name: (status, why) for name, status, why in cli._perm_checks_linux()}
    assert rows["Microphone"] == ("ok", "--voice via PipeWire pw-record")


def test_hypr_binds_text_lists_described_shortcuts(monkeypatch):
    import json
    import subprocess

    from freefall.brain import prompt

    binds = [
        {"modmask": 64, "key": "J", "description": "Toggle window split", "mouse": False},
        {"modmask": 65, "key": "E", "description": "Email", "mouse": False},
        {"modmask": 64, "key": "", "description": "Switch to workspace 1", "mouse": False},
        {"modmask": 0, "key": "XF86AudioMute", "description": "Mute", "mouse": False},
        {"modmask": 64, "key": "mouse:272", "description": "Move window", "mouse": True},
    ]
    monkeypatch.setenv("HYPRLAND_INSTANCE_SIGNATURE", "sig")
    monkeypatch.setattr(prompt, "_hypr_binds_cache", None)
    monkeypatch.setattr(subprocess, "run", lambda *a, **k: subprocess.CompletedProcess(a, 0, json.dumps(binds), ""))
    text = prompt.hypr_binds_text()
    assert "super+j = Toggle window split" in text and "super+shift+e = Email" in text
    assert "Switch to workspace 1\"" not in text and "super+1 ... super+9" in text
    assert "Mute" not in text and "Move window =" not in text


def test_focused_window_asks_hyprctl_for_json(monkeypatch):
    import json
    import subprocess

    from freefall.capture import displays_linux as d

    seen = {}

    def run(cmd, **kw):
        seen["cmd"] = cmd
        out = json.dumps({"class": "foot", "title": "omarchy:  ~"}) if "-j" in cmd else "Window 55 -> foot:"
        return subprocess.CompletedProcess(cmd, 0, out, "")

    monkeypatch.setenv("HYPRLAND_INSTANCE_SIGNATURE", "sig")
    monkeypatch.setattr(d.subprocess, "run", run)
    assert d.focused_window() == 'foot "omarchy: ~"'
    assert seen["cmd"] == ["hyprctl", "activewindow", "-j"]


def test_focused_window_tells_no_focus_apart_from_hyprctl_failure(monkeypatch):
    # An empty workspace answers {} (or an object without a class): no window
    # has the keyboard focus, which is "" — not the same as "unknown".
    import json
    import subprocess

    from freefall.capture import displays_linux as d

    monkeypatch.setenv("HYPRLAND_INSTANCE_SIGNATURE", "sig")
    monkeypatch.setattr(d.subprocess, "run", lambda cmd, **kw: subprocess.CompletedProcess(cmd, 0, "{}", ""))
    assert d.focused_window() == ""
    assert d.focused_window_detail() == ""

    # hyprctl missing or failing: the focus cannot be known -> None. Holding
    # typing on that guess would block every line where Hyprland is absent.
    def fail(cmd, **kw):
        return subprocess.CompletedProcess(cmd, 1, "", "hyprctl: boom")

    monkeypatch.setattr(d.subprocess, "run", fail)
    assert d.focused_window() is None
    assert d.focused_window_detail() is None

    def missing(cmd, **kw):
        raise FileNotFoundError("hyprctl")

    monkeypatch.setattr(d.subprocess, "run", missing)
    assert d.focused_window() is None
    assert d.focused_window_detail() is None

    # A classless but parsed reply still counts as "answered": nothing focused.
    monkeypatch.setattr(d.subprocess, "run",
                        lambda cmd, **kw: subprocess.CompletedProcess(cmd, 0, json.dumps({"title": "x"}), ""))
    assert d.focused_window() == ""


def test_window_list_names_what_runs_in_each_terminal(monkeypatch):
    from freefall.capture import displays_linux as d

    monitors = [{"x": 0, "y": 0, "width": 2560, "height": 1440, "scale": 1, "activeWorkspace": {"id": 41}}]
    clients = [
        {"class": "foot", "title": "javipas@omarchy:~", "pid": 10, "at": [1287, 56], "size": [1261, 1372],
         "workspace": {"id": 41}, "mapped": True},
        {"class": "foot", "title": "other", "pid": 20, "at": [0, 0], "size": [100, 100],
         "workspace": {"id": 7}, "mapped": True},  # not on a visible workspace
    ]
    monkeypatch.setattr(d, "_hyprctl_json", lambda args: monitors if args[0] == "monitors" else clients)
    monkeypatch.setattr(d, "_process_tree", lambda: ({10: [11], 11: [12]}, {11: "bash", 12: "hermes"}))
    assert d.window_list(1280, 720) == ['foot "javipas@omarchy:~", running hermes, center 959 371']
    assert d.window_list(1280, 720, grid=True)[0].endswith("center 749 515")
