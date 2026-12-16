"""Linux display enumeration and grim capture, with hyprctl/grim faked.

Every test monkeypatches subprocess.run, so no real Hyprland session or
screenshot tool is needed and the suite passes on any platform.
"""
from __future__ import annotations

import json
import subprocess
import sys
from types import SimpleNamespace

import pytest

from freefall.capture import backends, displays
from freefall.capture import displays_linux
from freefall.types import DisplayGeometry

# Two enabled monitors (scale 1 and 1.5) plus one disabled one to skip.
MONITORS = [
    {"id": 0, "name": "DP-1", "x": 0, "y": 0, "width": 1920, "height": 1080,
     "scale": 1.0, "focused": True, "disabled": False},
    {"id": 1, "name": "HDMI-A-1", "x": 1920, "y": 0, "width": 2560, "height": 1440,
     "scale": 1.5, "focused": False, "disabled": False},
    {"id": 2, "name": "DP-2", "x": 0, "y": 1080, "width": 1280, "height": 720,
     "scale": 1.0, "focused": False, "disabled": True},
]

CURSOR = {"x": 100.5, "y": -20.25}


class _Proc:
    def __init__(self, stdout=b"", stderr=b"", returncode=0):
        self.stdout = stdout
        self.stderr = stderr
        self.returncode = returncode


def _ppm(width: int = 8, height: int = 6, color=(10, 20, 30)) -> bytes:
    header = f"P6\n{width} {height}\n255\n".encode("ascii")
    return header + bytes(color) * (width * height)


@pytest.fixture(autouse=True)
def hyprland_env(monkeypatch):
    monkeypatch.setenv("HYPRLAND_INSTANCE_SIGNATURE", "test-signature")


def _fake_hyprctl(monkeypatch, calls):
    """subprocess.run that answers hyprctl monitors/cursorpos from fixtures."""

    def run(cmd, **kwargs):
        calls.append(cmd)
        assert cmd[0] == "hyprctl", f"unexpected command {cmd}"
        if cmd[1:] == ["monitors", "-j"]:
            return _Proc(json.dumps(MONITORS).encode())
        if cmd[1:] == ["cursorpos", "-j"]:
            return _Proc(json.dumps(CURSOR).encode())
        raise AssertionError(f"unexpected hyprctl args {cmd[1:]}")

    monkeypatch.setattr(subprocess, "run", run)


def test_list_displays_parses_hyprctl_monitors(monkeypatch):
    calls = []
    _fake_hyprctl(monkeypatch, calls)
    found = displays_linux.list_displays()

    assert calls == [["hyprctl", "monitors", "-j"]]
    assert [d.display_id for d in found] == [1, 2]  # disabled DP-2 skipped
    main, second = found
    assert (main.x, main.y, main.width_pt, main.height_pt) == (0.0, 0.0, 1920.0, 1080.0)
    assert main.scale == 1.0 and main.is_main
    # Hyprland x/y are logical; physical size divided by scale back to points.
    assert (second.x, second.y) == (1920.0, 0.0)
    assert pytest.approx(second.width_pt) == 2560 / 1.5
    assert pytest.approx(second.height_pt) == 960.0
    assert second.scale == 1.5 and not second.is_main


def test_list_displays_caches_monitor_names(monkeypatch):
    _fake_hyprctl(monkeypatch, [])
    displays_linux.list_displays()
    assert displays_linux.monitor_name(1) == "DP-1"
    assert displays_linux.monitor_name(2) == "HDMI-A-1"
    assert displays_linux.monitor_name(99) is None


def test_cursor_position_is_logical_floats(monkeypatch):
    calls = []
    _fake_hyprctl(monkeypatch, calls)
    assert displays_linux.cursor_position() == (100.5, -20.25)
    assert calls == [["hyprctl", "cursorpos", "-j"]]


def test_window_snapshot_reports_address_class_title(monkeypatch):
    # The OS evidence diffs these snapshots: address, class and title of
    # every mapped client, titles collapsed like window_list() does. Hidden
    # and address-less clients are not part of what the evidence saw.
    clients = [
        {"address": "0xaaa", "class": "foot", "title": "  omarchy:   freefall ", "pid": 1},
        {"address": "0xbbb", "class": "firefox", "title": "Docs"},
        {"address": "0xccc", "class": "ghost", "title": "gone", "hidden": True},
        {"address": "", "class": "noaddr", "title": "no address"},
    ]

    def run(cmd, **kwargs):
        assert cmd[0] == "hyprctl" and cmd[1:] == ["clients", "-j"], f"unexpected {cmd}"
        return _Proc(json.dumps(clients).encode())

    monkeypatch.setattr(subprocess, "run", run)
    assert displays_linux.window_snapshot() == [
        {"address": "0xaaa", "class": "foot", "title": "omarchy: freefall"},
        {"address": "0xbbb", "class": "firefox", "title": "Docs"},
    ]


# Client fixtures for the target re-check's identity functions: foot fills
# the top-left, firefox floats over it (and is the topmost window there),
# ghost is hidden and the address-less entry is not a window at all.
FOOT = {"address": "0xaaa", "class": "foot", "pid": 100, "at": [0, 0], "size": [500, 400], "focusHistoryID": 1}
FIREFOX = {"address": "0xbbb", "class": "firefox", "pid": 200, "at": [100, 100], "size": [300, 200], "focusHistoryID": 2}
GHOST = {"address": "0xccc", "class": "ghost", "pid": 300, "at": [0, 0], "size": [900, 900], "hidden": True,
         "focusHistoryID": 3}
NOADDR = {"address": "", "class": "noaddr", "pid": 400, "at": [0, 0], "size": [900, 900]}


def test_identity_at_picks_the_topmost_window_covering_the_point():
    clients = [FOOT, FIREFOX]
    ident = displays_linux.identity_at(clients, 150, 150)  # both cover; firefox is on top
    assert ident == {"address": "0xbbb", "pid": 200, "class": "firefox", "at": (100, 100), "size": (300, 200)}
    # The identity is address/pid/class/geometry only: a retitling app must
    # not look like a different window, and focus order is not the target.
    assert "title" not in ident and "focusHistoryID" not in ident
    assert displays_linux.identity_at(clients, 450, 50)["address"] == "0xaaa"  # only foot there
    assert displays_linux.identity_at(clients, 900, 900) is None  # the desktop


def test_identity_at_falls_back_to_list_order_without_focus_history():
    # Older Hyprland has no focusHistoryID: hyprctl's order is the fallback,
    # later entries are more recently raised.
    clients = [{k: v for k, v in FOOT.items() if k != "focusHistoryID"},
               {k: v for k, v in FIREFOX.items() if k != "focusHistoryID"}]
    assert displays_linux.identity_at(clients, 150, 150)["address"] == "0xbbb"


def test_identity_at_skips_hidden_and_addressless_clients():
    clients = [FOOT, GHOST, NOADDR]
    # Only the hidden and the address-less entries cover (800, 800): neither
    # is on screen, so nothing covers the point.
    assert displays_linux.identity_at(clients, 800, 800) is None


def test_visible_clients_filters_what_is_not_on_screen(monkeypatch):
    def run(cmd, **kwargs):
        assert cmd[0] == "hyprctl" and cmd[1:] == ["clients", "-j"], f"unexpected {cmd}"
        return _Proc(json.dumps([FOOT, GHOST, NOADDR, FIREFOX]).encode())

    monkeypatch.setattr(subprocess, "run", run)
    assert [c["address"] for c in displays_linux.visible_clients()] == ["0xaaa", "0xbbb"]


def test_window_at_reports_the_window_there_and_raises_when_hyprctl_fails(monkeypatch):
    def run_ok(cmd, **kwargs):
        assert cmd[0] == "hyprctl" and cmd[1:] == ["clients", "-j"], f"unexpected {cmd}"
        return _Proc(json.dumps([FOOT, FIREFOX]).encode())

    monkeypatch.setattr(subprocess, "run", run_ok)
    ident = displays_linux.window_at(150, 150)
    assert ident == {"address": "0xbbb", "pid": 200, "class": "firefox", "at": (100, 100), "size": (300, 200)}
    assert displays_linux.window_at(900, 900) is None  # the desktop

    def run_bad(cmd, **kwargs):
        return _Proc(b"", b"bad request", 1)

    monkeypatch.setattr(subprocess, "run", run_bad)
    with pytest.raises(OSError, match="bad request"):
        displays_linux.window_at(10, 10)  # a failed query is unknown, never "changed"


def test_focused_identity_reports_the_focused_window_or_none(monkeypatch):
    # The answer is scripted per test through a mutable holder.
    holder = {"win": dict(FOOT, title="foot")}

    def run(cmd, **kwargs):
        assert cmd[0] == "hyprctl" and cmd[1:] == ["activewindow", "-j"], f"unexpected {cmd}"
        return _Proc(json.dumps(holder["win"]).encode())

    monkeypatch.setattr(subprocess, "run", run)
    ident = displays_linux.focused_identity()
    assert ident == {"address": "0xaaa", "pid": 100, "class": "foot", "at": (0, 0), "size": (500, 400)}
    assert "title" not in ident  # the identity ignores what the app titles itself
    holder["win"] = {}  # Hyprland answers, nothing has the focus
    assert displays_linux.focused_identity() is None


def test_missing_hyprctl_raises_helpful_oserror(monkeypatch):
    def run(cmd, **kwargs):
        raise FileNotFoundError(2, "No such file or directory")

    monkeypatch.setattr(subprocess, "run", run)
    with pytest.raises(OSError, match="hyprctl not found"):
        displays_linux.list_displays()


def test_missing_instance_signature_raises_oserror(monkeypatch):
    monkeypatch.delenv("HYPRLAND_INSTANCE_SIGNATURE")
    with pytest.raises(OSError, match="HYPRLAND_INSTANCE_SIGNATURE"):
        displays_linux.cursor_position()


def test_hyprctl_failure_raises_oserror_with_stderr(monkeypatch):
    def run(cmd, **kwargs):
        return _Proc(b"", b"bad request", 1)

    monkeypatch.setattr(subprocess, "run", run)
    with pytest.raises(OSError, match="bad request"):
        displays_linux.list_displays()


def test_linux_dispatch_in_displays_module(monkeypatch):
    calls = []
    _fake_hyprctl(monkeypatch, calls)
    monkeypatch.setattr(displays, "sys", SimpleNamespace(platform="linux"))
    assert len(displays.list_displays()) == 2
    assert displays.cursor_position() == (100.5, -20.25)
    assert len(calls) == 2


def test_grim_backend_uses_monitor_name_when_listed(monkeypatch):
    calls = []

    def run(cmd, **kwargs):
        calls.append(cmd)
        if cmd[0] == "hyprctl":  # populate the monitor-name cache
            assert cmd[1:] == ["monitors", "-j"]
            return _Proc(json.dumps(MONITORS).encode())
        assert cmd[0] == "grim"
        return _Proc(stdout=_ppm())

    monkeypatch.setattr(subprocess, "run", run)
    displays_linux.list_displays()
    display = DisplayGeometry(display_id=1, x=0, y=0, width_pt=1920, height_pt=1080)
    img = backends.GrimBackend().grab(display, 4)
    # 8x6 PPM downscaled to the max_edge=4 long edge.
    assert img.size == (4, 3)
    assert img.mode == "RGB"
    assert calls[-1] == ["grim", "-t", "ppm", "-o", "DP-1", "-"]


def test_grim_backend_uses_geometry_without_monitor_name(monkeypatch):
    calls = []

    def run(cmd, **kwargs):
        calls.append(cmd)
        assert cmd[0] == "grim"
        return _Proc(stdout=_ppm())

    monkeypatch.setattr(subprocess, "run", run)
    # display_id 99 was never listed, so monitor_name is None -> grim -g.
    display = DisplayGeometry(display_id=99, x=10, y=20, width_pt=800, height_pt=600)
    img = backends.GrimBackend().grab(display, 1280)
    assert img.size == (8, 6)  # small enough, never upscaled
    assert calls[0] == ["grim", "-t", "ppm", "-g", "10,20 800x600", "-"]


def test_grim_backend_failure_raises_capture_error(monkeypatch):
    def run(cmd, **kwargs):
        return _Proc(b"", b"unable to capture", 1)

    monkeypatch.setattr(subprocess, "run", run)
    display = DisplayGeometry(display_id=1, x=0, y=0, width_pt=1920, height_pt=1080)
    with pytest.raises(backends.CaptureError, match="unable to capture"):
        backends.GrimBackend().grab(display, 1280)


@pytest.mark.parametrize("prefer", ["auto", "grim"])
def test_make_backend_linux_prefers_grim(monkeypatch, prefer):
    monkeypatch.setattr(backends, "sys", SimpleNamespace(platform="linux"))
    assert isinstance(backends.make_backend(prefer), backends.GrimBackend)


def test_make_backend_linux_rejects_sck_and_exclusions(monkeypatch):
    monkeypatch.setattr(backends, "sys", SimpleNamespace(platform="linux"))
    with pytest.raises(backends.CaptureError, match="macOS-only"):
        backends.make_backend("sck")
    with pytest.raises(backends.CaptureError, match="--exclude-app requires macOS"):
        backends.make_backend("auto", ["com.example.app"])
