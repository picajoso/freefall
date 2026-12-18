"""focused_window_box: the focused window's frame-pixel box for the
window-scoped find. Offline: _hyprctl_json is monkeypatched with the same
monitor/client numbers test_platform_linux.py's window_list test uses
(2560x1440 at scale 1, frame 1280x720 -> 0.5 px per logical px)."""

import asyncio

import pytest

from freefall.capture import displays_linux as d


def fake_hyprctl(monkeypatch, monitors, win):
    def run(args):
        if args[0] == "monitors":
            return monitors
        if args[0] == "activewindow":
            return win
        raise AssertionError(f"unexpected hyprctl call: {args}")

    monkeypatch.setattr(d, "_hyprctl_json", run)


MON = {"x": 0, "y": 0, "width": 2560, "height": 1440, "scale": 1}
# The window_list test's client: at (1287, 56), size (1261, 1372).
CLIENT = {"class": "foot", "title": "javipas@omarchy:~", "address": "0xabc",
          "at": [1287, 56], "size": [1261, 1372]}


def test_maps_the_focused_client_to_a_frame_box(monkeypatch):
    fake_hyprctl(monkeypatch, [MON], CLIENT)
    box, label = d.focused_window_box(1280, 720)
    # (1287*0.5, 56*0.5, 2548*0.5, 1428*0.5), truncated like the frame grid.
    assert box == (643, 28, 1274, 714)
    assert label == 'foot "javipas@omarchy:~"'  # window_list's title style


def test_title_is_normalized_and_truncated(monkeypatch):
    long = {"class": "chromium", "title": "  a   very   long   " + "x" * 90,
            "address": "0x1", "at": [0, 0], "size": [100, 100]}
    fake_hyprctl(monkeypatch, [MON], long)
    _box, label = d.focused_window_box(1280, 720)
    title = label[len('chromium "'):-1]
    assert "  " not in title and len(title) == 60  # like window_list's titles


def test_scale_maps_logical_pixels_like_window_list(monkeypatch):
    # scale 2: the capture covers 2560/2 = 1280 logical px, so 1:1 at 1280.
    mon = dict(MON, scale=2)
    win = dict(CLIENT, at=[640, 20], size=[640, 360])
    fake_hyprctl(monkeypatch, [mon], win)
    box, _label = d.focused_window_box(1280, 720)
    assert box == (640, 20, 1280, 380)


def test_a_window_off_the_captured_monitor_is_none(monkeypatch):
    # The capture is of the first monitor: a client laid out beyond it has
    # no box on the frame.
    win = dict(CLIENT, at=[4000, 56])
    fake_hyprctl(monkeypatch, [MON], win)
    assert d.focused_window_box(1280, 720) is None


def test_nothing_focused_is_none(monkeypatch):
    # An empty workspace answers {} or an object without an address.
    fake_hyprctl(monkeypatch, [MON], {})
    assert d.focused_window_box(1280, 720) is None
    fake_hyprctl(monkeypatch, [MON], {"class": "foot"})
    assert d.focused_window_box(1280, 720) is None


def test_outside_hyprland_raises_and_the_loop_guard_answers_none(monkeypatch):
    # _hyprctl_json raises OSError outside Hyprland; focused_window_box
    # lets it through (the caller guards), and loop._focused_window_box —
    # the seam find uses — turns it into None: the full-frame find runs.
    from freefall.brain import loop as loop_mod

    def boom(args):
        raise OSError("HYPRLAND_INSTANCE_SIGNATURE is not set")

    monkeypatch.setattr(d, "_hyprctl_json", boom)
    with pytest.raises(OSError):
        d.focused_window_box(1280, 720)
    monkeypatch.setattr(d, "focused_window_box", boom)
    assert asyncio.run(loop_mod._focused_window_box(1280, 720)) is None
