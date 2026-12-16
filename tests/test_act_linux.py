"""Linux uinput input backend: pure translations tested with a fake device.

Nothing here touches /dev/uinput, hyprctl or wtype: the os/fcntl/subprocess/
time/atexit references inside the module are swapped for recorders, in the
same style as the Windows backend tests.
"""
from __future__ import annotations

import os
import re
import struct
import sys
import time
from types import SimpleNamespace

import pytest

linux = pytest.importorskip("freefall.act.linux", reason="Linux backend needs fcntl")

from freefall.act.events import HeldState, OSEvent, plan_events
from freefall.act.keys import KEY_CODES
from freefall.commands import parse_line

# The x/y inside the Lua dispatch argv, to fake the compositor's report.
_MOVE_RE = re.compile(r"x = (-?\d+), y = (-?\d+)")


def eval_move(x: int, y: int) -> list[str]:
    """The exact argv of the Lua dispatch, verified against Hyprland 0.57.2:
    hl.dsp.cursor.move takes ONE table, and dispatch is a hl.dispatch shortcut."""
    return ["hyprctl", "eval", f"hl.dispatch(hl.dsp.cursor.move({{x = {x}, y = {y}}}))"]


@pytest.fixture
def dev(monkeypatch):
    """LinuxBackend side effects recorded instead of executed."""
    rec = SimpleNamespace(
        fd=42,
        opened=[],
        closes=[],
        ioctls=[],  # (fd, request, arg)
        events=[],  # parsed (type, code, value) from every os.write buffer
        cmds=[],  # (argv, kwargs) passed to subprocess.run
        sleeps=[],
        atexit=[],
        run_result=SimpleNamespace(returncode=0, stdout="ok", stderr=""),
        run_queue=[],  # per-call results while non-empty (probe + fallback)
        run_exc=None,
        run_hook=None,  # called with the argv while a subprocess call is "running"
    )

    def fake_open(path, flags):
        rec.opened.append((path, flags))
        return rec.fd

    def fake_write(_fd, buf):
        rec.events.extend((t, c, v) for _s, _us, t, c, v in struct.iter_unpack("llHHi", buf))

    def fake_ioctl(fd, request, arg=0):
        rec.ioctls.append((fd, request, arg))
        return 0

    def fake_run(cmd, **kwargs):
        rec.cmds.append((list(cmd), kwargs))
        if rec.run_hook is not None:
            rec.run_hook(list(cmd))
        if rec.run_exc is not None:
            raise rec.run_exc
        return rec.run_queue.pop(0) if rec.run_queue else rec.run_result

    monkeypatch.setattr(linux, "os", SimpleNamespace(
        open=fake_open,
        write=fake_write,
        close=lambda fd: rec.closes.append(fd),
        O_WRONLY=os.O_WRONLY,
        O_NONBLOCK=os.O_NONBLOCK,
    ))
    monkeypatch.setattr(linux, "fcntl", SimpleNamespace(ioctl=fake_ioctl))
    monkeypatch.setattr(linux, "subprocess", SimpleNamespace(run=fake_run))
    monkeypatch.setattr(linux, "time", SimpleNamespace(sleep=lambda s: rec.sleeps.append(s)))
    monkeypatch.setattr(linux, "atexit", SimpleNamespace(register=rec.atexit.append))

    # The landing check reads the real cursor through _read_cursor. Each entry
    # of cursor_reads is consumed in order by one reading; once the queue is
    # empty the fake compositor reports the target of the last move command
    # (the move was honored), so tests that are not about landing never see a
    # miss — and the queue lets landing tests script exact readings.
    rec.cursor_reads: list = []
    rec.cursor_read_count = 0

    def fake_read_cursor():
        rec.cursor_read_count += 1
        if rec.cursor_reads:
            return rec.cursor_reads.pop(0)
        for argv, _kw in reversed(rec.cmds):
            if argv[1:3] == ["dispatch", "movecursor"]:
                return int(argv[3]), int(argv[4])
            if argv[0] == "hyprctl" and argv[1] == "eval" and "cursor.move" in argv[2]:
                m = _MOVE_RE.search(argv[2])
                if m:
                    return int(m.group(1)), int(m.group(2))
        return None

    monkeypatch.setattr(linux, "_read_cursor", fake_read_cursor)
    return rec


def test_ioctl_numbers_match_the_kernel():
    assert linux.UI_SET_EVBIT == 0x40045564  # _IOW('U', 100, int)
    assert linux.UI_SET_KEYBIT == 0x40045565  # _IOW('U', 101, int)
    assert linux.UI_SET_RELBIT == 0x40045566  # _IOW('U', 102, int)
    assert linux.UI_DEV_SETUP == 0x405c5503  # _IOW('U', 3, struct uinput_setup)
    assert linux.UI_DEV_CREATE == 0x5501  # _IO('U', 1)
    assert linux.UI_DEV_DESTROY == 0x5502  # _IO('U', 2)


def test_device_is_created_lazily_and_fully_configured(dev):
    b = linux.LinuxBackend()
    assert dev.opened == []  # nothing before the first event that needs it

    b.post(OSEvent("key_down", key="a", keycode=KEY_CODES["a"]))

    assert dev.opened == [("/dev/uinput", os.O_WRONLY | os.O_NONBLOCK)]
    evbits = [arg for _fd, req, arg in dev.ioctls if req == linux.UI_SET_EVBIT]
    assert evbits == [linux.EV_KEY, linux.EV_REL, linux.EV_SYN]
    keybits = {arg for _fd, req, arg in dev.ioctls if req == linux.UI_SET_KEYBIT}
    assert keybits == {linux.BTN_LEFT, linux.BTN_RIGHT, linux.BTN_MIDDLE, *linux.LINUX_KEYCODES.values()}
    relbits = [arg for _fd, req, arg in dev.ioctls if req == linux.UI_SET_RELBIT]
    assert relbits == [linux.REL_X, linux.REL_Y, linux.REL_WHEEL, linux.REL_HWHEEL]
    assert [(fd, req) for fd, req, _arg in dev.ioctls[-2:]] == [(dev.fd, linux.UI_DEV_SETUP), (dev.fd, linux.UI_DEV_CREATE)]
    assert dev.sleeps == [0.3]
    assert dev.events == [(linux.EV_KEY, 30, 1), (linux.EV_SYN, 0, 0)]  # KEY_A down + SYN


def test_device_setup_struct(dev):
    b = linux.LinuxBackend()
    b.post(OSEvent("key_down", key="a", keycode=0))
    setup = next(arg for _fd, req, arg in dev.ioctls if req == linux.UI_DEV_SETUP)
    assert len(setup) == 92
    bustype, vendor, product, version, name, ff = struct.unpack("HHHH80sI", setup)
    assert (bustype, vendor, product, version) == (linux.BUS_USB, 0x1234, 0x5678, 0)
    assert name.rstrip(b"\x00") == b"freefall-virtual-input"
    assert ff == 0


def test_left_click_moves_then_presses_and_releases(dev):
    b = linux.LinuxBackend()
    b.post(OSEvent("mouse_move", 100, 200))
    b.post(OSEvent("mouse_down", button="left"))
    b.post(OSEvent("mouse_up", button="left"))

    assert [cmd for cmd, _kw in dev.cmds] == [eval_move(100, 200)]
    assert dev.cmds[0][1]["timeout"] == 2
    assert dev.events == [
        (linux.EV_KEY, linux.BTN_LEFT, 1), (linux.EV_SYN, linux.SYN_REPORT, 0),
        (linux.EV_KEY, linux.BTN_LEFT, 0), (linux.EV_SYN, linux.SYN_REPORT, 0),
    ]


def test_coordinates_move_before_each_button_event(dev):
    b = linux.LinuxBackend()
    b.post(OSEvent("mouse_down", 100, 200, button="right"))
    b.post(OSEvent("mouse_up", 100, 200, button="right"))
    b.post(OSEvent("mouse_down", 5, 6, button="middle"))

    assert [cmd for cmd, _kw in dev.cmds] == [eval_move(100, 200), eval_move(100, 200), eval_move(5, 6)]
    codes = [c for t, c, _v in dev.events if t == linux.EV_KEY]
    assert codes == [linux.BTN_RIGHT, linux.BTN_RIGHT, linux.BTN_MIDDLE]


def test_landing_check_presses_when_the_cursor_arrived(dev):
    # Default: the fake compositor honors the move, so the reading is already
    # on target — the press goes out with no retry.
    b = linux.LinuxBackend()
    b.post(OSEvent("mouse_down", 100, 200, button="left"))
    assert [cmd for cmd, _kw in dev.cmds] == [eval_move(100, 200)]
    assert dev.events == [(linux.EV_KEY, linux.BTN_LEFT, 1), (linux.EV_SYN, 0, 0)]


def test_landing_check_retries_the_move_once_and_presses(dev):
    # First reading misses; the retry's reading follows the move and hits.
    dev.cursor_reads = [(900, 900)]
    b = linux.LinuxBackend()
    b.post(OSEvent("mouse_down", 100, 200, button="left"))
    assert [cmd for cmd, _kw in dev.cmds] == [eval_move(100, 200), eval_move(100, 200)]
    assert dev.events == [(linux.EV_KEY, linux.BTN_LEFT, 1), (linux.EV_SYN, 0, 0)]


def test_landing_check_refuses_to_press_when_the_cursor_misses_twice(dev):
    dev.cursor_reads = [(900, 900), (901, 900)]
    b = linux.LinuxBackend()
    with pytest.raises(linux.CursorLandingError, match="cursor did not reach the target; observe before retrying"):
        b.post(OSEvent("mouse_down", 100, 200, button="left"))
    assert len(dev.cmds) == 2  # the move and exactly one retry
    assert dev.events == []  # the press never went out


def test_landing_check_refuses_to_press_when_the_cursor_is_unreadable(dev):
    # No reading is no evidence: the press is refused just like a miss.
    dev.cursor_reads = [None, None]
    b = linux.LinuxBackend()
    with pytest.raises(linux.CursorLandingError, match="position unreadable"):
        b.post(OSEvent("mouse_down", 100, 200, button="left"))
    assert dev.events == []


def test_landing_check_tolerates_two_pixels(dev):
    # Hyprland rounds on both sides; 2 px of slack is not a miss.
    dev.cursor_reads = [(102, 198)]
    b = linux.LinuxBackend()
    b.post(OSEvent("mouse_down", 100, 200, button="left"))
    assert len(dev.cmds) == 1  # no retry
    assert dev.events == [(linux.EV_KEY, linux.BTN_LEFT, 1), (linux.EV_SYN, 0, 0)]


def test_landing_check_only_guards_the_press(dev):
    # A move or a release carries coordinates too, but only the press commits
    # to a target: those events move without a landing reading (the release
    # still posts, a stuck button would be worse than the miss it guards).
    b = linux.LinuxBackend()
    b.post(OSEvent("mouse_move", 100, 200))
    b.post(OSEvent("mouse_up", 100, 200, button="left"))
    assert [cmd for cmd, _kw in dev.cmds] == [eval_move(100, 200), eval_move(100, 200)]
    assert dev.events == [(linux.EV_KEY, linux.BTN_LEFT, 0), (linux.EV_SYN, 0, 0)]


def test_clicks_do_not_pay_for_the_drag_endpoint_check(dev):
    # A click's release re-moves to the same verified point, but it is not a
    # drag endpoint: the landing readings are one per press, never per release.
    b = linux.LinuxBackend()
    b.post(OSEvent("mouse_down", 100, 200, button="left"))
    b.post(OSEvent("mouse_up", 100, 200, button="left"))
    assert dev.cursor_read_count == 1


def test_drag_endpoint_hit_is_silent(dev):
    # A drag that ends where it aimed: no error, press and release both out.
    b = linux.LinuxBackend()
    b.post(OSEvent("mouse_move", 10, 10))
    b.post(OSEvent("mouse_down", 10, 10, button="left"))
    b.post(OSEvent("mouse_drag", 30, 50))
    b.post(OSEvent("mouse_up", 30, 50, button="left"))
    assert dev.events == [
        (linux.EV_KEY, linux.BTN_LEFT, 1), (linux.EV_SYN, 0, 0),
        (linux.EV_KEY, linux.BTN_LEFT, 0), (linux.EV_SYN, 0, 0),
    ]
    assert dev.cursor_read_count == 2  # the press and the endpoint


def test_drag_endpoint_miss_is_reported_after_the_release(dev):
    # The reference checks the endpoint after the whole drag
    # (linux-computer-use server.py:275-279): the release is already out when
    # the reading happens, so a miss is the command's error — the model
    # observes and retries the drag — and never a stuck button.
    dev.cursor_reads = [(10, 10), (900, 900)]  # the press lands; the endpoint misses
    b = linux.LinuxBackend()
    b.post(OSEvent("mouse_move", 10, 10))
    b.post(OSEvent("mouse_down", 10, 10, button="left"))
    b.post(OSEvent("mouse_drag", 20, 30))
    with pytest.raises(linux.CursorLandingError,
                       match="cursor did not reach the target; observe before retrying") as ei:
        b.post(OSEvent("mouse_up", 30, 50, button="left"))
    assert "target 30, 50" in str(ei.value)
    assert dev.cursor_read_count == 2  # press + endpoint: no retry reading
    assert (linux.EV_KEY, linux.BTN_LEFT, 0) in dev.events  # the button went up
    assert len(dev.cmds) == 4  # move, down, drag, up: no re-move after the miss


def test_hold_then_release_has_no_endpoint_to_check(dev):
    # hold mouse + move commands + release mouse: the press and the release
    # carry no coordinates (events.py plans a coordless mouse_down for hold),
    # so there is nothing for the backend to land — zero readings.
    b = linux.LinuxBackend()
    b.post(OSEvent("mouse_down", button="left"))
    b.post(OSEvent("mouse_drag", 20, 30, button="left"))
    b.post(OSEvent("mouse_drag", 40, 60, button="left"))
    b.post(OSEvent("mouse_up", button="left"))
    assert dev.cursor_read_count == 0
    assert dev.events == [
        (linux.EV_KEY, linux.BTN_LEFT, 1), (linux.EV_SYN, 0, 0),
        (linux.EV_KEY, linux.BTN_LEFT, 0), (linux.EV_SYN, 0, 0),
    ]


def test_unknown_mouse_button_raises(dev):
    b = linux.LinuxBackend()
    with pytest.raises(ValueError, match="unknown mouse button"):
        b.post(OSEvent("mouse_down", button="side"))


def test_double_click_posts_both_pairs(dev):
    b = linux.LinuxBackend()
    for state in (1, 2):  # the event list already holds the down/up pairs
        b.post(OSEvent("mouse_down", button="left", click_state=state))
        b.post(OSEvent("mouse_up", button="left", click_state=state))
    assert dev.events == [
        (linux.EV_KEY, linux.BTN_LEFT, 1), (linux.EV_SYN, 0, 0),
        (linux.EV_KEY, linux.BTN_LEFT, 0), (linux.EV_SYN, 0, 0),
    ] * 2
    assert dev.cmds == []  # no coordinates: the cursor stays put


def test_drag_moves_with_the_button_held(dev):
    b = linux.LinuxBackend()
    b.post(OSEvent("mouse_move", 10, 10))
    b.post(OSEvent("mouse_down", 10, 10, button="left"))
    b.post(OSEvent("mouse_drag", 20, 30))
    b.post(OSEvent("mouse_drag", 30, 50))
    b.post(OSEvent("mouse_up", 30, 50, button="left"))

    assert [cmd for cmd, _kw in dev.cmds] == [
        eval_move(10, 10),
        eval_move(10, 10),
        eval_move(20, 30),
        eval_move(30, 50),
        eval_move(30, 50),
    ]
    assert dev.events == [
        (linux.EV_KEY, linux.BTN_LEFT, 1), (linux.EV_SYN, 0, 0),
        (linux.EV_KEY, linux.BTN_LEFT, 0), (linux.EV_SYN, 0, 0),
    ]


def test_press_ctrl_t_uses_linux_keycodes(dev):
    b = linux.LinuxBackend()
    for e in plan_events(parse_line("press ctrl+t"), None, HeldState()):
        b.post(e)
    assert dev.events == [
        (linux.EV_KEY, 29, 1), (linux.EV_SYN, 0, 0),  # KEY_LEFTCTRL down
        (linux.EV_KEY, 20, 1), (linux.EV_SYN, 0, 0),  # KEY_T down
        (linux.EV_KEY, 20, 0), (linux.EV_SYN, 0, 0),  # KEY_T up
        (linux.EV_KEY, 29, 0), (linux.EV_SYN, 0, 0),  # KEY_LEFTCTRL up
    ]


def test_scroll_maps_cg_line_units_to_linux_wheel(dev):
    b = linux.LinuxBackend()
    b.post(OSEvent("scroll", 10, 20, dx=0, dy=-3))  # CG: dy -3 = 3 lines down
    assert [cmd for cmd, _kw in dev.cmds] == [eval_move(10, 20)]
    assert dev.events == [(linux.EV_REL, linux.REL_WHEEL, -1), (linux.EV_SYN, 0, 0)] * 3

    b.post(OSEvent("scroll", None, None, dx=-2, dy=1))  # CG: dx -2 = right, dy +1 = up
    assert len(dev.cmds) == 1  # no coordinates: no move
    assert dev.events[6:] == [
        (linux.EV_REL, linux.REL_WHEEL, 1), (linux.EV_SYN, 0, 0),
        (linux.EV_REL, linux.REL_HWHEEL, 1), (linux.EV_SYN, 0, 0),
        (linux.EV_REL, linux.REL_HWHEEL, 1), (linux.EV_SYN, 0, 0),
    ]


def test_unicode_runs_wtype_with_the_exact_text(dev):
    b = linux.LinuxBackend()
    b.post(OSEvent("unicode", text="ñ@€"))
    assert dev.cmds[0][0] == ["wtype", "-d", "12", "--", "ñ@€"]
    assert dev.cmds[0][1]["timeout"] == 10 + 3 * 12 / 1000  # grows with the per-key delay
    assert dev.opened == []  # text needs no virtual device


def test_wtype_failure_raises_oserror_with_stderr(dev):
    dev.run_result = SimpleNamespace(returncode=1, stdout="", stderr="wtype: cannot connect")
    b = linux.LinuxBackend()
    with pytest.raises(OSError, match="cannot connect"):
        b.post(OSEvent("unicode", text="hola"))


def test_missing_wtype_raises_oserror(dev):
    dev.run_exc = FileNotFoundError(2, "No such file or directory")
    b = linux.LinuxBackend()
    with pytest.raises(OSError, match="wtype not found"):
        b.post(OSEvent("unicode", text="hola"))


def test_wtype_marks_own_input_during_the_call(dev):
    # wtype makes Hyprland fire the Esc brake's bind once per call: the whole
    # call must run inside a selfinput.own_input() window.
    seen = []
    dev.run_hook = lambda argv: seen.append(linux.selfinput.own_escape_recent())
    b = linux.LinuxBackend()
    b.post(OSEvent("unicode", text="ñ@€"))
    assert [cmd for cmd, _kw in dev.cmds] == [["wtype", "-d", "12", "--", "ñ@€"]]
    assert seen == [True]  # our own input while wtype runs
    assert linux.selfinput.own_escape_recent()  # the window outlives the call


def test_wtype_failure_still_marks_own_input(dev):
    dev.run_result = SimpleNamespace(returncode=1, stdout="", stderr="wtype: cannot connect")
    b = linux.LinuxBackend()
    with pytest.raises(OSError, match="cannot connect"):
        b.post(OSEvent("unicode", text="hola"))
    assert linux.selfinput.own_escape_recent()  # marked even when wtype fails


def test_own_input_window_for_the_brake():
    selfinput = linux.selfinput
    selfinput.reset()
    t = time.monotonic()
    assert not selfinput.own_escape_recent(now=t)
    with selfinput.own_input():
        # active during: True even with a clock far past any window
        assert selfinput.own_escape_recent(now=t + 1000)
        with selfinput.own_input():  # nesting counts, it is not a flag
            pass
        assert selfinput.own_escape_recent(now=t + 1000)  # outer context still running
    t_end = time.monotonic()  # ~ the exit mark
    assert selfinput.own_escape_recent(now=t_end + 0.1)  # just after: True
    assert not selfinput.own_escape_recent(now=t_end + selfinput.WINDOW_S + 0.1)  # past the window


def test_escape_key_down_marks_own_escape(dev, monkeypatch):
    calls = []
    monkeypatch.setattr(linux.selfinput, "mark_own_escape", lambda: calls.append(1))
    b = linux.LinuxBackend()
    b.post(OSEvent("key_down", key="escape", keycode=KEY_CODES["escape"]))
    b.post(OSEvent("key_up", key="escape", keycode=KEY_CODES["escape"]))
    assert calls == [1]  # only the down press is marked
    assert dev.events[0] == (linux.EV_KEY, 1, 1)  # KEY_ESC down


def test_key_map_covers_every_shared_name():
    assert set(KEY_CODES) - set(linux.LINUX_KEYCODES) == {"fn", "help"}
    assert linux.LINUX_KEYCODES["a"] == 30
    assert linux.LINUX_KEYCODES["t"] == 20
    assert linux.LINUX_KEYCODES["cmd"] == 125  # KEY_LEFTMETA
    assert linux.LINUX_KEYCODES["option"] == 56  # KEY_LEFTALT
    assert linux.LINUX_KEYCODES["control"] == 29  # KEY_LEFTCTRL
    assert linux.LINUX_KEYCODES["delete"] == 14  # Backspace on a Mac keyboard
    assert linux.LINUX_KEYCODES["forwarddelete"] == 111  # Delete
    assert linux.LINUX_KEYCODES["return"] == 28  # KEY_ENTER
    assert linux.LINUX_KEYCODES["escape"] == 1  # KEY_ESC


def test_unmapped_key_raises_value_error(dev):
    b = linux.LinuxBackend()
    with pytest.raises(ValueError, match="unavailable key"):
        b.post(OSEvent("key_down", key="fn", keycode=KEY_CODES["fn"]))


def test_move_tries_lua_eval_first_and_caches_it(dev):
    b = linux.LinuxBackend()
    b.post(OSEvent("mouse_move", 10, 20))
    assert [cmd for cmd, _kw in dev.cmds] == [eval_move(10, 20)]
    assert dev.cmds[0][1]["timeout"] == 2
    b.post(OSEvent("mouse_move", 30, 40))  # cached eval: no second probe
    assert [cmd for cmd, _kw in dev.cmds] == [eval_move(10, 20), eval_move(30, 40)]


def test_old_hyprland_falls_back_to_movecursor_and_caches_it(dev):
    dev.run_queue = [
        SimpleNamespace(returncode=0, stdout="unknown request", stderr=""),  # hyprlang build
        SimpleNamespace(returncode=0, stdout="ok", stderr=""),
    ]
    b = linux.LinuxBackend()
    b.post(OSEvent("mouse_move", 10, 20))
    assert [cmd for cmd, _kw in dev.cmds] == [
        eval_move(10, 20),
        ["hyprctl", "dispatch", "movecursor", "10", "20"],
    ]
    b.post(OSEvent("mouse_move", 30, 40))  # cached dispatch: eval never retried
    assert [cmd for cmd, _kw in dev.cmds] == [
        eval_move(10, 20),
        ["hyprctl", "dispatch", "movecursor", "10", "20"],
        ["hyprctl", "dispatch", "movecursor", "30", "40"],
    ]


def test_both_move_methods_failing_raises_oserror_with_the_text(dev):
    dev.run_queue = [
        SimpleNamespace(returncode=0, stdout="unknown request", stderr=""),
        SimpleNamespace(returncode=7, stdout="error: ... ) expected near ...", stderr=""),
    ]
    b = linux.LinuxBackend()
    with pytest.raises(OSError, match="expected near"):
        b.post(OSEvent("mouse_move", 10, 20))


def test_eval_error_other_than_unknown_request_raises_oserror(dev):
    dev.run_result = SimpleNamespace(returncode=1, stdout="error: bad dispatch", stderr="")
    b = linux.LinuxBackend()
    with pytest.raises(OSError, match="bad dispatch"):
        b.post(OSEvent("mouse_move", 1, 2))


def test_error_stdout_with_exit_code_zero_still_raises(dev):
    # hyprctl sometimes returns 0 with an error on stdout: only "ok" counts.
    dev.run_result = SimpleNamespace(returncode=0, stdout="error: ... ) expected near ...", stderr="")
    b = linux.LinuxBackend()
    with pytest.raises(OSError, match="expected near"):
        b.post(OSEvent("mouse_move", 1, 2))


def test_missing_hyprctl_raises_oserror(dev):
    dev.run_exc = FileNotFoundError(2, "No such file or directory")
    b = linux.LinuxBackend()
    with pytest.raises(OSError, match="hyprctl not found"):
        b.post(OSEvent("mouse_move", 1, 2))


def test_sleep_event_only_sleeps(dev):
    b = linux.LinuxBackend()
    b.post(OSEvent("sleep", ms=250))
    assert dev.sleeps == [0.25]
    assert dev.opened == [] and dev.cmds == []


def test_unknown_event_kind_raises(dev):
    b = linux.LinuxBackend()
    with pytest.raises(ValueError, match="unknown event kind"):
        b.post(OSEvent("bogus"))


def test_close_destroys_device_and_reopens_lazily(dev):
    b = linux.LinuxBackend()
    b.post(OSEvent("key_down", key="a", keycode=0))
    assert dev.atexit == [b.close]  # cleanup registered for interpreter exit

    b.close()
    b.close()  # idempotent
    assert [(fd, req) for fd, req, _arg in dev.ioctls if req == linux.UI_DEV_DESTROY] == [(dev.fd, linux.UI_DEV_DESTROY)]
    assert dev.closes == [dev.fd]

    b.post(OSEvent("key_down", key="b", keycode=0))  # lazily recreated
    assert len(dev.opened) == 2


def test_backend_factory_returns_linux_backend(monkeypatch):
    from freefall.act import backend
    from freefall.act.quartz import DryRunBackend

    monkeypatch.setattr(backend, "sys", SimpleNamespace(platform="linux"))
    instance = backend.live_backend()
    assert isinstance(instance, linux.LinuxBackend)
    assert instance.name == "uinput"
    assert instance._fd is None  # constructed without touching the device
    # dry-run never touches the platform backend
    assert isinstance(backend.make_input_backend(False), DryRunBackend)
