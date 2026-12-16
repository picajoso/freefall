"""The confirmation crop and the dialog choice.

Everything here runs against synthetic frames and fake subprocesses: the GTK
dialog is never opened and zenity is never executed, so the tests work on any
machine (the rules forbid opening windows from tests anyway)."""
import asyncio
import stat
from io import BytesIO
from pathlib import Path

import pytest
from PIL import Image

from freefall.commands import parse_line
from freefall.safety import gate as g
from freefall.types import Frame


def make_frame(width=1280, height=720, color=(90, 110, 140)) -> Frame:
    """A real JPEG frame of one solid color: the crop checks read pixels."""
    img = Image.new("RGB", (width, height), color)
    buf = BytesIO()
    img.save(buf, "JPEG", quality=90)
    return Frame(jpeg=buf.getvalue(), width=width, height=height, t=1.0)


def load_png(data: bytes) -> Image.Image:
    return Image.open(BytesIO(data))


def is_red(px) -> bool:
    r, gr, b = px[:3]
    return r > 200 and gr < 80 and b < 80


def fake_subprocess(monkeypatch, calls, *, gtk_rc=0, dialog_rc=0, dialog_error=None,
                    inspect_dialog=None):
    """A create_subprocess_exec stand-in that never runs anything. The GTK
    availability check returns gtk_rc; the dialog invocation optionally
    inspects the crop while the dialog would be up (the temp file must exist
    then), then answers dialog_rc or raises dialog_error."""

    async def fake(*cmd, **kw):
        calls.append(tuple(cmd))
        if len(cmd) > 1 and cmd[1] == "-c":  # the one-time /usr/bin/python3 check
            rc = gtk_rc

            class Check:
                returncode = rc  # the gate reads it after wait(), like a real process
                async def wait(self):
                    return rc
            return Check()
        if inspect_dialog is not None:
            inspect_dialog(tuple(cmd))
        if dialog_error is not None:
            raise dialog_error

        class Dialog:
            returncode = dialog_rc
            async def wait(self):
                return dialog_rc
        return Dialog()

    monkeypatch.setattr(asyncio, "create_subprocess_exec", fake)


def crop_snapshot(store):
    """Read the crop while the dialog is up: the temp file must exist then."""

    def inspect(cmd):
        assert "--image" in cmd, "the dialog invocation must carry the crop"
        path = Path(cmd[cmd.index("--image") + 1])
        store["mode"] = stat.S_IMODE(path.stat().st_mode)
        store["png"] = path.read_bytes()
        store["path"] = path

    return inspect


@pytest.fixture(autouse=True)
def _fresh_gtk_cache():
    """The GTK availability check is cached once per process; no test may
    inherit another test's answer."""
    g._GTK_DIALOG_OK = None
    yield
    g._GTK_DIALOG_OK = None


# --------------------------------------------------------------- the crop


def test_crop_is_the_configured_size_with_the_marker_at_the_point():
    png = g.crop_point_png(make_frame(), 640, 360)
    img = load_png(png)
    assert img.size == (g.CONFIRM_CROP_W, g.CONFIRM_CROP_H) == (480, 216)
    # the crosshair runs through the marked point: the crop center is red
    assert is_red(img.getpixel((240, 108)))
    # far from the marker the frame color survives: the crop shows the area,
    # not a wall of red
    assert not is_red(img.getpixel((5, 5)))


def test_crop_is_clamped_to_the_frame_edges():
    frame = make_frame()
    # near the top-left corner the box cannot go negative: the point sits at
    # (10, 10) inside the crop instead of being lost off-frame
    img = load_png(g.crop_point_png(frame, 10, 10))
    assert img.size == (480, 216)
    assert is_red(img.getpixel((10, 10)))
    # near the bottom-right corner the box shifts to the frame edge
    img = load_png(g.crop_point_png(frame, 1270, 710))
    assert img.size == (480, 216)
    assert is_red(img.getpixel((470, 206)))  # (1270-800, 710-504)


def test_frame_smaller_than_the_crop_yields_the_whole_frame():
    img = load_png(g.crop_point_png(make_frame(300, 150), 150, 75))
    assert img.size == (300, 150)
    assert is_red(img.getpixel((150, 75)))


def test_action_point_per_verb():
    assert g.action_point(parse_line("click 100 200")) == (100, 200)
    assert g.action_point(parse_line("double 10 20")) == (10, 20)
    # a drag marks the press, not the release
    assert g.action_point(parse_line("drag 10 20 300 400")) == (10, 20)
    assert g.action_point(parse_line("scroll 100 200 0 -3")) == (100, 200)
    assert g.action_point(parse_line("hold mouse"), pointer=(55, 66)) == (55, 66)
    assert g.action_point(parse_line("hold mouse")) is None  # pointer never seen
    assert g.action_point(parse_line('type "hola"')) is None
    assert g.action_point(parse_line("press return")) is None


# ------------------------------------------------------- dialog selection


def test_desktop_confirm_prefers_the_gtk_dialog_and_passes_the_crop(monkeypatch, tmp_path):
    script = tmp_path / "freefall_confirm.py"
    script.write_text("# stand-in\n")
    monkeypatch.setenv("FREEFALL_CONFIRM_DIALOG", str(script))
    monkeypatch.setenv("FREEFALL_UI_LANG", "en")
    calls, seen = [], {}
    fake_subprocess(monkeypatch, calls, inspect_dialog=crop_snapshot(seen))
    frame = make_frame()
    target = g.ConfirmTarget(frame, (640, 360))
    assert asyncio.run(g.desktop_confirm(parse_line("click 640 360"),
                                         g.Verdict("confirm", "risk 0.90"), target)) is True
    assert len(calls) == 2  # the one-time GTK check, then the dialog
    assert calls[0][:2] == ("/usr/bin/python3", "-c")
    dialog = calls[1]
    assert dialog[0] == "/usr/bin/python3" and dialog[1] == str(script)
    body = dialog[dialog.index("--text") + 1]
    assert "click 640 360" in body and "risk 0.90" in body
    assert dialog[dialog.index("--yes") + 1] == "Yes, do it"
    assert dialog[dialog.index("--no") + 1] == "No"
    assert dialog[dialog.index("--timeout") + 1] == "60"
    # the crop was there while the dialog was up: a real PNG of the frame
    # area around the point, readable only by this user
    assert seen["mode"] == 0o600
    img = load_png(seen["png"])
    assert img.size == (480, 216) and is_red(img.getpixel((240, 108)))
    # and gone once the dialog ended
    assert not seen["path"].exists()


def test_desktop_confirm_gtk_dialog_has_no_image_without_a_point(monkeypatch, tmp_path):
    script = tmp_path / "freefall_confirm.py"
    script.write_text("# stand-in\n")
    monkeypatch.setenv("FREEFALL_CONFIRM_DIALOG", str(script))
    monkeypatch.setenv("FREEFALL_UI_LANG", "en")
    calls = []

    def inspect(cmd):
        assert "--image" not in cmd, "keys and text have no screen point to show"

    fake_subprocess(monkeypatch, calls, inspect_dialog=inspect)
    # a frame but no point (a key press), and a point but no frame
    target = g.ConfirmTarget(make_frame(), None)
    assert asyncio.run(g.desktop_confirm(parse_line("press return"),
                                         g.Verdict("confirm", "risk"), target)) is True
    target = g.ConfirmTarget(None, (100, 200))
    assert asyncio.run(g.desktop_confirm(parse_line("click 100 200"),
                                         g.Verdict("confirm", "risk"), target)) is True
    # the availability check ran once (cached) and each ask got a dialog
    assert len(calls) == 3


def test_desktop_confirm_falls_back_to_zenity_when_system_python_lacks_gtk(monkeypatch, tmp_path):
    script = tmp_path / "freefall_confirm.py"
    script.write_text("# stand-in\n")
    monkeypatch.setenv("FREEFALL_CONFIRM_DIALOG", str(script))
    calls = []
    fake_subprocess(monkeypatch, calls, gtk_rc=1)  # the gi import check fails
    assert asyncio.run(g.desktop_confirm(parse_line("click 100 200"),
                                         g.Verdict("confirm", "risk"))) is True
    assert len(calls) == 2  # the check, then zenity
    zenity = calls[1]
    assert zenity[0] == "zenity" and "--default-cancel" in zenity
    assert "--image" not in zenity  # zenity cannot show the crop


def test_desktop_confirm_uses_zenity_when_the_script_is_missing(monkeypatch, tmp_path):
    monkeypatch.setenv("FREEFALL_CONFIRM_DIALOG", str(tmp_path / "nope.py"))
    calls = []
    fake_subprocess(monkeypatch, calls)
    assert asyncio.run(g.desktop_confirm(parse_line("click 100 200"),
                                         g.Verdict("confirm", "risk"))) is True
    assert len(calls) == 1 and calls[0][0] == "zenity"  # no check, no GTK path


# ------------------------------------------------- the temp crop lifecycle


def test_temp_crop_png_is_removed_when_the_dialog_answers_no(monkeypatch, tmp_path):
    script = tmp_path / "freefall_confirm.py"
    script.write_text("# stand-in\n")
    monkeypatch.setenv("FREEFALL_CONFIRM_DIALOG", str(script))
    calls, seen = [], {}
    fake_subprocess(monkeypatch, calls, dialog_rc=1, inspect_dialog=crop_snapshot(seen))
    target = g.ConfirmTarget(make_frame(), (640, 360))
    assert asyncio.run(g.desktop_confirm(parse_line("click 640 360"),
                                         g.Verdict("confirm", "risk"), target)) is False
    assert not seen["path"].exists()


def test_temp_crop_png_is_removed_when_the_dialog_fails_to_start(monkeypatch, tmp_path):
    script = tmp_path / "freefall_confirm.py"
    script.write_text("# stand-in\n")
    monkeypatch.setenv("FREEFALL_CONFIRM_DIALOG", str(script))
    calls, seen = [], {}
    fake_subprocess(monkeypatch, calls, dialog_error=OSError("spawn failed"),
                    inspect_dialog=crop_snapshot(seen))
    target = g.ConfirmTarget(make_frame(), (640, 360))
    assert asyncio.run(g.desktop_confirm(parse_line("click 640 360"),
                                         g.Verdict("confirm", "risk"), target)) is False
    assert not seen["path"].exists()


def test_a_broken_frame_does_not_block_the_question(monkeypatch, tmp_path):
    script = tmp_path / "freefall_confirm.py"
    script.write_text("# stand-in\n")
    monkeypatch.setenv("FREEFALL_CONFIRM_DIALOG", str(script))
    calls = []
    fake_subprocess(monkeypatch, calls)  # no --image inspection: no crop is made
    # a frame whose jpeg is not an image: the crop fails, the dialog runs
    # without the crop rather than the question dying with it
    target = g.ConfirmTarget(Frame(jpeg=b"not a jpeg", width=640, height=360, t=1.0), (10, 10))
    assert asyncio.run(g.desktop_confirm(parse_line("click 10 10"),
                                         g.Verdict("confirm", "risk"), target)) is True
    assert len(calls) == 2 and "--image" not in calls[1]


# --------------------------------------------------- gate -> confirm flow


def test_finalize_gives_confirm_the_frame_and_the_point():
    seen = {}

    async def confirm(cmd, verdict, target):
        seen["target"] = target
        return False

    frame = make_frame()
    gate = g.SafetyGate(None, live=True, confirm=confirm)
    v = asyncio.run(gate.check(parse_line("click 100 200"), frame))
    assert v.action == "deny" and "(not confirmed)" in v.reason
    assert seen["target"].point == (100, 200)
    assert seen["target"].frame is frame


def test_finalize_gives_confirm_no_point_for_keys():
    seen = {}

    async def confirm(cmd, verdict, target):
        seen["target"] = target
        return False

    frame = make_frame()
    gate = g.SafetyGate(None, live=True, confirm=confirm)
    v = asyncio.run(gate.check(parse_line("press return"), frame))
    assert v.action == "deny"
    assert seen["target"].point is None


def test_hold_mouse_marks_the_tracked_pointer():
    seen = {}

    async def confirm(cmd, verdict, target):
        seen["target"] = target
        return False

    frame = make_frame()
    gate = g.SafetyGate(None, live=True, confirm=confirm)
    gate.last_point = (77, 88)
    v = asyncio.run(gate.finalize(parse_line("hold mouse"), g.Verdict("confirm", "risk"), frame))
    assert v.action == "deny"
    assert seen["target"].point == (77, 88)
    # without a pointer position there is no point, and no marker
    gate2 = g.SafetyGate(None, live=True, confirm=confirm)
    asyncio.run(gate2.finalize(parse_line("hold mouse"), g.Verdict("confirm", "risk"), frame))
    assert seen["target"].point is None
