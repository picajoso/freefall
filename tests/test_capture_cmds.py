"""`snap` and `record`: the planner's look-at-the-screen-as-a-file commands.

Every test is offline: the parser is pure, the coordinate mapping is pure
math, and the subprocess side runs through the injectable runner/popen of
act/capture_tools.py faked here — no real grim, wl-copy, hyprctl or screen
recorder is ever spawned, and no test writes outside its tmp_path (HOME is
re-pointed there). The brain-level tests reuse the build() pattern of
test_find_snap.py: a dry-run brain with the printed lines and feedback
captured, one line through _dispatch.
"""
from __future__ import annotations

import pytest

from freefall.commands import Command, Rejected, format_command, parse_all, parse_line


# ------------------------------------------------------------------ grammar


def test_snap_parses_a_region_a_bare_line_and_its_aliases():
    cmd = parse_line("snap 10 20 100 200", width=640, height=480)
    assert isinstance(cmd, Command) and cmd.verb == "snap"
    assert cmd.args == {"x1": 10, "y1": 20, "x2": 100, "y2": 200}
    assert format_command(cmd) == "snap 10 20 100 200"
    bare = parse_line("snap", width=640, height=480)
    assert bare.args == {"region": None} and format_command(bare) == "snap"
    for alias in ("screenshot", "screengrab"):
        aliased = parse_line(f"{alias} 1 2 3 4", width=640, height=480)
        assert isinstance(aliased, Command) and aliased.verb == "snap"
        assert aliased.args == {"x1": 1, "y1": 2, "x2": 3, "y2": 4}


def test_snap_rejects_bad_regions():
    for line in ("snap 10 20", "snap 10 20 100 200 300", "snap a b c d",
                 "snap -5 0 10 10", "snap 0 0 700 480", "snap 0 0 640 480"):
        parsed = parse_line(line, width=640, height=480)
        assert isinstance(parsed, Rejected), line
    # A region whose corners are reversed is fine: the capture normalises it.
    assert parse_line("snap 100 200 10 20", width=640, height=480).args["x1"] == 100


def test_record_parses_seconds_within_the_bounds():
    for n in (1, 5, 30):
        cmd = parse_line(f"record {n}", width=640, height=480)
        assert isinstance(cmd, Command) and cmd.args == {"seconds": n}
        assert format_command(cmd) == f"record {n}"
    for line in ("record 0", "record 31", "record -3", "record abc", "record 5 6", "record"):
        assert isinstance(parse_line(line, width=640, height=480), Rejected), line
    aliased = parse_line("screenrecord 10", width=640, height=480)
    assert isinstance(aliased, Command) and aliased.verb == "record"


def test_snap_region_converts_from_the_grid_exactly_like_drag():
    # The region is written in the same space as click/drag: on the 0-1000
    # grid the corners become frame pixels with the same numbers a drag gets.
    snap = parse_all("snap 100 200 300 400", width=1280, height=720, space="norm1000")[0]
    drag = parse_all("drag 100 200 300 400", width=1280, height=720, space="norm1000")[0]
    assert snap.args == drag.args == {"x1": 128, "y1": 144, "x2": 384, "y2": 288}
    assert snap.raw == "snap 128 144 384 288" and snap.source == "snap 100 200 300 400"
    # Bare snap carries no coordinates: the grid leaves it alone.
    bare = parse_all("snap", width=1280, height=720, space="norm1000")[0]
    assert bare.args == {"region": None} and bare.raw == "snap"
