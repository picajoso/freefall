"""The find-snap off a window-scoped find: the stored _find_result centres
must stay FRAME pixels (ocr_region maps the crop's words back), so a click
the model aimed near one still runs at the exact centre, like today.
Offline: same seams as test_find_region.py plus the live-mode OS evidence
helpers, which would otherwise ask Hyprland."""

import asyncio

from test_find_region import make, wire  # the same brain and seams


def test_find_snap_works_off_a_region_hit(monkeypatch):
    wire(monkeypatch)  # the region path finds "Descargar" at centre (275, 61)

    async def no_focus():
        return None  # live mode asks Hyprland for OS evidence: never here

    from freefall.brain import loop as loop_mod

    monkeypatch.setattr(loop_mod, "_focused_window", no_focus)
    monkeypatch.setattr(loop_mod, "_window_snapshot", no_focus)
    brain = make(['find "Descargar"\n', "click 280 65\n", 'done "ok"\n'],
                 app_response_timeout_s=0.05)
    executed = []
    real = brain.executor.execute

    async def execute(cmd, fr):
        executed.append(cmd)
        return await real(cmd, fr)

    brain.executor.execute = execute
    result = asyncio.run(brain.run("click the download button"))
    assert result.status == "done"
    clicks = [c for c in executed if c.verb == "click"]
    assert len(clicks) == 1
    # 5 px from the verified centre, inside the box grown by the margin:
    # the click leaves at the centre — a frame pixel, the region mapped back.
    assert (clicks[0].args["x"], clicks[0].args["y"]) == (275, 61)
