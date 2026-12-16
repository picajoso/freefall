import pytest


@pytest.fixture(autouse=True)
def _no_real_hyprland_focus(monkeypatch):
    """Tests never ask the real compositor which window is focused, which
    binds toggle or which windows are open: results would depend on the
    developer's desktop. Tests that need them patch these themselves."""
    import freefall.brain.loop as loop

    async def unknown_focus():
        return None  # focus unknown (the API's "no lo sé"): never blocks typing

    monkeypatch.setattr(loop, "_focused_window", unknown_focus)
    monkeypatch.setattr(loop, "_toggle_combos", lambda: set())

    async def no_windows(*a):
        return []

    monkeypatch.setattr(loop, "_window_lines", no_windows)

    async def no_snapshot():
        return None  # window snapshot unknown: the OS evidence has nothing to diff

    monkeypatch.setattr(loop, "_window_snapshot", no_snapshot)

    async def no_addresses():
        return None  # window list unknown: a launch watch relies on frames only

    monkeypatch.setattr(loop, "_window_addresses", no_addresses)

    async def no_pixel_mask(frame):
        return []  # no bar/dialog mask: the loop's pixel comparisons run unmasked

    monkeypatch.setattr(loop, "_pixel_mask", no_pixel_mask)


@pytest.fixture(autouse=True)
def _no_real_hyprland_binds(monkeypatch):
    from freefall import hyprbinds

    monkeypatch.setattr(hyprbinds, "_binds", [])
