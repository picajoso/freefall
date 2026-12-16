import pytest


@pytest.fixture(autouse=True)
def _no_real_hyprland_focus(monkeypatch):
    """Tests never ask the real compositor which window is focused or which
    binds toggle: results would depend on the developer's desktop. Tests that
    need them patch these themselves."""
    import freefall.brain.loop as loop

    async def no_focus():
        return ""

    monkeypatch.setattr(loop, "_focused_window", no_focus)
    monkeypatch.setattr(loop, "_toggle_combos", lambda: set())

    async def no_windows(*a):
        return []

    monkeypatch.setattr(loop, "_window_lines", no_windows)


@pytest.fixture(autouse=True)
def _no_real_hyprland_binds(monkeypatch):
    from freefall import hyprbinds

    monkeypatch.setattr(hyprbinds, "_binds", [])
