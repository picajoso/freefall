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
    async def no_clients():
        return None  # client list unknown: the target re-check has no "before"

    monkeypatch.setattr(loop, "_visible_clients", no_clients)

    async def no_window_at(*a):
        return None  # window under a point unknown: the re-check cannot run

    monkeypatch.setattr(loop, "_window_at", no_window_at)

    async def no_focus_identity():
        return None  # focused identity unknown: keys are never held

    monkeypatch.setattr(loop, "_focused_identity", no_focus_identity)

    async def not_an_agent_console():
        return False  # the focused window never looks like an AI-agent
                      # console: the guard never holds on the real desktop

    monkeypatch.setattr(loop, "_agent_console_focused", not_an_agent_console)

    async def not_own_console(*a):
        return False  # Freefall's own console is never seen: the own-console
                      # guard never holds on the real desktop

    monkeypatch.setattr(loop, "_own_console_focused", not_own_console)
    monkeypatch.setattr(loop, "_own_console_at", not_own_console)

    async def no_dialog_at(*a):
        return None  # Freefall dialogs unknown: the click guard never blocks
    monkeypatch.setattr(loop, "_freefall_dialog_at", no_dialog_at)

    async def no_dialog_open():
        return None  # dialog state unknown: the planner context says nothing
    monkeypatch.setattr(loop, "_freefall_dialog_open", no_dialog_open)


@pytest.fixture(autouse=True)
def _no_real_hyprland_binds(monkeypatch):
    from freefall import hyprbinds

    monkeypatch.setattr(hyprbinds, "_binds", [])
