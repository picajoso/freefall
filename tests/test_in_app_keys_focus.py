"""In-app keystrokes need the named app's window to hold the focus.

The 2026-12-20 18:29 session was the failure: the task said "Abre una
pestaña con Gmail en Firefox", Chromium held the keyboard focus (the HEY
PWA window left over from earlier work), and `press ctrl+t` — not typed
text, not a bare Enter — slipped past the wrong-focus brake and opened
the tab in Chromium. The brake now covers every in-app keystroke; super
combos and the machine's launch binds stay free (they are how the model
reaches the app), and a click dispatched earlier in the same turn stands
the brake down once (stale-focus race), never the safety holds.
Offline like the other focus tests: monkeypatched Hyprland, dry backend.
"""
import asyncio

import freefall.brain.loop as loop

from test_brain import make


def _focus(monkeypatch, window: str):
    async def fake_focus():
        return window

    monkeypatch.setattr(loop, "_focused_window", fake_focus)


def test_ctrl_t_is_held_when_the_task_names_firefox_and_chromium_has_the_focus(monkeypatch):
    # The exact 18:29 order, end to end: no key may reach Chromium.
    _focus(monkeypatch, 'chrome-app.hey.com__-Default "Imbox"')
    events = []
    brain, provider, backend, _ = make('press ctrl+t\ntype "gmail.com"\npress return\n',
                                       max_turns=1, dry_run=False)
    brain._log = lambda type_, **fields: events.append(type_)
    asyncio.run(brain.run("Abre una pestaña con Gmail en Firefox"))
    assert not any(e.kind in ("key_down", "unicode") for e in backend.posted), \
        "ctrl+t (or the typing) landed in Chromium"
    assert events.count("wrong_focus") == 3  # all three lines braked
    assert any("NOT run" in f and "Firefox" in f for f in brain.feedback)


def test_ctrl_t_runs_when_the_named_app_is_focused(monkeypatch):
    _focus(monkeypatch, 'firefox "Mozilla Firefox"')
    brain, provider, backend, _ = make('press ctrl+t\n', max_turns=1, dry_run=False)
    asyncio.run(brain.run("Abre una pestaña en Firefox"))
    assert any(e.kind == "key_down" for e in backend.posted)


def test_super_combos_and_plain_keys_are_outside_the_brake(monkeypatch):
    # super+shift+b is the machine's browser launch bind: pressing it is HOW
    # the model reaches Firefox, so it never counts as a wrong-app action
    # even when Chromium holds the focus. (The launch-table lookup is not
    # part of this contract: the super exemption alone carries it offline.)
    _focus(monkeypatch, 'chrome-app.hey.com__-Default "Imbox"')
    brain, provider, backend, _ = make('press super+shift+b\n', max_turns=1, dry_run=False)
    asyncio.run(brain.run("Abre Firefox"))
    assert any(e.kind == "key_down" for e in backend.posted)


def test_a_click_earlier_in_the_turn_stands_the_brake_down(monkeypatch):
    # Same-turn focus flow: click Firefox's center, then ctrl+t. The focus
    # check for the press may still see the stale (Chromium) focus — the
    # brake must not punish the flow; the next turn's effect check verifies
    # where the keys really landed.
    _focus(monkeypatch, 'chrome-app.hey.com__-Default "Imbox"')
    brain, provider, backend, _ = make('click 321 371\npress ctrl+t\n', max_turns=1,
                                       dry_run=False, early_done_threshold=None)
    asyncio.run(brain.run("Abre una pestaña en Firefox"))
    assert any(e.kind == "key_down" for e in backend.posted)
    # Across turns the brake is back: a press with no click before it is
    # held again (fresh brain, fresh turn).
    brain2, _, backend2, _ = make('press ctrl+t\n', max_turns=1, dry_run=False)
    asyncio.run(brain2.run("Abre una pestaña en Firefox"))
    assert not any(e.kind == "key_down" for e in backend2.posted)


def test_esc_and_alt_f4_count_as_in_app_keys(monkeypatch):
    # esc dismisses in-app dialogs; alt+f4 kills the focused app: both are
    # wrong-app actions under a mismatched focus, both are braked.
    _focus(monkeypatch, 'chrome-app.hey.com__-Default "Imbox"')
    brain, provider, backend, _ = make('press alt+f4\n', max_turns=1, dry_run=False)
    asyncio.run(brain.run("Cierra el diálogo de Firefox"))
    assert not any(e.kind == "key_down" for e in backend.posted)
