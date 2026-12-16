"""Launch-combo detection: the binds whose app needs the longer wait."""
from freefall import hyprbinds


def _bind(modmask, key, description):
    return {"modmask": modmask, "key": key, "description": description}


# Shapes taken from this machine's real binds (hyprctl binds -j).
BINDS = [
    _bind(64, "Return", "Terminal"),
    _bind(64, "Space", "Omarchy menu"),
    _bind(65, "F", "File manager"),
    _bind(65, "Return", "Browser"),
    _bind(64, "N", "Editor"),
    _bind(64, "E", "Email"),
    _bind(64, "W", "Close window"),
    _bind(64, "Q", "Close window"),
    _bind(64, "O", "Toggle menu"),
    _bind(64, "F", "Full screen"),
    _bind(0, "PowerOff", "Power menu"),
]


def test_launch_combos_open_an_app_or_the_menu(monkeypatch):
    monkeypatch.setattr(hyprbinds, "_binds", BINDS)
    assert hyprbinds.is_launch_combo(frozenset({"cmd", "return"})), "Terminal"
    assert hyprbinds.is_launch_combo(frozenset({"cmd", "space"})), "Omarchy menu"
    assert hyprbinds.is_launch_combo(frozenset({"cmd", "shift", "f"})), "File manager"
    assert hyprbinds.is_launch_combo(frozenset({"cmd", "shift", "return"})), "Browser"
    assert hyprbinds.is_launch_combo(frozenset({"cmd", "n"})), "Editor"
    assert hyprbinds.is_launch_combo(frozenset({"cmd", "e"})), "Email"


def test_close_window_and_toggles_are_not_launch_combos(monkeypatch):
    monkeypatch.setattr(hyprbinds, "_binds", BINDS)
    # "Close window" has no launch word at all: the word list keeps it out.
    assert not hyprbinds.is_launch_combo(frozenset({"cmd", "w"}))
    assert not hyprbinds.is_launch_combo(frozenset({"cmd", "q"}))
    # A toggle that says "menu" is still a toggle, and "full screen" no word.
    assert not hyprbinds.is_launch_combo(frozenset({"cmd", "o"}))
    assert not hyprbinds.is_launch_combo(frozenset({"cmd", "f"}))
    # A destructive bind is never a launcher, launch word or not ("Power menu").
    assert not hyprbinds.is_launch_combo(frozenset({"poweroff"}))


def test_no_binds_no_launch_combos(monkeypatch):
    # Empty when hyprctl is unavailable: nothing counts as a launcher.
    monkeypatch.setattr(hyprbinds, "_binds", [])
    assert not hyprbinds.is_launch_combo(frozenset({"cmd", "return"}))