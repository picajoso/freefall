#!/usr/bin/env python3
"""Yes/No confirmation window for Freefall (system python3 + GTK 4).

The brain runs inside a virtualenv without PyGObject, so the confirmation
window lives here and runs under /usr/bin/python3, which carries gi + GTK 4
on this Linux install. The safety gate (src/freefall/safety/gate.py) starts
it when there is no terminal to ask in: the question goes as --text and, for
an action with a known screen point, a PNG crop around that point as
--image, so the user sees exactly what will be touched before answering.

Safety defaults: the "No" button takes the focus (Enter answers No), Escape
answers No, closing the window counts as No, and --timeout seconds without
an answer count as No. Exit status 0 means yes; anything else means no.
"""
from __future__ import annotations

import argparse
import sys

import gi

gi.require_version("Gtk", "4.0")
gi.require_version("Gdk", "4.0")
gi.require_version("Gio", "2.0")
from gi.repository import Gdk, Gio, GLib, Gtk  # noqa: E402  (imported after require_version)

# GApplication rejects "freefall-confirm" (GLib requires a D-Bus well-known
# name, and dashes are not allowed there), so the Wayland app id has to be
# the dotted form; the X11 WM class keeps the freefall-confirm spelling via
# prgname below. Window rules should match app_id:org.freefall.confirm or the
# "Freefall" title.
APP_ID = "org.freefall.confirm"
WM_CLASS = "freefall-confirm"
TITLE = "Freefall"


def _parse_args(argv=None):
    ap = argparse.ArgumentParser(prog="freefall-confirm",
                                 description="Freefall yes/no confirmation window")
    ap.add_argument("--text", default="", help="the question to ask")
    ap.add_argument("--image", default=None,
                    help="PNG crop around the point the action will act on")
    ap.add_argument("--yes", default="Yes", help="label of the yes button")
    ap.add_argument("--no", default="No", help="label of the no button (the default answer)")
    ap.add_argument("--timeout", type=float, default=60.0,
                    help="seconds without an answer count as no")
    return ap.parse_args(argv)


def build(app: Gtk.Application, args, answer):
    """The dialog widget tree, built but not shown; returns (window, no button).
    Kept separate from main() so the widget API can be checked headlessly,
    without opening a window."""
    win = Gtk.ApplicationWindow(application=app)
    win.set_title(TITLE)
    win.set_default_size(640, 480)

    box = Gtk.Box(orientation=Gtk.Orientation.VERTICAL, spacing=14)
    box.set_margin_top(18)
    box.set_margin_bottom(18)
    box.set_margin_start(18)
    box.set_margin_end(18)
    win.set_child(box)

    if args.image:
        try:
            box.append(Gtk.Image.new_from_file(args.image))
        except Exception:
            pass  # a missing or broken crop must not block the question

    label = Gtk.Label(label=args.text)
    label.set_wrap(True)
    label.set_xalign(0.0)
    box.append(label)

    buttons = Gtk.Box(orientation=Gtk.Orientation.HORIZONTAL, spacing=8)
    buttons.set_halign(Gtk.Align.CENTER)
    yes = Gtk.Button(label=args.yes)
    no = Gtk.Button(label=args.no)
    yes.connect("clicked", lambda _b: answer(True))
    no.connect("clicked", lambda _b: answer(False))
    buttons.append(yes)
    buttons.append(no)
    box.append(buttons)

    # Escape is always No, whatever holds the focus.
    keys = Gtk.EventControllerKey.new()

    def on_key(_controller, keyval, _keycode, _state):
        if keyval == Gdk.KEY_Escape:
            answer(False)
            return True
        return False

    keys.connect("key-pressed", on_key)
    win.add_controller(keys)
    return win, no


def main(argv=None) -> int:
    args = _parse_args(argv)
    # The app id becomes the Wayland app id and the prgname the X11 class, so
    # window managers can group and place the dialog by it. NON_UNIQUE keeps
    # every ask its own instance: a leftover dialog must never answer a new
    # question by accident (its activation would return without asking).
    GLib.set_prgname(WM_CLASS)
    app = Gtk.Application(application_id=APP_ID, flags=Gio.ApplicationFlags.NON_UNIQUE)
    # no / closed / timeout is the default answer; only an explicit yes sets 0.
    state = {"code": 1, "window": None, "timeout": 0, "done": False}

    def answer(allowed: bool) -> None:
        if state["done"]:
            return  # already on its way out (e.g. Escape right after a click)
        state["done"] = True
        state["code"] = 0 if allowed else 1
        if state["timeout"]:
            GLib.source_remove(state["timeout"])
            state["timeout"] = 0
        if state["window"] is not None:
            state["window"].destroy()
        app.quit()

    def on_activate(application: Gtk.Application) -> None:
        win, no = build(application, args, answer)
        state["window"] = win

        def on_destroy(_w):
            # Closed from the window manager without answering: that is a no.
            if not state["done"]:
                state["done"] = True
                state["code"] = 1
                if state["timeout"]:
                    GLib.source_remove(state["timeout"])
                    state["timeout"] = 0
                app.quit()

        win.connect("destroy", on_destroy)
        win.present()
        # "No" is the default answer: it takes the focus, so Enter (which
        # activates the focused button) also answers No unless the user tabs
        # to Yes on purpose.
        no.grab_focus()
        # No answer in time is a no; the source is removed when answered so it
        # cannot fire into a dead loop.
        def on_timeout():
            answer(False)
            return False  # one-shot; answer() removes the source as well

        state["timeout"] = GLib.timeout_add(max(1, int(args.timeout * 1000)), on_timeout)

    app.connect("activate", on_activate)
    try:
        app.run(None)
    except Exception as exc:  # no display, no GTK backend: the question cannot be shown
        print(f"freefall-confirm: {exc}", file=sys.stderr)
        return 1
    return state["code"]


if __name__ == "__main__":
    sys.exit(main())
