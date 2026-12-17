"""The ordinal counting words of same-title windows (Task K, item 5).

Three windows with the same title must not be asked about with the same
sentence: the question counts the windows sharing its speakable name ("la
primera de las tres") from the clients geometry window_target resolved.
Counting is reading order (top to bottom, left to right) with the address
breaking the tie of stacked windows. Pure functions: no window, no mic."""
from __future__ import annotations

from freefall.listen_confirm import _ordinal_for, ordinal_phrase

TITLE = "DuckDuckGo - Protección. Privacidad. Tranquilidad. — Mozilla Firefox"


def row(address, at, size=(800, 600), title=TITLE, cls="firefox"):
    return {"class": cls, "title": title, "at": at, "size": size,
            "pid": 1, "address": address}


def test_the_counting_words_of_each_position():
    assert ordinal_phrase(0, 3, "es") == "la primera de las tres"
    assert ordinal_phrase(1, 3, "es") == "la segunda de las tres"
    assert ordinal_phrase(2, 3, "es") == "la tercera de las tres"
    assert ordinal_phrase(0, 3, "en") == "the first of three"
    assert ordinal_phrase(1, 2, "en") == "the second of two"
    # past ten the number is spoken (a count, never a coordinate)
    assert "11" in ordinal_phrase(10, 12, "es")
    assert "11" in ordinal_phrase(10, 12, "en")


def test_three_same_title_windows_are_counted_in_reading_order():
    # reading order: top row left to right, then the one below — the rows
    # arrive in no particular order (hyprctl's list order), the count sorts
    rows = [row("0x1", (0, 0)), row("0x3", (900, 0)), row("0x2", (0, 800))]
    shuffled = [rows[2], rows[0], rows[1]]
    for r in rows:
        r["class_rows"] = shuffled
    assert _ordinal_for(rows[0], "es") == "la primera de las tres"   # top left
    assert _ordinal_for(rows[1], "es") == "la segunda de las tres"   # top right
    assert _ordinal_for(rows[2], "es") == "la tercera de las tres"   # below


def test_stacked_windows_still_get_different_ordinals():
    # the same centre: the address breaks the tie, so the two windows are
    # counted apart (one is "primera", the other "segunda")
    a, b = row("0xaaa", (0, 0)), row("0xbbb", (0, 0))
    for r in (a, b):
        r["class_rows"] = [a, b]
    assert _ordinal_for(a, "es") == "la primera de las dos"
    assert _ordinal_for(b, "es") == "la segunda de las dos"


def test_a_sibling_with_a_different_title_is_not_counted():
    # the grouping is the SPEAKABLE name: a window of another title is not
    # a twin, there is nothing to count
    twin, other = row("0x1", (0, 0)), row("0x2", (0, 800), title="New Tab")
    twin["class_rows"] = [twin, other]
    assert _ordinal_for(twin, "es") == ""


def test_a_single_window_is_not_counted():
    alone = row("0x1", (0, 0))
    alone["class_rows"] = [alone]
    assert _ordinal_for(alone, "es") == ""
    # no geometry at all (an older row): never a guess
    bare = row("0x1", (0, 0))
    assert _ordinal_for(bare, "es") == ""
