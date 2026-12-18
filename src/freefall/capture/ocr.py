"""Locate text on a frame with OCR (tesseract, by subprocess).

The planner can ask `find "text"`: instead of guessing pixel coordinates
for a text-labelled target, the model gets verified candidates back as
next-turn feedback. A full OCR costs seconds, so it runs once per `find`
line, in a thread (the brain loop wraps it in asyncio.to_thread), never
on the turn's critical path twice. One language at a time (`pick_lang`):
`spa+eng` together measured 4.8 s on a full screen, over the bound the
old 4 s timeout allowed; each language alone ran in ~2.4 s.

The pure parts (parse_tsv, find_text) never touch the machine, so tests
run without tesseract or a screen; run_tesseract/ocr_frame are the only
functions that reach the system.
"""
from __future__ import annotations

import math
import os
import subprocess
import tempfile
import unicodedata
from dataclasses import dataclass, replace
from difflib import SequenceMatcher

# Each tesseract call is bounded: a hung OCR must not stall the planner.
# 8 s leaves margin over a measured ~4.3 s for the x2-upscaled 1280x720 frame.
TSV_TIMEOUT_S = 8.0
# A query must be at least this similar (difflib ratio) to count as a hit
# when nothing matches exactly. 0.82 keeps spurious pairs out ('confirmación'
# vs 'confirm-crop' scored 0.78 on a real screen) while OCR typos (~0.95)
# still match.
FUZZY_MIN_RATIO = 0.82
# At most this many approximate hits stand in for exact ones.
FUZZY_MAX_HITS = 3
# At most this many candidates in total (the feedback lists them numbered).
MAX_CANDIDATES = 8


@dataclass(frozen=True)
class Word:
    """One OCR word and where it sits on the frame, in frame pixels.

    `line` is the (block, par, line) triple from the TSV: words of one
    text line share it, which is what lets a multi-word query match
    consecutive words of the same line only.
    """

    text: str
    left: int
    top: int
    width: int
    height: int
    conf: float  # 0..100
    line: tuple[int, int, int]

    @property
    def box(self) -> tuple[int, int, int, int]:
        """(left, top, right, bottom) in frame pixels."""
        return (self.left, self.top, self.left + self.width, self.top + self.height)

    @property
    def centre(self) -> tuple[int, int]:
        return (self.left + self.width // 2, self.top + self.height // 2)


def parse_tsv(tsv: str) -> list[Word]:
    """The words of a tesseract TSV, in reading order.

    Only word rows (level 5) with text count; the header, block, line and
    paragraph rows are skipped. Malformed rows are skipped too: a
    truncated OCR must not crash the turn that asked for it.
    """
    out: list[Word] = []
    for row in tsv.splitlines():
        f = row.split("\t")
        if len(f) < 12 or f[0] != "5" or not f[11].strip():
            continue
        try:
            nums = [int(f[i]) for i in (2, 3, 4, 5, 6, 7, 8, 9)]  # block par line word left top w h
            conf = float(f[10])
        except ValueError:
            continue
        out.append(Word(text=f[11], left=nums[4], top=nums[5], width=nums[6], height=nums[7],
                        conf=conf, line=(nums[0], nums[1], nums[2])))
    return out


def _norm_word(text: str) -> str:
    """Case- and accent-folded, punctuation dropped: `Descargar:` -> `descargar`."""
    s = unicodedata.normalize("NFD", text)
    s = "".join(c for c in s if not unicodedata.combining(c))
    return "".join(c for c in s.casefold() if c.isalnum() or c.isspace())


def _norm(text: str) -> str:
    return " ".join(w for w in (_norm_word(t) for t in text.split()) if w)


def _by_line(words: list[Word]) -> list[list[Word]]:
    """The words grouped by TSV line, lines in reading order."""
    lines: dict[tuple[int, int, int], list[Word]] = {}
    for w in words:
        lines.setdefault(w.line, []).append(w)
    return list(lines.values())


def _union(ws: list[Word]) -> tuple[int, int, int, int]:
    """The smallest box holding every word's box."""
    return (min(w.left for w in ws), min(w.top for w in ws),
            max(w.left + w.width for w in ws), max(w.top + w.height for w in ws))


def _mean_conf(ws: list[Word]) -> float:
    return sum(w.conf for w in ws) / max(1, len(ws))


def find_text(words: list[Word], query: str) -> list[tuple[str, tuple[int, int, int, int]]]:
    """Where `query` appears on the frame, best first.

    Exact first: consecutive words of one TSV line equal to the query's
    words (case- and accent-insensitive, punctuation ignored), most
    confident first, at most MAX_CANDIDATES of them. When nothing matches
    exactly, the FUZZY_MAX_HITS closest windows stand in (difflib ratio
    >= FUZZY_MIN_RATIO). A hit is (text, box): the matched words joined
    as they appear on screen, and their combined box in frame pixels.
    """
    qwords = [w for w in (_norm_word(t) for t in query.split()) if w]
    if not qwords:
        return []
    qtext = " ".join(qwords)
    exact: list[tuple[float, str, tuple[int, int, int, int]]] = []
    fuzzy: list[tuple[float, str, tuple[int, int, int, int]]] = []
    n = len(qwords)
    for ws in _by_line(words):
        for i in range(len(ws) - n + 1):
            window = ws[i : i + n]
            if all(_norm_word(w.text) == q for w, q in zip(window, qwords)):
                exact.append((_mean_conf(window), " ".join(w.text for w in window), _union(window)))
        # Approximate: same-size windows (the whole line when it is shorter),
        # compared as normalized text so accents and case never matter here.
        windows = [ws[i : i + n] for i in range(len(ws) - n + 1)] if len(ws) >= n else ([ws] if ws else [])
        for window in windows:
            ratio = SequenceMatcher(None, qtext, " ".join(_norm_word(w.text) for w in window)).ratio()
            fuzzy.append((ratio, " ".join(w.text for w in window), _union(window)))
    if exact:
        exact.sort(key=lambda h: -h[0])  # stable: equal confidence keeps reading order
        return [(t, b) for _, t, b in exact[:MAX_CANDIDATES]]
    fuzzy = [h for h in fuzzy if h[0] >= FUZZY_MIN_RATIO]
    fuzzy.sort(key=lambda h: -h[0])
    return [(t, b) for _, t, b in fuzzy[:FUZZY_MAX_HITS]]


_LANGS: str | None = None  # cached language choice, once per process


def _installed_langs() -> list[str]:
    """The languages tesseract has traineddata for (one --list-langs call)."""
    out = subprocess.run(["tesseract", "--list-langs"], capture_output=True, text=True,
                         timeout=TSV_TIMEOUT_S).stdout
    # The first line is a header ("List of available languages ...:").
    return [name.strip() for name in out.splitlines()[1:] if name.strip()]


def pick_lang(env_lang: str, installed: list[str]) -> str:
    """The one language to OCR with: Spanish when the UI language is Spanish
    (or FREEFALL_UI_LANG is unset and spa is installed), English when it is
    English; the other one when the chosen language has no traineddata.
    Never a combination: measured slower than either language alone."""
    first, second = ("eng", "spa") if env_lang.lower().startswith("en") else ("spa", "eng")
    return first if first in installed else second


def _languages() -> str:
    """The language choice for this process (the --list-langs check and the
    environment read run once)."""
    global _LANGS
    if _LANGS is None:
        try:
            installed = _installed_langs()
        except Exception:
            return "eng"  # no list to read: tesseract's own default
        _LANGS = pick_lang(os.environ.get("FREEFALL_UI_LANG", ""), installed)
    return _LANGS


def run_tesseract(jpeg: bytes, timeout: float = TSV_TIMEOUT_S) -> str:
    """The frame's OCR as TSV text. Raises FileNotFoundError when
    tesseract is missing and RuntimeError when it fails."""
    import shutil

    if shutil.which("tesseract") is None:
        raise FileNotFoundError("tesseract is not installed")
    # One thread: tesseract with its default thread pool measured ~25 %
    # slower than OMP_THREAD_LIMIT=1 on a full screen.
    env = {**os.environ, "OMP_THREAD_LIMIT": "1"}
    with tempfile.NamedTemporaryFile(suffix=".jpg") as img:
        img.write(jpeg)
        img.flush()
        proc = subprocess.run(["tesseract", img.name, "stdout", "-l", _languages(), "tsv"],
                              capture_output=True, timeout=timeout, env=env)
    if proc.returncode != 0:
        raise RuntimeError(f"tesseract failed: {proc.stderr.decode(errors='replace').strip()[:200]}")
    return proc.stdout.decode(errors="replace")


def _upscale(jpeg: bytes) -> bytes:
    """The frame at double size (LANCZOS): tesseract at 1x missed small text
    that is clearly visible on a real screen; at 2x it reads it (~4.3 s for a
    1280x720 frame). Pillow is already a hard dependency of the capture path."""
    from io import BytesIO

    from PIL import Image

    with Image.open(BytesIO(jpeg)) as im:
        big = im.resize((2 * im.width, 2 * im.height), Image.LANCZOS)
        buf = BytesIO()
        big.save(buf, "JPEG", quality=92)
        return buf.getvalue()


def ocr_frame(jpeg: bytes) -> list[Word]:
    """The words on one frame (jpeg bytes), in frame-pixel boxes. This is
    the function the brain loop runs in a thread; tests monkeypatch it.

    The image is magnified x2 before tesseract (small text needs it) and the
    boxes come back divided by 2, so they stay in the frame's pixels.
    """
    words = parse_tsv(run_tesseract(_upscale(jpeg)))
    return [replace(w, left=w.left // 2, top=w.top // 2, width=w.width // 2, height=w.height // 2)
            for w in words]


# --- window-scoped find -----------------------------------------------------
# The planner's `find "text"` used to OCR the whole frame; small text inside
# apps was missed (HEY Calendar month-view titles read at 91 % on the native
# screen but not in the downscaled frame). ocr_region crops to the focused
# window first and magnifies harder, which is affordable only within these
# bounds:
#   - never below the full-frame x2 magnification: a window-scoped crop must
#     not be WORSE at small text than today's full frame;
#   - capped at x4: tesseract time grows with pixels, and the full-frame x2
#     pass already measures ~4.3 s of the 8 s bound (TSV_TIMEOUT_S);
#   - a crop under 2 % of the frame area is not worth scoping: the focused
#     window may be a small dialog, and the caller skips to the full frame.
REGION_MIN_FACTOR = 2.0
REGION_MAX_FACTOR = 4.0
REGION_MIN_AREA_FRAC = 0.02


def region_factor(crop_w: int, crop_h: int, frame_w: int, frame_h: int) -> float:
    """The magnification for a crop of the frame: the pixel-budget rule.

    The upscale target is the same pixel count as today's full-frame x2 pass,
    (2*frame_w)*(2*frame_h); the factor is the square root of target / crop
    area, clamped to [REGION_MIN_FACTOR, REGION_MAX_FACTOR]. A whole-screen
    crop gets ~2 (same as today); a small crop gets up to 4."""
    target = (2 * frame_w) * (2 * frame_h)
    area = max(1, crop_w * crop_h)
    return min(REGION_MAX_FACTOR, max(REGION_MIN_FACTOR, math.sqrt(target / area)))


def ocr_region(jpeg: bytes, box: tuple[int, int, int, int]) -> list[Word]:
    """The words of one region of a frame, mapped back to frame pixels.

    This is the function the brain loop runs in a thread for a window-scoped
    find; tests monkeypatch it the same way they monkeypatch ocr_frame. The
    crop is magnified by region_factor (never below today's full-frame x2)
    and every word's box is divided back by that factor and offset by the
    crop's top-left, so the centres stay frame pixels like ocr_frame's.
    Raises whatever run_tesseract raises (FileNotFoundError when tesseract
    is missing) — the caller decides the fallback.
    """
    from io import BytesIO

    from PIL import Image

    left, top, right, bottom = box
    with Image.open(BytesIO(jpeg)) as im:
        # Clip to the frame: a box partly off it OCRs only what is there.
        l, t = max(0, int(left)), max(0, int(top))
        r, b = min(im.width, int(right)), min(im.height, int(bottom))
        if r <= l or b <= t:
            return []  # nothing of the region is on the frame
        factor = region_factor(r - l, b - t, im.width, im.height)
        big = im.crop((l, t, r, b)).resize(
            (int((r - l) * factor), int((b - t) * factor)), Image.LANCZOS)
    buf = BytesIO()
    big.save(buf, "JPEG", quality=92)
    words = parse_tsv(run_tesseract(buf.getvalue()))
    return [replace(w, left=l + int(w.left / factor), top=t + int(w.top / factor),
                    width=int(w.width / factor), height=int(w.height / factor))
            for w in words]
