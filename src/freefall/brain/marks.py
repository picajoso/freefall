"""Screen marks for the planner and the mask of the regions that always change.

Two ideas ported from MiniSkydive's runtime as pure functions over frames:

- the target (runtime.py `_annotate_pointer_marker`, prompts.py coordinate
  rule): after a click/double/drag, the planner's next screenshot carries a
  thin red crosshair at the exact point the action landed, so a click that
  missed by a few pixels is visible at a glance instead of being guessed.
  Only the planner's copy is marked — the ring's frames stay untouched
  because the detector and the verifier read them.
- the mask (runtime.py `_visual_diff_ratio`): regions that always change —
  the desktop bar's clock and meters (the monitor's reserved margins) and
  Freefall's own confirmation dialogs — are excluded from the loop's pixel
  comparisons instead of counting as the action's effect.

Nothing here touches the desktop: a frame in, a marked frame or a list of
frame-pixel rectangles out. The Hyprland queries that feed the mask live in
capture/displays_linux.py and brain/loop.py.
"""
from __future__ import annotations

import math
from typing import Sequence

from ..types import DisplayGeometry, Frame

# The target: the same thin red as the confirmation crop's marker
# (safety/gate.py crop_point_png), drawn on the planner's copy only.
MARK_COLOR = (255, 0, 0)
MARK_RADIUS = 12
MARK_ARM = 7  # how far the cross arms extend past the circle


def draw_click_mark(frame: Frame, x: int, y: int) -> Frame:
    """A copy of `frame` with a thin red crosshair at (x, y), frame pixels.

    The ring's frame is never modified — the detector and the verifier keep
    reading the untouched capture; this copy is the planner's only. The point
    is clamped to the frame (a click at the edge still shows its target). A
    capture that cannot be decoded raises: the caller sends the frame
    untouched, the mark is an aid and never a reason to fail a turn."""
    from io import BytesIO

    from PIL import Image, ImageDraw

    img = Image.open(BytesIO(frame.jpeg)).convert("RGB")
    w, h = img.width, img.height
    cx = max(0, min(int(x), w - 1))
    cy = max(0, min(int(y), h - 1))
    draw = ImageDraw.Draw(img)
    r = min(MARK_RADIUS, max(4, min(w, h) // 20))
    draw.ellipse((cx - r, cy - r, cx + r, cy + r), outline=MARK_COLOR, width=2)
    draw.line((cx - r - MARK_ARM, cy, cx + r + MARK_ARM, cy), fill=MARK_COLOR, width=2)
    draw.line((cx, cy - r - MARK_ARM, cx, cy + r + MARK_ARM), fill=MARK_COLOR, width=2)
    # A filled dot on the exact pixel: the arms only point at it, the dot is it.
    draw.ellipse((cx - 2, cy - 2, cx + 2, cy + 2), fill=MARK_COLOR)
    buf = BytesIO()
    img.save(buf, "JPEG", quality=80)
    return Frame(jpeg=buf.getvalue(), width=frame.width, height=frame.height, t=frame.t, seq=frame.seq,
                display=frame.display, changed=frame.changed, diff=frame.diff, label=frame.label,
                meta={**frame.meta, "click_mark": True})


def mask_rects(frame_w: int, frame_h: int, display: DisplayGeometry | None,
               reserved: Sequence[int] | None, dialogs: Sequence[dict] | None) -> list[tuple[int, int, int, int]]:
    """Frame-pixel rectangles (x0, y0, x1, y1), half-open, that always change
    and must not count in the loop's pixel comparisons:

    (a) the desktop bar — the monitor's reserved margins, the "reserved"
        field of `hyprctl monitors -j` ([left, top, right, bottom] in
        logical px): the bar's clock and meters tick every second and are
        never the action's effect;
    (b) Freefall's own confirmation dialogs (client rows with at/size in
        logical px, already filtered by the caller): they float over the
        screen while the agent waits for an answer, so their pixels moving
        would hold the loop on itself.

    Everything is scaled from the monitor's logical space to the frame's
    pixels and clipped to the frame. Without the frame's display geometry
    there is nothing to scale from: []. Unknown margins or dialogs (None)
    simply contribute nothing — no Hyprland, no mask."""
    if display is None or display.width_pt <= 0 or display.height_pt <= 0:
        return []
    sx = frame_w / display.width_pt
    sy = frame_h / display.height_pt

    def to_frame(x0: float, y0: float, x1: float, y1: float) -> tuple[int, int, int, int] | None:
        """Logical global rect -> frame pixels, clipped; None when it does not
        intersect the frame. The edges round outward: the mask should cover
        the region, never fall a pixel short of it."""
        fx0 = max(0, min(int((x0 - display.x) * sx), frame_w))
        fy0 = max(0, min(int((y0 - display.y) * sy), frame_h))
        fx1 = max(0, min(int(math.ceil((x1 - display.x) * sx)), frame_w))
        fy1 = max(0, min(int(math.ceil((y1 - display.y) * sy)), frame_h))
        return (fx0, fy0, fx1, fy1) if fx1 > fx0 and fy1 > fy0 else None

    rects: list[tuple[int, int, int, int]] = []
    if reserved is not None and len(reserved) == 4:
        left, top, right, bottom = (int(v) for v in reserved)
        mx0, my0 = display.x, display.y
        mx1, my1 = display.x + display.width_pt, display.y + display.height_pt
        strips = (
            to_frame(mx0, my0, mx1, my0 + top) if top else None,        # the bar above
            to_frame(mx0, my1 - bottom, mx1, my1) if bottom else None,  # any bar below
            to_frame(mx0, my0, mx0 + left, my1) if left else None,      # a reserved left edge
            to_frame(mx1 - right, my0, mx1, my1) if right else None,    # a reserved right edge
        )
        rects.extend(r for r in strips if r is not None)
    for d in dialogs or []:
        at, size = d.get("at"), d.get("size")
        if not at or not size or len(at) != 2 or len(size) != 2:
            continue
        rect = to_frame(at[0], at[1], at[0] + size[0], at[1] + size[1])
        if rect is not None:
            rects.append(rect)
    return rects
