"""`find` scoped to a window region: region_factor's pixel-budget rule and
ocr_region's crop-and-map-back, with no tesseract and no screen —
run_tesseract is monkeypatched exactly like test_ocr.py does."""

from io import BytesIO

import pytest
from PIL import Image

from freefall.capture import ocr

# One word at (80, 40, 160, 40): the fake below returns it whatever the crop
# size is, so the boxes read as MAGNIFIED-crop pixels, like real tesseract.
REGION_TSV = (
    "level\tpage_num\tblock_num\tpar_num\tline_num\tword_num\tleft\ttop\twidth\theight\tconf\ttext\n"
    "5\t1\t1\t1\t1\t1\t80\t40\t160\t40\t91.00\tCrit\n"
)


def make_jpeg(w: int, h: int) -> bytes:
    buf = BytesIO()
    Image.new("RGB", (w, h), "white").save(buf, "JPEG")
    return buf.getvalue()


def test_whole_frame_crop_keeps_todays_x2():
    # A window covering the whole screen gets today's magnification.
    assert ocr.region_factor(640, 480, 640, 480) == pytest.approx(2.0)
    assert ocr.region_factor(1280, 720, 1280, 720) == pytest.approx(2.0)


def test_small_crop_gets_up_to_x4():
    # A tiny dialog is capped, not magnified into tesseract's slow zone.
    assert ocr.region_factor(20, 20, 1280, 720) == ocr.REGION_MAX_FACTOR == 4.0
    # Between the bounds: a quarter of the frame's pixels gets x3 exactly.
    assert ocr.region_factor(640, 640, 1280, 720) == pytest.approx(3.0)


def test_upscale_never_exceeds_the_full_frame_x2_pixel_budget():
    # The budget rule holds for every crop size: the region pass is never
    # heavier for tesseract than today's full-frame x2 pass.
    fw, fh = 1280, 720
    target = (2 * fw) * (2 * fh)
    for cw, ch in [(1280, 720), (640, 640), (320, 180), (64, 64), (8, 8)]:
        factor = ocr.region_factor(cw, ch, fw, fh)
        assert int(cw * factor) * int(ch * factor) <= target


def test_ocr_region_maps_words_back_to_frame_pixels(monkeypatch):
    seen = {}

    def fake(jpeg, timeout=None):
        seen["jpeg"] = jpeg
        with Image.open(BytesIO(jpeg)) as up:
            seen["size"] = up.size
        return REGION_TSV

    monkeypatch.setattr(ocr, "run_tesseract", fake)
    # Crop (100, 50)-(300, 150) of a 640x480 frame: 200x100 px. The pixel
    # budget would ask for ~x7.8; the cap holds it at x4, so the magnified
    # image is 800x400 before tesseract.
    words = ocr.ocr_region(make_jpeg(640, 480), (100, 50, 300, 150))
    assert seen["size"] == (800, 400)
    w = words[0]
    assert w.text == "Crit"
    # (80, 40, 160, 40) magnified / 4, offset by the crop: frame pixels.
    assert (w.left, w.top, w.width, w.height) == (120, 60, 40, 10)
    assert w.centre == (140, 65)


def test_ocr_region_clips_a_box_to_the_frame(monkeypatch):
    seen = {}

    def fake(jpeg, timeout=None):
        with Image.open(BytesIO(jpeg)) as up:
            seen["size"] = up.size
        return REGION_TSV

    monkeypatch.setattr(ocr, "run_tesseract", fake)
    # A box hanging off the frame OCRs only the part that is on it.
    words = ocr.ocr_region(make_jpeg(640, 480), (100, 50, 700, 600))
    factor = ocr.region_factor(540, 430, 640, 480)  # the clipped crop
    assert seen["size"] == (int(540 * factor), int(430 * factor))
    w = words[0]
    assert w.left == 100 + int(80 / factor)
    assert w.top == 50 + int(40 / factor)


def test_ocr_region_outside_the_frame_has_no_words(monkeypatch):
    # Nothing of the region is on the frame: no tesseract call, no words.
    monkeypatch.setattr(ocr, "run_tesseract",
                        lambda jpeg, timeout=None: pytest.fail("must not OCR"))
    assert ocr.ocr_region(make_jpeg(640, 480), (700, 500, 800, 600)) == []
