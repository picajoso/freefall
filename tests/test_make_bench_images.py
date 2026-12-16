"""scripts/make_bench_images.py draws the fixed synthetic images the bench
plans against. Offline: Pillow only, no screen, no network."""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import pytest
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "scripts" / "make_bench_images.py"
pytestmark = pytest.mark.skipif(not SCRIPT.exists(), reason="needs scripts/make_bench_images.py")


@pytest.fixture(scope="module")
def images():
    sys.path.insert(0, str(SCRIPT.parent))
    spec = importlib.util.spec_from_file_location("make_bench_images", SCRIPT)
    mod = importlib.util.module_from_spec(spec)
    sys.modules["make_bench_images"] = mod
    spec.loader.exec_module(mod)
    yield mod
    sys.modules.pop("make_bench_images", None)
    sys.path.remove(str(SCRIPT.parent))


def test_generates_the_four_benchmark_images(images, tmp_path):
    assert images.main(["--out", str(tmp_path)]) == 0
    names = {"escritorio.png", "gestor-archivos.png", "navegador.png", "terminal.png"}
    assert {p.name for p in tmp_path.iterdir()} == names
    for name in names:
        img = Image.open(tmp_path / name)
        img.load()
        assert img.size == (1280, 800)


def test_the_committed_images_are_valid(images):
    """The bench plans against committed pixels, so the generated files must
    be in the repo and load as the sizes the task file expects."""
    committed = ROOT / "bench" / "images"
    for name in ("escritorio.png", "gestor-archivos.png", "navegador.png", "terminal.png"):
        path = committed / name
        assert path.is_file(), f"run scripts/make_bench_images.py and commit bench/images/{name}"
        img = Image.open(path)
        img.load()
        assert img.size == (1280, 800)
