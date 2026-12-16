"""Generate the fixed synthetic images the DRY-RUN speed bench plans against.

    .venv/bin/python scripts/make_bench_images.py            # writes bench/images/
    .venv/bin/python scripts/make_bench_images.py --out /tmp/imgs

These are drawings, not screen captures: no real window, no real content, no
user data, and the same bytes every time on one machine, so a bench run is
repeatable and nothing private ever reaches a model. Four fake desktops in
Spanish, one per example task in bench/tasks.example.toml:

  escritorio.png         a desktop with icons and a taskbar
  gestor-archivos.png    a file manager with a sidebar and folders
  navegador.png          a browser with a search box and results
  terminal.png            a terminal window with a prompt

The generated PNGs are committed next to the task file: the bench must render
the same pixels for everyone who clones the repo, and drawing them at bench
time would make results depend on which font that machine resolves.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
W, H = 1280, 800

# Font candidates in order; the first that exists wins, so the drawings look
# the same on any machine that has one of them. Liberation and DejaVu cover
# the Spanish accents used in the labels.
_SANS = (
    "/usr/share/fonts/liberation/LiberationSans-Regular.ttf",
    "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
)
_SANS_BOLD = (
    "/usr/share/fonts/liberation/LiberationSans-Bold.ttf",
    "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
)
_MONO = (
    "/usr/share/fonts/TTF/JetBrainsMonoNerdFont-Regular.ttf",
    "/usr/share/fonts/liberation/LiberationMono-Regular.ttf",
    "/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf",
)


def _load(paths: tuple[str, ...], size: int):
    from PIL import ImageFont

    for path in paths:
        try:
            return ImageFont.truetype(path, size)
        except OSError:
            continue
    return ImageFont.load_default(size=size)


def _font(size: int = 20, bold: bool = False, mono: bool = False):
    return _load(_MONO if mono else (_SANS_BOLD if bold else _SANS), size)


def _window(draw, x, y, w, h, title, title_bar=(52, 56, 62)):
    """A generic window: title bar with a title and three dots."""
    draw.rectangle((x, y, x + w, y + h), fill=(248, 248, 248), outline=(120, 120, 120), width=2)
    draw.rectangle((x, y, x + w, y + 40), fill=title_bar)
    draw.text((x + 16, y + 10), title, fill=(235, 235, 235), font=_font(18))
    for i, color in enumerate(((255, 95, 86), (255, 189, 46), (37, 199, 42))):
        cx = x + w - 28 - i * 26
        draw.ellipse((cx, y + 13, cx + 14, y + 27), fill=color)


def escritorio():
    from PIL import Image, ImageDraw

    img = Image.new("RGB", (W, H), (38, 60, 92))  # a plain desktop wallpaper
    d = ImageDraw.Draw(img)
    icons = (("Archivos", (90, 160, 235)), ("Navegador", (120, 200, 120)),
             ("Terminal", (70, 70, 70)), ("Correo", (235, 170, 80)))
    for i, (label, color) in enumerate(icons):
        x, y = 40 + i * 150, 60
        d.rounded_rectangle((x, y, x + 96, y + 96), radius=14, fill=color)
        d.text((x - 6, y + 108), label, fill=(240, 240, 240), font=_font(18))
    # A taskbar along the bottom.
    d.rectangle((0, H - 52, W, H), fill=(24, 26, 30))
    d.text((24, H - 40), "Inicio", fill=(230, 230, 230), font=_font(20, bold=True))
    for i, label in enumerate(("Archivos", "Navegador", "Terminal")):
        d.text((130 + i * 160, H - 40), label, fill=(200, 200, 200), font=_font(18))
    d.text((W - 130, H - 40), "10:24", fill=(230, 230, 230), font=_font(18))
    return img


def gestor_archivos():
    from PIL import Image, ImageDraw

    img = Image.new("RGB", (W, H), (210, 214, 220))
    d = ImageDraw.Draw(img)
    _window(d, 60, 40, W - 120, H - 90, "Archivos")
    wx, wy = 60, 40
    # Sidebar.
    d.rectangle((wx, wy + 40, wx + 240, wy + H - 90), fill=(232, 234, 238))
    for i, item in enumerate(("Inicio", "Documentos", "Descargas", "Imágenes", "Vídeos")):
        y = wy + 60 + i * 44
        if item == "Descargas":
            d.rectangle((wx + 8, y - 6, wx + 232, y + 30), fill=(200, 214, 235))
        d.text((wx + 20, y), item, fill=(40, 40, 40), font=_font(19))
    # File area: folders and files with names the tasks mention.
    entries = (("proyectos", True), ("facturas", True), ("informe.pdf", False),
               ("foto.png", False), ("notas.txt", False), ("presupuesto.ods", False))
    for i, (name, is_folder) in enumerate(entries):
        col, row = i % 3, i // 3
        x = wx + 280 + col * 300
        y = wy + 80 + row * 220
        color = (240, 200, 90) if is_folder else (235, 235, 235)
        d.rounded_rectangle((x, y, x + 110, y + 90), radius=8, fill=color, outline=(150, 150, 150))
        d.text((x - 10, y + 100), name, fill=(30, 30, 30), font=_font(18))
    d.text((wx + 280, wy + H - 150), "6 elementos", fill=(90, 90, 90), font=_font(17))
    return img


def navegador():
    from PIL import Image, ImageDraw

    img = Image.new("RGB", (W, H), (222, 226, 232))
    d = ImageDraw.Draw(img)
    _window(d, 40, 30, W - 80, H - 70, "Navegador")
    wx, wy, ww = 40, 30, W - 80
    # Address bar and a search box with the query already typed.
    d.rounded_rectangle((wx + 20, wy + 52, wx + ww - 20, wy + 92), radius=10,
                        fill=(255, 255, 255), outline=(160, 160, 160))
    d.text((wx + 36, wy + 62), "buscador.ejemplo/buscar?q=wayland", fill=(70, 70, 70), font=_font(18))
    d.rounded_rectangle((wx + 160, wy + 130, wx + ww - 160, wy + 180), radius=12,
                        fill=(255, 255, 255), outline=(90, 130, 220), width=3)
    d.text((wx + 180, wy + 143), "cómo funciona wayland", fill=(20, 20, 20), font=_font(22))
    # Three search results.
    results = (
        ("Wayland: ventanas, entrada y composición — documentación", "docs.ejemplo/wayland"),
        ("¿Qué es un compositor de Wayland? — foro", "foro.ejemplo/t/2841"),
        ("Hyprland: compositor dinámico para Wayland", "git.ejemplo/hyprland"),
    )
    for i, (title, url) in enumerate(results):
        y = wy + 230 + i * 130
        d.text((wx + 160, y), url, fill=(0, 120, 60), font=_font(17))
        d.text((wx + 160, y + 26), title, fill=(25, 60, 190), font=_font(22, bold=True))
        d.text((wx + 160, y + 58), "Resultado de búsqueda número " + str(i + 1) + " (página de ejemplo).",
               fill=(80, 80, 80), font=_font(17))
    return img


def terminal():
    from PIL import Image, ImageDraw

    img = Image.new("RGB", (W, H), (196, 200, 208))
    d = ImageDraw.Draw(img)
    _window(d, 80, 50, W - 160, H - 110, "Terminal", title_bar=(30, 32, 36))
    wx, wy = 80, 50
    d.rectangle((wx, wy + 40, wx + W - 160, wy + H - 110), fill=(24, 26, 30))
    lines = (
        ("$ ", (120, 220, 120)), ("ls -la", (235, 235, 235)),
        ("", None),
        ("total 32", (200, 200, 200)),
        ("drwxr-xr-x  5 javi  staff   160 dic 15 09:12 proyectos", (200, 200, 200)),
        ("drwxr-xr-x  2 javi  staff    64 dic 14 18:40 facturas", (200, 200, 200)),
        ("-rw-r--r--  1 javi  staff  8211 dic 15 08:03 informe.pdf", (200, 200, 200)),
        ("-rw-r--r--  1 javi  staff  1024 dic 13 21:55 notas.txt", (200, 200, 200)),
        ("$ ", (120, 220, 120)),
    )
    font = _font(19, mono=True)
    y = wy + 60
    for text, color in lines:
        if color is not None and text:
            if text.startswith("$ "):
                d.text((wx + 24, y), "$", fill=color, font=font)
                d.text((wx + 44, y), text[2:], fill=(235, 235, 235), font=font)
            else:
                d.text((wx + 24, y), text, fill=color, font=font)
        y += 34
    # A blinking-style block cursor after the last prompt.
    d.rectangle((wx + 44, y - 26, wx + 58, y - 4), fill=(235, 235, 235))
    return img


IMAGES = {
    "escritorio.png": escritorio,
    "gestor-archivos.png": gestor_archivos,
    "navegador.png": navegador,
    "terminal.png": terminal,
}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="make_bench_images", description=__doc__.split("\n\n")[0])
    ap.add_argument("--out", default=str(ROOT / "bench" / "images"), help="where to write the PNGs")
    args = ap.parse_args(argv)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    for name, draw in IMAGES.items():
        path = out / name
        draw().save(path, format="PNG")
        print(f"wrote {path} ({path.stat().st_size // 1024} KB)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
