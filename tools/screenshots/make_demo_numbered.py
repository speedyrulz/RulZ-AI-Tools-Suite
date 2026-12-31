"""Nine numbered placeholder pictures (photo-01.jpg ... photo-09.jpg, landscape and portrait in turn) for the
"new look" pictures of RulZ Image Grid and RulZ Image Tournament.

    python make_demo_numbered.py OUT_DIR
"""
from __future__ import annotations

import colorsys
import os
import sys

from PIL import Image, ImageDraw, ImageFont


def rgb(hue: float, sat: float, val: float) -> tuple:
    return tuple(round(c * 255) for c in colorsys.hsv_to_rgb((hue % 360) / 360, sat, val))


out = sys.argv[1]
os.makedirs(out, exist_ok=True)
font = ImageFont.truetype(os.path.join(os.environ["WINDIR"], "Fonts", "segoeuib.ttf"), 160)
for n in range(1, 10):
    w, h = (1200, 800) if n % 2 else (800, 1100)
    hue = 42 + (n - 1) * 40
    top, bottom = rgb(hue, 0.57, 0.35), rgb(hue + 48, 0.55, 0.75)
    column = Image.new("RGB", (1, h))
    column.putdata([tuple(round(a + (b - a) * y / (h - 1)) for a, b in zip(top, bottom)) for y in range(h)])
    im = column.resize((w, h))
    d = ImageDraw.Draw(im)
    d.ellipse((w * 0.2, h * 0.2, w * 0.8, h * 0.8), outline="white", width=9)
    d.text((w / 2, h / 2), str(n), fill="white", font=font, anchor="mm")
    im.save(os.path.join(out, f"photo-{n:02}.jpg"), quality=92)
