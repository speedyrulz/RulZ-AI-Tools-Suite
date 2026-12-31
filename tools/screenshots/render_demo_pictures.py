"""The demo gallery of capture_render.mjs: a drawn travel poster and five of make_demo_images' scenes.

    python render_demo_pictures.py OUT_DIR

Writes 1.jpg to 6.jpg and pictures.json (size and prompt of each). Everything is drawn; needs Pillow, numpy and the
Windows font Arial Black.
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

import make_demo_images as demo
from demo_guard import own_folder

POSTER_PROMPT = (
    'A vintage travel poster for a mountain lake town. Bold red headline text at the top reads "LAKE AURORA". Below, a '
    "calm turquoise lake with a small wooden pier, snow-capped peaks and pine forest at sunrise, flat screen-print style "
    'with limited colors, smaller cream text at the bottom reads "VISIT THIS SUMMER".'
)


def poster() -> Image.Image:
    w, h = 1792, 2304  # twice the final size, for smooth edges
    rng = np.random.default_rng(4)
    cream, red = (244, 232, 204), (190, 70, 58)
    sky = demo.vgrad(h, w, [(160, 198, 188), (224, 214, 180), (246, 200, 148)], 0.05, 0.55)
    img = Image.fromarray(sky.astype(np.uint8))
    d = ImageDraw.Draw(img)

    for cx, cy, s in [(230, 1020, 170), (1500, 930, 230), (900, 990, 120)]:  # flat clouds
        for dx, dy, r in [(0, 0, 0.55), (0.6, -0.2, 0.42), (-0.65, 0.08, 0.36), (1.15, 0.12, 0.3)]:
            d.ellipse([cx + dx * s - r * s, cy + dy * s - r * s * 0.55, cx + dx * s + r * s, cy + dy * s + r * s * 0.55],
                      fill=(250, 238, 210))

    def peak(x: float, top: float, half: float, color, base: float = 1490) -> None:
        d.polygon([(x - half, base), (x, top), (x + half, base)], fill=color)
        cap = (base - top) * 0.33
        cw = half * 0.33
        d.polygon([(x, top), (x + cw, top + cap), (x + cw * 0.45, top + cap * 0.75), (x + cw * 0.1, top + cap * 1.15),
                   (x - cw * 0.4, top + cap * 0.7), (x - cw, top + cap)], fill=(250, 243, 222))

    peak(330, 1040, 620, (128, 160, 162))
    peak(1500, 1000, 640, (128, 160, 162))
    peak(880, 1120, 560, (92, 132, 144))
    peak(150, 1180, 470, (66, 106, 120))
    peak(1710, 1170, 500, (66, 106, 120))

    def pine(x: float, ground: float, th: float, color) -> None:
        for t in range(4):
            ty = ground - th * t / 5
            half = th * 0.2 * (1 - t / 5)
            d.polygon([(x - half, ty), (x + half, ty), (x, ty - th * 0.42)], fill=color)

    for x in range(0, w + 40, 46):  # forest along both shores, lower towards the middle
        edge = abs(x - w / 2) / (w / 2)
        pine(x + rng.uniform(-14, 14), 1500, 70 + 260 * edge ** 2 * rng.uniform(0.7, 1.25), (34, 80, 82))

    water = demo.vgrad(h - 1490, w, [(128, 180, 172), (64, 136, 146), (34, 92, 112)])
    img.paste(Image.fromarray(water.astype(np.uint8)), (0, 1490))
    d = ImageDraw.Draw(img)
    for _ in range(520):  # ripples
        y = rng.uniform(1500, 2030)  # none behind the bottom line of text
        near = (y - 1490) / (h - 1490)
        x = rng.normal(w / 2, 200 + 600 * near)
        length = 20 + 130 * near * rng.uniform(0.4, 1.4)
        color = (232, 222, 184) if rng.random() < 0.6 else (30, 84, 104)
        d.rounded_rectangle([x - length / 2, y, x + length / 2, y + 4 + 6 * near], radius=5, fill=color)

    # the pier and the rocks stay clear of the bottom line of text, which stands on plain water
    deck = [(820, 1660), (1000, 1635), (1792, 1860), (1792, 2010)]
    for x, y, depth in [(850, 1665, 110), (995, 1642, 95), (1180, 1750, 150), (1420, 1835, 150), (1660, 1940, 100)]:
        d.rectangle([x - 16, y - 70, x + 16, y + depth], fill=(92, 58, 40))
        d.ellipse([x - 16, y - 80, x + 16, y - 62], fill=(196, 150, 100))
    d.polygon(deck, fill=(184, 134, 86))
    for i in range(1, 17):
        t = i / 17
        a = (1000 + (1792 - 1000) * t, 1635 + (1860 - 1635) * t)
        b = (820 + (1792 - 820) * t, 1660 + (2010 - 1660) * t)
        d.line([a, b], fill=(128, 88, 58), width=6)
    d.line([deck[0], deck[3]], fill=(92, 58, 40), width=16)

    for x, y, r in [(1730, 2190, 110), (1610, 2255, 60), (60, 2190, 130), (170, 2255, 60)]:
        d.ellipse([x - r, y - r * 0.55, x + r, y + r * 0.55], fill=(150, 122, 94))
        d.ellipse([x - r * 0.7, y - r * 0.5, x + r * 0.4, y - r * 0.02], fill=(198, 170, 128))

    def text(y: int, words: str, size: int, color, spacing: int = 0) -> None:
        font = ImageFont.truetype(os.path.join(os.environ.get("WINDIR", r"C:\Windows"), "Fonts", "ariblk.ttf"), size)
        width = sum(d.textlength(c, font=font) + spacing for c in words) - spacing
        x = (w - width) / 2
        for c in words:
            d.text((x, y), c, font=font, fill=color, anchor="la")
            x += d.textlength(c, font=font) + spacing

    text(90, "LAKE", 430, red, 6)
    text(500, "AURORA", 325, red)
    text(2070, "VISIT THIS SUMMER", 108, cream, 4)

    framed = Image.new("RGB", (w, h), cream)
    mask = Image.new("L", (w, h), 0)
    ImageDraw.Draw(mask).rounded_rectangle([56, 56, w - 56, h - 56], radius=40, fill=255)
    framed.paste(img, (0, 0), mask)
    grain = np.asarray(framed, np.float32) + rng.normal(0, 5, (h, w, 1))
    return Image.fromarray(np.clip(grain, 0, 255).astype(np.uint8)).resize((w // 2, h // 2), Image.LANCZOS)


# scene, seed, prompt: the seeds were picked for a picture that shows what the prompt says
SCENES = [
    (demo.scene_aurora, 5, "Green and violet aurora curtains over snowy ridges and black pines, a starry polar night, digital painting."),
    (demo.scene_mountains, 22, "Golden hour over layered mountain ridges mirrored in a still lake, dark pines along the shore, digital painting."),
    (demo.scene_ocean, 8, "A calm ocean in the evening, the sun just above a clean horizon, a path of light across gentle waves, digital painting."),
    (demo.scene_dunes, 3, "Rolling sand dunes under a clear blue sky, a pale sun high on the right, warm light and cool shadow."),
    (demo.scene_hills, 14, "Rolling green hills under a bright blue sky, round trees along a ridge, wildflowers in the meadow."),
]


def main() -> None:
    out = Path(sys.argv[1])
    own_folder(out)  # stops when it holds files that no capture script made
    first = poster()
    first.save(out / "1.jpg", quality=93)
    pictures = [{"width": first.width, "height": first.height, "prompt": POSTER_PROMPT}]
    for n, (scene, seed, prompt) in enumerate(SCENES, start=2):
        rng = np.random.default_rng(seed)
        arr, _ = scene(rng, 1024, 1024)
        demo.finish(arr, rng, grain=2.5).save(out / f"{n}.jpg", quality=92)
        pictures.append({"width": 1024, "height": 1024, "prompt": prompt})
    (out / "pictures.json").write_text(json.dumps(pictures), encoding="utf-8")


if __name__ == "__main__":
    main()
