"""Builds the app's wordmarks from assets/logo-source.webp (needs Pillow).

Writes:
  assets/logo.png        transparent wordmark for dark backgrounds (black lettering turned white)
  assets/logo-light.png  transparent wordmark in the original colors, for light backgrounds

The app icon (assets/app.ico, app.png) is not made here: the suite's tools/make_app_icons.py draws it.
"""
from pathlib import Path

from PIL import Image

ASSETS = Path(__file__).resolve().parent.parent / "assets"
WHITE = (242, 242, 242)


def unblend_from_white(img):
    """Turns a logo on a white background into a transparent one, keeping edge antialiasing."""
    out = Image.new("RGBA", img.size)
    src, dst = img.load(), out.load()
    for y in range(img.height):
        for x in range(img.width):
            r, g, b = src[x, y]
            a = 255 - min(r, g, b)
            if a < 8:
                dst[x, y] = (0, 0, 0, 0)
                continue
            un = lambda c: max(0, min(255, round((c - (255 - a)) * 255 / a)))
            dst[x, y] = (un(r), un(g), un(b), a)
    return out


def lighten_black(img):
    """Recolors the black parts white, leaving the red untouched."""
    out = img.copy()
    px = out.load()
    for y in range(out.height):
        for x in range(out.width):
            r, g, b, a = px[x, y]
            if a and r - max(g, b) < 80:
                px[x, y] = WHITE + (a,)
    return out


source = Image.open(ASSETS / "logo-source.webp").convert("RGB")
logo = unblend_from_white(source)
logo = logo.crop(logo.getbbox())
logo.save(ASSETS / "logo-light.png")
lighten_black(logo).save(ASSETS / "logo.png")

print("Wrote logo.png, logo-light.png")
