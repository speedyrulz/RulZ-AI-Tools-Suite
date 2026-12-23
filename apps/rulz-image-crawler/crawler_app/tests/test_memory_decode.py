"""Lower peak memory while decoding in the crawler, with the same results (neardup, export, the runs' decode gate)."""

from __future__ import annotations

import asyncio
import io
from types import SimpleNamespace

import pytest
from PIL import Image, ImageOps

from crawler_app import dataset_export as de
from crawler_app import neardup, runs
from image_detection.decode_gate import DecodeGate

ORIENTATION = 0x0112


def _picture(mode="RGB", size=(160, 96)) -> Image.Image:
    rgb = Image.merge("RGB", [Image.effect_mandelbrot(size, (-2, -1.5, 1, 1.5), q) for q in (20, 60, 100)])
    if mode == "I;16":
        return Image.frombytes(mode, size, rgb.convert("LA").tobytes())
    return rgb.convert(mode)


def _encoded(img: Image.Image, fmt: str, orientation: int | None = None) -> bytes:
    kw = {}
    if orientation is not None:
        exif = Image.Exif()
        exif[ORIENTATION] = orientation
        kw["exif"] = exif
    buf = io.BytesIO()
    img.save(buf, fmt, **kw)
    return buf.getvalue()


@pytest.mark.parametrize("fmt", ["JPEG", "PNG", "WEBP"])
@pytest.mark.parametrize("orientation", range(1, 9))
def test_fingerprint_matches_the_copying_form(fmt, orientation):
    data = _encoded(_picture(size=(640, 384)), fmt, orientation)
    with Image.open(io.BytesIO(data)) as im:
        w, h = im.size
        im.draft(None, (max(64, w // 8), max(64, h // 8)))
        im.load()
        turned = ImageOps.exif_transpose(im)
        if turned.size != im.size:
            w, h = h, w
        want = neardup.Fingerprint(neardup.dhash(turned), w, h)
    assert neardup.fingerprint(data) == want


def _render_with_a_copy(data, crop, box, resize, monkeypatch):
    """render_image as it was: it worked on a copy of the decoded picture."""
    real = de._normal_mode
    with monkeypatch.context() as m:
        m.setattr(de, "_normal_mode", lambda img: real(img.copy()))
        return de.render_image(data, crop, box, resize)


def _animated(fmt: str) -> bytes:
    buf = io.BytesIO()
    _picture().save(buf, fmt, save_all=True, append_images=[_picture().rotate(180)])
    return buf.getvalue()


SOURCES = {
    "jpeg": lambda: _encoded(_picture(), "JPEG"),
    "jpeg-turned": lambda: _encoded(_picture(), "JPEG", 6),
    "jpeg-cmyk": lambda: _encoded(_picture("CMYK"), "JPEG"),
    "mpo": lambda: _animated("MPO"),
    "png": lambda: _encoded(_picture(), "PNG"),
    "png-turned": lambda: _encoded(_picture(), "PNG", 5),
    "png-rgba": lambda: _encoded(_picture("RGBA"), "PNG"),
    "png-palette": lambda: _encoded(_picture("P"), "PNG"),
    "png-16bit": lambda: _encoded(_picture("I;16"), "PNG"),
    "apng": lambda: _animated("PNG"),
    "gif": lambda: _animated("GIF"),
    "webp": lambda: _animated("WEBP"),
    "tiff": lambda: _encoded(_picture(), "TIFF", 3),
    "bmp": lambda: _encoded(_picture(), "BMP"),
}


@pytest.mark.parametrize("name", SOURCES)
@pytest.mark.parametrize("crop,resize", [(False, None), (True, 64)])
def test_render_image_gives_the_bytes_of_the_copying_form(name, crop, resize, monkeypatch):
    data = SOURCES[name]()
    assert de.render_image(data, crop, None, resize) == _render_with_a_copy(data, crop, None, resize, monkeypatch)


def test_a_runs_fingerprint_draws_from_the_services_gate():
    data = _encoded(_picture(), "PNG")
    gate = DecodeGate(1_000_000)
    taken = []
    real = gate.run

    async def spy(pixels, fn, *args):
        taken.append(pixels)
        return await real(pixels, fn, *args)

    gate.run = spy

    async def main():
        with_gate = await runs.Run._fingerprint(SimpleNamespace(svc=SimpleNamespace(decode_gate=gate)), data)
        without = await runs.Run._fingerprint(SimpleNamespace(svc=object()), data)
        return with_gate, without

    with_gate, without = asyncio.run(main())
    assert with_gate == without == neardup.fingerprint(data)
    assert taken == [160 * 96] and gate.free == gate.total
