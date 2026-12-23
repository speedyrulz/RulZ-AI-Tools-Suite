"""Image pipeline: decode -> skip tiny -> resize (never upscale) -> re-encode -> SHA-256.

The hash of the re-encoded bytes is the image's cache identity, so the same image at the
same MAX_EDGE is never re-run.
"""

from __future__ import annotations

import base64
import binascii
import hashlib
import io
import math
import sys
from dataclasses import dataclass

import httpx
from PIL import Image, ImageOps, UnidentifiedImageError

try:  # optional: lets Pillow open HEIC/AVIF if the extension sends them
    import pillow_heif

    pillow_heif.register_heif_opener()
except Exception:  # pragma: no cover
    pass

BROWSER_UA = (
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
    "(KHTML, like Gecko) Chrome/141.0.0.0 Safari/537.36"
)

MAX_JPEG_COMMENT = 65533  # bytes


class ImageError(Exception):
    """The image could not be fetched or decoded. Fails only that image."""


class ImageTooSmall(Exception):
    def __init__(self, width: int, height: int):
        super().__init__(f"short edge {min(width, height)} px is below the minimum")
        self.width, self.height = width, height


@dataclass(frozen=True)
class PreparedImage:
    data: bytes
    mime: str
    sha256: str
    width: int
    height: int

    @property
    def data_url(self) -> str:
        return f"data:{self.mime};base64,{base64.b64encode(self.data).decode('ascii')}"


def decode_b64(data_b64: str) -> bytes:
    if data_b64.startswith("data:"):
        _, _, data_b64 = data_b64.partition(",")
    try:
        return base64.b64decode(data_b64, validate=False)
    except (binascii.Error, ValueError) as e:
        raise ImageError(f"invalid base64: {e}") from e


async def fetch_url(client: httpx.AsyncClient, url: str, timeout_s: float, max_bytes: int) -> bytes:
    if not url.lower().startswith(("http://", "https://")):
        raise ImageError("only http(s) URLs are supported")
    try:
        async with client.stream(
            "GET",
            url,
            timeout=timeout_s,
            follow_redirects=True,
            headers={"User-Agent": BROWSER_UA, "Accept": "image/avif,image/webp,image/*,*/*;q=0.8"},
        ) as resp:
            if resp.status_code >= 400:
                raise ImageError(f"fetch failed: HTTP {resp.status_code}")
            length = resp.headers.get("content-length", "")
            if length.isdigit() and int(length) > max_bytes:
                raise ImageError("image too large")
            buf = bytearray()
            async for chunk in resp.aiter_bytes():  # stop as soon as it's over the limit
                buf += chunk
                if len(buf) > max_bytes:
                    raise ImageError("image too large")
            return bytes(buf)
    except httpx.HTTPError as e:
        raise ImageError(f"fetch failed: {type(e).__name__}: {e}") from e


def _has_transparency(img: Image.Image) -> bool:
    if img.mode in ("RGBA", "LA", "PA"):
        alpha = img.getchannel("A")
        return alpha.getextrema()[0] < 255
    if img.mode == "P" and "transparency" in img.info:
        return _has_transparency(img.convert("RGBA"))
    return False


_STRIP_ROWS = 256

# 16-bit grayscale modes -> offset of each pixel's high byte in tobytes() (I;16N is the machine's order).
_HIGH_BYTE = {"I;16": 1, "I;16L": 1, "I;16B": 0, "I;16N": 0 if sys.byteorder == "big" else 1}


def _to_8bit(img: Image.Image) -> Image.Image:
    """High-bit-depth grayscale to 8-bit "L". convert("RGB") clips every value above 255, so a 16-bit
    grayscale PNG (mode I;16) would reach the model almost white. Every other mode is returned as is."""
    if img.mode in _HIGH_BYTE:
        # value // 256, exactly: keep each pixel's high byte. (Pillow's own I;16N -> I conversion clips.)
        # In strips: tobytes() of the whole picture, and the sliced copy of it, would more than double the memory.
        out = Image.new("L", img.size)
        for y in range(0, img.height, _STRIP_ROWS):
            strip = img.crop((0, y, img.width, min(y + _STRIP_ROWS, img.height)))
            high = strip.tobytes()[_HIGH_BYTE[img.mode] :: 2]
            out.paste(Image.frombytes("L", strip.size, high), (0, y))
        out.info = dict(img.info)
    elif img.mode in ("I", "F"):
        top = img.getextrema()[1]
        if top > 255 and math.isfinite(top):
            img = img.point(lambda v: v * (255 / top) + 0.5)  # + 0.5: round, as the convert below truncates
        out = img.convert("L")
    else:
        return img
    out.info.pop("transparency", None)  # in the old units, and ignored for grayscale anyway
    return out


def prepare_image(raw: bytes, max_edge: int, min_short_edge: int, jpeg_quality: int = 90) -> PreparedImage:
    """CPU-bound; call via asyncio.to_thread."""
    try:
        img = Image.open(io.BytesIO(raw))
        img.seek(0)  # first frame of animated GIF/WebP
        w, h = img.size
        if min(w, h) < min_short_edge:
            raise ImageTooSmall(w, h)  # from the header: no need to decode it
        # JPEG only: let the decoder scale by 1/2, 1/4 or 1/8 while decoding (DCT scaling, an area
        # average). draft() never goes below the size asked for, so the LANCZOS resize below still
        # only shrinks. EXIF rotation swaps both sides, so ask for the target in stored orientation.
        if img.format == "JPEG" and max(w, h) >= 2 * max_edge:
            s = max_edge / max(w, h)
            img.draft(img.mode, (max(1, round(w * s)), max(1, round(h * s))))
        img.load()
    except Image.DecompressionBombError as e:
        # Not an OSError: without this, one huge map or scan would end the caller's whole batch.
        raise ImageError(f"image too large to decode safely: {e}") from e
    except (UnidentifiedImageError, OSError, ValueError) as e:
        raise ImageError(f"cannot decode image: {e}") from e

    try:
        ImageOps.exif_transpose(img, in_place=True)  # in place: the default returns a full copy (double memory at peak)
    except Exception:  # noqa: BLE001 - damaged EXIF never fails a readable picture (when only rewriting the tags
        pass  # failed, the pixels are turned already)
    # Before the resize too: Pillow's reduce() (used by reducing_gap) refuses I;16 images.
    img = _to_8bit(img)
    w, h = img.size

    scale = max_edge / max(w, h)
    if scale < 1:
        # Pillow resizes "P" and "1" images with NEAREST whatever filter is asked: go to a real colour mode
        # first. The transparency decision below is unchanged (RGBA keeps the same alpha values).
        if img.mode == "P":
            img = img.convert("RGBA" if "transparency" in img.info else "RGB")
        elif img.mode == "1":
            img = img.convert("L")
        # reducing_gap: a fast box reduce to ~3x the target first, then LANCZOS from there
        img = img.resize(
            (max(1, round(w * scale)), max(1, round(h * scale))), Image.Resampling.LANCZOS, reducing_gap=3.0
        )

    buf = io.BytesIO()
    if _has_transparency(img):
        img = img.convert("RGBA")
        img.save(buf, format="PNG", optimize=False)
        mime = "image/png"
    else:
        img = img.convert("RGB")
        # Pillow writes the picture's comment into the JPEG, and fails (or never ends, for a text) on one that is
        # longer than a JPEG comment can be.
        comment = img.info.get("comment") or b""
        if len(comment.encode("utf-8", "replace") if isinstance(comment, str) else comment) > MAX_JPEG_COMMENT:
            del img.info["comment"]
        img.save(buf, format="JPEG", quality=jpeg_quality)
        mime = "image/jpeg"
    data = buf.getvalue()
    return PreparedImage(data=data, mime=mime, sha256=hashlib.sha256(data).hexdigest(), width=img.width, height=img.height)
