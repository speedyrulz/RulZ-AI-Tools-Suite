"""Small copies of a run's images for the grids on the Runs tab. Kept in memory only: nothing is written to disk, and
never into a run folder. The caller has already checked that the file may be shown."""

from __future__ import annotations

import io
import logging
import threading
from collections import OrderedDict
from pathlib import Path

from PIL import Image, ImageOps

log = logging.getLogger("rulz_optimizer")

HEIGHT = 300       # twice the 150 px the grids show, so it stays sharp on a high-DPI screen
MAX_WIDTH = 1200   # a very wide contact sheet
KEEP = 256         # thumbnails remembered, the least recently used goes first
_MODES = {"RGB", "RGBA", "L", "LA", "P"}  # others (16-bit, CMYK) would change their look: the original is shown

_lock = threading.Lock()
_made: OrderedDict[tuple[str, int, int], bytes] = OrderedDict()
_decoding = threading.BoundedSemaphore(2)  # a 16 MP image takes about 50 MB while it is decoded


def thumbnail(path: Path) -> bytes | None:
    """The image as a small WebP, or None when the original is to be shown instead: it is small or animated, or it
    cannot be read (for example while the trainer is still writing it). A None is not remembered, so the next request
    tries again; a file that changed gets a new thumbnail."""
    try:
        st = path.stat()
        key = (str(path), st.st_mtime_ns, st.st_size)
        with _lock:
            data = _made.get(key)
            if data is not None:
                _made.move_to_end(key)
                return data
        with _decoding:
            data = _make(path)
    except Exception:  # noqa: BLE001  Pillow raises many kinds for a damaged file; the original is served then
        log.debug("no thumbnail for %s", path, exc_info=True)
        return None
    if data is not None:
        with _lock:
            _made[key] = data
            while len(_made) > KEEP:
                _made.popitem(last=False)
    return data


def _make(path: Path) -> bytes | None:
    with Image.open(path) as im:
        if im.mode not in _MODES or getattr(im, "is_animated", False):
            return None
        if im.height <= HEIGHT and im.width <= MAX_WIDTH:
            return None
        icc = im.info.get("icc_profile")
        small = ImageOps.exif_transpose(im)  # browsers turn a photo by its EXIF orientation; the copy has no EXIF
        if small.mode not in ("RGB", "RGBA"):
            alpha = small.mode == "LA" or "transparency" in small.info
            if small.mode in ("L", "LA"):
                icc = None  # a grey profile does not fit the RGB copy
            small = small.convert("RGBA" if alpha else "RGB")
        small.thumbnail((MAX_WIDTH, HEIGHT), Image.Resampling.LANCZOS)
        out = io.BytesIO()
        small.save(out, "WEBP", quality=85, **({"icc_profile": icc} if icc else {}))
        return out.getvalue()
