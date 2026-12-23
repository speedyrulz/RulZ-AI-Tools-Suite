"""Small copies of large JPEGs for the page's cards: a browser holds a card's picture decoded at its full size
(48 MB for 12 MP, shown 400 px wide). Made in memory only; the files themselves are never changed."""

from __future__ import annotations

import io
import math
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from PIL import Image

MIN_EDGE = 1600  # smaller pictures are served as they are
EDGE = 800  # cards are at most about 400 CSS px wide: sharp at 2x
QUALITY = 85
_TURN = {
    2: Image.Transpose.FLIP_LEFT_RIGHT, 3: Image.Transpose.ROTATE_180, 4: Image.Transpose.FLIP_TOP_BOTTOM,
    5: Image.Transpose.TRANSPOSE, 6: Image.Transpose.ROTATE_270, 7: Image.Transpose.TRANSVERSE,
    8: Image.Transpose.ROTATE_90,
}  # EXIF orientation -> what makes the picture upright
POOL = ThreadPoolExecutor(max_workers=2, thread_name_prefix="thumb")  # two at a time, however many cards ask


def make_thumb(path: Path) -> bytes | None:
    """A JPEG with a long edge of EDGE, turned upright, keeping the colour profile; None when the original is to be
    served instead. Only JPEG is shrunk: most decode at a fraction of their size (draft), while a large PNG or WebP
    would have to be decoded whole, at hundreds of MB."""
    try:
        with Image.open(path, formats=("JPEG",)) as im:  # by content, not by name; MPO counts as JPEG
            if im.mode not in ("L", "RGB") or max(im.size) < MIN_EDGE:
                return None
            scale = EDGE / max(im.size)
            # asked for as stored (before the EXIF turn); draft never goes below the size asked for
            im.draft(im.mode, (math.ceil(im.width * scale), math.ceil(im.height * scale)))
            # From the EXIF alone, as browsers turn a picture: Pillow's exif_transpose also goes by the XMP.
            exif = Image.Exif()
            exif.load(im.info.get("exif") or b"")
            turn = _TURN.get(exif.get(0x0112))
            im.thumbnail((EDGE, EDGE), Image.Resampling.LANCZOS)
            out = im.copy() if turn is None else im.transpose(turn)
            icc = im.info.get("icc_profile")
            out.info.clear()  # no other metadata (a JPEG comment would be copied over)
            buf = io.BytesIO()
            out.save(buf, "JPEG", quality=QUALITY, icc_profile=icc)
            return buf.getvalue()
    except Exception:  # noqa: BLE001 - damaged, not a JPEG, too large to open...: the original is served
        return None
