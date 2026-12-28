"""Small copies of large JPEGs for the page's cards: a browser holds a card's picture decoded at its full size
(48 MB for 12 MP, shown 400 px wide); and of the pictures of a test, which are kept nowhere else. Made in memory only;
the files themselves are never changed."""

from __future__ import annotations

import io
import math
import os
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from image_detection.preprocess import _to_8bit
from PIL import Image

MIN_EDGE = 1600  # smaller pictures are served as they are
EDGE = 800  # cards are at most about 400 CSS px wide: sharp at 2x
QUALITY = 85
SAMPLE_EDGE, SAMPLE_QUALITY = 400, 80  # a test's cards: all of them stay in memory
_TURN = {
    2: Image.Transpose.FLIP_LEFT_RIGHT, 3: Image.Transpose.ROTATE_180, 4: Image.Transpose.FLIP_TOP_BOTTOM,
    5: Image.Transpose.TRANSPOSE, 6: Image.Transpose.ROTATE_270, 7: Image.Transpose.TRANSVERSE,
    8: Image.Transpose.ROTATE_90,
}  # EXIF orientation -> what makes the picture upright
POOL = ThreadPoolExecutor(max_workers=2, thread_name_prefix="thumb")  # two at a time, however many cards ask


def _turn_of(im: Image.Image) -> Image.Transpose | None:
    """From the EXIF alone, as browsers turn a picture: Pillow's exif_transpose also goes by the XMP."""
    exif = Image.Exif()
    exif.load(im.info.get("exif") or b"")
    return _TURN.get(exif.get(0x0112))


def sample_thumb(data: bytes) -> bytes | None:
    """A JPEG with a long edge of at most SAMPLE_EDGE of any picture the engine reads (the first frame of an animated
    one), turned upright, see-through parts on white, with no metadata but the colour profile; None when none can be
    made. Decodes the whole picture (a JPEG at a fraction of its size): call it in a worker thread."""
    try:
        with Image.open(io.BytesIO(data)) as im:
            # A profile of another kind of colours (CMYK, say) does not fit what is written.
            icc = im.info.get("icc_profile") if im.mode in ("L", "RGB", "RGBA", "P") else None
            try:
                turn = _turn_of(im)
            except Exception:  # noqa: BLE001 - damaged EXIF: shown as it is stored, as a browser does
                turn = None
            scale = min(1.0, SAMPLE_EDGE / max(im.size))
            im.draft(im.mode, (math.ceil(im.width * scale), math.ceil(im.height * scale)))  # JPEG only
            out = _to_8bit(im)
            if out.mode in ("RGBA", "LA", "PA") or "transparency" in out.info:
                out = out.convert("RGBA")
                out.thumbnail((SAMPLE_EDGE, SAMPLE_EDGE), Image.Resampling.LANCZOS)
                white = Image.new("RGB", out.size, "white")
                white.paste(out, mask=out.getchannel("A"))
                out = white
            else:
                if out.mode not in ("L", "RGB"):
                    out = out.convert("RGB")
                out.thumbnail((SAMPLE_EDGE, SAMPLE_EDGE), Image.Resampling.LANCZOS)
            if turn is not None:
                out = out.transpose(turn)
            out.info.clear()
            buf = io.BytesIO()
            out.save(buf, "JPEG", quality=SAMPLE_QUALITY, icc_profile=icc)
            return buf.getvalue()
    except Exception:  # noqa: BLE001 - damaged, too large to open, no memory for it now...: a card without a picture
        return None


def etag(st: os.stat_result) -> str:
    """The ETag of make_thumb's picture of the file `st` is of. It must change with the file and with how the small copy
    is made: raise the leading 1 when make_thumb changes in a way the three sizes do not say."""
    return f'"1-{st.st_mtime_ns:x}-{st.st_size:x}-{MIN_EDGE}-{EDGE}-{QUALITY}"'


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
            turn = _turn_of(im)
            im.thumbnail((EDGE, EDGE), Image.Resampling.LANCZOS)
            out = im.copy() if turn is None else im.transpose(turn)
            icc = im.info.get("icc_profile")
            out.info.clear()  # no other metadata (a JPEG comment would be copied over)
            buf = io.BytesIO()
            out.save(buf, "JPEG", quality=QUALITY, icc_profile=icc)
            return buf.getvalue()
    except Exception:  # noqa: BLE001 - damaged, not a JPEG, too large to open...: the original is served
        return None
