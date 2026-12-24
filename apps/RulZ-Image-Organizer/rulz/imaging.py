"""Image decoding, EXIF dates, thumbnails and face crops."""
from __future__ import annotations

import hashlib
import io
import math
import os
from contextlib import nullcontext
from datetime import datetime, timedelta
from pathlib import Path
from typing import BinaryIO

import numpy as np
from PIL import Image, PngImagePlugin

from . import config

try:  # HEIC/HEIF support (iPhone photos)
    import pillow_heif

    pillow_heif.register_heif_opener()
except Exception:  # pragma: no cover - optional
    pass

Image.MAX_IMAGE_PIXELS = 300_000_000
# One text field of a PNG may be as big as Pillow allows for all of them together (64 MB): with its own limit of 1 MB a
# good picture with a long description (a big AI workflow, say) couldn't be opened at all.
PngImagePlugin.MAX_TEXT_CHUNK = PngImagePlugin.MAX_TEXT_MEMORY

_EXIF_IFD = 0x8769
_DATETIME_ORIGINAL = 36867
_DATETIME_DIGITIZED = 36868
_DATETIME = 306
_ORIENTATION = 274
_GPS_IFD = 0x8825
_TURNS = {2: Image.Transpose.FLIP_LEFT_RIGHT, 3: Image.Transpose.ROTATE_180, 4: Image.Transpose.FLIP_TOP_BOTTOM,
          5: Image.Transpose.TRANSPOSE, 6: Image.Transpose.ROTATE_270, 7: Image.Transpose.TRANSVERSE,
          8: Image.Transpose.ROTATE_90}  # EXIF orientation -> how to get the picture upright
_SIDEWAYS = {_TURNS[n] for n in (5, 6, 7, 8)}


class LoadedImage:
    """An image decoded (and EXIF-rotated) at reduced size."""

    def __init__(self, image: Image.Image, full_size: tuple[int, int], taken_at: float | None,
                 position: tuple[float, float] | None = None):
        self.image = image
        self.full_size = full_size  # oriented size of the original file
        self.taken_at = taken_at
        self.position = position    # (latitude, longitude) from its EXIF

    def bgr(self) -> np.ndarray:
        return np.ascontiguousarray(np.asarray(self.image)[:, :, ::-1])


def _profile_to_srgb(im: Image.Image, icc: bytes) -> Image.Image:
    """Convert from the photo's embedded colour profile to sRGB, from the picture's own mode (a CMYK photo must
    go through its CMYK profile before it is turned into RGB). Transparency is kept for the white background that
    comes after: a palette picture becomes RGBA first (its colours are RGB), RGBA goes through as RGBA, and a grey
    picture with alpha has its alpha set aside while the grey goes through its profile. Best effort: the picture is
    returned as it is (palette pictures as RGBA) when the profile is sRGB already, doesn't fit the mode or can't be
    read."""
    if im.mode in ("P", "PA"):
        im = im.convert("RGBA")
    if im.mode not in ("RGB", "RGBA", "CMYK", "L", "LA"):
        return im
    try:
        import io

        from PIL import ImageCms

        src = ImageCms.ImageCmsProfile(io.BytesIO(icc))
        if ImageCms.getProfileDescription(src).strip().lower().startswith("srgb"):
            return im
        dst = ImageCms.createProfile("sRGB")
        if im.mode == "LA":
            alpha = im.getchannel("A")
            out = ImageCms.profileToProfile(im.convert("L"), src, dst, outputMode="RGB").convert("RGBA")
            out.putalpha(alpha)
            return out
        mode = "RGBA" if im.mode == "RGBA" else "RGB"
        return ImageCms.profileToProfile(im, src, dst, outputMode=mode)
    except Exception:  # noqa: BLE001 - a broken profile must not stop the export
        return im


def _read_exif(im: Image.Image) -> Image.Exif:
    """The picture's EXIF; empty when it is damaged (the picture itself can be fine)."""
    try:
        return im.getexif()
    except Exception:  # noqa: BLE001 - Pillow raises all sorts for it, also SyntaxError
        return Image.Exif()


def _turn_of(im: Image.Image) -> Image.Transpose | None:
    """How the decoded picture has to be turned, as its EXIF says. The EXIF is read after decoding: Pillow turns a TIFF
    by itself then, and drops the tag."""
    try:
        return _TURNS.get(_read_exif(im).get(_ORIENTATION))
    except Exception:  # noqa: BLE001 - a damaged tag: shown as it is stored
        return None


def _on_white(im: Image.Image) -> Image.Image:
    """RGB, with white where the picture is see-through. Done strip by strip: the whole picture as RGBA on top of the
    original and the result would be a third copy of it."""
    bg = Image.new("RGB", im.size, (255, 255, 255))
    for top in range(0, im.height, _STRIP):
        rgba = im.crop((0, top, im.width, min(im.height, top + _STRIP))).convert("RGBA")
        bg.paste(rgba, (0, top), mask=rgba.getchannel("A"))
    return bg


def load(path: str, max_side: int, srgb: bool = False, quick: bool = False) -> LoadedImage:
    """Decode the photo (EXIF-oriented, RGB, at most ``max_side`` on the long side). ``srgb``: apply the embedded
    colour profile first, on the photo's own mode (before any conversion to RGB). ``quick``: for showing only. A JPEG
    at least twice as long as ``max_side`` is always decoded at a reduced scale; the pixels differ a little from the
    ones that faces and look-alikes are found from."""
    with Image.open(path) as im:
        w, h = im.size
        exif = _read_exif(im)
        taken = _exif_date(exif)
        position = _exif_position(exif)
        if im.format in ("JPEG", "MPO"):  # MPO: JPEG with a second (3D / depth) frame, common from phones
            # Decode at a reduced scale – much faster for big camera files.
            # Pillow keeps both sides at least as long as asked: a square holds a 3:2 photo back, its own shape doesn't.
            box = tuple(max(1, side * max_side // max(w, h)) for side in (w, h)) if quick else (max_side, max_side)
            im.draft("RGB", box)
        im.load()
        icc = im.info.get("icc_profile") if srgb else None
        turn = _turn_of(im)
    # From here on ``im`` is the only name for the picture (inside the "with" the decoded original would stay in memory
    # too), so each step lets go of the full-size copy before it.
    if turn is not None:  # not with ImageOps.exif_transpose: it writes the EXIF anew, which fails for one odd value
        im = im.transpose(turn)
        im.info.pop("exif", None)  # it still says to turn it
        if turn in _SIDEWAYS:
            w, h = h, w
    if (w - h) * (im.width - im.height) < 0:  # a TIFF: some Pillow versions turn it, or only its size, themselves
        w, h = h, w
    if icc:
        im = _profile_to_srgb(im, icc)
    if im.mode in _HIGH_DEPTH:
        im = _to_8bit(im)
    elif im.mode in ("RGBA", "LA", "P", "PA"):
        im = _on_white(im)
    elif im.mode not in ("RGB", "L"):  # grey is made RGB when it is small: the same, for a third of the memory
        im = im.convert("RGB")
    if max(im.size) > max_side:
        im.thumbnail((max_side, max_side), Image.Resampling.LANCZOS)
    if im.mode != "RGB":
        im = im.convert("RGB")
    # Pillow writes this into every JPEG made of the picture (a private note passed on), and can't when it is long.
    im.info.pop("comment", None)
    return LoadedImage(im, (w, h), taken, position)


_STRIP = 256  # rows of a big picture that are converted at a time
_HIGH_DEPTH = ("I;16", "I;16L", "I;16B", "I;16N", "I", "F")


def _to_8bit(im: Image.Image) -> Image.Image:
    """16-bit / 32-bit int / float grayscale to 8-bit grey. A plain convert() clips everything above 255 to white. Strip
    by strip: as float32 the whole picture would take eight times the memory of the result."""
    strips = [(top, min(im.height, top + _STRIP)) for top in range(0, im.height, _STRIP)]

    def pixels(top: int, bottom: int) -> np.ndarray:
        return np.asarray(im.crop((0, top, im.width, bottom)), dtype=np.float32)

    hi = float(np.max([pixels(*s).max() for s in strips])) if im.width and im.height else 0.0
    if im.mode == "F" and hi <= 1.0:
        scale = 255.0           # float images are usually 0..1
    elif hi <= 255:
        scale = 1.0             # 8-bit values stored in a wider mode
    elif hi <= 65535 and im.mode != "F":
        scale = 255.0 / 65535   # 16-bit range
    else:
        scale = 255.0 / hi
    out = Image.new("L", im.size)
    for top, bottom in strips:
        gray = np.clip(pixels(top, bottom) * scale + 0.5, 0, 255).astype(np.uint8)
        out.paste(Image.fromarray(gray), (0, top))
    return out


_EPOCH = datetime(1970, 1, 1)


def _offset_seconds(month: int, day: int, hour: int, minute: int) -> float:
    """This PC's UTC offset (local minus UTC) on that date and time of day, read from 1971, the earliest year
    Windows answers for. An approximation for dates before 1970: today's time zone and daylight saving rules."""
    try:
        proxy = datetime(1971, month, min(day, 28) if month == 2 else day, hour, minute)
        return (proxy - _EPOCH).total_seconds() - proxy.timestamp()
    except (ValueError, OverflowError, OSError):
        return 0.0


def local_timestamp(dt: datetime) -> float:
    """Unix seconds for a naive local date and time, negative before 1970. ``datetime.timestamp()`` raises
    OSError on Windows before 1970, so those dates are worked out by hand with this PC's UTC offset on the same
    day of 1971 (see ``_offset_seconds``: not exact where the offset or daylight saving rules were different)."""
    if dt >= datetime(1970, 1, 2):
        return dt.timestamp()
    return (dt - _EPOCH).total_seconds() - _offset_seconds(dt.month, dt.day, dt.hour, dt.minute)


def local_datetime(ts: float) -> datetime:
    """The naive local date and time of unix seconds ``ts``; unlike ``datetime.fromtimestamp`` it also works for
    negative values (dates before 1970) on Windows. Raises ValueError/OverflowError for absurd values."""
    if ts >= 86400:
        return datetime.fromtimestamp(ts)
    utc = _EPOCH + timedelta(seconds=ts)
    return utc + timedelta(seconds=_offset_seconds(utc.month, utc.day, utc.hour, utc.minute))


def read_taken_at(path: str) -> float | None:
    """The date the photo was taken, from the EXIF in the file now (None: no date in it, or it can't be read)."""
    try:
        with Image.open(path) as im:
            return _exif_date(im.getexif())
    except Exception:  # noqa: BLE001 - not a picture any more, unreadable: no date
        return None


def _exif_date(exif) -> float | None:
    values = []
    try:
        sub = exif.get_ifd(_EXIF_IFD)
        values += [sub.get(_DATETIME_ORIGINAL), sub.get(_DATETIME_DIGITIZED)]
    except Exception:
        pass
    try:
        values.append(exif.get(_DATETIME))
    except Exception:  # noqa: BLE001 - damaged: no date
        pass
    for v in values:
        if not v:
            continue
        try:
            s = str(v).strip().replace("\x00", "")[:19]
            dt = datetime.strptime(s, "%Y:%m:%d %H:%M:%S")
            if dt.year >= 1800 and not _placeholder(dt):
                return local_timestamp(dt)
        except (ValueError, OverflowError, OSError):
            continue
    return None


def _placeholder(dt: datetime) -> bool:
    """The "no date" of some programs (day zero of their calendars), which nobody took a photo on."""
    return (dt.year, dt.month, dt.day) == (1899, 12, 30) or dt == datetime(1900, 1, 1)


def _exif_position(exif) -> tuple[float, float] | None:
    """(latitude, longitude) in degrees from the photo's GPS data; None when there is none or it makes no sense.
    0, 0 is what cameras write without a fix, not a place."""
    try:
        gps = exif.get_ifd(_GPS_IFD)
        lat = _degrees(gps.get(2), gps.get(1), "S", 90)
        lon = _degrees(gps.get(4), gps.get(3), "W", 180)
    except Exception:  # noqa: BLE001 - damaged GPS data: no position
        return None
    if lat is None or lon is None or (abs(lat) < 1e-6 and abs(lon) < 1e-6):
        return None
    return lat, lon


def _degrees(value, ref, negative: str, limit: int) -> float | None:
    if value is None:
        return None
    parts = [float(v) for v in value]
    if not 1 <= len(parts) <= 3 or any(not math.isfinite(p) or p < 0 for p in parts):
        return None
    deg = sum(p / 60 ** n for n, p in enumerate(parts))
    if deg > limit:
        return None
    if isinstance(ref, bytes):
        ref = ref.decode("ascii", "ignore")
    return -deg if str(ref or "").strip("\x00 ").upper().startswith(negative) else deg


# ---- what a picture looks like (for look-alike photos, see duplicates.py) --------------------------------------------
_HASH_SIDE = 32
_PLAIN = 8.0  # grey levels left once a smooth gradient is taken away: a clear sky has 0 to 7, photos 11 and up


def _hash_tables():
    n = _HASH_SIDE
    k = np.arange(n)
    dct = np.cos(np.pi * (2 * k[None, :] + 1) * k[:, None] / (2 * n))
    # the 64 slowest waves across the picture, without the flat one (its brightness)
    waves = sorted(((u, v) for u in range(n) for v in range(n) if u or v),
                   key=lambda t: (t[0] ** 2 + t[1] ** 2, t))[:64]
    y, x = np.mgrid[0:n, 0:n]
    plane, _ = np.linalg.qr(np.stack([np.ones(n * n), x.ravel(), y.ravel()], 1).astype(np.float64))
    return dct, np.array([w[0] for w in waves]), np.array([w[1] for w in waves]), plane


_DCT, _WAVE_U, _WAVE_V, _PLANE = _hash_tables()


def look_hashes(img: Image.Image) -> tuple[int | None, int | None]:
    """Two 64-bit hashes of what the picture looks like, as signed integers (SQLite's): which of its 64 slowest waves
    are strong (pHash), and where it gets brighter from left to right (dHash). A resized, recompressed or slightly
    brighter copy differs in a few bits. (None, None) for a picture too plain to compare: a wall, a clear sky."""
    gray = img.convert("L")
    small = np.asarray(gray.resize((_HASH_SIDE, _HASH_SIDE), Image.Resampling.BOX), dtype=np.float64)
    flat = small.ravel()
    if float((flat - _PLANE @ (_PLANE.T @ flat)).std()) < _PLAIN:
        return None, None
    waves = (_DCT @ small @ _DCT.T)[_WAVE_U, _WAVE_V]
    steps = np.asarray(gray.resize((9, 8), Image.Resampling.BOX), dtype=np.int16)
    return _signed64(waves > np.median(waves)), _signed64((steps[:, 1:] > steps[:, :-1]).ravel())


def _signed64(bits: np.ndarray) -> int:
    return int.from_bytes(np.packbits(bits).tobytes(), "big", signed=True)


def save_thumbnail(img: Image.Image, dest: Path) -> None:
    w, h = img.size
    short = min(w, h)
    scale = min(1.0, config.THUMB_SHORT_SIDE / short)
    # Keep panoramas from becoming huge.
    scale = min(scale, 1440 / max(w, h)) if max(w, h) * scale > 1440 else scale
    thumb = img.resize((max(1, round(w * scale)), max(1, round(h * scale))), Image.Resampling.LANCZOS) \
        if scale < 1 else img
    _write_jpeg(thumb, dest, quality=85, optimize=True)


def _write_jpeg(img: Image.Image, dest: Path, **options) -> None:
    """Pillow, given a path, writes to the disk by itself and doesn't always notice that the drive was full: the end of
    the picture was missing then. So it is made in memory, and Python writes it: whole, or it raises and leaves none."""
    out = io.BytesIO()
    img.save(out, "JPEG", **options)
    dest.parent.mkdir(parents=True, exist_ok=True)
    f = open(dest, "wb")
    try:
        with f:
            f.write(out.getbuffer())
    except OSError:
        try:
            os.unlink(dest)
        except OSError:
            pass
        raise


def save_face_crop(img: Image.Image, box_norm, dest: Path) -> None:
    """Save a square crop around a face (box normalized to ``img``)."""
    save_crop(face_crop(img, box_norm), dest)


def face_crop(img: Image.Image, box_norm) -> Image.Image:
    """Square crop around a face (box normalized to ``img``), FACE_CROP_SIZE pixels."""
    W, H = img.size
    x, y, w, h = box_norm[0] * W, box_norm[1] * H, box_norm[2] * W, box_norm[3] * H
    cx, cy = x + w / 2, y + h / 2
    side = max(w, h) * 1.6
    left, top = cx - side / 2, cy - side / 2
    crop = img.crop((round(left), round(top), round(left + side), round(top + side)))
    # Areas outside the image are filled black by crop(); that's fine for edge faces.
    return crop.resize((config.FACE_CROP_SIZE, config.FACE_CROP_SIZE), Image.Resampling.LANCZOS)


def save_crop(crop: Image.Image, dest: Path) -> None:
    _write_jpeg(crop, dest, quality=88)


def fingerprint(file: str | BinaryIO, size: int) -> str:
    """Cheap content fingerprint used to recognise moved/renamed files; "" when it can't be read. ``file`` is a path,
    or a file open for reading, which stays open."""
    h = hashlib.blake2b(digest_size=12)
    h.update(str(size).encode())
    try:
        with nullcontext(file) if hasattr(file, "read") else open(file, "rb") as f:
            f.seek(0)
            h.update(f.read(65536))
            if size > 131072:
                f.seek(-65536, os.SEEK_END)
                h.update(f.read(65536))
    except OSError:
        return ""
    return h.hexdigest()
