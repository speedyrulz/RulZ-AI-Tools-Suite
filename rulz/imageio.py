"""Reading, writing and converting images (Unicode-safe paths, 8/16-bit, alpha)."""
from __future__ import annotations

import io
import os
import re
import shutil
import struct
import sys
import time
import uuid
import zlib
from pathlib import Path

import cv2
import numpy as np
from PySide6.QtGui import QImage

from . import heif

IMAGE_EXTS = {".jpg", ".jpeg", ".jpe", ".jfif", ".png", ".bmp", ".webp", ".tif", ".tiff"} | heif.EXTS


def is_image(path: str | Path) -> bool:
    return Path(path).suffix.lower() in IMAGE_EXTS


_REDUCED = {
    False: {2: cv2.IMREAD_REDUCED_COLOR_2, 4: cv2.IMREAD_REDUCED_COLOR_4, 8: cv2.IMREAD_REDUCED_COLOR_8},
    True: {2: cv2.IMREAD_REDUCED_GRAYSCALE_2, 4: cv2.IMREAD_REDUCED_GRAYSCALE_4, 8: cv2.IMREAD_REDUCED_GRAYSCALE_8},
}


def load(path: str | Path, max_side: int | None = None) -> np.ndarray:
    """Load as BGR or BGRA, keeping 16-bit depth, with camera rotation (EXIF) applied. HEIC and AVIF come as 8-bit.

    The file is decoded once. max_side marks a thumbnail: a big JPEG is then decoded at 1/2, 1/4 or 1/8
    size (still at least max_side), which is several times faster, and a HEIC may give the small copy in it;
    shrink() takes it the rest of the way.
    """
    return load_sized(path, max_side)[0]


def load_sized(path: str | Path, max_side: int | None = None) -> tuple[np.ndarray, tuple[int, int]]:
    """load(), plus the picture's full (height, width) with its rotation applied, which a JPEG or HEIC decoded at
    a reduced size (max_side) isn't."""
    data = read(path)
    img = decode(data, Path(path).name, max_side)
    if max_side is None:
        return img, img.shape[:2]
    size = _full_size(data, img)
    if size is None:  # can't tell how far it was reduced: decode it at full size after all
        img = decode(data, Path(path).name)
        size = img.shape[:2]
    return img, size


def read(path: str | Path) -> np.ndarray:
    """The file's bytes (for decode(), can_copy_unchanged() and icc_profile(), so a file is read once)."""
    data = np.fromfile(str(path), dtype=np.uint8)
    if data.size == 0:
        raise ValueError(f"Can't read {Path(path).name}: the file is empty")
    return data


TOO_BIG = "This picture is too big for the memory of this PC."
FLOAT_MAX = 16.0  # the brightest value of a floating-point picture that is taken: white is 1, highlights go over it


def decode(data: np.ndarray, name: str, max_side: int | None = None) -> np.ndarray:
    """load() of bytes from read(); `name` is the file's name for the error message."""
    if heif.kind(data):  # by content: phones and chat apps also name such files .jpg
        try:
            return heif.decode(data, max_side)
        except heif.Missing as e:
            raise heif.Missing(e.kind, name) from None
        except MemoryError:
            raise MemoryError(TOO_BIG) from None
        except ValueError as e:
            raise ValueError(f"Can't read {name}" + (f": {e}" if str(e) else "")) from None
    try:
        img = _decode(data, max_side)
    except cv2.error as e:  # OpenCV's own message is a wall of C++ details
        if e.code == cv2.Error.StsNoMem:  # nothing wrong with the file
            raise MemoryError(TOO_BIG) from None
        img = None
    if img is None:
        raise ValueError(f"Can't read {name}")
    if img.dtype.kind in "iu" and img.dtype not in (np.uint8, np.uint16):
        # nothing here knows what is black and white in such a picture: cleaned up, it came out as 0s and 1s
        raise ValueError(f"Can't read {name}: only 8-bit and 16-bit pictures are supported")
    if img.dtype.kind == "f" and np.max(img, initial=0.0, where=np.isfinite(img)) > FLOAT_MAX:
        # 0 to 255, say: everything over 1 is cut off, so such a picture was saved as solid white
        raise ValueError(f"Can't read {name}: its brightness values go far over 1; save it as a 16-bit picture first")
    return img


def _bytes(src) -> np.ndarray:
    return src if isinstance(src, np.ndarray) else np.fromfile(str(src), dtype=np.uint8)


def _full_size(data: np.ndarray, img: np.ndarray) -> tuple[int, int] | None:
    """The (height, width) of the picture `img` was decoded from, maybe at 1/2, 1/4 or 1/8 size; None when
    that can't be told."""
    if heif.kind(data):
        try:
            return heif.size(data)
        except Exception:  # noqa: BLE001 - whatever the library says about a damaged file
            return None
    info = _jpeg_info(data) if data[:2].tobytes() == b"\xff\xd8" else None
    if info is None:
        return img.shape[:2]
    h, w = info[:2]
    sizes = ((w, h), (h, w)) if _jpeg_orientation(data) >= 5 else ((h, w), (w, h))
    for f in (1, 2, 4, 8):  # libjpeg's reduced sizes are rounded up
        for fh, fw in sizes:
            if (-(-fh // f), -(-fw // f)) == img.shape[:2]:
                return fh, fw
    return None


def _decode(data: np.ndarray, max_side: int | None) -> np.ndarray | None:
    if (icc := cmyk_profile(data)) is not None and (img := _decode_cmyk(data, icc, max_side)) is not None:
        return img
    if data[:2].tobytes() == b"\xff\xd8":
        # JPEG has no alpha, so these flags lose nothing and apply the EXIF orientation.
        flags = cv2.IMREAD_ANYCOLOR | cv2.IMREAD_ANYDEPTH
        info = _jpeg_info(data) if max_side else None
        if info is not None:
            flags = _REDUCED[info[2] == 1].get(_reduction(info, max_side), flags)
        return cv2.imdecode(data, flags)
    # IMREAD_UNCHANGED keeps alpha and 16-bit but ignores the EXIF orientation, which is applied below.
    img = cv2.imdecode(data, cv2.IMREAD_UNCHANGED)
    if img is None:
        return None
    kind = data[:2].tobytes()
    tiff = kind in (b"II", b"MM")
    if tiff and img.ndim == 3 and img.dtype != np.uint8 and _ifd_value(data, 0, len(data), _PLANAR) == 2:
        return None  # stored one color after the other: OpenCV mixes them up at more than 8 bits, and says nothing
    if kind == b"BM" and img.ndim == 3 and img.shape[2] == 4 and len(data) >= 18 \
            and struct.unpack_from("<I", data, 14)[0] < _BMP_ALPHA_HEADER:
        return np.ascontiguousarray(img[:, :, :3])  # the fourth byte means nothing, but OpenCV takes it for alpha
    if img.ndim == 2 and data[:8].tobytes() == b"\x89PNG\r\n\x1a\n":
        img = _with_clear_gray(data, img)
    if tiff and img.dtype == np.uint8 and img.ndim == 3 and img.shape[2] == 4 \
            and _ifd_value(data, 0, len(data), _EXTRA_SAMPLES) == _UNASSOCIATED_ALPHA:
        _unpremultiply(img)
    orientation = _orientation(data)
    if orientation > 1 and tiff:
        # OpenCV's TIFF reader may already have rotated it; these flags always do, exactly once.
        if img.ndim == 2 or img.shape[2] != 4:
            rotated = cv2.imdecode(data, cv2.IMREAD_ANYCOLOR | cv2.IMREAD_ANYDEPTH)
            img = rotated if rotated is not None else img
    elif orientation > 1:
        img = orient(img, orientation)
    if tiff and img.ndim == 2 and img.dtype == np.uint16 and _ifd_value(data, 0, len(data), _PHOTOMETRIC) == 0:
        img = 65535 - img  # 0 is white; OpenCV turns only 8-bit ones round
    return img


def _reduction(info: tuple[int, int, int], max_side: int) -> int:
    """1, 2, 4 or 8: how far a JPEG (its _jpeg_info()) can be decoded smaller and still be at least max_side."""
    f = 8
    while f > 1 and max(info[0], info[1]) // f < max_side:
        f //= 2
    return f


def cmyk_profile(data: np.ndarray) -> bytes | None:
    """The color profile of a CMYK JPEG or 8-bit TIFF, which decode() goes by; None for any other picture. One without
    a profile is left to OpenCV, and so is a TIFF with a channel more or turned by its orientation (both rare)."""
    head = data[:4].tobytes()
    if head[:2] == b"\xff\xd8":
        info = _jpeg_info(data)
        if info is None or info[2] != 4:
            return None
    elif head not in (b"II*\0", b"MM\0*") or _ifd_value(data, 0, len(data), _PHOTOMETRIC) != _SEPARATED \
            or _ifd_value(data, 0, len(data), _BITS) != 8 or _ifd_value(data, 0, len(data), _SAMPLES) != 4 \
            or _orientation(data) != 1:
        return None
    icc = icc_profile(data)
    return icc if icc and icc[16:20] == b"CMYK" else None


def _decode_cmyk(data: np.ndarray, icc: bytes, max_side: int | None) -> np.ndarray | None:
    """A CMYK picture in the colors its profile gives the inks, as sRGB. OpenCV turns the inks into RGB by plain
    arithmetic: a printed photo's sky and grass came out far too bright, and its profile can't go along to say
    otherwise. None when it can't be done (Pillow is missing, the profile is damaged); OpenCV has to do then."""
    try:
        from PIL import ImageCms, JpegImagePlugin, TiffImagePlugin

        jpeg = data[:2].tobytes() == b"\xff\xd8"
        # as in heif.py: not with Image.open(), which has a size limit of its own
        im = (JpegImagePlugin.JpegImageFile if jpeg else TiffImagePlugin.TiffImageFile)(io.BytesIO(data))
        if im.mode != "CMYK":
            return None
        if jpeg and max_side:
            f = _reduction(_jpeg_info(data), max_side)
            im.draft(None, (max(1, im.width // f), max(1, im.height // f)))
        # As Photoshop does it: colors as they are printed on the paper, whose black becomes the screen's black
        to_rgb = ImageCms.buildTransform(ImageCms.ImageCmsProfile(io.BytesIO(icc)), ImageCms.createProfile("sRGB"),
                                         "CMYK", "RGB", ImageCms.Intent.RELATIVE_COLORIMETRIC,
                                         ImageCms.Flags.BLACKPOINTCOMPENSATION)
        im.load()
        w, h = im.size
        img = np.empty((h, w, 3), np.uint8)
        for y in range(0, h, 64):  # a few rows at a time: no second whole copy
            band = to_rgb.apply(im.crop((0, y, w, min(h, y + 64))))
            cv2.cvtColor(np.asarray(band), cv2.COLOR_RGB2BGR, dst=img[y:y + 64])
    except MemoryError:
        raise MemoryError(TOO_BIG) from None
    except Exception:  # noqa: BLE001 - whatever is wrong with the file or its profile
        return None
    return orient(img, _jpeg_orientation(data)) if jpeg else img


_EXTRA_SAMPLES, _UNASSOCIATED_ALPHA = 0x0152, 2
_PHOTOMETRIC, _PLANAR = 0x0106, 0x011C
_BITS, _SAMPLES = 0x0102, 0x0115
_SEPARATED = 5  # Photometric: CMYK
_BMP_ALPHA_HEADER = 56  # bytes: a shorter BMP header has no place to say which bits are alpha


def _png_chunks(data):
    """(kind, content start, content size) of each chunk of a PNG file (its bytes or read()'s array), up to the end."""
    pos, n = 8, len(data)
    while pos + 8 <= n:
        size, kind = struct.unpack_from(">I4s", data, pos)
        yield kind, pos + 8, size
        if kind == b"IEND":
            return
        pos += 12 + size


def _webp_chunks(data):
    """(kind, content start, content size) of each chunk of a WebP file."""
    pos, n = 12, len(data)
    while pos + 8 <= n:
        kind, size = struct.unpack_from("<4sI", data, pos)
        yield kind, pos + 8, size
        pos += 8 + size + (size & 1)


def _with_clear_gray(data: np.ndarray, img: np.ndarray) -> np.ndarray:
    """A grayscale PNG that marks one shade as see-through (a tRNS chunk) as BGRA; OpenCV drops the mark. As it is
    when there is no such chunk or no pixel of that shade."""
    try:
        for kind, start, size in _png_chunks(data):
            if kind == b"tRNS" and size == 2:
                bits, shade = int(data[24]), struct.unpack_from(">H", data, start)[0]
                if bits < 8:  # decoded to 0..255
                    shade = shade * 255 // (2 ** bits - 1)
                clear = img == shade
                if not clear.any():
                    return img
                # in the picture's own type: np.where() made an int64 plane first (192 MB for a 24 MP picture)
                alpha = np.full_like(img, np.iinfo(img.dtype).max)
                alpha[clear] = 0
                del clear
                return cv2.merge([img, img, img, alpha])
            if kind == b"IDAT":
                break
    except (struct.error, IndexError, ValueError):
        pass
    return img


def _unpremultiply(img: np.ndarray) -> None:
    """Undo, in place, the alpha multiplication OpenCV's TIFF reader (libtiff's RGBA interface) applies to
    8-bit pictures stored with straight alpha, as Photoshop, GIMP and Pillow write them. Without this,
    see-through pixels come in darker and Save all writes them back that way."""
    if img[:, :, 3].min(initial=255) == 255:  # nothing see-through: nothing was multiplied
        return
    for y in range(0, len(img), 64):  # a few rows at a time: all at once took 1 GB for a 24 MP picture
        band = img[y:y + 64]
        a = band[:, :, 3:].astype(np.uint32)
        c = band[:, :, :3].astype(np.uint32)
        band[:, :, :3] = np.minimum(255, (c * 255 + a // 2) // np.maximum(a, 1))


def has_plain_extra(data: np.ndarray) -> bool:
    """True for an RGB TIFF whose extra channel isn't said to be transparency (ExtraSamples 0)."""
    return (data[:2].tobytes() in (b"II", b"MM") and _ifd_value(data, 0, len(data), _EXTRA_SAMPLES) == 0
            and _ifd_value(data, 0, len(data), _PHOTOMETRIC) == 2)


def may_have_alpha(src) -> bool:
    """Whether a PNG, WebP or TIFF file says that it has transparency, which can still be none in any pixel. False for
    every other type. Nothing is decoded. src is the file's path or its bytes (read())."""
    data = _bytes(src)
    head = data[:12].tobytes()
    try:
        if head[:8] == b"\x89PNG\r\n\x1a\n":
            if data[25] in (4, 6):  # the color type: gray or RGB, with alpha
                return True
            for kind, _start, _size in _png_chunks(data):
                if kind in (b"tRNS", b"IDAT"):  # a see-through shade or palette comes before the picture data
                    return kind == b"tRNS"
        elif head[:4] == b"RIFF" and head[8:12] == b"WEBP":
            for kind, start, _size in _webp_chunks(data):
                if kind == b"ALPH" or kind == b"VP8X" and data[start] & 0x10:
                    return True
                if kind == b"VP8L":  # after its first byte: width - 1, height - 1 (14 bits each), alpha used
                    return bool(struct.unpack_from("<I", data, start + 1)[0] >> 28 & 1)
                if kind == b"VP8 ":
                    return False
        elif head[:2] in (b"II", b"MM"):
            extra = _ifd_value(data, 0, len(data), _EXTRA_SAMPLES)
            # 1 or 2: transparency; 0: some other channel (has_plain_extra()). OpenCV writes a fourth without a word
            return extra in (1, 2) or extra is None and _ifd_value(data, 0, len(data), _SAMPLES) == 4
    except (struct.error, IndexError):
        pass
    return False


def can_copy_unchanged(src) -> bool:
    """True when load() gives this file's picture as stored, with nothing to bake in: no EXIF rotation and
    no CMYK colors. Such a file can be copied as is when nothing about it changes, instead of re-encoded. Never for
    HEIC and AVIF, which most programs that train on pictures don't read. src is the file's path or its bytes
    (read())."""
    data = _bytes(src)
    if heif.kind(data):
        return False
    if data[:2].tobytes() == b"\xff\xd8":
        info = _jpeg_info(data)
        return info is not None and info[2] in (1, 3) and _jpeg_orientation(data) == 1
    return _orientation(data) == 1


def orient(img: np.ndarray, orientation: int) -> np.ndarray:
    """Apply an EXIF orientation (1-8) the way OpenCV does."""
    turned = orientation >= 5
    if turned:
        img = cv2.transpose(img)
    flip = {2: 1, 3: -1, 4: 0, 6: 1, 7: -1, 8: 0}.get(orientation)
    if flip is None:
        return img
    # in place when the transpose made a new picture: flipping into another one held it twice
    return cv2.flip(img, flip, dst=img) if turned else cv2.flip(img, flip)


def _ifd_value(buf, start: int, end: int, tag: int) -> int | None:
    """First value of a short-number tag in the first IFD of the TIFF structure (EXIF block, TIFF or BigTIFF
    file) at buf[start:end], or None when it isn't there."""
    try:
        bo = {b"II": "<", b"MM": ">"}[bytes(buf[start:start + 2])]
        big = struct.unpack_from(bo + "H", buf, start + 2)[0] == 43
        # BigTIFF has 8-byte offsets and counts where a TIFF has 4-byte ones (and a 2-byte entry count)
        off, num, head, entry = ("Q", "Q", 8, 20) if big else ("I", "H", 2, 12)
        ifd = start + struct.unpack_from(bo + off, buf, start + (8 if big else 4))[0]
        for i in range(struct.unpack_from(bo + num, buf, ifd)[0]):
            e = ifd + head + entry * i
            if e + entry > end:
                break
            if struct.unpack_from(bo + "H", buf, e)[0] == tag:
                count = struct.unpack_from(bo + off, buf, e + 4)[0]
                value = e + (12 if big else 8)
                # a few shorts (two, or four in a BigTIFF) sit in the entry itself; more are stored at an offset
                at = value if count <= (4 if big else 2) else start + struct.unpack_from(bo + off, buf, value)[0]
                return struct.unpack_from(bo + "H", buf, at)[0]
    except (KeyError, struct.error, OverflowError):
        pass
    return None


def _exif_orientation(buf, start: int, end: int) -> int:
    """Orientation tag of the TIFF structure (EXIF block or TIFF file) at buf[start:end], else 1."""
    v = _ifd_value(buf, start, end, 0x0112)
    return v if v is not None and 1 <= v <= 8 else 1


def _orientation(data: np.ndarray) -> int:
    """EXIF orientation of a PNG, WebP or TIFF file (1 when there is none)."""
    head = data[:12].tobytes()
    try:
        if head[:8] == b"\x89PNG\r\n\x1a\n":
            for kind, start, size in _png_chunks(data):
                if kind == b"eXIf":
                    return _exif_orientation(data, start, start + size)
        elif head[:4] == b"RIFF" and head[8:12] == b"WEBP":
            for kind, start, size in _webp_chunks(data):
                if kind == b"EXIF":
                    s = start + (6 if data[start:start + 6].tobytes() == b"Exif\0\0" else 0)
                    return _exif_orientation(data, s, start + size)
        elif head[:2] in (b"II", b"MM"):
            return _exif_orientation(data, 0, len(data))
    except struct.error:
        pass
    return 1


def _jpeg_segments(data: np.ndarray):
    """(marker, payload start, payload end) of each segment of a JPEG's header, up to the start of the scan."""
    pos, n = 2, len(data)
    while pos + 4 <= n:
        if data[pos] != 0xFF:
            return
        marker = int(data[pos + 1])
        if marker == 0xFF:  # fill byte
            pos += 1
            continue
        if marker in (0x01, *range(0xD0, 0xD8)):  # markers without a length
            pos += 2
            continue
        size = struct.unpack_from(">H", data, pos + 2)[0]
        yield marker, pos + 4, pos + 2 + size
        if marker == 0xDA:
            return
        pos += 2 + size


def _jpeg_info(data: np.ndarray) -> tuple[int, int, int] | None:
    """(height, width, components) from a JPEG's frame header, or None."""
    try:
        for marker, start, _end in _jpeg_segments(data):
            if 0xC0 <= marker <= 0xCF and marker not in (0xC4, 0xC8, 0xCC):
                h, w = struct.unpack_from(">HH", data, start + 1)
                return (h, w, int(data[start + 5])) if h and w else None
            if marker == 0xDA:  # start of scan before any frame header
                return None
    except (struct.error, IndexError):
        pass
    return None


def _jpeg_orientation(data: np.ndarray) -> int:
    """EXIF orientation of a JPEG (1 when there is none); OpenCV applies it when decoding."""
    try:
        for marker, start, end in _jpeg_segments(data):
            if marker == 0xE1 and data[start:start + 6].tobytes() == b"Exif\0\0":
                return _exif_orientation(data, start + 6, end)
    except (struct.error, IndexError):
        pass
    return 1


def shrink(img: np.ndarray, max_side: int) -> np.ndarray:
    h, w = img.shape[:2]
    f = max_side / max(h, w)
    if f >= 1:
        return img
    return cv2.resize(img, (max(1, round(w * f)), max(1, round(h * f))), interpolation=cv2.INTER_AREA)


def to_8bit(img: np.ndarray) -> np.ndarray:
    if img.dtype == np.uint8:
        return img
    if img.dtype == np.uint16:
        # rounded, in one pass (a shift by 8 bits rounded down and took 0.2 s for a 24 MP picture)
        return cv2.convertScaleAbs(img, alpha=255.0 / 65535.0)
    return np.clip(img * 255.0 + 0.5, 0, 255).astype(np.uint8)


def to_qimage(img: np.ndarray) -> QImage:
    """The picture as a QImage, made safely on any thread. It's 32-bit BGRA, the layout Qt keeps pixmaps in,
    so QPixmap.fromImage() on the GUI thread is a plain copy (half the time of a 24-bit picture's). The pixels are
    written straight into the QImage's own memory: made in an array first and copied over, a 24 MP picture was
    held twice (96 MB more)."""
    img = np.ascontiguousarray(to_8bit(img))
    h, w = img.shape[:2]
    if img.ndim == 2 or img.shape[2] == 1:
        code, fmt = cv2.COLOR_GRAY2BGRA, QImage.Format_RGB32
    elif img.shape[2] == 4:  # multiplies the color by alpha, whatever the channel order
        code, fmt = cv2.COLOR_RGBA2mRGBA, QImage.Format_ARGB32_Premultiplied
    else:
        code, fmt = cv2.COLOR_BGR2BGRA, QImage.Format_RGB32
    q = QImage(w, h, fmt)
    if q.isNull():
        raise MemoryError(TOO_BIG)
    cv2.cvtColor(img, code, dst=np.frombuffer(q.bits(), np.uint8).reshape(h, w, 4))  # 4 bytes a pixel: no padding
    return q


ICC_MAX = 16 << 20  # bytes; real profiles are a few MB at most


def icc_profile(src) -> bytes | None:
    """The ICC color profile a JPEG, PNG, WebP or TIFF file carries, or None. src is its path or bytes (read()).
    For HEIC and AVIF also one made from the color numbers they can hold instead (heif.icc_profile())."""
    data = _bytes(src)
    if heif.kind(data):
        try:
            return heif.icc_profile(data)
        except (struct.error, ValueError, IndexError):
            return None
    head = data[:12].tobytes()
    try:
        if head[:2] == b"\xff\xd8":  # APP2 segments numbered 1 to n, each saying n
            parts, count = {}, 0
            for marker, start, end in _jpeg_segments(data):
                if marker == 0xE2 and data[start:start + 12].tobytes() == b"ICC_PROFILE\0":
                    parts[int(data[start + 12])] = data[start + 14:end].tobytes()
                    count = int(data[start + 13])
            if not parts or sorted(parts) != list(range(1, count + 1)):  # a piece missing: not kept
                return None
            return b"".join(parts[k] for k in sorted(parts))
        if head[:8] == b"\x89PNG\r\n\x1a\n":
            for kind, start, size in _png_chunks(data):
                if kind == b"iCCP":  # name, 0, compression method, zlib data
                    body = data[start:start + size].tobytes()
                    # with a limit: a small damaged or malicious file can unpack to gigabytes
                    unpack = zlib.decompressobj()
                    icc = unpack.decompress(body[body.index(b"\0") + 2:], ICC_MAX)
                    return icc if unpack.eof else None
                if kind == b"IDAT":
                    break
        elif head[:4] == b"RIFF" and head[8:12] == b"WEBP":
            for kind, start, size in _webp_chunks(data):
                if kind == b"ICCP":
                    return data[start:start + size].tobytes() or None
        elif head[:2] in (b"II", b"MM"):
            return _tiff_icc(data)
    except (struct.error, ValueError, IndexError, zlib.error):
        pass
    return None


_ICC_TAG = 34675  # a TIFF's ICC profile (InterColorProfile)


def _tiff_icc(data: np.ndarray) -> bytes | None:
    """The ICC profile in the first IFD of a classic TIFF (not BigTIFF), or None."""
    bo = "<" if data[:2].tobytes() == b"II" else ">"
    n = len(data)
    if struct.unpack_from(bo + "H", data, 2)[0] != 42:
        return None
    ifd = struct.unpack_from(bo + "I", data, 4)[0]
    for i in range(struct.unpack_from(bo + "H", data, ifd)[0]):
        e = ifd + 2 + 12 * i
        if e + 12 > n:
            break
        tag, kind, count = struct.unpack_from(bo + "HHI", data, e)
        if tag == _ICC_TAG and kind in (1, 7) and count > 4:  # BYTE or UNDEFINED; a profile is far longer
            at = struct.unpack_from(bo + "I", data, e + 8)[0]
            return data[at:at + count].tobytes() if at + count <= n else None
    return None


def _gray_icc_as_rgb(icc: bytes) -> bytes | None:
    """A gray profile as one for RGB pixels with the same brightness curve, which shows equal red, green and blue as the
    gray one shows gray. For a gray picture with transparency, which is saved as RGB: its gray profile was dropped, and
    the picture came out lighter or darker in other programs. None when the profile has no such curve for XYZ."""
    try:
        if icc[16:24] != b"GRAYXYZ ":
            return None
        tags = {}
        for i in range(struct.unpack_from(">I", icc, 128)[0]):
            tag, at, size = struct.unpack_from(">4sII", icc, 132 + 12 * i)
            tags[tag] = icc[at:at + size]
        curve = tags[b"kTRC"]
        if curve[:4] not in (b"curv", b"para"):
            return None

        def xyz(*v: float) -> bytes:
            return b"XYZ \0\0\0\0" + struct.pack(">3i", *(round(x * 65536) for x in v))

        # sRGB's red, green and blue. Which ones does not matter to a gray pixel, only that they add up to white
        red, green = (0.43607, 0.22249, 0.01392), (0.38515, 0.71687, 0.09708)
        blue = tuple(white - r - g for white, r, g in zip((0.9642, 1.0, 0.8249), red, green))
        # not the source's other tags: those that go with gray or with one device mean nothing here
        new = [(t, tags[t]) for t in (b"desc", b"cprt", b"wtpt") if t in tags]
        new += [(b"rXYZ", xyz(*red)), (b"gXYZ", xyz(*green)), (b"bXYZ", xyz(*blue)),
                (b"rTRC", curve), (b"gTRC", curve), (b"bTRC", curve)]
        at, table, body = 132 + 12 * len(new), b"", b""
        for tag, value in new:
            table += struct.pack(">4sII", tag, at + len(body), len(value))
            body += value + b"\0" * (-len(value) % 4)
        head = bytearray(icc[:128])
        head[:4], head[16:20] = struct.pack(">I", at + len(body)), b"RGB "
        head[84:100] = bytes(16)  # the source's checksum
        return bytes(head) + struct.pack(">I", len(new)) + table + body
    except (struct.error, KeyError):
        return None


def _icc_fits(icc: bytes, img: np.ndarray) -> bool:
    """True when the profile is whole (the size in its header) and its color space is the picture's (not a
    CMYK file's profile on its RGB pixels)."""
    gray = img.ndim == 2 or img.shape[2] == 1
    return (len(icc) >= 128 and int.from_bytes(icc[:4], "big") == len(icc)
            and icc[16:20] == (b"GRAY" if gray else b"RGB "))


def _icc_insert(ext: str, buf, icc: bytes) -> tuple[int, bytes] | None:
    """(offset, bytes to put there) that adds the ICC profile to an encoded JPEG or PNG (as OpenCV writes them),
    or None when it can't be added."""
    if ext == ".jpg":
        at = 4 + struct.unpack_from(">H", buf, 4)[0] if buf[2:4] == b"\xff\xe0" else 2  # after the JFIF header
        chunks = [icc[i:i + 65519] for i in range(0, len(icc), 65519)]  # a segment holds at most 64 KB
        if len(chunks) > 255:
            return None
        segments = b"".join(b"\xff\xe2" + struct.pack(">H", 16 + len(c)) + b"ICC_PROFILE\0" + bytes((i + 1, len(chunks)))
                            + c for i, c in enumerate(chunks))
        return at, segments
    if ext == ".png":  # an iCCP chunk straight after IHDR, before the picture data as required
        body = b"ICC Profile\0\0" + zlib.compress(icc)
        chunk = struct.pack(">I", len(body)) + b"iCCP" + body + struct.pack(">I", zlib.crc32(b"iCCP" + body))
        return 8 + 12 + struct.unpack_from(">I", buf, 8)[0], chunk
    return None


def _splice(buf, inserts: list[tuple[int, bytes]]) -> list:
    """The pieces of `buf` (a memoryview: nothing is copied) with each (offset, bytes) put in at its offset;
    inserts at the same offset stay in the order given."""
    pieces, done = [], 0
    for at, extra in sorted(inserts, key=lambda i: i[0]):
        pieces += [buf[done:at], extra]
        done = at
    pieces.append(buf[done:])
    return pieces


def _webp_extended(buf, icc: bytes | None, exif: bytes | None):
    """An encoded WebP (OpenCV's simple lossless layout) with an ICC profile and/or an EXIF block added: a list
    of pieces for write_atomic(), or `buf` itself when nothing is added. Nothing big is copied."""
    if buf[12:16] != b"VP8L" or buf[20] != 0x2F or not (icc or exif):
        return buf
    # The simple lossless layout has no room for either: the extended one (VP8X header) does.
    bits = struct.unpack_from("<I", buf, 21)[0]  # width - 1, height - 1 (14 bits each), alpha used
    w, h, alpha = (bits & 0x3FFF) + 1, ((bits >> 14) & 0x3FFF) + 1, (bits >> 28) & 1
    flags = (0x20 if icc else 0) | (0x10 if alpha else 0) | (0x08 if exif else 0)
    vp8x = (b"VP8X" + struct.pack("<I", 10) + bytes((flags, 0, 0, 0))
            + (w - 1).to_bytes(3, "little") + (h - 1).to_bytes(3, "little"))
    iccp = [b"ICCP" + struct.pack("<I", len(icc)), icc, b"\0" * (len(icc) & 1)] if icc else []
    # the profile before the picture data and EXIF after it, the order the WebP container sets
    exif = [b"EXIF" + struct.pack("<I", len(exif)), exif, b"\0" * (len(exif) & 1)] if exif else []
    body = [b"WEBP" + vp8x, *iccp, buf[12:], *exif]
    return [b"RIFF" + struct.pack("<I", sum(map(len, body))), *body]


def _tiff_with_icc(buf, icc: bytes):
    """An encoded TIFF (as OpenCV writes it: one picture) with the ICC profile added. The profile and a new copy
    of the first IFD, with the profile's tag in it, are added at the end and the header points to the new IFD;
    the picture data and the old IFD's values stay where they are. A list of pieces for write_atomic(), with
    nothing big copied; `buf` itself when it can't be done safely (BigTIFF, more than one picture, a profile
    already there)."""
    try:
        bo = {b"II": "<", b"MM": ">"}[bytes(buf[:2])]
        if struct.unpack_from(bo + "H", buf, 2)[0] != 42:
            return buf
        ifd = struct.unpack_from(bo + "I", buf, 4)[0]
        n = struct.unpack_from(bo + "H", buf, ifd)[0]
        entries = [bytes(buf[ifd + 2 + 12 * i:ifd + 14 + 12 * i]) for i in range(n)]
        if struct.unpack_from(bo + "I", buf, ifd + 2 + 12 * n)[0] != 0:  # a next IFD: more than one picture
            return buf
        tags = [struct.unpack_from(bo + "H", e)[0] for e in entries]
        if _ICC_TAG in tags or tags != sorted(tags):
            return buf
        pad = b"\0" * (len(buf) & 1)  # values start on an even offset
        at = len(buf) + len(pad)
        value = [icc, b"\0" * (len(icc) & 1)]
        entries.append(struct.pack(bo + "HHII", _ICC_TAG, 7, len(icc), at))  # UNDEFINED, count = bytes
        entries.sort(key=lambda e: struct.unpack_from(bo + "H", e)[0])
        new = at + sum(map(len, value))
        directory = struct.pack(bo + "H", n + 1) + b"".join(entries) + struct.pack(bo + "I", 0)
        if new + len(directory) >= 2 ** 32:
            return buf
        return [buf[:4], struct.pack(bo + "I", new), buf[8:], pad, *value, directory]
    except (KeyError, struct.error):
        return buf


# ---- EXIF: the camera details a re-saved picture keeps ----------------------------------------------------------
# Field types and their sizes in bytes (TIFF 6.0 / Exif 2.3)
_ASCII, _SHORT, _LONG, _RATIONAL, _UNDEFINED, _SRATIONAL = 2, 3, 4, 5, 7, 10
_TYPE_FORMAT = {_SHORT: "H", _LONG: "I", _RATIONAL: "II", _SRATIONAL: "ii"}
_TYPE_SIZE = {_ASCII: 1, _SHORT: 2, _LONG: 4, _RATIONAL: 8, _SRATIONAL: 8}
_EXIF_POINTER = 0x8769
_INTEROP_POINTER = 0xA005
_EXIF_VALUE_MAX = 256  # bytes; anything longer is left out
# The only tags kept, each with the type and number of values Exif 2.3 gives it (None: any): who made the
# picture with what, when, and how it was exposed. A new EXIF block is built from these alone, so nothing else
# of the source's can come along: not its GPS location, thumbnails (IFD1), maker note, XMP, comments, serial
# numbers or unique ID. Tags of the wrong type are left out. Of the Interoperability IFD only "R03" is kept: that is how
# a camera says Adobe RGB without a color profile.
_KEEP_IFD0 = {
    0x010F: (_ASCII, None),  # Make
    0x0110: (_ASCII, None),  # Model
    0x0131: (_ASCII, None),  # Software
    0x0132: (_ASCII, None),  # DateTime
    0x013B: (_ASCII, None),  # Artist
    0x8298: (_ASCII, None),  # Copyright
}
_KEEP_EXIF = {
    0x829A: (_RATIONAL, 1),  # ExposureTime
    0x829D: (_RATIONAL, 1),  # FNumber
    0x8822: (_SHORT, 1),  # ExposureProgram
    0x8827: (_SHORT, None),  # ISOSpeedRatings
    0x9003: (_ASCII, None),  # DateTimeOriginal
    0x9004: (_ASCII, None),  # DateTimeDigitized
    0x9010: (_ASCII, None),  # OffsetTime
    0x9011: (_ASCII, None),  # OffsetTimeOriginal
    0x9012: (_ASCII, None),  # OffsetTimeDigitized
    0x9204: (_SRATIONAL, 1),  # ExposureBiasValue
    0x9207: (_SHORT, 1),  # MeteringMode
    0x9209: (_SHORT, 1),  # Flash
    0x920A: (_RATIONAL, 1),  # FocalLength
    0xA001: (_SHORT, 1),  # ColorSpace
    0xA405: (_SHORT, 1),  # FocalLengthIn35mmFilm
    0xA432: (_RATIONAL, 4),  # LensSpecification
    0xA433: (_ASCII, None),  # LensMake
    0xA434: (_ASCII, None),  # LensModel
}


def _exif_tiff(data: np.ndarray) -> bytes | memoryview | None:
    """The EXIF block (TIFF structure) of a JPEG, PNG, WebP, HEIC or AVIF file, or None. A TIFF file is such a
    structure itself: a view of it, as a copy of a big one would take hundreds of MB."""
    head = data[:12].tobytes()
    if head[:2] == b"\xff\xd8":
        for marker, start, end in _jpeg_segments(data):
            if marker == 0xE1 and data[start:start + 6].tobytes() == b"Exif\0\0":
                return data[start + 6:end].tobytes()
    elif head[:8] == b"\x89PNG\r\n\x1a\n":
        for kind, start, size in _png_chunks(data):
            if kind == b"eXIf":
                return data[start:start + size].tobytes()
    elif head[:4] == b"RIFF" and head[8:12] == b"WEBP":
        for kind, start, size in _webp_chunks(data):
            if kind == b"EXIF":
                block = data[start:start + size].tobytes()
                return block[6:] if block[:6] == b"Exif\0\0" else block
    elif head[:4] in (b"II*\0", b"MM\0*"):  # not BigTIFF
        return memoryview(data)
    elif heif.kind(data):
        return heif.exif(data)
    return None


def _exif_ifd(block: bytes, bo: str, offset: int, keep: dict) -> tuple[dict, int | None]:
    """({tag: (type, count, value little-endian)} of the kept tags, offset or None of the IFD under it: the Exif IFD
    under IFD0, else the Interoperability IFD) of the IFD at `offset`. Values are read and written again, never copied
    as bytes. Raises ValueError when it's damaged."""
    n = len(block)
    if not 8 <= offset <= n - 2:
        raise ValueError("IFD outside the block")
    count_entries = struct.unpack_from(bo + "H", block, offset)[0]
    if offset + 2 + 12 * count_entries + 4 > n:  # the entries and the next-IFD link after them
        raise ValueError("IFD cut short")
    kept, pointer = {}, None
    for i in range(count_entries):
        e = offset + 2 + 12 * i
        tag, kind, count = struct.unpack_from(bo + "HHI", block, e)
        link = _EXIF_POINTER if keep is _KEEP_IFD0 else _INTEROP_POINTER
        if tag == link and kind in (_LONG, 13) and count == 1:  # 13: IFD
            pointer = struct.unpack_from(bo + "I", block, e + 8)[0]
            continue
        want = keep.get(tag)
        if want is None or kind != want[0] or count == 0 or (want[1] is not None and count != want[1]):
            continue
        size = count * _TYPE_SIZE[kind]
        if size > _EXIF_VALUE_MAX:
            continue
        at = e + 8 if size <= 4 else struct.unpack_from(bo + "I", block, e + 8)[0]
        if at + size > n:
            raise ValueError("value outside the block")
        raw = bytes(block[at:at + size])
        if kind == _ASCII:
            text = raw.split(b"\0", 1)[0].strip()  # nothing after the end of the text
            if text:
                kept[tag] = (kind, len(text) + 1, text + b"\0")
        else:
            fmt = _TYPE_FORMAT[kind] * count
            kept[tag] = (kind, count, struct.pack("<" + fmt, *struct.unpack(bo + fmt, raw)))
    return kept, pointer


def _says_adobe_rgb(block: bytes, bo: str, interop: int) -> bool:
    try:
        index = _exif_ifd(block, bo, interop, {0x0001: (_ASCII, None)})[0].get(0x0001)
    except (ValueError, struct.error):  # damaged: the other details are fine
        return False
    return index is not None and index[2] == b"R03\0"


def camera_exif(src) -> tuple[dict, dict] | None:
    """The camera details of a JPEG, PNG, WebP, HEIC, AVIF or classic TIFF file that a re-saved picture keeps (see
    _KEEP_IFD0 and _KEEP_EXIF), for save(); None when there are none, or when its EXIF can't be read (then none is
    kept). src is the file's path or its bytes (read())."""
    try:
        block = _exif_tiff(_bytes(src))
        if not block:
            return None
        bo = {b"II": "<", b"MM": ">"}[bytes(block[:2])]
        if struct.unpack_from(bo + "H", block, 2)[0] != 42:
            raise ValueError("not a TIFF structure")
        ifd0, pointer = _exif_ifd(block, bo, struct.unpack_from(bo + "I", block, 4)[0], _KEEP_IFD0)
        sub, interop = _exif_ifd(block, bo, pointer, _KEEP_EXIF) if pointer is not None else ({}, None)
        if interop is not None and _says_adobe_rgb(block, bo, interop):
            sub[_INTEROP_POINTER] = (_LONG, 1, bytes(4))  # _exif_block() writes the IFD and puts its offset here
        return (ifd0, sub) if ifd0 or sub else None
    except Exception:  # noqa: BLE001 - a damaged EXIF block only means none is kept
        return None


def _ifd_bytes(entries: dict, at: int, next_ifd: int = 0) -> bytes:
    """An IFD (little-endian) at offset `at` with its longer values right after it."""
    head = 2 + 12 * len(entries) + 4
    cells, extra = [], b""
    for tag in sorted(entries):
        kind, count, value = entries[tag]
        if len(value) <= 4:
            cell = value.ljust(4, b"\0")
        else:
            cell = struct.pack("<I", at + head + len(extra))
            extra += value + b"\0" * (len(value) & 1)  # each value on an even offset
        cells.append(struct.pack("<HHI", tag, kind, count) + cell)
    return struct.pack("<H", len(entries)) + b"".join(cells) + struct.pack("<I", next_ifd) + extra


def _exif_block(kept: tuple[dict, dict], img: np.ndarray) -> bytes | None:
    """A new EXIF block (TIFF structure, little-endian) of the kept camera details, for a picture already turned
    upright (Orientation 1) with img's size; None when nothing is kept or anything is wrong."""
    try:
        ifd0, sub = kept
        if not ifd0 and not sub:
            return None
        ifd0 = {**ifd0, 0x0112: (_SHORT, 1, struct.pack("<H", 1))}  # Orientation: as stored
        if sub:
            h, w = img.shape[:2]
            sub = {**sub, 0x9000: (_UNDEFINED, 4, b"0230"),  # ExifVersion, which an Exif IFD must have
                   0xA002: (_LONG, 1, struct.pack("<I", w)), 0xA003: (_LONG, 1, struct.pack("<I", h))}
            ifd0[_EXIF_POINTER] = (_LONG, 1, struct.pack("<I", 0))
            first = _ifd_bytes(ifd0, 8)  # the same length with the real offset in it
            ifd0[_EXIF_POINTER] = (_LONG, 1, struct.pack("<I", 8 + len(first)))
        block = b"II*\0" + struct.pack("<I", 8) + _ifd_bytes(ifd0, 8)
        if sub:
            if _INTEROP_POINTER in sub:
                at = len(block) + len(_ifd_bytes(sub, len(block)))
                sub[_INTEROP_POINTER] = (_LONG, 1, struct.pack("<I", at))
            block += _ifd_bytes(sub, len(block))
            if _INTEROP_POINTER in sub:
                block += _ifd_bytes({0x0001: (_ASCII, 4, b"R03\0"), 0x0002: (_UNDEFINED, 4, b"0100")}, len(block))
        return block if len(block) <= 60000 else None  # fits in one JPEG segment
    except Exception:  # noqa: BLE001 - then no EXIF is written, never a failed save
        return None


def _exif_insert(ext: str, buf, exif: bytes) -> tuple[int, bytes] | None:
    """(offset, bytes to put there) that adds the EXIF block to an encoded JPEG or PNG, or None."""
    if ext == ".jpg":  # an APP1 segment right after the JFIF header, before any ICC profile segments
        at = 4 + struct.unpack_from(">H", buf, 4)[0] if buf[2:4] == b"\xff\xe0" else 2
        return at, b"\xff\xe1" + struct.pack(">H", 8 + len(exif)) + b"Exif\0\0" + exif
    if ext == ".png":  # an eXIf chunk before the first picture data chunk
        for kind, start, _size in _png_chunks(buf):
            if kind == b"IDAT":
                chunk = struct.pack(">I", len(exif)) + b"eXIf" + exif + struct.pack(">I", zlib.crc32(b"eXIf" + exif))
                return start - 8, chunk  # where the chunk's own header starts
    return None


_PNG_DENSE = [cv2.IMWRITE_PNG_COMPRESSION, 3]
# Quickest first: OpenCV's own settings (one row filter, runs only), then the best filter for each row with runs only
_PNG_QUICK = ([], [*_PNG_DENSE, cv2.IMWRITE_PNG_STRATEGY, cv2.IMWRITE_PNG_STRATEGY_RLE])
_TIFF_PLAIN = [cv2.IMWRITE_TIFF_COMPRESSION, 1]


def _sample(img: np.ndarray) -> list[np.ndarray]:
    """Bands of whole rows from all over the picture, to try encoder settings on; none when the picture is too
    small for that to be worth it."""
    h, rows = img.shape[0], 16
    n = max(12, min(24, h // 128))
    if h < 3 * n * rows or img.size < 300_000:
        return []
    return [img[y:y + rows] for y in np.linspace(0, h - rows, n).astype(int)]


def _encoded_size(ext: str, img: np.ndarray, params: list[int]) -> int:
    ok, buf = cv2.imencode(ext, img, params)
    return len(buf) if ok else sys.maxsize


def _png_params(img: np.ndarray) -> list[int]:
    """The quickest PNG settings that hardly make the file bigger. Looking for repeated patterns takes most of the
    time and gains nothing in a photo, but a lot in a screenshot or a drawing with a pattern, so the settings are
    tried on bands of the picture first. One band that gets clearly bigger is enough to say no: a picture that is
    part text and part flat color came out several times bigger when only the total counted."""
    bands = _sample(img)
    if bands:
        dense = [_encoded_size(".png", b, _PNG_DENSE) for b in bands]
        total = sum(dense)
        for params in _PNG_QUICK:
            more = 0
            for band, size in zip(bands, dense):
                extra = _encoded_size(".png", band, params) - size
                more += extra
                if extra > max(0.1 * size, 0.005 * total):
                    break
            else:
                if more <= 0.02 * total:
                    return params
    return _PNG_DENSE


def _tiff_params(img: np.ndarray) -> list[int]:
    """No compression for a TIFF that OpenCV's usual one (LZW) would make bigger, as it does with the fine noise
    of a 16-bit photo: that is far quicker, and a smaller file. An 8-bit one is hardly ever that noisy."""
    bands = _sample(img) if img.dtype == np.uint16 else []
    if bands and sum(_encoded_size(".tif", b, []) for b in bands) >= sum(b.nbytes for b in bands):
        return _TIFF_PLAIN
    return []


def _quick_webp(img: np.ndarray):
    """An 8-bit color picture as a lossless WebP in about half the time OpenCV takes, or None when OpenCV is to do it.
    OpenCV always looks hard for repeated patterns: 15 to 20 s of work for a 24 MP photo, which has none, so its file gets
    only 1 to 3 % bigger without. A screenshot's can get many times bigger, and is made quickly either way. So where a PNG
    needs that search (_png_params()), a WebP gets it too. Pillow makes the quick one: OpenCV has no setting for it."""
    if img.ndim != 3 or img.shape[2] not in (3, 4) or not _sample(img) or _png_params(img) is _PNG_DENSE:
        return None
    try:
        from PIL import Image, WebPImagePlugin  # noqa: F401 - the second lets save() know the type

        rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB if img.shape[2] == 3 else cv2.COLOR_BGRA2RGBA)
        out = io.BytesIO()
        Image.fromarray(rgb).save(out, "WEBP", lossless=True, quality=0, method=2)
        return out.getbuffer()
    except Exception:  # noqa: BLE001 - no Pillow, or too big a picture, which OpenCV refuses with the usual words
        return None


SIDE_MAX = {".webp": 16383, ".jpg": 65500}  # longest side these formats (and OpenCV's writer) can hold


def _float_to_16bit(img: np.ndarray) -> np.ndarray:
    """A float picture (black 0, white 1) as 16-bit: values outside are cut off, "not a number" is black. OpenCV
    writes a float PNG by rounding to whole 8-bit numbers, which left the picture black."""
    out = np.empty(img.shape, np.uint16)
    for y in range(0, len(img), 64):  # a few rows at a time: no second float copy of the whole picture
        band = np.nan_to_num(img[y:y + 64], nan=0.0, posinf=1.0, neginf=0.0)
        out[y:y + 64] = np.clip(band, 0.0, 1.0) * 65535.0 + 0.5
    return out


def save(path: str | Path, img: np.ndarray, icc: bytes | None = None,
         exif: tuple[dict, dict] | None = None) -> None:
    """Write in the format given by the file extension. `icc` is the source's color profile (icc_profile()),
    kept in a JPEG, PNG, WebP or TIFF so a wide-gamut photo (Display P3, Adobe RGB) looks the same as before;
    without it, viewers take the colors for sRGB and show them duller. `exif` is the source's camera details
    (camera_exif()), written into a JPEG, PNG or WebP as a new EXIF block of those alone."""
    ext = Path(path).suffix.lower()
    params: list[int] = []
    if ext in (".jpg", ".jpeg", ".jpe", ".jfif"):
        ext = ".jpg"
        img = to_8bit(img)
        if img.ndim == 3 and img.shape[2] == 4:
            img = cv2.cvtColor(img, cv2.COLOR_BGRA2BGR)
        # Full-resolution color (4:4:4). OpenCV's default halves it (4:2:0), which blurred color edges again
        # right after the clean-up restored them: about four times the color error at quality 97.
        params = [cv2.IMWRITE_JPEG_QUALITY, 97,
                  cv2.IMWRITE_JPEG_SAMPLING_FACTOR, cv2.IMWRITE_JPEG_SAMPLING_FACTOR_444]
    elif ext == ".webp":
        img = to_8bit(img)
        params = [cv2.IMWRITE_WEBP_QUALITY, 101]  # >100 = lossless
    elif ext == ".png":
        if img.dtype.kind == "f":  # a float TIFF saved as PNG
            img = _float_to_16bit(img)
        params = _png_params(img)
    elif ext in (".tif", ".tiff"):
        params = _tiff_params(img)
    elif ext == ".bmp":
        img = to_8bit(img)
    buf = _quick_webp(img) if ext == ".webp" else None
    try:
        ok, buf = (True, buf) if buf is not None else cv2.imencode(ext, img, params)
    except cv2.error as e:
        if e.code == cv2.Error.StsNoMem:
            raise MemoryError(TOO_BIG) from None
        ok = False
    if not ok:
        most = SIDE_MAX.get(ext)
        why = f": this file type holds at most {most} pixels a side" if most and max(img.shape[:2]) > most else ""
        raise ValueError(f"Can't encode {Path(path).name}{why}")
    if icc and icc[16:20] == b"GRAY" and img.ndim == 3 and img.shape[2] == 4 \
            and all(np.array_equal(img[:, :, 0], img[:, :, c]) for c in (1, 2)):
        icc = _gray_icc_as_rgb(icc)
    icc = icc if icc and _icc_fits(icc, img) else None
    block = _exif_block(exif, img) if exif and ext in (".jpg", ".png", ".webp") else None
    if not (icc or block):
        write_atomic(path, buf)
        return
    # Views of the encoded file with the small new parts between them: joined into new bytes, it was held about
    # four times (520 MB for a 24 MP 16-bit TIFF).
    data = memoryview(buf).cast("B")
    if ext == ".webp":
        data = _webp_extended(data, icc, block)
    elif ext in (".jpg", ".png"):
        exif_at = _exif_insert(ext, data, block) if block else None
        icc_at = _icc_insert(ext, data, icc) if icc else None
        # where both go at the same place: JPEG has EXIF before the ICC segments, PNG the iCCP chunk before eXIf
        inserts = [exif_at, icc_at] if ext == ".jpg" else [icc_at, exif_at]
        data = _splice(data, [i for i in inserts if i])
    elif ext in (".tif", ".tiff") and icc:
        data = _tiff_with_icc(data, icc)
    write_atomic(path, data)


REPLACE_TRIES = 5  # Windows refuses to replace a file a viewer or virus scanner has open, for a moment
REPLACE_WAIT = 0.15  # seconds between those tries


def write_atomic(path: str | Path, data: bytes | np.ndarray | memoryview | list) -> None:
    """Write `data` (or, for a list, its pieces one after another) to `path` so that the file is either the old one
    or the whole new one, never half of it: a crash or a full disk mid-write used to leave a cut-off picture on the
    final name, after the user had agreed to replace the good one. Written to a side file in the same folder (a
    different name for every call, as two pictures are saved at once, and no picture extension, so nothing else
    picks it up), then moved over the target in one step. The side file is removed whenever anything fails.

    A link in the output folder is written through, as it was before saving became atomic: the file it points
    to is replaced (the side file goes beside that), not the link. Only a link is resolved: resolving every
    path costs about 20 ms a file on Windows, and lstat is cheap."""
    path = Path(path)
    if os.path.islink(path):
        path = Path(os.path.realpath(path))
    # the name cut short: a picture whose name is near Windows' 255-character limit must still fit
    tmp = path.with_name(f".{path.stem[:40]}.{uuid.uuid4().hex}.part")
    try:
        with open(tmp, "xb") as f:
            for piece in data if isinstance(data, list) else (data,):
                f.write(memoryview(piece) if isinstance(piece, np.ndarray) else piece)
            f.flush()
            os.fsync(f.fileno())
        _keep_attributes(path, tmp)
        for attempt in range(REPLACE_TRIES):
            try:
                os.replace(tmp, path)
                return
            except PermissionError:
                if attempt == REPLACE_TRIES - 1:
                    raise
                time.sleep(REPLACE_WAIT)
    except BaseException:
        try:
            tmp.unlink()
        except OSError:
            pass
        raise


_KEPT_ATTRIBUTES = 0x2 | 0x4 | 0x2000  # Windows: hidden, system, not content indexed


def _keep_attributes(path: Path, tmp: Path) -> None:
    """Give the side file the replaced file's hidden/system flags (Windows) or permissions (elsewhere), which
    replacing a file by another one would otherwise drop. Nothing when there is no old file or it can't be read."""
    try:
        if sys.platform == "win32":
            import ctypes

            kernel = ctypes.WinDLL("kernel32")  # its own copy: the return type set here stays here
            kernel.GetFileAttributesW.restype = ctypes.c_uint32  # "no such file" is 0xFFFFFFFF, not -1
            kernel.GetFileAttributesW.argtypes = [ctypes.c_wchar_p]
            kernel.SetFileAttributesW.argtypes = [ctypes.c_wchar_p, ctypes.c_uint32]
            old = kernel.GetFileAttributesW(str(path))
            if old == 0xFFFFFFFF or not old & _KEPT_ATTRIBUTES:  # no old file, or nothing to keep
                return
            new = kernel.GetFileAttributesW(str(tmp))
            if new != 0xFFFFFFFF:
                kernel.SetFileAttributesW(str(tmp), new | (old & _KEPT_ATTRIBUTES))
        elif path.exists():
            shutil.copymode(path, tmp)
    except (OSError, AttributeError, ValueError):
        pass


def sweep_parts(paths) -> None:
    """Remove the stale side files write_atomic() may have left for these output paths: any in each output
    folder, and for an output that is a link, only that linked file's own in the folder it points to (that
    folder may be shared with other programs, so nothing else there is touched)."""
    folders, linked = set(), {}
    for p in map(Path, paths):
        folders.add(p.parent)
        try:
            if os.path.islink(p):
                target = Path(os.path.realpath(p))
                linked.setdefault(target.parent, set()).add(_name_key(target.stem[:40]))
        except OSError:
            pass
    for folder in folders:
        remove_stale_parts(folder)
    for folder, stems in linked.items():
        if folder not in folders:
            remove_stale_parts(folder, stems)


# write_atomic()'s side file: "." + up to 40 characters of the name + "." + 32 hex digits + ".part"
_PART_NAME = re.compile(r"\..{0,40}\.[0-9a-f]{32}\.part", re.S)
PART_MAX_AGE = 3600  # seconds; a younger one may belong to another copy of the app saving right now


def _name_key(name: str) -> str:
    """A file name as the file system compares it: Windows ignores upper and lower case."""
    return name.casefold() if sys.platform == "win32" else name


def remove_stale_parts(folder: str | Path, stems: set[str] | None = None) -> None:
    """Delete the side files write_atomic() left in `folder` (not its subfolders) when the app was killed
    mid-save. Only regular files with exactly that kind of name, over an hour old, and with `stems`, only those
    of files with these names (cut to 40 characters as write_atomic() does, and as _name_key() gives them).
    Errors are ignored."""
    try:
        old = time.time() - PART_MAX_AGE
        with os.scandir(folder) as entries:
            for e in entries:
                try:
                    if _PART_NAME.fullmatch(e.name) and (stems is None or _name_key(e.name[1:-38]) in stems) \
                            and e.is_file(follow_symlinks=False) \
                            and e.stat(follow_symlinks=False).st_mtime < old:
                        os.unlink(e.path)
                except OSError:
                    pass
    except OSError:
        pass
