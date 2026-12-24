"""Reading HEIC/HEIF and AVIF pictures (phone photos, pictures from the web) for imageio.py.

The pixels come from two libraries, imported only when such a picture is met: pillow-heif reads HEIC, Pillow itself
reads AVIF. Both read the file's header first and the pixels later, so the size is checked in between. What neither
tells (the color of an AVIF) and what is wanted before anything is opened (whether there is transparency) is read
from the file's boxes here. Both types are ISO media files: boxes of a size, a four-letter kind and content.
"""
from __future__ import annotations

import functools
import io
import math
import struct
import sys
import time
from pathlib import Path

import cv2
import numpy as np

EXTS = {".heic", ".heif", ".avif"}
_AVIF_BRANDS = {b"avif", b"avis"}
_HEIC_BRANDS = {b"heic", b"heix", b"heim", b"heis", b"hevc", b"hevx", b"hevm", b"hevs"}
_ANY_BRANDS = {b"mif1", b"msf1"}  # "some HEIF file": what is in it is said by the other brands, if at all

PILLOW_MIN = (11, 3)  # the first one that reads AVIF in every ready-made Windows package; as in requirements.txt
PILLOW_HEIF_MIN = (1, 8)  # older ones can crash on a damaged file; as in requirements.txt

# As many pixels as libavif takes. The biggest phone pictures have 200 million. The size stands in the file's header,
# where a file of a few hundred bytes can claim anything.
MAX_PIXELS = 16384 * 16384
_ROWS = 64  # rows converted at a time


class Missing(ValueError):
    """The library that reads this type is missing or too old. `why` is the sentence for the user."""

    def __init__(self, kind: str, name: str = ""):
        what, package = ("AVIF", "Pillow") if kind == ".avif" else ("HEIC", "pillow-heif")
        self.kind = kind
        self.why = (f"{what} pictures need the package {package}, which is missing or too old: close the app, then "
                    'start it with "Launch RulZ Image Preparer.bat" or press Repair in the RulZ launcher. Both install it.')
        super().__init__(f"Can't read {name}: {self.why}" if name else self.why)


class _Refused(ValueError):
    """Not opened, for a reason that can be told to the user."""


# ---- the libraries ---------------------------------------------------------------------------------------------

def _version(text: str) -> tuple[int, ...]:
    numbers = []
    for part in text.split(".")[:2]:
        digits = part[:len(part) - len(part.lstrip("0123456789"))]
        numbers.append(int(digits or 0))
    return tuple(numbers)


@functools.cache
def available(kind: str) -> bool:
    """True when pictures of this type (".heic", ".heif" or ".avif") can be read. The first call imports the library."""
    try:
        if kind == ".avif":
            import PIL
            from PIL import AvifImagePlugin

            return _version(PIL.__version__) >= PILLOW_MIN and bool(AvifImagePlugin.SUPPORTED)
        import pillow_heif

        # Its import works also when its compiled part can't be loaded; a call then raises.
        return _version(pillow_heif.__version__) >= PILLOW_HEIF_MIN and bool(pillow_heif.libheif_version())
    except Exception:  # noqa: BLE001 - not there, or broken: a DLL that can't be loaded raises all sorts
        return False


TRY_AGAIN = 24 * 3600  # seconds


def _tried_file() -> Path:
    return Path(sys.prefix) / "rulz-heif-tried"  # in the app's own .venv


def start_check() -> None:
    """For the start file: exit code 2 when a library is missing and it is time to try to install it. After a try that
    failed (no network, say) not again for a day, as each one holds the start up; sooner when the user opened such a
    picture meanwhile, which removes the mark."""
    if available(".heic") and available(".avif"):
        return
    mark = _tried_file()
    try:
        # Not from 0 on: Windows' clock goes in steps, so a file just written can look a moment newer than now
        if -5 <= time.time() - mark.stat().st_mtime < TRY_AGAIN:
            return
    except OSError:
        pass
    try:
        mark.write_bytes(b"")
    except OSError:  # a .venv that can't be written to: nothing can be installed in it either
        return
    sys.exit(2)


def _need(kind: str) -> None:
    if available(kind):
        return
    try:
        if sys.prefix != sys.base_prefix:
            _tried_file().unlink(missing_ok=True)  # the next start tries again at once
    except OSError:
        pass
    raise Missing(kind)


# ---- the file's boxes ------------------------------------------------------------------------------------------

def kind(data) -> str | None:
    """".heic" or ".avif" when the bytes (or their first few hundred) are such a file, whatever its name says."""
    head = bytes(data[:512])
    if head[4:8] != b"ftyp" or len(head) < 16:
        return None
    end = min(len(head), int.from_bytes(head[:4], "big"))
    major, others = head[8:12], {head[i:i + 4] for i in range(16, end - 3, 4)}
    for brands in ({major}, others):
        if brands & _AVIF_BRANDS:
            return ".avif"
        if brands & _HEIC_BRANDS:
            return ".heic"
    return ".heic" if major in _ANY_BRANDS or others & _ANY_BRANDS else None


def _boxes(buf, pos: int, end: int):
    """(kind, content start, content end) of each box in buf[pos:end]."""
    while pos + 8 <= end:
        size, name = struct.unpack_from(">I4s", buf, pos)
        start = pos + 8
        if size == 1:
            size = struct.unpack_from(">Q", buf, start)[0]
            start += 8
        stop = end if size == 0 else pos + size
        if stop < start or stop > end:
            raise ValueError("box outside its parent")
        yield name, start, stop
        pos = stop


def _top_box(src, wanted: bytes) -> tuple[int, bytes] | None:
    """(content start, content) of the first box `wanted` at the top level of a file (its path or bytes), or None. Of a
    file only that box is read, not the picture data."""
    if isinstance(src, (str, Path)):
        with open(src, "rb") as f:
            def read(at: int, n: int) -> bytes:
                f.seek(at)
                return f.read(n)

            return _look_for(read, f.seek(0, 2), wanted)
    return _look_for(lambda at, n: bytes(src[at:at + n]), len(src), wanted)


def _look_for(read, size: int, wanted: bytes) -> tuple[int, bytes] | None:
    pos = 0
    while pos + 8 <= size:
        head = read(pos, 16)
        length, name = struct.unpack_from(">I4s", head)
        start = pos + 8
        if length == 1 and len(head) == 16:
            length, start = struct.unpack_from(">Q", head, 8)[0], pos + 16
        stop = size if length == 0 else pos + length
        if stop < start or stop > size:
            return None
        if name == wanted:
            return start, read(start, stop - start)
        pos = stop
    return None


class _Meta:
    """What the "meta" box says about the file's items: the primary one, their properties, and which belong together."""

    def __init__(self, buf: bytes):
        self.primary: int | None = None
        self.props: dict[int, list[tuple[bytes, bytes]]] = {}  # item -> (kind, content) of its properties
        self.refs: list[tuple[bytes, int, list[int]]] = []  # (kind, from item, to items)
        owned, everything = [], []
        for name, a, b in _boxes(buf, 4, len(buf)):  # 4: version and flags
            if name == b"pitm":
                self.primary = struct.unpack_from(">I" if buf[a] else ">H", buf, a + 4)[0]
            elif name == b"iref":
                self._read_refs(buf, a, b)
            elif name == b"iprp":
                for inner, c, d in _boxes(buf, a, b):
                    if inner == b"ipco":
                        everything = [(k, buf[s:e]) for k, s, e in _boxes(buf, c, d)]
                    elif inner == b"ipma":
                        owned += self._read_owners(buf, c)
        for item, numbers in owned:
            self.props.setdefault(item, []).extend(everything[n - 1] for n in numbers if 0 < n <= len(everything))

    def _read_refs(self, buf: bytes, a: int, b: int) -> None:
        fmt, size = (">I", 4) if buf[a] else (">H", 2)
        for name, c, _d in _boxes(buf, a + 4, b):
            source, count = struct.unpack_from(fmt, buf, c)[0], struct.unpack_from(">H", buf, c + size)[0]
            at = c + size + 2
            self.refs.append((name, source, [struct.unpack_from(fmt, buf, at + size * i)[0] for i in range(count)]))

    @staticmethod
    def _read_owners(buf: bytes, at: int) -> list[tuple[int, list[int]]]:
        version, wide = buf[at], buf[at + 3] & 1
        count = struct.unpack_from(">I", buf, at + 4)[0]
        at += 8
        found = []
        for _ in range(count):
            item = struct.unpack_from(">I" if version else ">H", buf, at)[0]
            at += 4 if version else 2
            n = buf[at]
            at += 1
            if wide:  # the top bit says "must be understood", the rest is the number
                numbers = [struct.unpack_from(">H", buf, at + 2 * i)[0] & 0x7FFF for i in range(n)]
            else:
                numbers = [buf[at + i] & 0x7F for i in range(n)]
            at += n * (2 if wide else 1)
            found.append((item, numbers))
        return found


def _meta(src) -> _Meta | None:
    try:
        box = _top_box(src, b"meta")
        return _Meta(box[1]) if box else None
    except (struct.error, IndexError, ValueError):  # damaged: the library says what it makes of the file
        return None


_ALPHA_NAMES = (b"urn:mpeg:mpegB:cicp:systems:auxiliary:alpha", b"urn:mpeg:hevc:2015:auxid:1",
                b"urn:mpeg:avc:2015:auxid:1")


def has_alpha(src) -> bool:
    """True when the picture (its path or bytes) comes with transparency, read from the header alone. The picture can
    still turn out to be solid all over: decode() then leaves the channel out. A phone's depth map or HDR gain map
    is no transparency. False for a file that is not HEIC or AVIF, or can't be read."""
    try:
        if isinstance(src, (str, Path)):
            with open(src, "rb") as f:
                head = f.read(512)
        else:
            head = src
        type_ = kind(head)
        if type_ is None:
            return False
        meta = _meta(src)
        if meta is not None and meta.primary is not None:
            # a big picture is stored as a grid of tiles, and each tile can have its own transparency
            shown = {meta.primary}.union(*(to for name, a, to in meta.refs if name == b"dimg" and a == meta.primary))
            alpha = {item for item, props in meta.props.items()
                     if any(name == b"auxC" and c[4:].split(b"\0")[0] in _ALPHA_NAMES for name, c in props)}
            return any(name == b"auxl" and a in alpha and shown.intersection(to) for name, a, to in meta.refs)
        # an animated AVIF can do without items
        data = Path(src).read_bytes() if isinstance(src, (str, Path)) else src
        return type_ == ".avif" and available(".avif") and _open_avif(data).mode == "RGBA"
    except Exception:  # noqa: BLE001 - reading the picture itself tells what is wrong with it
        return False


def is_transparent(data) -> bool:
    """True when the picture really has see-through parts. Only one whose header speaks of transparency is decoded for
    it: such a channel is often solid all over, and the picture can then be a JPEG."""
    if not has_alpha(data):
        return False
    img = decode(data)
    return img.ndim == 3 and img.shape[2] == 4


# ---- color -----------------------------------------------------------------------------------------------------
# Numbers of ITU-T H.273, which an "nclx" color box holds: primaries, transfer (the brightness curve), matrix.
_PRIMARIES = {  # x, y of red, green, blue and white
    1: (0.640, 0.330, 0.300, 0.600, 0.150, 0.060, 0.3127, 0.3290),  # sRGB, BT.709
    9: (0.708, 0.292, 0.170, 0.797, 0.131, 0.046, 0.3127, 0.3290),  # BT.2020
    11: (0.680, 0.320, 0.265, 0.690, 0.150, 0.060, 0.3140, 0.3510),  # DCI-P3
    12: (0.680, 0.320, 0.265, 0.690, 0.150, 0.060, 0.3127, 0.3290),  # Display P3
}
_GAMMA = {4: 2.2, 5: 2.8, 8: 1.0}  # transfers that are far from the sRGB curve, which stands in for all others
_PQ, _HLG = 16, 18
_WHITE_NITS, _PEAK_NITS = 203.0, 1000.0  # white paper in an HDR picture, and the brightest that is told apart


def _color(src) -> tuple[bytes | None, tuple[int, int, bool] | None]:
    """(ICC profile, (primaries, transfer, black is 0)) as the file names them, None for what it doesn't."""
    boxes = []
    meta = _meta(src)
    if meta is not None and meta.primary is not None:
        # Phones store a picture as a grid of tiles and name the colors on the tiles only: all alike, so the first says it
        tiles = [n for name, a, to in meta.refs if name == b"dimg" and a == meta.primary for n in to[:1]]
        for item in (meta.primary, *tiles):
            boxes = [c for name, c in meta.props.get(item, []) if name == b"colr"]
            if boxes:
                break
    else:  # an animated AVIF without items: the box is deep inside "moov", and there is no other of that name
        moov = (_top_box(src, b"moov") or (0, b""))[1]
        at = moov.find(b"colr")
        if at >= 4:
            boxes = [moov[at + 4:at - 4 + int.from_bytes(moov[at - 4:at], "big")]]
    icc = nclx = None
    for c in boxes:
        if c[:4] in (b"prof", b"rICC") and len(c) > 4 + 128:
            icc = icc or c[4:]
        elif c[:4] == b"nclx" and len(c) >= 11:
            nclx = nclx or (*struct.unpack_from(">HH", c, 4), c[10] >= 0x80)
    return icc, nclx


def _is_hdr(nclx: tuple[int, int, bool] | None) -> bool:
    return nclx is not None and nclx[1] in (_PQ, _HLG)


def icc_profile(data) -> bytes | None:
    """The color profile that belongs to the pixels decode() gives: the file's own, or one made here when the file only
    names its colors by number and they are not sRGB's (without it, a Display P3 picture would look dull). None for
    sRGB, and for HDR, which decode() turns into sRGB."""
    icc, nclx = _color(data)
    if nclx is None or icc and not _is_hdr(nclx):
        return icc
    primaries, transfer, _full = nclx
    if _is_hdr(nclx):
        return None
    # BT.601's primaries (5, 6) count as sRGB: they are close, and written for pictures that are sRGB
    if primaries not in (9, 11, 12):
        primaries = 1
    return None if primaries == 1 and transfer not in _GAMMA else _make_icc(primaries, _GAMMA.get(transfer))


def _to_xyz(primaries: int) -> np.ndarray:
    """The matrix from linear RGB to XYZ (white has Y = 1)."""
    xy = np.array(_PRIMARIES[primaries]).reshape(4, 2)
    xyz = np.column_stack((xy[:, 0] / xy[:, 1], np.ones(4), (1 - xy.sum(axis=1)) / xy[:, 1]))
    return xyz[:3].T * np.linalg.solve(xyz[:3].T, xyz[3])


_PROFILE_NAMES = {1: "sRGB", 9: "BT.2020", 11: "DCI-P3", 12: "Display P3"}


@functools.cache
def _make_icc(primaries: int, gamma: float | None) -> bytes:
    """An ICC version 4 profile with these primaries and the sRGB curve, or a plain gamma."""
    def fixed(*values) -> bytes:
        return b"".join(struct.pack(">i", round(v * 65536)) for v in values)

    def text(s: str) -> bytes:
        return b"mluc" + struct.pack(">IIIHHII", 0, 1, 12, 0x656E, 0x5553, 2 * len(s), 28) + s.encode("utf-16-be")

    to_xyz = _to_xyz(primaries)
    bradford = np.array([[0.8951, 0.2664, -0.1614], [-0.7502, 1.7135, 0.0367], [0.0389, -0.0685, 1.0296]])
    d50 = np.array([0.9642, 1.0, 0.8249])  # the white every ICC profile is told in
    adapt = np.linalg.inv(bradford) @ np.diag((bradford @ d50) / (bradford @ to_xyz.sum(axis=1))) @ bradford
    red, green, blue = (adapt @ to_xyz).T
    if gamma is None:
        curve = b"para" + struct.pack(">IHH", 0, 3, 0) + fixed(2.4, 1 / 1.055, 0.055 / 1.055, 1 / 12.92, 0.04045)
    else:
        curve = b"para" + struct.pack(">IHH", 0, 0, 0) + fixed(gamma)
    name = _PROFILE_NAMES[primaries] + (f" gamma {gamma}" if gamma else "")
    tags = [(b"desc", text(name)), (b"cprt", text("No copyright, use freely")),
            (b"wtpt", b"XYZ \0\0\0\0" + fixed(*d50)),
            (b"chad", b"sf32\0\0\0\0" + fixed(*adapt.ravel())), (b"rXYZ", b"XYZ \0\0\0\0" + fixed(*red)),
            (b"gXYZ", b"XYZ \0\0\0\0" + fixed(*green)), (b"bXYZ", b"XYZ \0\0\0\0" + fixed(*blue)),
            (b"rTRC", curve), (b"gTRC", curve), (b"bTRC", curve)]
    at = 128 + 4 + 12 * len(tags)
    table, body, places = b"", b"", {}
    for tag, value in tags:
        if value not in places:  # the three curves are one
            places[value] = at + len(body)
            body += value + b"\0" * (-len(value) % 4)
        table += tag + struct.pack(">II", places[value], len(value))
    header = (struct.pack(">I4sI", at + len(body), b"\0\0\0\0", 0x04300000) + b"mntrRGB XYZ "
              + struct.pack(">6H", 2026, 1, 1, 0, 0, 0) + b"acsp" + bytes(28) + fixed(*d50))
    return header.ljust(128, b"\0") + struct.pack(">I", len(tags)) + table + body


class _Sdr:
    """Turns the stored values of an HDR picture (PQ or HLG, `top` the highest value) into plain 8-bit sRGB. Taken as
    they are, they look gray and flat, and 8 bits have no way to say "HDR" that other programs would understand.
    White paper (203 nits, ITU-R BT.2408) becomes white; what is brighter (lamps, the sun) is squeezed into the last
    part of the range instead of being cut off."""

    KNEE = 0.8  # of white: everything darker keeps its brightness

    def __init__(self, primaries: int, transfer: int, top: int):
        v = np.arange(top + 1) / top
        if transfer == _PQ:  # SMPTE ST 2084
            p = v ** (32 / 2523)
            light = 10000 * (np.maximum(p - 3424 / 4096, 0) / (2413 / 128 - 2392 / 128 * p)) ** (16384 / 2610)
        else:  # HLG, ITU-R BT.2100, for a screen of 1000 nits
            a, b, c = 0.17883277, 0.28466892, 0.55991073
            light = _PEAK_NITS * np.where(v <= 0.5, v * v / 3, (np.exp((v - c) / a) + b) / 12)
        self.light = (light / _WHITE_NITS).astype(np.float32)
        primaries = primaries if primaries in _PRIMARIES else 9
        to_xyz = _to_xyz(primaries)
        self.luma = to_xyz[1].astype(np.float32) if transfer == _HLG else None
        self.matrix = (np.linalg.inv(_to_xyz(1)) @ to_xyz).astype(np.float32)
        s = np.arange(65536) / 65535
        srgb = np.where(s <= 0.0031308, 12.92 * s, 1.055 * s ** (1 / 2.4) - 0.055)
        self.srgb = np.round(255 * srgb).astype(np.uint8)

    def __call__(self, bgr: np.ndarray) -> np.ndarray:
        rgb = np.take(self.light, bgr[:, :, ::-1], mode="clip")
        if self.luma is not None:  # HLG's brightness curve goes by the pixel, not by each color
            y = rgb @ self.luma * (_WHITE_NITS / _PEAK_NITS)
            rgb *= (np.maximum(y, 1e-6) ** 0.2)[:, :, None]
        rgb = np.maximum(rgb @ self.matrix.T, 0)
        high = rgb.max(axis=2, keepdims=True)
        knee, span = self.KNEE, 1 - self.KNEE
        x, most = np.maximum(high - knee, 0) / span, (_PEAK_NITS / _WHITE_NITS - knee) / span
        squeezed = knee + span * x * (1 + x / (most * most)) / (1 + x)
        rgb *= np.where(high > knee, squeezed / np.maximum(high, 1e-6), 1)  # all three alike: the hue stays
        return self.srgb[(np.minimum(rgb, 1) * 65535 + 0.5).astype(np.uint16)][:, :, ::-1]


# ---- the picture -----------------------------------------------------------------------------------------------

def _open_heic(data):
    """The primary picture of a HEIC file as pillow-heif has it, its pixels not decoded yet."""
    import pillow_heif

    # Its own way to 8 bits cuts the lower bits off, so more than 8 bits are asked for as they are stored.
    file = pillow_heif.open_heif(bytes(data), convert_hdr_to_8bit=False, hdr_to_16bit=False, bgr_mode=True,
                                 remove_stride=False)
    image = file[file.primary_index]
    # The primary one can't be read, and the first other one is not what the file shows. Alone, it is.
    if not image.info.get("primary") and len(file) > 1:
        raise ValueError("no primary picture")
    return image


def _open_avif(data, exif: bool = False):
    """An AVIF file as Pillow has it, its pixels not decoded yet. Not with Image.open(): that has a size limit of its
    own, far under this app's."""
    from PIL import AvifImagePlugin

    raw = bytes(data)
    if not exif:
        # Without its EXIF. A damaged one stops Pillow from opening the file at all, and the way the picture is turned
        # stands in the file's own boxes; Pillow puts that into the EXIF it gives.
        box = _top_box(raw, b"meta")
        if box and b"Exif" in box[1]:
            raw = raw[:box[0]] + box[1].replace(b"Exif", b"skip") + raw[box[0] + len(box[1]):]
    return AvifImagePlugin.AvifImageFile(io.BytesIO(raw))


def size(data) -> tuple[int, int]:
    """The (height, width) of the picture, upright, from the header."""
    if kind(data) == ".avif":
        _need(".avif")
        im = _open_avif(data)
        w, h = im.size
        return (w, h) if im.getexif().get(0x0112, 1) >= 5 else (h, w)
    _need(".heic")
    w, h = _open_heic(data).size
    return h, w


def exif(data) -> bytes | None:
    """The file's EXIF block (TIFF structure), or None."""
    type_ = kind(data)
    if type_ is None or not available(type_):
        return None
    image = _open_avif(data, exif=True) if type_ == ".avif" else _open_heic(data)
    block = image.info.get("exif")
    return block[6:] if block and block[:6] == b"Exif\0\0" else block


def _open_checked(data):
    """The picture as its library has it, not decoded yet, with a size that can be taken."""
    image = _open_avif(data) if kind(data) == ".avif" else _open_heic(data)
    w, h = image.size
    if w * h > MAX_PIXELS:
        raise _Refused(f"it says it has {w} x {h} pixels, which is more than this app can open")
    return image


def _embedded_thumbnail(data, image, max_side: int) -> np.ndarray | None:
    """The small copy that phones put into a HEIC file, when it has at least max_side pixels on its longer side and is
    the same picture (same shape, turn, crop and color; pillow-heif checks that). Takes no time next to the picture."""
    if not image.info.get("thumbnails") or max(image.info["thumbnails"]) < max_side:
        return None
    from pillow_heif import HeifImageFile

    w, h = image.size
    f = max_side / max(w, h)
    im = HeifImageFile(io.BytesIO(bytes(data)))
    if im.draft(None, (math.floor(w * f), math.floor(h * f))) is None or max(im.size) < max_side:
        return None
    return cv2.cvtColor(np.asarray(im), cv2.COLOR_RGB2BGR) if im.mode == "RGB" else None


def _decode_heic(image, nclx: tuple[int, int, bool] | None) -> np.ndarray:
    """pillow-heif's picture, which libheif has turned upright by the file's own boxes. EXIF says the same once more
    and is not looked at."""
    image.load()
    w, h = image.size
    mode, _, bits = image.mode.partition(";")
    channels = {"L": 1, "I": 1}.get(mode, len(mode))
    top = 2 ** int(bits or 8) - 1
    dtype = np.uint8 if top == 255 else np.dtype("<u2")
    rows = np.frombuffer(image.data, dtype).reshape(h, -1)[:, :w * channels]
    stored = rows if channels == 1 else rows.reshape(h, w, channels)
    low = 0
    if channels == 1 and nclx and not nclx[2]:  # gray comes as stored, also when it uses video's 16 to 235 for 0 to 255
        low, top = (n * (top + 1) // 256 for n in (16, 235))
    img = _to_8bit(stored, top, nclx, low)
    if mode == "BGRa":
        from .imageio import _unpremultiply  # here, as imageio imports this module

        _unpremultiply(img)
    return img


def _decode_avif(image, nclx: tuple[int, int, bool] | None) -> np.ndarray:
    """Pillow's picture (always 8 bits, rounded by libavif, with straight alpha). Its boxes that say how to turn it come
    as an EXIF orientation: Pillow leaves the turning to the caller."""
    image.load()
    w, h = image.size
    turn = image.getexif().get(0x0112, 1)
    img = np.empty((h, w) if image.mode == "L" else (h, w, len(image.mode)), np.uint8)
    for y in range(0, h, _ROWS):  # Pillow keeps 4 bytes for each pixel: a whole copy of it first would be a third one
        band = np.asarray(image.crop((0, y, w, min(h, y + _ROWS))))
        if img.ndim == 3:
            band = cv2.cvtColor(band, cv2.COLOR_RGBA2BGRA if img.shape[2] == 4 else cv2.COLOR_RGB2BGR)
        img[y:y + _ROWS] = band
    image.close()
    if _is_hdr(nclx):
        img = _to_8bit(img, 255, nclx)
    from .imageio import orient  # here, as imageio imports this module

    return np.ascontiguousarray(orient(img, turn))


def _to_8bit(stored: np.ndarray, top: int, nclx: tuple[int, int, bool] | None, low: int = 0) -> np.ndarray:
    """A new 8-bit picture from stored values of `low` (black) to `top` (white), rounded; an HDR one as sRGB."""
    sdr = _Sdr(nclx[0], nclx[1], top - low) if _is_hdr(nclx) else None
    if sdr and stored.ndim == 2:
        stored = np.repeat(stored[:, :, None], 3, axis=2)
    img = np.empty(stored.shape, np.uint8)
    for y in range(0, len(stored), _ROWS):
        band = stored[y:y + _ROWS]
        if low:
            band = np.maximum(band, low) - band.dtype.type(low)
        out = band if top - low == 255 else cv2.convertScaleAbs(band, alpha=255 / (top - low)).reshape(band.shape)
        img[y:y + _ROWS] = out
        if sdr:
            img[y:y + _ROWS, :, :3] = sdr(band[:, :, :3])
    return img


def decode(data, max_side: int | None = None) -> np.ndarray:
    """The primary picture, upright, as 8-bit gray, BGR or BGRA. Raises Missing, MemoryError, or ValueError, with a
    reason when there is one to give. max_side allows a smaller picture, as in imageio.load()."""
    type_ = kind(data) or ".heic"
    _need(type_)
    try:
        nclx = _color(data)[1]
        image = _open_checked(data)
        if type_ == ".avif":
            img = _decode_avif(image, nclx)
        else:
            small = None
            if max_side and image.mode == "BGR" and not _is_hdr(nclx):
                small = _embedded_thumbnail(data, image, max_side)
            img = _decode_heic(image, nclx) if small is None else small
    except (MemoryError, _Refused):
        raise
    except Exception as e:  # noqa: BLE001 - both libraries raise all sorts for a damaged file
        if "memory" in str(e).lower() or "allocat" in str(e).lower():
            raise MemoryError from None
        raise ValueError from None
    if img.ndim == 3 and img.shape[2] == 4 and img[:, :, 3].min() == 255:  # solid all over: no transparency
        img = np.ascontiguousarray(img[:, :, :3])
    return img
