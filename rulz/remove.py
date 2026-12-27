"""The Remove brush: painted areas (a watermark, a date, text) are filled with what could have been there.

Uses big-LaMa - "Resolution-robust Large Mask Inpainting with Fourier Convolutions", Suvorov et al., WACV 2022
(https://github.com/advimman/lama, Apache-2.0) as an ONNX file (huggingface.co/smile-forge/big-lama-onnx, labelled
Apache-2.0, pinned to one revision). It runs with onnxruntime on the processor only: the graphics card stays free, and
an ONNX file can't run code of its own when it is loaded. onnxruntime and the 209 MB file are optional extras.

What is under the paint is never shown to the model, so what it fills in is made up from the surroundings. Every pixel
that isn't painted stays exactly as it was. Filling takes seconds, so results are kept (Patches); filled() is the
one function to call for a picture of the list.
"""
from __future__ import annotations

import contextlib
import errno
import hashlib
import json
import os
import re
import struct
import threading
import zlib
from collections import OrderedDict
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np

from . import config, imageio
from .ai_jpeg import Cancelled, has_size, package_installed, sha256_of
from .shadows import Stroke, _draw

REPO = "smile-forge/big-lama-onnx"
REVISION = "4211d2c742f0e3c1076f7e53fcea6cc374addbe8"
MODEL_URL = f"https://huggingface.co/{REPO}/resolve/{REVISION}/inpainter/inpainter.onnx"
MODEL_FILE = "big-lama.onnx"
MODEL_SIZE = 208851664
MODEL_SHA256 = "ef85edd865769c03c753b5faa066be713a46a9c80c8f77954c67c0bb3a4ba2ff"

# Goes up whenever the same picture and strokes would come out differently: what was kept before then no longer counts.
RECIPE = 1
TILE = 768  # the largest square the model gets, in pixels: 1.3 GB of memory while it works
SMALLEST = 512  # the smallest, so that it sees enough
CONTEXT = 128  # picture kept around the painted area, at least
THICK = 192  # a painted area thicker than this is filled on a smaller copy: at full size its middle comes out empty
THIN = 128  # a stretch at the end of a thick area that is longer than this, and not thick, is filled apart from it
OVERLAP = 32  # how far two pieces of a long mark reach over the cut between them, where one fades into the other
GAP = 32  # painted areas closer together than this are filled together
MAX_PAINTED = 0.6  # of the picture
# The editor keeps points inside 0..1 and its brush goes up to 0.2 of the longer side. This only keeps out numbers that
# can't be drawn: a damaged session file could have them.
POINT_RANGE = (-1.0, 2.0)
MAX_RADIUS = 0.5
# The pixels this close outside the painted area are hidden from the model too. A brush that follows a mark closely
# leaves its soft edge or its JPEG noise unpainted, and shown those, the model draws the whole mark again (measured on
# 10 pictures with 1 px of a mark left: all of it came back; with 3 px hidden 5 to 10% of it, in the first pixel).
EDGE = 3
# As the model had to guess those pixels as well, how far off it is there is known, and taken off its fill beside
# them, twice: (blur, reach into the painted area in pixels, limit in 0..1). First the tone, which is 1 to 2 levels of
# 255 off over the whole fill (it shows on a clear sky), then the detail, without which thin lines show here and there
# where the fill meets the picture. A pixel that is off by more than the limit counts for less and less: it is the
# mark's own soft edge, left by a tight brush, and not a wrong guess. (With the limit on their average only, a soft edge
# pulled the fill 5.6 levels toward the mark; now it is under 1. A limit that rises where the picture has much detail
# takes a wide soft edge for detail: 14 levels, for borders that are hardly better on the 12 test pictures.)
JOINS = ((6.0, 16.0, 4 / 255), (1.5, 2.0, 8 / 255))
# See-through pixels with less alpha than this (of 1) are hidden from the model: their color is hardly seen or not
# at all, and is often black, white or an old background. Above it the color counts for something in the picture.
SEE_THROUGH = 1 / 16

PIECES_MAX_BYTES = 64 << 20  # of finished pieces kept in memory (see _pieces)
FOLDER = "removed"  # in the app's data folder: what Patches keeps on the disk
DISK_MAX_BYTES = 500 * 10 ** 6
MEMORY_MAX_BYTES = 64 << 20

READY, NO_PACKAGE, NO_MODEL = "ready", "no_package", "no_model"

NOT_SET_UP = "The Remove brush isn't set up on this PC yet, so its painted areas can't be filled."
DAMAGED = "The Remove brush's model file is damaged. Set the brush up again to download a new one."
UNREADABLE = ("The Remove brush's model file can't be read right now. Another program, such as a virus scanner, may be "
              "using it, or Windows doesn't let this app open it. Try again in a moment.")
NO_RUNTIME = ("onnxruntime, which the Remove brush needs, can't be started. On Windows it needs the Microsoft Visual "
              "C++ Redistributable.")
TOO_LITTLE_MEMORY = ("There isn't enough free memory to fill the painted areas (it takes about 1.3 GB). Close other "
                     "programs and try again.")
TOO_MUCH_PAINTED = ("More than 60% of the picture is painted with the Remove brush. Paint less: the rest is needed to "
                    "work out what goes there.")
NOTHING_AROUND = "There is nothing visible left around the area painted with the Remove brush to fill it from."


class NotReady(RuntimeError):
    """The painted areas can't be filled now (the model isn't set up or can't run); the text says why. Never save the
    picture as it is instead: the mark would still be in it."""


def _lacks_memory(e: Exception) -> bool:
    """onnxruntime's and OpenCV's errors are of classes of their own, and too little memory comes as text in them
    ("std::bad_alloc", "bad allocation", "Failed to allocate 90739201 bytes")."""
    return isinstance(e, MemoryError) or "alloc" in str(e).lower()


@contextlib.contextmanager
def _memory_in_words():
    """Around all that works on whole pictures: too little memory anywhere is said plainly."""
    try:
        yield
    except (MemoryError, cv2.error) as e:
        if _lacks_memory(e):
            raise NotReady(TOO_LITTLE_MEMORY) from None
        raise


# ---- what is painted ----------------------------------------------------------------------------------------
@dataclass(frozen=True)
class RemoveEdit:
    """What is painted with the Remove brush: strokes as in shadows.ShadowEdit, in fractions of the upright picture.
    ValueError for numbers that can't be drawn: an edit that says something is painted and paints nothing would let
    the mark through."""

    strokes: tuple[Stroke, ...] = field(default_factory=tuple)

    def __post_init__(self):
        lo, hi = POINT_RANGE
        for s in self.strokes:
            # nan fails these too
            if not (0 < s.radius <= MAX_RADIUS and s.points
                    and all(lo <= x <= hi and lo <= y <= hi for x, y in s.points)):
                raise ValueError("A stroke of the Remove brush has numbers that can't be drawn")

    @property
    def active(self) -> bool:
        return any(not s.erase for s in self.strokes)

    def to_dict(self) -> dict:
        return {"strokes": [{"p": [list(p) for p in s.points], "r": s.radius, "e": s.erase} for s in self.strokes]}

    @classmethod
    def from_dict(cls, d: dict) -> "RemoveEdit":
        return cls(tuple(Stroke(tuple((float(x), float(y)) for x, y in s["p"]), float(s["r"]), bool(s.get("e")))
                         for s in d.get("strokes", []) if s.get("p")))


def painted_area(edit: RemoveEdit, h: int, w: int) -> np.ndarray:
    """The painted area as a bool mask of h x w. At the picture's full size these are exactly the pixels that are
    filled; a painter's preview can ask for its own size. There is no soft edge: a pixel is painted or it isn't."""
    mask = np.zeros((h, w), np.uint8)
    _draw(mask, edit.strokes)
    return mask > 127


# ---- what is filled in which order ----------------------------------------------------------------------------
_Box = tuple[slice, slice]  # rows and columns


@dataclass(frozen=True)
class _Piece:
    """What one run of the model fills."""

    core: _Box  # in the picture
    own: _Box  # the same without what it reaches over the cuts, where its fill fades out
    paint: np.ndarray  # bool, the size of core: the pixels to fill
    crop: _Box  # what the model gets to see
    scale: float  # 1, or less for a thick area


def _box(mask: np.ndarray, part: _Box = (slice(0, None), slice(0, None))) -> _Box:
    """The rows and columns of this part of the mask with anything in them (there must be something)."""
    x, y, w, h = cv2.boundingRect(mask[part].view(np.uint8))
    return _moved((slice(y, y + h), slice(x, x + w)), part[0].start, part[1].start)


def _moved(box: _Box, down: int, right: int) -> _Box:
    return slice(box[0].start + down, box[0].stop + down), slice(box[1].start + right, box[1].stop + right)


def _span(a: int, b: int, limit: int, context: int, smallest: int) -> slice:
    """a..b widened by the context, to at least the smallest size, inside 0..limit."""
    size = min(limit, max(smallest, b - a + 2 * context))
    start = min(max(0, (a + b - size) // 2), limit - size)
    return slice(start, start + size)


def _cut_place(painted: np.ndarray, step: int) -> int:
    """Where to cut a mark that is longer than a step in two: where it is thinnest, or has a gap, of all places that
    don't make more pieces than needed. painted: the number of painted pixels in each row or column along it."""
    size = len(painted)
    n = -(-size // step)
    k = n // 2
    middle = size * k // n
    room = min(k * step - middle, middle - size + (n - k) * step, step // 4)
    place = np.arange(middle - room, middle + room + 1)
    return int(place[np.lexsort((np.abs(place - middle), painted[place]))[0]])


def _plan(mask: np.ndarray, unknown: np.ndarray, hidden: np.ndarray | None = None) -> list[_Piece]:
    """The pieces an area is filled in, in order: parts that lie close together as one, long ones cut in pieces along
    their length. Each piece sees those done before it, and reaches a little over the cuts.
    mask: bool, that area; unknown: bool, all that the model can't be shown (that area and more; at least one pixel
    can); hidden: bool, the see-through part of that, or None."""
    height, width = mask.shape
    rows, cols = _box(mask)
    near = cv2.dilate(mask[rows, cols].view(np.uint8), np.ones((GAP - 2 * EDGE + 1,) * 2, np.uint8))
    count, labels, stats, _ = cv2.connectedComponentsWithStats(near, connectivity=8, ltype=cv2.CV_32S)
    del near
    # how far each pixel is from the nearest one that can be shown (the picture's edge isn't one)
    grow = EDGE + 1 if hidden is None else max(height, width)
    top, left = max(0, rows.start - grow), max(0, cols.start - grow)
    far = cv2.distanceTransform(unknown[top:rows.stop + grow, left:cols.stop + grow].view(np.uint8), cv2.DIST_L2, 5)
    limit = THICK // 2 + EDGE  # the depth from which an area is thick
    pieces = []

    def cut(group: np.ndarray, y: int, x: int, part: _Box) -> None:
        """group: bool, a group's painted pixels, at y, x in the picture; part: the rows and columns to fill."""
        part = _box(group, part)
        place = _moved(part, y, x)
        depth = np.where(group[part], far[_moved(place, -top, -left)], 0)
        if hidden is not None:  # how deep it is where nobody sees it only counts when that is all of it
            seen = np.where(hidden[place], 0, depth)
            depth = seen if seen.any() else depth
        # CONTEXT / s is always more than the deepest pixel's distance, so every piece has something to show
        s = min(1.0, THICK / (2 * max(1.0, float(depth.max()) - EDGE)))
        along = int(depth.shape[1] >= depth.shape[0])  # 0: it is cut between two rows, 1: between two columns
        size, step = depth.shape[along], int((TILE - 2 * CONTEXT) / s)
        places = []
        if s < 1:
            thick = np.flatnonzero(depth.max(axis=1 - along) > limit)
            places = [int(p) for p in (thick[0] - limit, thick[-1] + limit) if THIN < p < size - THIN]
        if not places and size > step:
            places = [_cut_place(np.count_nonzero(depth, axis=1 - along), step)]
        if places:
            for a, b in zip([0, *places], [*places, size]):
                piece = list(part)
                piece[along] = slice(part[along].start + a, part[along].start + b)
                if group[tuple(piece)].any():
                    cut(group, y, x, tuple(piece))
            return
        crop = tuple(_span(p.start, p.stop, most, int(CONTEXT / s), int(SMALLEST / s))
                     for p, most in zip(place, (height, width)))
        more = int(OVERLAP / s)
        wider = _box(group, tuple(slice(max(0, p.start - more), p.stop + more) for p in part))
        pieces.append(_Piece(_moved(wider, y, x), place, group[wider].copy(), crop, s))

    for i in range(1, count):
        x, y, w, h = (int(v) for v in stats[i, :4])
        group = mask[rows, cols][y:y + h, x:x + w] & (labels[y:y + h, x:x + w] == i)
        first = len(pieces)
        cut(group, rows.start + y, cols.start + x, (slice(0, h), slice(0, w)))
        pieces[first:] = sorted(pieces[first:], key=lambda p: p.scale)  # the coarse ones first: the finer go over them
    return pieces


# ---- filling ------------------------------------------------------------------------------------------------
def _white(dtype: np.dtype) -> float:
    return 1.0 if dtype.kind == "f" else float(np.iinfo(dtype).max)


def _white_seen(crop: np.ndarray, unknown: np.ndarray) -> float:
    """What the model is to take for white in this part of the picture. Mostly white itself, but 10 or 12 bits kept in a
    16-bit file would be next to black, for which it draws a pattern, and in a float picture lights can be brighter
    than 1 (up to 4 times counts, or the rest gets too dark)."""
    white = _white(crop.dtype)
    if crop.dtype == np.uint8:
        return white
    most = float(np.fmax.reduce(crop, axis=None, initial=0, where=~unknown[..., None]))  # nan doesn't count
    if crop.dtype.kind == "f":
        return min(max(most, 1.0), 4.0)
    return next((bits for bits in (1023.0, 4095.0) if most <= bits), white)


def _rgb(pixels: np.ndarray, white: float) -> np.ndarray:
    """BGR or gray pixels of any depth as the model takes them: float32 RGB in 0..1."""
    rgb = cv2.cvtColor(pixels.astype(np.float32),
                       cv2.COLOR_GRAY2RGB if pixels.shape[2] == 1 else cv2.COLOR_BGR2RGB)
    if pixels.dtype.kind == "f":
        np.nan_to_num(rgb, copy=False)
    rgb *= np.float32(1.0 / white)
    return np.clip(rgb, 0.0, 1.0, out=rgb)


def _enlarged(small: np.ndarray, size: tuple[int, int], part: _Box) -> np.ndarray:
    """Rows and columns `part` of `small` enlarged to size (height, width), without making the rest of it."""
    fy, fx = small.shape[0] / size[0], small.shape[1] / size[1]
    top, left = part[0].start, part[1].start
    back = np.array([[fx, 0, (left + 0.5) * fx - 0.5], [0, fy, (top + 0.5) * fy - 0.5]], np.float64)
    return cv2.warpAffine(small, back, (part[1].stop - left, part[0].stop - top),
                          flags=cv2.INTER_CUBIC | cv2.WARP_INVERSE_MAP, borderMode=cv2.BORDER_REPLICATE)


def _joined(got: np.ndarray, true: np.ndarray, rim: np.ndarray, paint: np.ndarray) -> np.ndarray:
    """The model's fill, moved beside the rim by what it was off there (see JOINS), written over `got`.
    rim: bool, pixels that the model had to guess but `true` has."""
    deep = cv2.distanceTransform(paint.view(np.uint8), cv2.DIST_L2, 5) - 1.0
    for blur, reach, limit in JOINS:
        off = true - got
        square = np.einsum("ijk,ijk->ij", off, off) / 3
        limit **= 2  # as what it is compared with
        trust = np.where(rim, (1 + square / limit) ** -2, 0).astype(np.float32)
        off = cv2.GaussianBlur(off * trust[..., None], (0, 0), blur)
        off /= cv2.GaussianBlur(trust, (0, 0), blur)[..., None] + 1e-4  # so it fades out where there is none to trust
        # on the rim itself in full, for the second round
        share = np.exp(np.minimum(-deep / reach, 0)) / (1 + np.einsum("ijk,ijk->ij", off, off) / 3 / limit)
        got += off * share[..., None]
    return got


def _fill_piece(model, color: np.ndarray, true: np.ndarray, piece: _Piece, unknown: np.ndarray, rim: np.ndarray,
                gray: bool) -> np.ndarray:
    """The new pixels of the piece's core, in the picture's own type (only the painted ones count).
    color: the picture so far, true: the picture as it came, h x w x 1 or 3; unknown: bool, what isn't known yet, and
    rim: bool, what has to be guessed though it isn't painted, both in the piece's crop."""
    crop = color[piece.crop]
    h, w = crop.shape[:2]
    top, left = piece.crop[0].start, piece.crop[1].start
    within = _moved(piece.core, -top, -left)
    # the core and a little around it, in the crop: what joining needs
    margin = EDGE + 4 * int(np.ceil(JOINS[0][0]))
    part = tuple(slice(max(0, p.start - margin), min(n, p.stop + margin)) for p, n in zip(within, (h, w)))
    inner = _moved(within, -part[0].start, -part[1].start)
    unknown = unknown.copy()
    done = piece.paint & ~unknown[within]  # filled by a piece before, across the cut
    unknown[within] |= piece.paint
    white = _white_seen(crop, unknown)
    if piece.scale < 1:
        size = max(64, round(w * piece.scale)), max(64, round(h * piece.scale))
        small = cv2.resize(crop, size, interpolation=cv2.INTER_AREA).reshape(size[1], size[0], -1)
        hole = cv2.resize(unknown.view(np.uint8) * 255, size, interpolation=cv2.INTER_AREA) > 0
        if hole.all():  # the little that can be shown is lost in the smaller copy
            raise ValueError(NOTHING_AROUND)
        got = _enlarged(model(_rgb(small, white), hole), (h, w), part)
    else:
        got = model(_rgb(crop, white), unknown)[part]
    paint = np.zeros(got.shape[:2], bool)
    paint[inner] = piece.paint & ~rim[within]
    got = _joined(np.array(got, np.float32), _rgb(true[piece.crop][part], white), (rim & unknown)[part], paint)[inner]
    if gray:
        got = got.mean(axis=2, keepdims=True).repeat(color.shape[2], axis=2)
    else:
        got = got[:, :, ::-1]
    got = np.clip(got, 0.0, 1.0)
    if done.any():  # from what the other piece filled over to this one's
        y, x = (np.maximum(np.maximum(own.start - at, at - own.stop + 1), 0) * piece.scale / OVERLAP
                for own, at in zip(piece.own, (np.arange(c.start, c.stop) for c in piece.core)))
        share = np.where(done, np.maximum(1 - y[:, None] - x, 0), 1).astype(np.float32)[..., None]
        old = crop[within].astype(np.float32) / np.float32(white)
        got = got * share + old * (1 - share)
    got = got * np.float32(white)
    if color.dtype.kind != "f":
        got = np.rint(got)
    return got.astype(color.dtype)


# A piece whose surroundings are the same as last time isn't worked out again: with 12 marks to paint over, the 12th
# stroke would otherwise wait for the 11 before it too. Used with _lock held and emptied with the model.
_pieces: OrderedDict = OrderedDict()  # digest of all that goes into a piece -> its pixels


def _piece_key(model, color, true, piece: _Piece, unknown, rim, gray: bool) -> tuple:
    h = hashlib.sha256(repr((color.dtype.str, piece.core, piece.own, piece.crop, piece.scale, gray)).encode())
    for a in (color[piece.crop], true[piece.crop], unknown, rim, piece.paint):
        h.update(np.ascontiguousarray(a))
    return model, h.digest()


def _colors(img: np.ndarray) -> np.ndarray:
    """The picture without its alpha, always with a channel axis: a view, so what is written goes into the picture."""
    return img[:, :, None] if img.ndim == 2 else img[:, :, :3]


def _is_gray(color: np.ndarray, known: np.ndarray) -> bool:
    """True when no pixel that is known has any color: the fill then mustn't bring a tint into the picture."""
    if color.shape[2] == 1:
        return True
    for y in range(0, len(color), 256):  # a few rows at a time: most pictures are done after the first
        b, g, r = (color[y:y + 256, :, c] for c in range(3))
        if (((b != g) | (g != r)) & known[y:y + 256]).any():
            return False
    return True


@_memory_in_words()
def _fill(img: np.ndarray, edit: RemoveEdit, cancel=None, progress=None, alpha: bool = True):
    """(filled picture, its pieces' (core, paint)); the picture itself and nothing when nothing is painted.
    alpha: whether a fourth channel is transparency."""
    height, width = img.shape[:2]
    mask = painted_area(edit, height, width)
    painted = cv2.countNonZero(mask.view(np.uint8))
    if not painted:
        return img, []
    if painted > MAX_PAINTED * mask.size:
        raise ValueError(TOO_MUCH_PAINTED)
    hidden = None
    if alpha and img.ndim == 3 and img.shape[2] == 4:
        hidden = ~(img[:, :, 3] >= SEE_THROUGH * _white(img.dtype))  # ~ and >=: also where alpha isn't a number
        hidden = hidden if hidden.any() else None
    # what the model isn't shown: what is painted and not filled yet, the rim beside it and see-through pixels
    disc = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * EDGE + 1, 2 * EDGE + 1))
    unknown = cv2.dilate(mask.view(np.uint8), disc).view(bool)
    rim = unknown & ~mask
    if hidden is not None:
        unknown |= hidden
        rim &= ~hidden
    if unknown.all():
        raise ValueError(NOTHING_AROUND)
    # The rim is filled as well, for the pieces that come after: a gap left between what is filled and the picture gets
    # a dark line from the model, which it then goes on with. In the end the rim is put back as it was.
    mask |= rim
    pieces = _plan(mask, unknown, hidden)
    del mask
    true = _colors(img)
    gray = _is_gray(true, ~unknown)
    out = img.copy()
    color = _colors(out)
    if progress is not None:
        progress(0, len(pieces))
    _take_lock(cancel)
    try:
        for i, piece in enumerate(pieces):
            if cancel is not None and cancel():
                raise Cancelled()
            model = _load()
            around, edge = unknown[piece.crop], rim[piece.crop]
            key = _piece_key(model, color, true, piece, around, edge, gray)
            new = _pieces.pop(key, None)
            if new is None:
                new = _fill_piece(model, color, true, piece, around, edge, gray)
            _pieces[key] = new  # the last used at the end
            size = sum(a.nbytes for a in _pieces.values())
            while size > PIECES_MAX_BYTES and len(_pieces) > 1:
                size -= _pieces.popitem(last=False)[1].nbytes
            np.copyto(color[piece.core], new, where=piece.paint[..., None])
            unknown[piece.core] &= ~piece.paint if hidden is None else ~piece.paint | hidden[piece.core]
            if progress is not None:
                progress(i + 1, len(pieces))
    finally:
        _give_lock()
    np.copyto(color, true, where=rim[..., None])
    return out, [(p.core, p.paint & ~rim[p.core]) for p in pieces]


def fill(img: np.ndarray, edit: RemoveEdit, cancel=None, progress=None) -> np.ndarray:
    """A new picture with the painted areas filled; `img` (as imageio.decode gives it) is never changed, and comes
    back itself when nothing is painted. Every pixel outside the painted area, and the alpha of all of them, is the
    same in both.
    cancel: a callable that returns True once Cancel was pressed, or None; checked before each run of the model (2 to
    6 seconds each), then ai_jpeg.Cancelled is raised. progress: called with (runs done, runs in all).
    ValueError when too much is painted, NotReady when the model can't be used."""
    return _fill(img, edit, cancel, progress)[0]


# ---- the model ------------------------------------------------------------------------------------------------
def model_path() -> Path:
    return config.models_dir() / MODEL_FILE


def runtime_installed() -> bool:
    return package_installed("onnxruntime")


_damaged = None  # _stamp() of a model file with the wrong bytes: it counts as not there, even if it can't be deleted


def _stamp(path: Path) -> tuple | None:
    try:
        st = path.stat()
    except OSError:
        return None
    return path, st.st_size, st.st_mtime_ns


def model_ok(path: Path | None = None) -> bool:
    path = path or model_path()
    return has_size(path, MODEL_SIZE) and (_damaged is None or _stamp(path) != _damaged)


def verify_download(path: Path) -> bool:
    return model_ok(path) and sha256_of(path) == MODEL_SHA256


def downloads() -> list:
    """What still has to be downloaded, as ui.ai_setup's downloader takes it: (address, where it goes, size, check).
    That one shows progress, can be cancelled, goes on where it stopped, and moves a file into place only when the
    check says it is the right one."""
    return [] if model_ok() else [(MODEL_URL, model_path(), MODEL_SIZE, verify_download)]


def status() -> str:
    if not runtime_installed():
        return NO_PACKAGE
    if not model_ok():
        return NO_MODEL
    return READY


def ready() -> bool:
    """Whether the brush is set up. Cheap: it looks for the package and at the file's size; the file's checksum is
    looked at when the model is loaded."""
    return status() == READY


def thread_count() -> int:
    """Half the processor's cores, at least 1 and at most 4. The number doesn't change the result (tested with 1
    and 2)."""
    return max(1, min(4, (os.cpu_count() or 1) // 2))


def _in_words(call, *args, **more):
    """Call into onnxruntime, with what goes wrong there said plainly."""
    try:
        return call(*args, **more)
    except Exception as e:  # noqa: BLE001 - see _lacks_memory
        if _lacks_memory(e):
            raise NotReady(TOO_LITTLE_MEMORY) from None
        raise NotReady(f"The Remove brush's model could not run: {(str(e) or type(e).__name__).splitlines()[0]}") from e


class _Lama:
    """The network. Called with float32 RGB (h x w x 3, 0..1) and a bool mask of what it is to fill in, it gives the
    picture back with that filled in. What the picture has under the mask makes no difference."""

    def __init__(self, path: Path):
        import onnxruntime as ort

        ort.disable_telemetry_events()
        options = ort.SessionOptions()
        options.intra_op_num_threads = thread_count()
        options.inter_op_num_threads = 1
        options.enable_cpu_mem_arena = False  # memory goes back after each run, and a quarter less at the most
        options.log_severity_level = 3  # errors only: there is no console to read warnings in
        self._session = _in_words(ort.InferenceSession, str(path), options, providers=["CPUExecutionProvider"])

    def __call__(self, rgb: np.ndarray, hole: np.ndarray) -> np.ndarray:
        h, w = hole.shape
        down, right = max(64, -(-h // 8) * 8) - h, max(64, -(-w // 8) * 8) - w  # it takes multiples of 8
        if down or right:
            rgb = np.pad(rgb, ((0, down), (0, right), (0, 0)), mode="symmetric")
            hole = np.pad(hole, ((0, down), (0, right)), mode="symmetric")
        out = _in_words(self._session.run, None, {"rgb": np.ascontiguousarray(rgb.transpose(2, 0, 1))[None],
                                                  "mask": hole.astype(np.float32)[None, None]})[0]
        return out[0].transpose(1, 2, 0)[:h, :w]


_model = None
_lock = threading.Lock()  # held while a picture is filled: one at a time, or the memory is needed twice
_release_pending = False


def _load():
    """The model, loaded when it isn't in memory yet (call with _lock held)."""
    global _model, _damaged
    if _model is None:
        if not ready():
            raise NotReady(NOT_SET_UP)
        path = model_path()
        # Its size alone was looked at until here. This takes about as long as the loading does (0.2 to 0.7 s), and what
        # is kept (Patches) says which model it is from.
        stamp = _stamp(path)
        try:
            right = sha256_of(path) == MODEL_SHA256
        except OSError:
            raise NotReady(UNREADABLE) from None
        if not right:
            _damaged = stamp  # so that the setup is offered again
            with contextlib.suppress(OSError):
                path.unlink()
            raise NotReady(DAMAGED)
        try:
            _model = _Lama(path)
        except ImportError:
            raise NotReady(NO_RUNTIME) from None
    return _model


def _drop() -> None:
    """Forget the model (call with _lock held)."""
    global _model, _release_pending
    _model, _release_pending = None, False
    _pieces.clear()


def release() -> None:
    """Unload the model to free its memory; the next use loads it again. Never waits: while a picture is being
    filled, the model is dropped as soon as that finishes."""
    global _release_pending
    _release_pending = True  # first: whoever holds the lock looks at it after letting go
    if _lock.acquire(blocking=False):
        try:
            _drop()
        finally:
            _lock.release()


def _take_lock(cancel) -> None:
    """Wait for the picture that is being filled now, but not once Cancel was pressed: that can be minutes."""
    while not _lock.acquire(timeout=0.1):
        if cancel is not None and cancel():
            raise Cancelled()


def _give_lock() -> None:
    _lock.release()
    if _release_pending:
        release()


# ---- keeping what was filled ----------------------------------------------------------------------------------
_MAGIC = b"RulZ removed 1\r\n"  # goes up when the layout below changes
_FILE_NAME = re.compile(r"[0-9a-f]{64}\.patch")


def patch_key(data: np.ndarray, img: np.ndarray, edit: RemoveEdit) -> str:
    """The name under which the filled pixels of this picture and these strokes are kept. data: the file's bytes
    (imageio.read), img: the picture decoded from them. Its size and type count too: a thumbnail decoded small from
    the same bytes gets pixels of its own."""
    strokes = [[[[float(x), float(y)] for x, y in s.points], float(s.radius), bool(s.erase)] for s in edit.strokes]
    about = [hashlib.sha256(data).hexdigest(), img.shape, img.dtype.str, strokes, MODEL_SHA256, RECIPE]
    if imageio.cmyk_profile(data) is not None:
        about.append("profile")  # not what was filled when such pictures were still decoded without their profile
    return hashlib.sha256(json.dumps(about).encode()).hexdigest()


def _packed(key: str, img: np.ndarray, parts) -> bytes:
    """The painted pixels of a filled picture as the bytes of a file: a checksum, the key, the picture's type, and for
    each part its place, which of its pixels are painted, and those pixels as a PNG, which loses nothing."""
    color, heads, blobs = _colors(img), [], []
    for core, paint in parts:
        pixels = np.where(paint[..., None], color[core], np.zeros(1, color.dtype))
        if pixels.dtype.kind == "f":  # a PNG has whole numbers only: the same bits, taken as those
            pixels = pixels.astype(np.float32).view(np.uint16).reshape(len(pixels), -1)
        ok, png = cv2.imencode(".png", pixels)
        if not ok:
            raise ValueError("Can't pack the filled pixels")
        bits = zlib.compress(np.packbits(paint).tobytes(), 1)
        heads.append([core[0].start, core[1].start, *paint.shape, len(bits), len(png)])
        blobs += [bits, png.tobytes()]
    head = json.dumps({"type": color.dtype.str, "channels": color.shape[2], "parts": heads}).encode()
    body = b"".join([bytes.fromhex(key), struct.pack("<I", len(head)), head, *blobs])
    return _MAGIC + hashlib.sha256(body).digest() + body


def _whole(key: str, packed: bytes) -> bool:
    """Whether these are the bytes _packed() made for this key, every one of them."""
    start = len(_MAGIC) + 32
    return (packed.startswith(_MAGIC) and packed[start:start + 32] == bytes.fromhex(key)
            and hashlib.sha256(memoryview(packed)[start:]).digest() == packed[len(_MAGIC):start])


def _pasted(img: np.ndarray, packed: bytes) -> np.ndarray:
    """A copy of the picture with the kept pixels in it. The bytes must be _whole() and for this very picture."""
    out = img.copy()
    color = _colors(out)
    at = len(_MAGIC) + 64
    size, = struct.unpack_from("<I", packed, at)
    head = json.loads(packed[at + 4:at + 4 + size])
    at += 4 + size
    dtype, channels = np.dtype(head["type"]), head["channels"]
    for y, x, h, w, bits, png in head["parts"]:
        paint = np.unpackbits(np.frombuffer(zlib.decompress(packed[at:at + bits]), np.uint8), count=h * w)
        pixels = cv2.imdecode(np.frombuffer(packed, np.uint8, png, at + bits), cv2.IMREAD_UNCHANGED)
        at += bits + png
        if dtype.kind == "f":
            pixels = np.ascontiguousarray(pixels).view(np.float32).astype(dtype)
        np.copyto(color[y:y + h, x:x + w], pixels.reshape(h, w, channels), where=paint.reshape(h, w, 1).view(bool))
    return out


class Patches:
    """The filled pixels of pictures done before, in memory and in a folder of the app's data folder. They only save
    time: the strokes are in the session file, so the folder can be deleted at any time, and a file that is missing,
    damaged or not ours is worked out again. Any number of threads and windows can use it at once: a file is written
    in one step under a name that says all that went into it, so two of them write the same one."""

    def __init__(self, folder: Path | None = None, disk_max: int = DISK_MAX_BYTES,
                 memory_max: int = MEMORY_MAX_BYTES):
        """folder: None for the app's own, which is looked up each time it's used."""
        self._folder, self._disk_max, self._memory_max = folder, disk_max, memory_max
        self._memory: OrderedDict[str, bytes] = OrderedDict()  # the last used at the end
        self._lock = threading.Lock()
        self._swept = False

    @property
    def folder(self) -> Path:
        return self._folder or config.data_path() / FOLDER

    def get(self, key: str) -> bytes | None:
        """What is kept under this key, checked, or None. Never raises for the disk's sake."""
        path = self.folder / f"{key}.patch"
        with self._lock:
            packed = self._memory.get(key)
        if packed is None:
            try:
                if path.stat().st_size > self._disk_max:  # not one of ours, and not to be read into memory
                    return None
                packed = path.read_bytes()
            except OSError:
                return None
            if not _whole(key, packed):
                return None  # what is worked out now is written over it
        self._remember(key, packed)
        with contextlib.suppress(OSError):
            os.utime(path)  # used now: the oldest go first
        return packed

    def put(self, key: str, packed: bytes) -> None:
        """Keep this. Never raises for the disk's sake: when there is no room even without the oldest, or the folder
        can't be made, it's kept in memory only."""
        self._remember(key, packed)
        if len(packed) > self._disk_max:
            return
        try:
            self.folder.mkdir(parents=True, exist_ok=True)
            try:
                imageio.write_atomic(self.folder / f"{key}.patch", packed)
            except OSError as e:
                if e.errno != errno.ENOSPC:
                    raise
                self._sweep(key, 2 * len(packed))  # the disk is full: a little more than needed, or it soon is again
                imageio.write_atomic(self.folder / f"{key}.patch", packed)
        except OSError:
            return
        self._sweep(key)

    def _remember(self, key: str, packed: bytes) -> None:
        with self._lock:
            self._memory[key] = packed
            self._memory.move_to_end(key)
            size = sum(map(len, self._memory.values()))
            while size > self._memory_max and len(self._memory) > 1:
                size -= len(self._memory.popitem(last=False)[1])

    def _sweep(self, newest: str, room: int = 0) -> None:
        """Delete the files used longest ago until the rest fits, and at least this many bytes of them. Only files with
        our kind of name are looked at."""
        if not self._swept:  # what a run that was killed while writing left behind
            self._swept = True
            imageio.remove_stale_parts(self.folder)
        files = []
        try:
            with os.scandir(self.folder) as entries:
                for e in entries:
                    if _FILE_NAME.fullmatch(e.name) and e.is_file(follow_symlinks=False):
                        st = e.stat(follow_symlinks=False)
                        files.append((e.name == f"{newest}.patch", st.st_mtime_ns, st.st_size, e.path))
        except OSError:  # deleted by another window meanwhile: it is looked at again after the next one
            pass
        size = sum(f[2] for f in files)
        most = min(self._disk_max, size - room)
        for _, _, bytes_, path in sorted(files):
            if size <= most:
                break
            try:
                os.unlink(path)
            except FileNotFoundError:
                pass  # another window was first
            except OSError:
                continue  # being read right now (Windows)
            size -= bytes_


patches = Patches()


class _Job:
    """A picture being filled now, for others who want the same one."""

    def __init__(self):
        self.over = threading.Event()
        self.packed: bytes | None = None  # the result; None when it was cancelled or went wrong
        self.progress: tuple[int, int] | None = None


_jobs: dict[str, _Job] = {}
_jobs_lock = threading.Lock()


@_memory_in_words()
def filled(data: np.ndarray, img: np.ndarray, edit: RemoveEdit | None, cancel=None, progress=None,
           store: Patches | None = None) -> np.ndarray:
    """fill(), but what was filled before is taken from the store, for which the model isn't needed, and what is
    filled now is kept there. Everything that shows, saves or crops a picture of the list calls this first.
    data: the file's bytes (imageio.read); img: the picture decoded from them, in full size. It comes back itself when
    nothing is painted (also with no edit at all), else a new picture; it is never changed.
    Two callers who want the same picture at once: one fills it, the other waits and gets the same. When the first is
    cancelled, the other takes over.
    Raises what fill() raises. NotReady must stop a save: never write the unfilled picture instead."""
    if edit is None or not edit.active:
        return img
    store = patches if store is None else store
    key = patch_key(data, img, edit)
    alpha = not imageio.has_plain_extra(data)  # a mask saved with a TIFF hides nothing
    unreadable = None  # what is kept, whole, and yet not to be read, as some other program made it: written over
    while True:
        packed = store.get(key)
        if packed is not None and packed != unreadable:
            try:
                return _pasted(img, packed)
            except Exception as e:  # noqa: BLE001 - see above
                if _lacks_memory(e):
                    raise
                unreadable = packed
        with _jobs_lock:
            job = _jobs.get(key)
            mine = job is None
            if mine:
                job = _jobs[key] = _Job()
        if not mine:
            packed = _wait(job, cancel, progress)
            if packed is not None:
                return _pasted(img, packed)
            continue
        try:
            packed = store.get(key)
            if packed is None or packed == unreadable:  # else the one before finished since it was looked for
                return _fill_and_keep(img, edit, cancel, progress, alpha, store, key, job)
        finally:
            with _jobs_lock:
                del _jobs[key]
            job.over.set()


def _fill_and_keep(img, edit, cancel, progress, alpha: bool, store, key: str, job: _Job) -> np.ndarray:
    def tell(done, total):
        job.progress = done, total
        if progress is not None:
            progress(done, total)

    out, parts = _fill(img, edit, cancel, tell, alpha)
    if parts:
        job.packed = _packed(key, out, parts)
        store.put(key, job.packed)
    return out


def _wait(job: _Job, cancel, progress) -> bytes | None:
    """Wait for what somebody else is filling."""
    told = None
    while not job.over.wait(0.1):
        if cancel is not None and cancel():
            raise Cancelled()
        if progress is not None and job.progress != told:
            told = job.progress
            progress(*told)
    return job.packed
