"""One crop per match: which of SAM's matches count, their crop boxes, and the names of the numbered files.

Only numbers and names in here: no window, no PyTorch and no Qt. ai_mask.find_each() finds the matches and
batch.crop_each() writes the files.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field

import numpy as np

from .crop import CropSettings, crop_box

SAME = 0.7  # boxes that share this much of the area they cover together are one match, found twice
SAME_SHAPE = 0.5  # and their shapes this much: a person right behind another can have nearly the same box
SHAPE_SIDE = 128  # pixels of a shape's longer side: enough to tell two people apart, and one takes 2 KB at most
LIMIT = 20  # matches of one picture: a crowd would make hundreds of files

# What an earlier run can have left: a picture of any type, or its caption. Not imageio.IMAGE_EXTS, as that brings
# Qt along; the phone types are in it for apps that write them.
_LEFT_BEHIND = {".jpg", ".jpeg", ".jpe", ".jfif", ".png", ".bmp", ".webp", ".tif", ".tiff", ".heic", ".heif", ".avif",
                ".txt"}
# [0-9], as \d also takes the digits of other scripts. No leading zero: photo_04 is not a name made here.
_NUMBERED = re.compile(r"(.*)_([1-9][0-9]*)(\.[^.]+)", re.DOTALL)


@dataclass(frozen=True)
class Match:
    """One thing SAM found."""

    score: float
    box: tuple[int, int, int, int]  # tight around its own mask, half-open (x0, y0, x1, y1), in the mask's pixels
    # its mask made small (shapes_of()), the same way for every match of a picture; None when only the box is known
    shape: np.ndarray | None = field(default=None, compare=False, repr=False)


@dataclass(frozen=True)
class LeftOut:
    """How many matches distinct() left out, by reason."""

    same: int = 0  # nearly the same box and shape as a surer one
    small: int = 0
    limit: int = 0  # over the limit, less sure than those kept


def _overlap(a: tuple, b: tuple) -> float:
    """Intersection over union of two boxes."""
    w, h = min(a[2], b[2]) - max(a[0], b[0]), min(a[3], b[3]) - max(a[1], b[1])
    if w <= 0 or h <= 0:
        return 0.0
    both = w * h
    return both / ((a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - both)


def made_small(masks):
    """Masks (count, height, width) at SHAPE_SIDE or smaller. Works for NumPy and PyTorch alike."""
    step = max(1, -(-max(masks.shape[1:]) // SHAPE_SIDE))
    return masks[:, ::step, ::step]


def shapes_of(masks: np.ndarray) -> list[np.ndarray]:
    """Match.shape of each of these bool masks: small, and eight pixels to a byte, as thousands can be kept."""
    return list(np.packbits(made_small(masks).reshape(len(masks), -1), axis=1))


def _count(shape: np.ndarray) -> int:
    return int(np.count_nonzero(np.unpackbits(shape)))


def _same(a: Match, b: Match, same: float) -> bool:
    """True when both are one thing, found twice."""
    if _overlap(a.box, b.box) < same:
        return False
    if a.shape is None or b.shape is None:
        return True
    either = _count(a.shape | b.shape)  # 0: too small to show up in the shapes, so the boxes decide
    return either == 0 or _count(a.shape & b.shape) >= SAME_SHAPE * either


def _place(m: Match) -> tuple:
    """Sorts left to right by centre, ties top to bottom. The box itself settles what is still equal."""
    x0, y0, x1, y1 = m.box
    return x0 + x1, y0 + y1, m.box


def distinct(matches, same: float = SAME, limit: int = LIMIT, smallest: float = 0,
             scale: float = 1.0) -> tuple[list[Match], LeftOut]:
    """(kept, left_out): the matches that get a crop, in the order they are numbered (left to right by centre, ties
    top to bottom), and how many went for which reason. The order they come in doesn't matter.

    Boxes with a shorter side under `smallest` go first, so that none of them pushes out a bigger one. Of matches whose
    boxes nearly cover each other (intersection over union of `same` or more) and whose shapes do so too, only the
    surest stays: a small thing inside a big one shares little of the big one's area, and a person behind another
    little of their shape, so those stay. Then all but the `limit` surest go. `smallest` is in the picture's pixels, so
    pass `scale`: the picture's pixels for each of the mask's (its longer side divided by the mask's)."""
    big = [m for m in matches if min(m.box[2] - m.box[0], m.box[3] - m.box[1]) * scale >= smallest]
    alone: list[Match] = []
    for m in sorted(big, key=lambda m: (-m.score, _place(m))):  # the surest first
        if not any(_same(m, k, same) for k in alone):
            alone.append(m)
    kept = alone[:max(0, limit)]
    return sorted(kept, key=_place), LeftOut(len(big) - len(alone), len(matches) - len(big), len(alone) - len(kept))


def boxes(kept, mask_size: tuple[int, int], picture_size: tuple[int, int], crop: CropSettings) -> list:
    """Each match's crop box (x0, y0, x1, y1) in the picture's pixels, by the rules of the box around all of them:
    crop_box() of a mask that is the match's rectangle. That looks at nothing of a mask but its outermost pixels.
    Sizes are (height, width)."""
    mask = np.zeros(mask_size, bool)  # one for all
    out = []
    for m in kept:
        x0, y0, x1, y1 = m.box
        mask[y0:y1, x0:x1] = True
        out.append(crop_box(mask, crop, *picture_size))
        mask[y0:y1, x0:x1] = False
    return out


def number_names(wanted, taken, there=None) -> list[list[str]]:
    """The file names for each (stem, ext, count) of `wanted`: photo_1.jpg, photo_2.jpg... (photo_1.jpg also when it
    is the only one, none for a count of 0).

    No name without extension is used twice, nor one in `taken` (lower case): a_1.txt is the caption of a_1.jpg and of
    a_1.png alike. When any name of a picture is in use, all of its files get the next base (photo_prepared_1..., then
    photo_prepared_2_1...), so one picture's files stay together.

    `there` is {name without extension: file names} of the pictures in the folder, all lower case. Such a name may be
    used only by a file of the very same name, which then replaces the one there."""
    used, there = set(taken), there or {}

    def in_use(name: str, ext: str) -> bool:
        name = name.lower()
        return name in used or bool(there.get(name, set()) - {name + ext.lower()})

    # (stem, ext) -> the first base worth a try, so that a thousand photo.jpg don't start over
    first: dict[tuple[str, str], int] = {}
    out = []
    for stem, ext, count in wanted:
        if count < 1:
            out.append([])
            continue
        same = stem.lower(), ext.lower()
        n = first.get(same, 0)
        while in_use(f"{_base(stem, n)}_1", ext):  # so it is for every such picture still to come, whatever its count
            n += 1
        first[same] = n
        while any(in_use(f"{_base(stem, n)}_{i}", ext) for i in range(1, count + 1)):
            n += 1
        names = [f"{_base(stem, n)}_{i}" for i in range(1, count + 1)]
        used.update(name.lower() for name in names)
        out.append([name + ext for name in names])
    return out


def _base(stem: str, n: int) -> str:
    """The nth name to try, as output_paths() makes them."""
    return stem if n == 0 else f"{stem}_prepared" if n == 1 else f"{stem}_prepared_{n}"


def leftovers(names, stem: str, count: int) -> list[str]:
    """Those of the folder's file `names` that an earlier run made and this one doesn't replace: `stem` with a number
    above `count` (photo_4.jpg when this run makes 3), pictures and captions, by number. Names are compared as Windows
    does, without case. `stem` is the base the names were made with, so photo_prepared for photo_prepared_1.jpg.

    It goes by the name alone: a picture of the user's own can be called photo_4.jpg too."""
    return all_leftovers(names, {stem: count})


def all_leftovers(names, counts: dict[str, int]) -> list[str]:
    """leftovers() for many pictures, {stem: count}, in one go through the names: a list of 5,000 pictures saved into
    one folder would go through all of its files 5,000 times."""
    counts = {stem.lower(): count for stem, count in counts.items()}
    found = []
    for name in names:
        m = _NUMBERED.fullmatch(name)
        if m is None or m[3].lower() not in _LEFT_BEHIND:
            continue
        stem, number = m[1].lower(), int(m[2])
        if number > counts.get(stem, number):
            found.append((stem, number, name.lower(), name))
    return [f[-1] for f in sorted(found)]
