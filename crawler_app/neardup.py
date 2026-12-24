"""Near-duplicate filter: a 64-bit difference hash (dHash) per image, compared within one run.

Near-duplicates here are resized or re-compressed copies of the same picture (a thumbnail and its full-size
original, the same photo served as JPEG and WebP). Crops and edits are not promised to be caught.

Two images are near-duplicates when their hashes differ in at most `max_distance` bits (Strict 4, Loose 8)
AND their aspect ratios differ by at most 2%. A hash with fewer than 8 or more than 56 bits set (a nearly
flat picture: a plain background, a blank frame) says little about the picture, so such images are never
grouped.

The index is used from the event loop only: `check` (lookup + insert) runs with no await in between, so two
copies arriving at once cannot both pass as new. The hash itself is computed before, in a worker thread
(`fingerprint`).
"""

from __future__ import annotations

import asyncio
import io
import itertools
from dataclasses import dataclass, field

from PIL import Image, ImageOps

MAX_DISTANCE = {"strict": 4, "loose": 8}
ASPECT_TOLERANCE = 0.02  # aspect ratios differing by more than 2% are different pictures
MIN_BITS, MAX_BITS = 8, 56  # outside this the hash is near-flat: treated as unique
MAX_FINGERPRINT_PIXELS = 100_000_000  # bigger images are not fingerprinted (treated as unique)


@dataclass(frozen=True)
class Fingerprint:
    hash: int  # 64-bit dHash
    width: int  # after EXIF rotation
    height: int

    def to_json(self) -> dict:
        """Kept on a saved match (matches.json "dhash"), so copies are compared pairwise when saving."""
        return {"hash": f"{self.hash:016x}", "width": self.width, "height": self.height}

    @classmethod
    def from_json(cls, d: object) -> Fingerprint | None:
        try:
            return cls(int(d["hash"], 16), int(d["width"]), int(d["height"]))  # type: ignore[index]
        except (TypeError, KeyError, ValueError):
            return None

    @property
    def aspect(self) -> float:
        return self.width / self.height

    @property
    def area(self) -> int:
        return self.width * self.height


def dhash(img: Image.Image) -> int:
    """64-bit difference hash: grayscale, 9x8, one bit per horizontal neighbour pair (left brighter)."""
    small = img.convert("L").resize((9, 8), Image.Resampling.LANCZOS)
    px = small.tobytes()  # one byte per pixel, row by row
    bits = 0
    for row in range(8):
        for col in range(8):
            left, right = px[row * 9 + col], px[row * 9 + col + 1]
            bits = (bits << 1) | (left > right)
    return bits


def fingerprint(data: bytes) -> Fingerprint | None:
    """The image's fingerprint, or None when it can't be made or says nothing (near-flat): such an image
    is treated as unique. Blocking (decodes the image): call it in a worker thread. Raises nothing but MemoryError:
    that says nothing about the image, so nobody may keep it as an answer (library.fill_prints)."""
    try:
        with Image.open(io.BytesIO(data)) as im:
            w, h = im.size
            if w * h > MAX_FINGERPRINT_PIXELS:
                return None
            im.seek(0)  # first frame of an animation
            # draft(): JPEGs are decoded at a reduced scale, which is all a 9x8 hash needs; other formats
            # are decoded whole (the caller holds the image's share of the in-flight byte budget meanwhile)
            im.draft(None, (max(64, w // 8), max(64, h // 8)))
            im.load()
            stored = im.size
            ImageOps.exif_transpose(im, in_place=True)  # in place: the default returns a full copy
            if im.size != stored:  # rotated by 90 or 270 degrees
                w, h = h, w
            value = dhash(im)
    except MemoryError:
        raise
    except Exception:  # noqa: BLE001 - any decode problem: unique, never an error
        return None
    if not w or not h:
        return None
    if not MIN_BITS <= value.bit_count() <= MAX_BITS:
        return None
    return Fingerprint(value, w, h)


def distance(a: int, b: int) -> int:
    return (a ^ b).bit_count()


def similar_aspect(a: float, b: float) -> bool:
    return abs(a - b) <= ASPECT_TOLERANCE * max(a, b)


def near(a: Fingerprint, b: Fingerprint, max_distance: int) -> bool:
    """Near-duplicates: at most max_distance bits apart AND aspect ratios within 2%."""
    return distance(a.hash, b.hash) <= max_distance and similar_aspect(a.aspect, b.aspect)


@dataclass
class _Item:
    fp: Fingerprint
    group: int
    state: str  # "pending" (being judged) or "judged"
    done: asyncio.Event = field(default_factory=asyncio.Event)  # set once judged, or once it failed


class NearDupIndex:
    """The fingerprints of one run's images. Event-loop only (no locking)."""

    def __init__(self, mode: str):
        self.max_distance = MAX_DISTANCE.get(mode, 0)
        self.enabled = mode in MAX_DISTANCE
        self._items: dict[str, _Item] = {}  # sha256 -> item
        self._hashes: dict[str, int] = {}  # sha256 -> its hash, in the same order: what every lookup goes through
        self._groups = itertools.count(1)

    def check(self, key: str, fp: Fingerprint | None) -> tuple[str, int | None, asyncio.Event | None]:
        """(action, group, wait_for). Lookup and insert in one step (no await inside):
        - "skip": a near-duplicate at least as large was judged already;
        - "wait": one at least as large is still being judged: wait for `wait_for`, then check again (if
          it fails it leaves the index, and this copy is judged instead);
        - "new": added (pending), with the group of its nearest smaller near-duplicate or a new group;
          group is None when it has no usable fingerprint (or the filter is off: nothing is added).
        Only direct near-duplicates count: A near B and B near C does not make A and C copies."""
        if not self.enabled or fp is None:
            return "new", None, None
        best: tuple[int, int] | None = None  # (distance, group) of the nearest smaller near-duplicate
        pending: asyncio.Event | None = None
        value, most = fp.hash, self.max_distance
        # On the event loop, once per picture, through every picture before it: the hashes alone first.
        for k in [k for k, h in self._hashes.items() if (value ^ h).bit_count() <= most]:
            item = self._items[k]
            if not near(fp, item.fp, most):
                continue
            if item.fp.area >= fp.area:
                if item.state == "judged":
                    return "skip", None, None
                pending = pending or item.done
                continue
            d = distance(fp.hash, item.fp.hash)
            if best is None or d < best[0]:
                best = (d, item.group)
        if pending is not None:
            return "wait", None, pending
        group = best[1] if best is not None else next(self._groups)
        self._items[key] = _Item(fp, group, "pending")
        self._hashes[key] = value
        return "new", group, None

    def judged(self, key: str) -> None:
        item = self._items.get(key)
        if item is not None:
            item.state = "judged"
            item.done.set()

    def failed(self, key: str) -> None:
        """A copy that could not be judged (a model or save error, or a cancel) leaves the index, so a later
        copy, or one waiting for it, is judged."""
        item = self._items.pop(key, None)
        self._hashes.pop(key, None)
        if item is not None:
            item.done.set()

    def settle(self, key: str) -> None:
        """Called when an image's judging ends whichever way: one still pending failed."""
        item = self._items.get(key)
        if item is not None and item.state == "pending":
            self.failed(key)

    def __len__(self) -> int:
        return len(self._items)
