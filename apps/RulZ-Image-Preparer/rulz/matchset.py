"""What the user made of one picture's matches, for "Each match separately": which are left out, whose box was adjusted,
and which numbers and boxes follow from that. No window code: Auto crop shows it, and changes it by what is clicked.

A match is known by its key, its place in MatchSet.matches. Keys stay the same when the limits change, so a match that
goes and comes back still has what was done to it.
"""
from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field, replace

from . import matches as matching
from .crop import CropSettings
from .handbox import Box, HandBox, whole_axes
from .matches import LeftOut, Match

SMALLEST = 64  # pixels of the picture: a crop of less is hardly of use
_ANY = 2.0  # as `same` of distinct(): no two boxes share this much, so nothing counts as found twice


@dataclass(frozen=True)
class Limits:
    """Which matches count at all: the surest `at_most` whose shorter side has `smallest` pixels (0: any)."""

    at_most: int = matching.LIMIT
    smallest: int = SMALLEST


@dataclass(frozen=True)
class Choices:
    """What the user chose. Never changed, only replaced, so an earlier one can be put back."""

    left_out: frozenset[int] = frozenset()
    boxes: Mapping[int, HandBox] = field(default_factory=dict)  # those adjusted by hand
    near: bool = False  # keep the ones that look like the same match found twice as well


@dataclass(frozen=True)
class Tile:
    """One match as it shows on the picture."""

    key: int
    number: int  # of its file; 0 when the user left it out
    box: Box  # what is drawn and cropped, in the picture's pixels
    whole: str = ""  # its axes that stay whole (handbox.py)
    by_hand: bool = False


class MatchSet:
    """The matches of one picture. `mask_size` and `size` are (height, width), of the mask and of the picture."""

    __slots__ = "matches", "mask_size", "size", "choices", "_last"

    def __init__(self, matches, mask_size, size):
        self.matches: tuple[Match, ...] = tuple(matches)
        self.mask_size, self.size = tuple(mask_size), tuple(size)
        self.choices = Choices()
        self._last = None  # (what it was worked out for, [(key, box)], LeftOut)

    @property
    def scores(self) -> list[float]:
        return [m.score for m in self.matches]

    # ---- what counts --------------------------------------------------------------------------------------------
    def _boxes(self, limits: Limits, crop: CropSettings) -> tuple[list[tuple[int, Box]], LeftOut]:
        """The matches that count, in the order they are numbered, with the box found for each. Kept for the next call:
        a box takes half a millisecond, and a click changes none of them."""
        # A copy of the settings as a dict: CropSettings can be changed after the call
        asked = limits, crop.to_dict(), self.choices.near
        last = self._last
        if last is None or last[0] != asked:
            kept, left_out = matching.distinct(
                self.matches, _ANY if self.choices.near else matching.SAME, limits.at_most, limits.smallest,
                max(self.size) / max(self.mask_size))
            keys = {id(m): key for key, m in enumerate(self.matches)}
            found = [(keys[id(m)], box)
                     for m, box in zip(kept, matching.boxes(kept, self.mask_size, self.size, crop)) if box is not None]
            last = self._last = asked, found, left_out  # in one go: a thread can be working it out as well
        return last[1], last[2]

    def tiles(self, limits: Limits, crop: CropSettings) -> list[Tile]:
        """Every match that counts, also those the user left out. The others are numbered 1, 2, 3... without a gap,
        as their files are."""
        tiles, number = [], 0
        for key, box in self._boxes(limits, crop)[0]:
            kept = key not in self.choices.left_out
            number += kept
            hand = self.choices.boxes.get(key)
            if hand is not None:
                box, whole = hand.area(crop.divisible_by), hand.whole
            else:
                whole = whole_axes(box, self.size, crop.divisible_by)
            tiles.append(Tile(key, number if kept else 0, box, whole, hand is not None))
        return tiles

    def areas(self, limits: Limits, crop: CropSettings) -> list[Box]:
        """The boxes to cut out, file 1 first."""
        return [t.box for t in self.tiles(limits, crop) if t.number]

    def not_counted(self, limits: Limits, crop: CropSettings) -> LeftOut:
        """How many matches don't count, by reason. Not those the user left out."""
        return self._boxes(limits, crop)[1]

    def why_none(self, limits: Limits, crop: CropSettings) -> str:
        """Why areas() is empty, for the closing message."""
        if not self.matches:
            return "nothing found"
        return "you left every match out" if self.tiles(limits, crop) else "every match is too small"

    # ---- what the user does. Each gives the choices from before, to go back to --------------------------------------
    def toggle(self, key: int) -> Choices:
        """Leave a match out, or take it back."""
        return self.put(replace(self.choices, left_out=self.choices.left_out ^ {key}))

    def set_box(self, key: int, box: HandBox | None) -> Choices:
        """None: back to the found box."""
        boxes = {k: b for k, b in self.choices.boxes.items() if k != key}
        if box is not None:
            boxes[key] = box
        return self.put(replace(self.choices, boxes=boxes))

    def set_near(self, near: bool) -> Choices:
        return self.put(replace(self.choices, near=near))

    def put(self, choices: Choices) -> Choices:
        before, self.choices = self.choices, choices
        return before


def changed_key(a: Choices, b: Choices) -> int | None:
    """The match that differs between the two; None when it is none, or not a single one."""
    keys = set(a.left_out ^ b.left_out)
    keys |= {k for k in {*a.boxes, *b.boxes} if a.boxes.get(k) != b.boxes.get(k)}
    return keys.pop() if len(keys) == 1 else None


def step(tiles: list[Tile], key: int | None, by: int) -> int | None:
    """The key of the match before (-1) or after (1) `key`; the first or last one when there is none yet."""
    if not tiles:
        return None
    keys = [t.key for t in tiles]
    if key not in keys:
        return keys[0 if by > 0 else -1]
    return keys[max(0, min(keys.index(key) + by, len(keys) - 1))]


def left_out_text(left: LeftOut) -> str:
    """"2 too small, 1 found twice"; "" when every match counts."""
    parts = ((left.small, "too small"), (left.same, "found twice"), (left.limit, "over the limit"))
    return ", ".join(f"{n} {why}" for n, why in parts if n)
