"""The crop box fixed by hand: what is stored, how it snaps, and what dragging it does. No window code.

Boxes are half-open (x0, y0, x1, y1) in whole pixels of the full, upright picture; sizes are (height, width).
`multiple` is Divisible by. A side is always a multiple of it, or the whole axis when the picture is smaller than one
multiple, as in crop.py. Shape limit is not forced on a box set by hand: outside_shape only says it is over.

`whole` names axes ("x", "y") on which a found box took the whole picture although that is no multiple, as cropping to
one would have cut off what was found. Such an axis stays as it was found until a gesture changes it.
"""
from __future__ import annotations

from dataclasses import dataclass

MIN_SIDE = 16  # no hand gesture makes a side smaller: it could hardly be grabbed again
MAX_SIDE = 1 << 20  # no real picture has a longer side; a stored size over it is damage

Box = tuple[int, int, int, int]


def _whole(values, count: int) -> bool:
    """True for a list of `count` whole numbers. A bool is an int to Python, but not a number here."""
    return isinstance(values, (list, tuple)) and len(values) == count and all(type(v) is int for v in values)


@dataclass(frozen=True)
class HandBox:
    """The box as the user left it, the size of the picture it was made on, and its axes that stay whole."""

    box: Box
    size: tuple[int, int]
    whole: str = ""

    def __post_init__(self):
        # plain tuples of plain ints: a NumPy number can't go into the session file
        object.__setattr__(self, "box", tuple(int(v) for v in self.box))
        object.__setattr__(self, "size", tuple(int(v) for v in self.size))

    def fits(self, size) -> bool:
        """False when the picture now has another size: the box would cut something else."""
        return self.size == tuple(size[:2])

    def area(self, multiple: int) -> Box:
        """What is drawn and cropped."""
        return snapped(self.box, self.size, multiple, self.whole)

    def to_dict(self) -> dict:
        d = {"box": list(self.box), "size": list(self.size)}
        return {**d, "whole": self.whole} if self.whole else d

    @classmethod
    def from_dict(cls, d) -> "HandBox | None":
        """None for anything damaged: the session file must never stop the app."""
        if not isinstance(d, dict):
            return None
        box, size, whole = d.get("box"), d.get("size"), d.get("whole", "")
        if not _whole(box, 4) or not _whole(size, 2) or whole not in ("", "x", "y", "xy"):
            return None
        (x0, y0, x1, y1), (height, width) = box, size
        if not (0 < height <= MAX_SIDE and 0 < width <= MAX_SIDE and 0 <= x0 < x1 <= width and 0 <= y0 < y1 <= height):
            return None
        if still_whole(box, size, whole) != whole:
            return None
        return cls(box, size, whole)


def _nearest(length: int, multiple: int) -> int:
    """The multiple nearest to `length`, the larger one when both are as near."""
    return (length + multiple // 2) // multiple * multiple


def _largest(room: int, multiple: int) -> int:
    """The longest side that fits the whole axis of length `room`."""
    return room // multiple * multiple or room


def _smallest(multiple: int) -> int:
    """The shortest side a hand gesture makes: a multiple, and at least MIN_SIDE."""
    return -(-max(multiple, MIN_SIDE) // multiple) * multiple


def _snap_span(lo: int, hi: int, limit: int, multiple: int) -> tuple[int, int]:
    length = min(max(_nearest(hi - lo, multiple), multiple), _largest(limit, multiple))
    lo = max(0, min((lo + hi - length) // 2, limit - length))  # whole numbers: a fitting span stays where it is
    return lo, lo + length


def whole_axes(box: Box, size, multiple: int) -> str:
    """The axes on which a found box takes the whole picture although that is no multiple (see the top)."""
    x0, y0, x1, y1 = box
    return "".join(axis for axis, lo, hi, limit in (("x", x0, x1, size[1]), ("y", y0, y1, size[0]))
                   if lo == 0 and hi == limit and limit % max(1, multiple))


def still_whole(box: Box, size, whole: str) -> str:
    """Those of the axes `whole` on which the box still takes the whole picture."""
    x0, y0, x1, y1 = box
    return "".join(axis for axis, lo, hi, limit in (("x", x0, x1, size[1]), ("y", y0, y1, size[0]))
                   if axis in whole and lo == 0 and hi == limit)


def snapped(box: Box, size, multiple: int, whole: str = "") -> Box:
    """The box that is drawn and cropped: width and height become the nearest multiples, about the same centre and
    inside the picture; the axes `whole` stay. The box as given is what is stored, so changing Divisible by back gives
    the first one back."""
    if multiple <= 1:
        return tuple(box)
    x0, y0, x1, y1 = box
    if "x" not in whole:
        x0, x1 = _snap_span(x0, x1, size[1], multiple)
    if "y" not in whole:
        y0, y1 = _snap_span(y0, y1, size[0], multiple)
    return x0, y0, x1, y1


def hit(box: Box, x: float, y: float, reach: float) -> str | None:
    """What a press at (x, y) takes hold of: a side "n" "s" "e" "w", a corner "ne" "nw" "se" "sw", "move" or None.
    `reach` is in picture pixels, worked out from the distance on the screen."""
    x0, y0, x1, y1 = box
    if not (x0 - reach <= x <= x1 + reach and y0 - reach <= y <= y1 + reach):
        return None
    # Inwards a side reaches a quarter of the box at most, so the middle of a small box still moves it.
    in_x, in_y = min(reach, (x1 - x0) / 4), min(reach, (y1 - y0) / 4)
    handle = "n" if y <= y0 + in_y else "s" if y >= y1 - in_y else ""
    handle += "w" if x <= x0 + in_x else "e" if x >= x1 - in_x else ""
    if handle:
        return handle
    return "move" if x0 <= x < x1 and y0 <= y < y1 else None


def _drag_side(lo: int, hi: int, limit: int, multiple: int, delta: int, low: bool) -> tuple[int, int]:
    """One axis with its low or high side dragged by `delta`; the other side stays where it is."""
    largest = (hi if low else limit - lo) // multiple * multiple
    smallest = min(_smallest(multiple), hi - lo)  # a box that is smaller already: dragging inwards never widens it
    # No delta: a press alone changes nothing. No room for one multiple: this side can't be dragged.
    if not delta or largest < smallest:
        return lo, hi
    length = hi - lo + (-delta if low else delta)  # under zero when dragged past the other side: no flip
    if length >= hi - lo > largest:  # an axis that stays whole, dragged outwards: a multiple would make it smaller
        return lo, hi
    length = min(max(_nearest(length, multiple), smallest), largest)
    return (hi - length, hi) if low else (lo, lo + length)


def _move_span(lo: int, hi: int, limit: int, delta: int) -> tuple[int, int]:
    length = hi - lo
    lo = max(0, min(lo + delta, limit - length))
    return lo, lo + length


def drag(start_box: Box, handle: str | None, dx: float, dy: float, size, multiple: int, whole: str = "") -> Box:
    """The box after `handle` (from hit) was dragged by (dx, dy) picture pixels. Always pass the box from the start
    of the drag and the whole distance since then, so rounding never adds up. It is snapped first: the sides that
    stay put are the ones that were drawn. The axes `whole` are left as they are while their sides aren't dragged."""
    multiple = max(1, multiple)
    x0, y0, x1, y1 = snapped(start_box, size, multiple, whole)
    height, width = size[:2]
    dx, dy = round(dx), round(dy)
    if handle == "move":
        x0, x1 = _move_span(x0, x1, width, dx)
        y0, y1 = _move_span(y0, y1, height, dy)
    elif handle:
        if "w" in handle or "e" in handle:
            x0, x1 = _drag_side(x0, x1, width, multiple, dx, "w" in handle)
        if "n" in handle or "s" in handle:
            y0, y1 = _drag_side(y0, y1, height, multiple, dy, "n" in handle)
    return x0, y0, x1, y1


def _draw_span(start: int, end: int, limit: int, multiple: int) -> tuple[int, int]:
    largest = _largest(limit, multiple)
    length = min(max(_nearest(abs(end - start), multiple), _smallest(multiple)), largest)
    lo = start if end >= start else start - length  # the corner the drag began at stays, unless a border is in the way
    lo = max(0, min(lo, limit - length))
    return lo, lo + length


def draw(x0: float, y0: float, x1: float, y1: float, size, multiple: int) -> Box | None:
    """A new box drawn from the corner (x0, y0) to (x1, y1), any way round. None when it is only a click."""
    multiple = max(1, multiple)
    height, width = size[:2]
    x0, x1 = (max(0, min(round(v), width)) for v in (x0, x1))
    y0, y1 = (max(0, min(round(v), height)) for v in (y0, y1))
    if abs(x1 - x0) < MIN_SIDE and abs(y1 - y0) < MIN_SIDE:
        return None
    left, right = _draw_span(x0, x1, width, multiple)
    top, bottom = _draw_span(y0, y1, height, multiple)
    return left, top, right, bottom


def nudge(box: Box, handle: str, dx: int, dy: int, size, multiple: int, whole: str = "") -> Box:
    """An arrow key. "move": (dx, dy) are pixels (1 or 10). A side ("e" or "s" with Shift): they count steps of one
    multiple, as a smaller step would snap straight back."""
    step = 1 if handle == "move" else max(1, multiple)
    return drag(box, handle, dx * step, dy * step, size, multiple, whole)


def outside_shape(box: Box, max_ratio: float | None) -> bool:
    """True when long side / short side is over Shape limit by more than a pixel's rounding."""
    if max_ratio is None:
        return False
    short, long = sorted((box[2] - box[0], box[3] - box[1]))
    return long > max_ratio * (short + 1) + 1e-9
