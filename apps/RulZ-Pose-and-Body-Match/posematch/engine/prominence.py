"""Ordering people in one image by how prominent they are."""

from __future__ import annotations

import math
from typing import Sequence

from posematch.contract import Person


def prominence(person: Person, width: int, height: int) -> float:
    """Clipped bbox area share of the image, times a centre penalty (1 at centre, 0.5 at corner)."""
    x0, y0, x1, y1 = person.bbox
    cx0, cy0 = max(x0, 0.0), max(y0, 0.0)
    cx1, cy1 = min(x1, float(width)), min(y1, float(height))
    area = max(cx1 - cx0, 0.0) * max(cy1 - cy0, 0.0) / float(width * height)
    bx, by = (x0 + x1) / 2.0, (y0 + y1) / 2.0
    half_diag = math.hypot(width, height) / 2.0
    d = min(max(math.hypot(bx - width / 2.0, by - height / 2.0) / half_diag, 0.0), 1.0)
    return area * (1.0 - 0.5 * d)


def sort_by_prominence(people: Sequence[Person], width: int, height: int) -> list[Person]:
    """Most prominent first. Ties: higher det_score, then smaller bbox x0."""
    return sorted(
        people,
        key=lambda p: (-prominence(p, width, height), -p.det_score, p.bbox[0]),
    )
