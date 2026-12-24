"""Which ranked matches are shown: minimum score, coverage and facing filters, top N
(docs/library.md section 11). Pure functions, no Qt; nothing is scored again."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

from .rank import RankedEntry

FACING_GROUPS: tuple[str, ...] = ("front", "three_quarter", "profile", "back")


def facing_group(yaw_deg: float | None) -> str | None:
    """The facing group of a yaw angle, the same for left and right (so mirroring a reference
    does not change it); None without a facing. The borders are those of facing_of's labels,
    with "back three-quarter" counted as back."""
    if yaw_deg is None:
        return None
    a = abs(yaw_deg)
    if a < 22.5:
        return "front"
    if a < 67.5:
        return "three_quarter"
    if a < 112.5:
        return "profile"
    return "back"


@dataclass(frozen=True)
class ViewFilters:
    """What to show of a ranking. An empty `facings` means every facing, also none."""

    min_score: float = 0.0
    facings: frozenset[str] = frozenset()
    arms_in_frame: bool = False
    legs_in_frame: bool = False
    min_limbs: int = 0

    def __post_init__(self) -> None:
        object.__setattr__(self, "facings", frozenset(self.facings))
        unknown = sorted(self.facings - set(FACING_GROUPS))
        if unknown:
            raise ValueError(f"unknown facing group {', '.join(map(repr, unknown))}")

    @property
    def narrows(self) -> bool:
        """True when anything other than the minimum score is set."""
        return bool(self.facings) or self.arms_in_frame or self.legs_in_frame or self.min_limbs > 0


def _passing(entries: Sequence[RankedEntry], filters: ViewFilters) -> list[RankedEntry]:
    """The entries that pass every filter except the facing one, in their order."""
    low, arms, legs, limbs = (
        filters.min_score, filters.arms_in_frame, filters.legs_in_frame, filters.min_limbs
    )
    if not (arms or legs or limbs > 0):
        return [e for e in entries if e.total >= low]
    return [
        e for e in entries
        if e.total >= low and (not arms or e.arms_in_frame) and (not legs or e.legs_in_frame)
        and e.limbs_compared >= limbs
    ]


def visible_entries(
    entries: Sequence[RankedEntry], filters: ViewFilters, top_n: int
) -> list[RankedEntry]:
    """The first `top_n` entries that pass the filters, in their order."""
    shown = _passing(entries, filters)
    if filters.facings:
        shown = [e for e in shown if facing_group(e.reference_yaw_deg) in filters.facings]
    return shown[:top_n]


def facing_counts(entries: Sequence[RankedEntry], filters: ViewFilters) -> dict[str, int]:
    """How many entries each facing group has under every other filter, so that picking one
    group does not put the others' counts to 0. `top_n` is not applied."""
    counts = dict.fromkeys(FACING_GROUPS, 0)
    for e in _passing(entries, filters):
        group = facing_group(e.reference_yaw_deg)
        if group is not None:
            counts[group] += 1
    return counts
