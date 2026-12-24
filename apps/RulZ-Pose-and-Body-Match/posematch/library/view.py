"""Which ranked matches are shown: minimum score, coverage and facing filters, top N
(docs/library.md section 11). Pure functions, no Qt; nothing is scored again."""

from __future__ import annotations

from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass
from operator import attrgetter

from posematch.option_names import FACING_GROUPS

from .rank import RankedEntry, best_of_each_file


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
    # The file keys of the pictures the user hid (marks.py): never shown. Not a search option.
    hidden: frozenset[str] = frozenset()

    def __post_init__(self) -> None:
        object.__setattr__(self, "facings", frozenset(self.facings))
        object.__setattr__(self, "hidden", frozenset(self.hidden))
        unknown = sorted(self.facings - set(FACING_GROUPS))
        if unknown:
            raise ValueError(f"unknown facing group {', '.join(map(repr, unknown))}")

    @property
    def narrows(self) -> bool:
        """True when a search option other than the minimum score is set; hidden pictures are none."""
        return bool(self.facings) or self.arms_in_frame or self.legs_in_frame or self.min_limbs > 0


def _passing(entries: Sequence[RankedEntry], filters: ViewFilters) -> list[RankedEntry]:
    """The entries that pass every filter except the facing one, in their order."""
    hidden = filters.hidden
    if hidden:
        entries = [e for e in entries if e.key not in hidden]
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
    """What to show of the scored people of a ranking (`RankResult.people`): the best person of each
    file that passes the filters, in their order, and of those the first `top_n`."""
    shown = _passing(entries, filters)
    if filters.facings:
        shown = [e for e in shown if facing_group(e.reference_yaw_deg) in filters.facings]
    if any(map(attrgetter("person"), shown)):
        return best_of_each_file(shown, top_n)
    return shown[:max(top_n, 0)]  # only main people: every file is there once


def facing_counts(entries: Sequence[RankedEntry], filters: ViewFilters) -> dict[str, int]:
    """How many files `visible_entries` would show with only that facing group picked, for each
    group, under every other filter and without a `top_n`. So picking one group does not put the
    others' counts to 0. A file whose people face different ways counts in several groups."""
    passing = _passing(entries, filters)
    groups = [facing_group(e.reference_yaw_deg) for e in passing]
    if any(map(attrgetter("person"), passing)):  # else every file is there once
        files: dict[str | None, set[str]] = {group: set() for group in (*FACING_GROUPS, None)}
        for group, e in zip(groups, passing):
            files[group].add(e.path)
        return {group: len(files[group]) for group in FACING_GROUPS}
    counted = Counter(groups)
    return {group: counted[group] for group in FACING_GROUPS}
