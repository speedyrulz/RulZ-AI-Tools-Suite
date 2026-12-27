"""Folding near-identical results (bursts) into groups: the calculation only (docs/library.md).

No database, no window, no file: the caller passes the results after the filters, best first, with
the saved joints and confidences of each, and gets back which positions belong together.

The rule, going down the list: a result joins the first (oldest) group whose best result it is
close to, else it starts its own group. Only a group's best is ever compared, never its other
members. How alike a pair is, is one number from 0 to 100 (`_compare`), and close means at or over
the limit. The same rule is computed group by group: the first result that is in no group
starts one, and is compared once with all later results that are in no group yet.
"""

from __future__ import annotations

import weakref
from dataclasses import dataclass
from typing import Callable, NamedTuple, Sequence

import numpy as np

from posematch.contract import JOINT_INDEX, NUM_JOINTS, SWAP_INDEX, Person
from posematch.scoring import compare_batch, weigh_batch
from posematch.scoring.frame import visible_mask

# The start value of the limit, 0 to 100. Measured on made-up bursts: with every joint 2 cm off, 85
# folds nearly all of a burst and 95 nothing; a forearm turned by 40 degrees stays apart at both.
GROUP_LIMIT = 85.0
# One limb may be this many times further off than the pose score as a whole. The pose score is a
# mean over some ten limbs, so without this a photo with one arm elsewhere would still count as alike.
WORST_LIMB = 2.5
# At most this many joints may be seen in only one of the two pictures. Unseen limbs are not
# compared, so without this a waist-up picture would swallow both standing and sitting people.
MAX_ONE_SIDED = 1
_BODY = [JOINT_INDEX[f"{side}_{part}"] for side in ("left", "right")
         for part in ("shoulder", "elbow", "wrist", "hip", "knee", "ankle")]
# Where the hips are in _BODY. A picture that shows both is never close to one that does not: with a
# hip unseen the lean of the upper body is not compared, so bending forward would pass for standing.
_HIPS = [_BODY.index(JOINT_INDEX[f"{side}_hip"]) for side in ("left", "right")]
MAX_GROUPED = 500  # only this many results, from the top, are grouped
CACHE_SLOTS = 1500  # different results a GroupingCache holds before it starts again
# A score this little under the limit still counts as at it. The scores carry rounding noise, the
# facing score most of all near 0 degrees, so two identical pictures can score 99.999999; without
# this a limit of 100 would not fold them. The same size as the batch scorer's widest tolerance.
ROUNDING = 1e-5


class ResultId(NamedTuple):
    """What names one result: the file, the person in it, and whether it is shown mirrored. A
    plain tuple of the three does as well."""

    file_id: int
    person: int
    mirrored: bool


@dataclass(frozen=True)
class GroupingResult:
    """The outcome of `group_similar`. Results are given as their positions in the input.

    groups     The groups in the order of their best result; each group's positions are in list
               order, so its first is its best. A result that is like no other is a group of one.
    singles    The positions after the first MAX_GROUPED, in order: not checked, each on its own.
    cancelled  True when `cancelled()` stopped the run; `groups` and `singles` are then empty.
    """

    groups: tuple[tuple[int, ...], ...] = ()
    singles: tuple[int, ...] = ()
    cancelled: bool = False

    @property
    def not_checked(self) -> int:
        """How many results were not compared because of MAX_GROUPED."""
        return len(self.singles)


class GroupingCache:
    """How alike the pairs already compared are, so that moving the limit (or the weights, which
    this does not depend on) does not compare them again. For one thread.

    A pair is kept by the ids of both sides, mirrored state included, and by which side was the
    group's best. All values belong to one set of saved poses, named by the caller's `token`: it
    is compared by identity and held by a weak reference (so it must allow one; a bare `object()`
    does not), and the cache is emptied by the next run with another token. Nothing is emptied when
    the token is freed: that can happen on another thread, in the middle of a run. A caller that is
    done with a set calls `clear`.

    Size: one square table with a row and a column per different id, at most CACHE_SLOTS (1,500)
    of them, about 20 MB when full. A run adds at most MAX_GROUPED ids; when
    they would not fit, the whole cache is emptied first.
    """

    def __init__(self) -> None:
        self._token: weakref.ref | None = None
        self.clear()

    def clear(self) -> None:
        """Forget every pair (the token stays)."""
        self._slots: dict[tuple, int] = {}
        self._alike = np.empty((0, 0))
        self._known = np.zeros((0, 0), dtype=bool)

    def __len__(self) -> int:
        """How many different ids have a place."""
        return len(self._slots)

    def _bind(self, token: object) -> None:
        if self._token is None or self._token() is not token:
            self.clear()
            self._token = weakref.ref(token)

    def _place(self, ids: Sequence[tuple]) -> np.ndarray:
        """The slot of each id, making places for the new ones."""
        new = dict.fromkeys(i for i in ids if i not in self._slots)
        if len(self._slots) + len(new) > CACHE_SLOTS:
            self.clear()
            new = dict.fromkeys(ids)
        for key in new:
            self._slots[key] = len(self._slots)
        self._grow(len(self._slots))
        return np.array([self._slots[i] for i in ids], dtype=np.intp)

    def _grow(self, needed: int) -> None:
        old = len(self._known)
        if needed <= old:
            return
        size = max(needed, min(2 * old, CACHE_SLOTS))
        for name in ("_alike", "_known"):
            table = getattr(self, name)
            bigger = np.zeros((size, size), dtype=table.dtype)
            bigger[:old, :old] = table
            setattr(self, name, bigger)


def _as_shown(ids: Sequence[tuple], joints3d: np.ndarray, conf: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Copies of the joints and confidences with every mirrored result turned into its mirror
    image, by the rules of contract.mirror_joints3d."""
    joints = np.array(joints3d, dtype=np.float64)
    conf = np.array(conf)  # keeps its dtype: the visibility thresholds are compared in it
    mirrored = np.array([bool(i[2]) for i in ids], dtype=bool)
    flipped = joints[mirrored][:, SWAP_INDEX]
    flipped[:, :, 0] = -flipped[:, :, 0]
    joints[mirrored] = flipped
    conf[mirrored] = conf[mirrored][:, SWAP_INDEX]
    return joints, conf


def _compare(best: int, others: np.ndarray, joints: np.ndarray, conf: np.ndarray,
             seen: np.ndarray, has_joint_conf: bool) -> np.ndarray:
    """How alike each of `others` is to the result `best` (the query), in one call: the highest
    limit at which the two still count as close. That is the lowest of the pose score, the facing
    score, and the worst limb's score with its distance from 100 divided by WORST_LIMB. NaN, close
    at no limit, where a pair cannot be compared, more than MAX_ONE_SIDED joints of the body are
    seen in only one of the two, or only one of the two shows both hips."""
    query = Person(  # scoring reads the 3D joints and the confidences only
        joints3d=joints[best], conf=conf[best], joints2d=np.zeros((NUM_JOINTS, 2), dtype=np.float32),
        bbox=(0.0, 0.0, 1.0, 1.0), det_score=1.0,
    )
    scores = weigh_batch(compare_batch(
        query, joints[others], conf[others], False, has_joint_conf=has_joint_conf,
    ))
    worst = np.where(scores.limb_compared, scores.limb_score, 100.0).min(axis=1)
    alike = np.minimum(np.minimum(scores.pose, scores.facing), 100.0 - (100.0 - worst) / WORST_LIMB)
    one_sided = (seen[others] != seen[best]).sum(axis=1)
    hips = seen[:, _HIPS].all(axis=1)
    return np.where((one_sided <= MAX_ONE_SIDED) & (hips[others] == hips[best]), alike, np.nan)


def group_similar(
    ids: Sequence[tuple[int, int, bool]],
    joints3d: np.ndarray,
    conf: np.ndarray,
    *,
    has_joint_conf: bool = True,
    limit: float = GROUP_LIMIT,
    cache: GroupingCache | None = None,
    token: object = None,
    cancelled: Callable[[], bool] | None = None,
    most: int | None = None,
) -> GroupingResult:
    """Group the results that are nearly the same pose, facing the same way.

    `ids` are the results, best first, each (file_id, person, mirrored); `joints3d` (N, 17, 3) and
    `conf` (N, 17) are their saved people in the same order, unmirrored: a result with `mirrored`
    is compared as its mirror image, and no other mirroring is tried. `has_joint_conf` is the
    engine's flag; it changes nothing that is used here.

    `limit`, 0 to 100, is how alike a pair must be, see `_compare` (ValueError outside that range).
    The group's best is the query of each comparison and the later result the reference. The
    other way round gives the same scores except for rounding.

    With a `cache`, `token` must name the set of saved poses the ids belong to (see
    GroupingCache); the result is the same as without one. `cancelled()` is asked before each
    group; when true the function returns at once with `cancelled` set and no groups.

    `most` is for a caller that needs only the best of the first `most` groups: it ends when that many
    have been started. The last one then holds its best only, and what was in no group yet is left out.
    """
    n = len(ids)
    if len(joints3d) != n or len(conf) != n:
        raise ValueError(f"{n} ids, but {len(joints3d)} joints and {len(conf)} confidences")
    if not 0.0 <= limit <= 100.0:  # also NaN
        raise ValueError(f"the limit must be from 0 to 100, got {limit}")
    if cache is not None and token is None:
        raise ValueError("a cache needs a token that names the set of saved poses")

    m = min(n, MAX_GROUPED)
    singles = tuple(range(m, n))
    if cache is not None:
        cache._bind(token)
    if m == 0:
        return GroupingResult(singles=singles)
    joints, shown_conf = _as_shown(ids[:m], joints3d[:m], conf[:m])
    seen = visible_mask(joints.reshape(-1, 3), shown_conf.reshape(-1)).reshape(m, NUM_JOINTS)[:, _BODY]
    slots = None if cache is None else cache._place([tuple(i) for i in ids[:m]])
    lowest = limit - ROUNDING

    groups: list[tuple[int, ...]] = []
    left = np.arange(m)  # positions that are in no group yet, in list order
    while len(left):
        if cancelled is not None and cancelled():
            return GroupingResult(cancelled=True)
        best, others = int(left[0]), left[1:]
        if not len(others) or len(groups) + 1 == most:
            groups.append((best,))
            break
        if cache is None:
            alike = _compare(best, others, joints, shown_conf, seen, has_joint_conf)
        else:
            row, cols = slots[best], slots[others]
            missing = ~cache._known[row, cols]
            if missing.any():
                cache._alike[row, cols[missing]] = _compare(
                    best, others[missing], joints, shown_conf, seen, has_joint_conf)
                cache._known[row, cols[missing]] = True
            alike = cache._alike[row, cols]
        close = alike >= lowest  # False for NaN
        groups.append((best, *others[close].tolist()))
        left = others[~close]
    return GroupingResult(groups=tuple(groups), singles=singles)
