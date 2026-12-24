"""Ranking a library against one query person, from the saved analyses only (docs/library.md).

Nothing here writes: the database is opened read-only, the folders of the library are not
walked, no thumbnail is made, and a reference file is only `os.stat`-ed.
"""

from __future__ import annotations

import math
import os
import sys
import time
import weakref
from dataclasses import dataclass, field
from operator import attrgetter
from pathlib import Path
from typing import Any

import numpy as np

from posematch.contract import CONF_THRESHOLD, JOINT_INDEX, NUM_JOINTS, Person, ScoreWeights
from posematch.scoring import BatchComparison, compare_batch, facing_batch, weigh_batch

from .files import map_files
from .store import (
    LibraryNotFound,
    MEMBERS_SQL,
    connect_readonly,
    storable_mtime,
)
from .thumbs import thumb_name, thumbs_dir

_STACK_ROWS = 4096  # saved people turned into arrays at a time
# The joints a reference must show for "arms in frame" and "legs in frame".
_ARM_JOINTS = [JOINT_INDEX[f"{side}_{part}"] for side in ("left", "right")
               for part in ("shoulder", "elbow", "wrist")]
_LEG_JOINTS = [JOINT_INDEX[f"{side}_{part}"] for side in ("left", "right")
               for part in ("hip", "knee", "ankle")]

GROUP_ORDER = (
    "missing", "not_analysed", "engine_error", "unreadable", "no_person", "not_enough_body",
)
GROUP_TITLES = {
    "missing": "File not found",
    "not_analysed": "Not analysed yet: run index",
    "engine_error": "Engine error at the last index run",
    "unreadable": "Could not read file",
    "no_person": "No person found",
    "not_enough_body": "Not enough body visible",
}


@dataclass
class RankedEntry:
    path: str
    key: str
    total: float
    pose: float
    facing: float | None
    facing_angle_deg: float | None
    mirrored: bool
    limbs_compared: int
    facing_uncertain: bool
    reference_facing: str | None  # plain-words label of the reference's facing
    reference_yaw_deg: float | None
    people_in_reference: int
    thumbnail: str | None
    file_id: int = -1  # the files row; not in to_dict() (the JSON output is unchanged)
    arms_in_frame: bool = False  # not in to_dict() either: for the view filters
    legs_in_frame: bool = False


_NOT_IN_DICT = frozenset({"file_id", "arms_in_frame", "legs_in_frame"})


@dataclass
class GroupEntry:
    path: str
    key: str
    error: str | None = None  # stored error text (engine_error and unreadable only)


@dataclass
class RankResult:
    library: str
    engine_id: str
    settings: dict[str, Any]
    members: int
    scored: int
    scoring_seconds: float
    ranked: list[RankedEntry] = field(default_factory=list)
    groups: dict[str, list[GroupEntry]] = field(default_factory=dict)
    other_engines: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        """Plain dicts, lists, strings, numbers, booleans and None; no NaN."""
        return {
            "library": self.library,
            "engine_id": self.engine_id,
            "settings": self.settings,
            "members": self.members,
            "scored": self.scored,
            "scoring_seconds": self.scoring_seconds,
            "ranked": [
                _clean({k: v for k, v in vars(e).items() if k not in _NOT_IN_DICT}) for e in self.ranked
            ],
            "groups": {
                name: [_clean(vars(e)) for e in self.groups.get(name, [])]
                for name in GROUP_ORDER
            },
            "other_engines": list(self.other_engines),
        }


def _clean(d: dict[str, Any]) -> dict[str, Any]:
    out = {}
    for k, v in d.items():
        if isinstance(v, float) and not math.isfinite(v):
            v = None
        out[k] = v
    return out


def require_library(data_dir: str | Path, library_name: str) -> None:
    """Open the store read-only and check that the library exists, so a command can fail
    before it loads a model. Raises NoLibraryData, LibraryVersionError or LibraryNotFound."""
    library_name = library_name.strip()
    conn = connect_readonly(data_dir)
    try:
        if conn.execute("SELECT 1 FROM libraries WHERE name = ?", (library_name,)).fetchone() is None:
            raise LibraryNotFound(f"no library named {library_name!r}")
    finally:
        conn.close()


@dataclass(frozen=True, slots=True)
class ReferenceRow:
    """One scorable reference of a ReferenceSet, in the row order of the stacked arrays (sorted by
    key)."""

    file_id: int
    key: str
    path: str
    thumbnail: str | None
    people_in_reference: int
    reference_facing: str | None  # plain-words label of the reference's facing
    reference_yaw_deg: float | None
    arms_in_frame: bool  # both shoulders, elbows and wrists seen
    legs_in_frame: bool  # both hips, knees and ankles seen


@dataclass(frozen=True)
class ReferenceSet:
    """What `rank_references` needs from the database, loaded once (see `load_reference_set`).

    It holds no database connection and is never changed after it is built (the arrays are
    read-only), so one set may be scored many times, from any thread. `groups` holds every group
    except `not_enough_body`, which depends on the query; do not modify it.
    """

    library: str
    engine_id: str
    has_joint_conf: bool
    members: int
    groups: dict[str, list[GroupEntry]]
    other_engines: tuple[str, ...]
    ref_joints: np.ndarray
    ref_conf: np.ndarray
    rows: tuple[ReferenceRow, ...]

    @property
    def scored(self) -> int:
        return len(self.rows)


def _stack_saved(rows: list[tuple[int, bytes, bytes]]) -> tuple[np.ndarray, np.ndarray]:
    """The joints and confidences of saved people, given as (file id, joints3d blob, conf blob), as
    `stack_people` gives them for the `Person` of each (float64 joints, float32 confidences)."""
    for file_id, joints_blob, conf_blob in rows:
        # joined, two damaged rows could make up for each other and shift the others
        if len(joints_blob) != NUM_JOINTS * 3 * 4 or len(conf_blob) != NUM_JOINTS * 4:
            raise ValueError(f"the saved person of file {file_id} is damaged")
    joints = np.empty((len(rows), NUM_JOINTS, 3), dtype=np.float64)
    conf = np.empty((len(rows), NUM_JOINTS), dtype=np.float32)
    for at in range(0, len(rows), _STACK_ROWS):  # in parts: joined at once is another whole copy
        part = rows[at:at + _STACK_ROWS]
        joints[at:at + len(part)] = np.frombuffer(
            b"".join(r[1] for r in part), dtype="<f4").reshape(-1, NUM_JOINTS, 3)
        conf[at:at + len(part)] = np.frombuffer(
            b"".join(r[2] for r in part), dtype="<f4").reshape(-1, NUM_JOINTS)
    return joints, conf


def _stamp_or_none(path: str) -> tuple[int, int] | None:
    """(size, modified time) of a file as an analysis of it stores them; None when it is gone."""
    try:
        st = os.stat(path)
    except (OSError, ValueError):
        return None
    return st.st_size, storable_mtime(st.st_mtime_ns)


def load_reference_set(
    data_dir: str | Path, library_name: str, engine_id: str, has_joint_conf: bool
) -> ReferenceSet:
    """Read a library's membership and saved analyses of `engine_id`, `os.stat` each member, sort
    the files into groups, stack the first person of every scorable file and work out the
    references' facing. Nothing depends on the query. Writes nothing.
    Raises LibraryError if there is no database and LibraryNotFound for an unknown name.
    """
    library_name = library_name.strip()
    conn = connect_readonly(data_dir)
    # Plain tuples of just the columns used: a sqlite3.Row or an os.stat_result per file costs
    # several times as much, and there is one of each per file.
    conn.row_factory = None
    try:
        # One read transaction (a WAL snapshot) for every query below, so a commit by `index` or
        # `library remove` in another process cannot give a mix of old and new rows.
        conn.execute("BEGIN")
        lib = conn.execute("SELECT id, name FROM libraries WHERE name = ?", (library_name,)).fetchone()
        if lib is None:
            raise LibraryNotFound(f"no library named {library_name!r}")
        lid, library_real_name = lib
        members = [(m[0], m[1], m[2]) for m in conn.execute(MEMBERS_SQL, (lid,))]  # (id, key, path)
        file_ids = (
            "SELECT sf.file_id FROM source_files sf JOIN sources s ON s.id = sf.source_id "
            "WHERE s.library_id = ?"
        )
        # file id -> ((size, mtime_ns), status, error) of this engine's analysis
        analyses: dict[int, tuple[tuple[Any, Any], str, str | None]] = {}
        # file id -> [(engine id, (size, mtime_ns))] of the other engines' (not a failed one)
        other_by_file: dict[int, list[tuple[str, tuple[Any, Any]]]] = {}
        for file_id, by, size, mtime_ns, status, error in conn.execute(
            f"SELECT file_id, engine_id, size, mtime_ns, status, error FROM analyses "
            f"WHERE file_id IN ({file_ids})", (lid,),
        ):
            if by == engine_id:
                analyses[file_id] = ((size, mtime_ns), sys.intern(status), error)
            elif status != "engine_error":
                other_by_file.setdefault(file_id, []).append((sys.intern(by), (size, mtime_ns)))
        first_people = {  # file id -> (file id, joints3d, conf)
            r[0]: r
            for r in conn.execute(
                f"SELECT file_id, joints3d, conf FROM people "
                f"WHERE engine_id = ? AND idx = 0 AND file_id IN ({file_ids})",
                (engine_id, lid),
            )
        }
        counts = dict(conn.execute(  # only the files with more than one person
            f"SELECT file_id, COUNT(*) FROM people WHERE engine_id = ? "
            f"AND file_id IN ({file_ids}) GROUP BY file_id HAVING COUNT(*) > 1", (engine_id, lid),
        ))
        conn.execute("COMMIT")  # ends the read transaction; nothing was written
        stamps = map_files(_stamp_or_none, [path for _, _, path in members])
    finally:
        if conn.in_transaction:
            conn.execute("ROLLBACK")
        conn.close()

    groups: dict[str, list[GroupEntry]] = {name: [] for name in GROUP_ORDER}
    other_engines: set[str] = set()
    to_score: list[tuple[int, str, str]] = []
    for member, stamp in zip(members, stamps, strict=True):
        file_id, key, path = member
        if stamp is None:
            groups["missing"].append(GroupEntry(path, key))
            continue
        for by, saved in other_by_file.get(file_id, ()):
            if saved == stamp:
                other_engines.add(by)
        saved, status, error = analyses.get(file_id, (None, "", None))
        if saved != stamp:
            groups["not_analysed"].append(GroupEntry(path, key))
        elif status == "engine_error":
            groups["engine_error"].append(GroupEntry(path, key, error))
        elif status == "unreadable":
            groups["unreadable"].append(GroupEntry(path, key, error))
        elif status == "no_person":
            groups["no_person"].append(GroupEntry(path, key))
        elif file_id in first_people:
            to_score.append(member)
        else:  # status ok but no person saved: cannot be scored, treat as not analysed
            groups["not_analysed"].append(GroupEntry(path, key))

    member_count = len(members)
    del members, stamps, other_by_file  # one per file each: not needed beside the arrays
    people = [first_people[fid] for fid, _, _ in to_score]
    del first_people
    ref_joints, ref_conf = _stack_saved(people)
    del people
    faces = facing_batch(ref_joints, ref_conf, has_joint_conf=has_joint_conf)
    seen = ref_conf >= CONF_THRESHOLD
    arms = seen[:, _ARM_JOINTS].all(axis=1).tolist()
    legs = seen[:, _LEG_JOINTS].all(axis=1).tolist()
    # One listing of the thumbnails folder instead of one stat per reference.
    thumb_folder = str(thumbs_dir(data_dir))
    try:
        with os.scandir(thumb_folder) as entries:
            thumb_files = {e.name for e in entries if e.is_file()}
    except OSError:
        thumb_files = set()
    rows = []
    for i, (file_id, key, path) in enumerate(to_score):
        face = faces.facing(i)
        name = thumb_name(key, *analyses[file_id][0])
        rows.append(ReferenceRow(
            file_id=int(file_id), key=key, path=path,
            thumbnail=os.path.join(thumb_folder, name) if name in thumb_files else None,
            people_in_reference=counts.get(file_id, 1),
            reference_facing=None if face is None else sys.intern(face.label),
            reference_yaw_deg=None if face is None else face.yaw_deg,
            arms_in_frame=arms[i],
            legs_in_frame=legs[i],
        ))
    for arr in (ref_joints, ref_conf):  # the set is shared between threads: never written
        arr.flags.writeable = False
    return ReferenceSet(
        library=library_real_name, engine_id=engine_id, has_joint_conf=has_joint_conf,
        members=member_count, groups=groups, other_engines=tuple(sorted(other_engines)),
        ref_joints=ref_joints, ref_conf=ref_conf, rows=tuple(rows),
    )


class LastComparison:
    """The part of the last ranking that the weights do not change, for a caller that ranks one
    set against one query again and again while a slider moves. For one thread. It keeps neither
    the set nor the query alive, and is emptied when the set is freed."""

    def __init__(self) -> None:
        self._last: tuple[weakref.ref, weakref.ref, bool, BatchComparison] | None = None

    def get(self, refset: ReferenceSet, query: Person, allow_mirror: bool) -> BatchComparison:
        last = self._last
        if last is not None and last[0]() is refset and last[1]() is query and last[2] == allow_mirror:
            return last[3]
        last = self._last = None  # freed before the next one is made
        compared = _compare(refset, query, allow_mirror)
        self._last = (weakref.ref(refset, self._set_freed), weakref.ref(query), allow_mirror, compared)
        return compared

    def _set_freed(self, ref: weakref.ref) -> None:
        last = self._last
        if last is not None and last[0] is ref:
            self._last = None


def _compare(refset: ReferenceSet, query: Person, allow_mirror: bool) -> BatchComparison:
    return compare_batch(
        query, refset.ref_joints, refset.ref_conf, allow_mirror, has_joint_conf=refset.has_joint_conf,
        limbs=False,  # the ranking shows the totals only
    )


def rank_references(
    refset: ReferenceSet,
    query: Person,
    *,
    weights: ScoreWeights = ScoreWeights(),
    allow_mirror: bool = True,
    last: LastComparison | None = None,
) -> RankResult:
    """Score a loaded ReferenceSet against `query`, best match first. Touches no database and no
    file, never changes `refset`, and may be called again with other weights from any thread.
    With `last` (one per thread) a call that changes only the weights reuses the comparison of the
    call before; the result is the same."""
    t0 = time.perf_counter()
    compared = (_compare(refset, query, allow_mirror) if last is None
                else last.get(refset, query, allow_mirror))
    scores = weigh_batch(compared, weights)
    scoring_seconds = time.perf_counter() - t0

    groups: dict[str, list[GroupEntry]] = {
        name: list(refset.groups.get(name, ())) for name in GROUP_ORDER
    }
    ranked: list[RankedEntry] = []
    # tolist() gives plain Python types (float, bool, int): the entries go to json.dumps.
    values = zip(refset.rows, *(a.tolist() for a in (
        scores.ok, scores.total, scores.pose, scores.facing, scores.facing_angle_deg,
        scores.mirrored, scores.limbs_compared, scores.facing_uncertain,
    )))
    for row, ok, total, pose, facing, angle, mirrored, limbs, uncertain in values:
        if not ok:
            groups["not_enough_body"].append(GroupEntry(row.path, row.key))
            continue
        ranked.append(RankedEntry(
            path=row.path, key=row.key, total=total, pose=pose, facing=facing,
            facing_angle_deg=angle, mirrored=mirrored, limbs_compared=limbs,
            facing_uncertain=uncertain,
            reference_facing=row.reference_facing,
            reference_yaw_deg=row.reference_yaw_deg,
            people_in_reference=row.people_in_reference,
            thumbnail=row.thumbnail,
            file_id=row.file_id,
            arms_in_frame=row.arms_in_frame,
            legs_in_frame=row.legs_in_frame,
        ))
    # Equal totals stay in the order of `refset.rows`, which is key order.
    ranked.sort(key=attrgetter("total"), reverse=True)
    for entries in groups.values():
        entries.sort(key=lambda e: e.key)

    return RankResult(
        library=refset.library, engine_id=refset.engine_id,
        settings={
            "pose_weight": weights.pose, "facing_weight": weights.facing,
            "combine": weights.combine, "allow_mirror": allow_mirror,
            "has_joint_conf": refset.has_joint_conf,
        },
        members=refset.members, scored=len(refset.rows), scoring_seconds=scoring_seconds,
        ranked=ranked, groups=groups, other_engines=list(refset.other_engines),
    )


def rank_library(
    data_dir: str | Path,
    library_name: str,
    engine_id: str,
    has_joint_conf: bool,
    query: Person,
    *,
    weights: ScoreWeights = ScoreWeights(),
    allow_mirror: bool = True,
) -> RankResult:
    """Rank the members of a library against `query`, best match first.

    Reads the stored membership and the saved analyses of `engine_id` only (never another
    engine's numbers). Each member file is `os.stat`-ed: a file that is gone is in the group
    `missing`; a file whose size or modified time differs from the saved analysis is in
    `not_analysed` until `index` runs again. Writes nothing.
    Raises LibraryError if there is no database and LibraryNotFound for an unknown name.
    This is `rank_references(load_reference_set(...), ...)`; a window that scores the same
    library many times calls the two parts itself.
    """
    refset = load_reference_set(data_dir, library_name, engine_id, has_joint_conf)
    return rank_references(refset, query, weights=weights, allow_mirror=allow_mirror)
