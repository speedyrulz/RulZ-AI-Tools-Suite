"""Ranking a library against one query person, from the saved analyses only (docs/library.md).

Nothing here writes: the database is opened read-only, the folders of the library are not
walked, no thumbnail is made, and a reference file is only `os.stat`-ed.
"""

from __future__ import annotations

import math
import os
import time
import weakref
from dataclasses import dataclass, field
from operator import attrgetter
from pathlib import Path
from typing import Any

import numpy as np

from posematch.contract import NUM_JOINTS, Person, ScoreWeights
from posematch.scoring import BatchComparison, compare_batch, facing_batch, weigh_batch

from .files import map_files
from .store import (
    LibraryNotFound,
    MEMBERS_SQL,
    connect_readonly,
    storable_mtime,
)
from .thumbs import thumb_name, thumbs_dir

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
            "ranked": [_clean({k: v for k, v in vars(e).items() if k != "file_id"}) for e in self.ranked],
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


def _stored_valid(a, stat_result: os.stat_result) -> bool:
    return (
        a["status"] != "engine_error"
        and a["size"] == stat_result.st_size
        and a["mtime_ns"] == storable_mtime(stat_result.st_mtime_ns)
    )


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


@dataclass(frozen=True)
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


def _stack_saved(rows: list[Any]) -> tuple[np.ndarray, np.ndarray]:
    """The joints and confidences of saved people rows, as `stack_people` gives them for the
    `Person` of each row (float64 joints, float32 confidences), read from the blobs in one go."""
    n = len(rows)
    for r in rows:  # joined, two damaged rows could make up for each other and shift the others
        if len(r["joints3d"]) != NUM_JOINTS * 3 * 4 or len(r["conf"]) != NUM_JOINTS * 4:
            raise ValueError(f"the saved person of file {r['file_id']} is damaged")
    joints = np.frombuffer(b"".join(r["joints3d"] for r in rows), dtype="<f4")
    conf = np.frombuffer(b"".join(r["conf"] for r in rows), dtype="<f4")
    return (
        joints.reshape(n, NUM_JOINTS, 3).astype(np.float64),
        conf.reshape(n, NUM_JOINTS).astype(np.float32),
    )


def _stat_or_none(path: str) -> os.stat_result | None:
    try:
        return os.stat(path)
    except (OSError, ValueError):
        return None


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
    try:
        # One read transaction (a WAL snapshot) for every query below, so a commit by `index` or
        # `library remove` in another process cannot give a mix of old and new rows.
        conn.execute("BEGIN")
        lib = conn.execute("SELECT id, name FROM libraries WHERE name = ?", (library_name,)).fetchone()
        if lib is None:
            raise LibraryNotFound(f"no library named {library_name!r}")
        lid = int(lib["id"])
        members = conn.execute(MEMBERS_SQL, (lid,)).fetchall()
        file_ids = (
            "SELECT sf.file_id FROM source_files sf JOIN sources s ON s.id = sf.source_id "
            "WHERE s.library_id = ?"
        )
        analyses: dict[int, Any] = {}
        other_by_file: dict[int, list[Any]] = {}
        for a in conn.execute(
            f"SELECT file_id, engine_id, size, mtime_ns, status, error FROM analyses "
            f"WHERE file_id IN ({file_ids})", (lid,),
        ):
            if a["engine_id"] == engine_id:
                analyses[a["file_id"]] = a
            else:
                other_by_file.setdefault(a["file_id"], []).append(a)
        first_people = {
            r["file_id"]: r
            for r in conn.execute(
                f"SELECT file_id, joints3d, conf FROM people "
                f"WHERE engine_id = ? AND idx = 0 AND file_id IN ({file_ids})",
                (engine_id, lid),
            )
        }
        counts = {
            r["file_id"]: int(r["n"])
            for r in conn.execute(
                f"SELECT file_id, COUNT(*) AS n FROM people WHERE engine_id = ? "
                f"AND file_id IN ({file_ids}) GROUP BY file_id", (engine_id, lid),
            )
        }
        conn.execute("COMMIT")  # ends the read transaction; nothing was written
        stats = dict(zip(
            [m["id"] for m in members], map_files(_stat_or_none, [m["path"] for m in members]), strict=True))
        # Rows are read in full before the connection closes; the stat calls above are done.
        member_rows = [(m["id"], m["key"], m["path"]) for m in members]
        library_real_name = lib["name"]
    finally:
        if conn.in_transaction:
            conn.execute("ROLLBACK")
        conn.close()

    groups: dict[str, list[GroupEntry]] = {name: [] for name in GROUP_ORDER}
    other_engines: set[str] = set()
    to_score: list[tuple[int, str, str]] = []
    for file_id, key, path in member_rows:
        st = stats[file_id]
        if st is None:
            groups["missing"].append(GroupEntry(path, key))
            continue
        for a in other_by_file.get(file_id, ()):
            if _stored_valid(a, st):
                other_engines.add(a["engine_id"])
        a = analyses.get(file_id)
        if a is None or a["size"] != st.st_size or a["mtime_ns"] != storable_mtime(st.st_mtime_ns):
            groups["not_analysed"].append(GroupEntry(path, key))
        elif a["status"] == "engine_error":
            groups["engine_error"].append(GroupEntry(path, key, a["error"]))
        elif a["status"] == "unreadable":
            groups["unreadable"].append(GroupEntry(path, key, a["error"]))
        elif a["status"] == "no_person":
            groups["no_person"].append(GroupEntry(path, key))
        elif file_id in first_people:
            to_score.append((file_id, key, path))
        else:  # status ok but no person saved: cannot be scored, treat as not analysed
            groups["not_analysed"].append(GroupEntry(path, key))

    ref_joints, ref_conf = _stack_saved([first_people[fid] for fid, _, _ in to_score])
    faces = facing_batch(ref_joints, ref_conf, has_joint_conf=has_joint_conf)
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
        a = analyses[file_id]
        name = thumb_name(key, a["size"], a["mtime_ns"])
        rows.append(ReferenceRow(
            file_id=int(file_id), key=key, path=path,
            thumbnail=os.path.join(thumb_folder, name) if name in thumb_files else None,
            people_in_reference=counts.get(file_id, 1),
            reference_facing=None if face is None else face.label,
            reference_yaw_deg=None if face is None else face.yaw_deg,
        ))
    for arr in (ref_joints, ref_conf):  # the set is shared between threads: never written
        arr.flags.writeable = False
    return ReferenceSet(
        library=library_real_name, engine_id=engine_id, has_joint_conf=has_joint_conf,
        members=len(member_rows), groups=groups, other_engines=tuple(sorted(other_engines)),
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
        query, refset.ref_joints, refset.ref_conf, allow_mirror, has_joint_conf=refset.has_joint_conf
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
