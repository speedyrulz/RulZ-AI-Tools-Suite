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
from array import array
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Iterable

import numpy as np

from posematch.contract import CONF_THRESHOLD, JOINT_INDEX, NUM_JOINTS, Box, Person, ScoreWeights
from posematch.scoring import BatchComparison, compare_batch, facing_batch, weigh_batch
from posematch.scoring.facing import facing_label

from .files import map_files, with_tick
from .store import (
    LibraryNotFound,
    MEMBERS_SQL,
    connect_readonly,
    storable_mtime,
)
from .thumbs import thumb_name, thumbs_dir

_STACK_ROWS = 4096  # saved people turned into arrays at a time
_TOP_ROWS = 512  # entries made before a caller that wants the top only is asked whether it has enough
# Another person of a picture is left out when the longer side of their box is less than this part of
# the main person's: somebody far in the background. The longer side, so that someone who lies or
# crouches beside a standing person counts. A starting value.
MIN_OTHER_SIZE = 0.25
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


@dataclass(frozen=True, slots=True)
class ReferenceRow:
    """One scorable person of a ReferenceSet, in the row order of the stacked arrays."""

    file_id: int
    key: str
    path: str
    thumbnail: str | None
    people_in_reference: int  # all that were saved, also the ones left out as too small
    reference_facing: str | None  # plain-words label of the person's facing
    reference_yaw_deg: float | None
    arms_in_frame: bool  # both shoulders, elbows and wrists seen
    legs_in_frame: bool  # both hips, knees and ankles seen
    person: int  # the saved idx, 0 = most prominent


@dataclass(frozen=True)
class SavedPlaces:
    """Where the people of a ReferenceSet are in their pictures, in its row order. Arrays, because a
    box and a size as Python tuples in every row or RankedEntry would make a large set or ranking a
    third bigger."""

    boxes: np.ndarray  # (N, 4) float64: x0, y0, x1, y1
    sizes: np.ndarray  # (N, 2): width, height of the picture, 0 when not saved

    def box(self, row: int) -> Box | None:
        x0, y0, x1, y1 = self.boxes[row].tolist()
        return (x0, y0, x1, y1) if 0 < x1 - x0 < math.inf and 0 < y1 - y0 < math.inf else None

    def image_size(self, row: int) -> tuple[int, int] | None:
        width, height = self.sizes[row].tolist()
        return (width, height) if width > 0 and height > 0 else None


class _Looked:
    """A field of RankedEntry that is given either as its value or as the SavedPlaces to look it up
    in when it is read. A ranking gives the latter: it makes an entry per person at every slider
    step, and only the few that are shown are ever asked for these fields."""

    def __set_name__(self, owner: type, name: str) -> None:
        self._name, self._kept = name, "_" + name

    def __get__(self, entry: Any, owner: type | None = None) -> Any:
        if entry is None:
            return None  # the field's default
        value = getattr(entry, self._kept)
        if isinstance(value, SavedPlaces):
            return getattr(value, self._name)(entry.row)
        return value

    def __set__(self, entry: Any, value: Any) -> None:
        setattr(entry, self._kept, value)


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
    # Nor are these. Which saved person of the picture it is, 0 = most prominent:
    person: int = 0
    # x0, y0, x1, y1 in pixels of the upright picture; None when not usable (not finite, no height
    # or no width):
    box: Box | None = _Looked()  # type: ignore[assignment]
    # width and height of the upright picture; None when not saved:
    image_size: tuple[int, int] | None = _Looked()  # type: ignore[assignment]
    # the row in the arrays of the ReferenceSet it was ranked from; -1 when made by hand:
    row: int = -1


_NOT_IN_DICT = frozenset({"file_id", "arms_in_frame", "legs_in_frame", "person", "_box", "_image_size", "row"})


@dataclass
class GroupEntry:
    path: str
    key: str
    error: str | None = None  # stored error text (engine_error and unreadable only)


@dataclass
class RankResult:
    """A ranking. `ranked` has one entry per file. `people` has every scored person, best first: the
    same list as `ranked` unless everyone in a picture was scored; not in to_dict()."""

    library: str
    engine_id: str
    settings: dict[str, Any]
    members: int
    scored: int
    scoring_seconds: float
    ranked: list[RankedEntry] = field(default_factory=list)
    groups: dict[str, list[GroupEntry]] = field(default_factory=dict)
    other_engines: list[str] = field(default_factory=list)
    people: list[RankedEntry] = None  # type: ignore[assignment]  # None: the list `ranked`

    def __post_init__(self) -> None:
        if self.people is None:
            self.people = self.ranked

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


@dataclass(frozen=True)
class ReferenceSet:
    """What `rank_references` needs from the database, loaded once (see `load_reference_set`).

    It holds no database connection and is never changed after it is built (the arrays are
    read-only), so one set may be scored many times, from any thread. `groups` holds every group
    except `not_enough_body`, which depends on the query; do not modify it.

    The arrays and `rows` have the main person (idx 0) of each scorable file first, sorted by the
    file's key, then the other people, sorted by key and idx. Row `i` belongs to the file whose main
    person is row `file_of[i]`.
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
    main_people: int  # how many rows are main people: the number of scorable files
    file_of: np.ndarray
    places: SavedPlaces

    @property
    def scored(self) -> int:
        """The number of scorable files."""
        return self.main_people


def _damaged(person: tuple[Any, ...]) -> bool:
    """Whether a saved person, (file id, joints3d blob, conf blob, ...), has not the bytes it should."""
    return any(
        not isinstance(blob, bytes) or len(blob) != numbers * 4
        for blob, numbers in ((person[1], NUM_JOINTS * 3), (person[2], NUM_JOINTS))
    )


def _stack_saved(rows: list[tuple[Any, ...]]) -> tuple[np.ndarray, np.ndarray]:
    """The joints and confidences of saved people, given as (file id, joints3d blob, conf blob, ...),
    as `stack_people` gives them for the `Person` of each (float64 joints, float32 confidences)."""
    for row in rows:
        # joined, two damaged rows could make up for each other and shift the others
        if _damaged(row):
            raise ValueError(f"the saved person of file {row[0]} is damaged")
    joints = np.empty((len(rows), NUM_JOINTS, 3), dtype=np.float64)
    conf = np.empty((len(rows), NUM_JOINTS), dtype=np.float32)
    for at in range(0, len(rows), _STACK_ROWS):  # in parts: joined at once is another whole copy
        part = rows[at:at + _STACK_ROWS]
        joints[at:at + len(part)] = np.frombuffer(
            b"".join(r[1] for r in part), dtype="<f4").reshape(-1, NUM_JOINTS, 3)
        conf[at:at + len(part)] = np.frombuffer(
            b"".join(r[2] for r in part), dtype="<f4").reshape(-1, NUM_JOINTS)
    return joints, conf


def _of_files(wanted: np.ndarray, read: Iterable[int], values: array, width: int) -> np.ndarray:
    """The rows of the `wanted` files (ids) in `values`, which has `width` numbers for each file of
    `read`, in that order."""
    read_ids = np.fromiter(read, dtype=np.int64)
    order = np.argsort(read_ids)
    return np.array(values).reshape(-1, width)[order[np.searchsorted(read_ids, wanted, sorter=order)]]


def _longer_sides(boxes: np.ndarray) -> np.ndarray:
    """The longer side of each box, NaN when it is not usable (not finite, or without a width or
    height)."""
    with np.errstate(invalid="ignore", over="ignore"):
        sides = boxes[:, 2:] - boxes[:, :2]
        return np.where((np.isfinite(sides) & (sides > 0)).all(axis=1), sides.max(axis=1), np.nan)


def _others_to_score(
    others: list[tuple[Any, ...]], row_of: dict[int, int], main_boxes: np.ndarray
) -> list[tuple[Any, ...]]:
    """Of the people (file id, joints3d, conf, x0, y0, x1, y1, idx) that are not the main one of
    their file: those of the files in `row_of` (file id -> row of the main person and their box) who
    are not much smaller than the main person, by row and idx. A damaged one is left out: a new analysis
    would skip the unchanged file, so an error could not be got rid of."""
    others = sorted(
        (p for p in others if p[0] in row_of and not _damaged(p)), key=lambda p: (row_of[p[0]], p[7]))
    if not others:
        return []
    size = _longer_sides(np.array([p[3:7] for p in others], dtype=np.float64))
    main_size = _longer_sides(main_boxes)[[row_of[p[0]] for p in others]]
    too_small = size < MIN_OTHER_SIZE * main_size  # False with a NaN
    return [p for p, small in zip(others, too_small.tolist()) if not small]


def _stamp_or_none(path: str) -> tuple[int, int] | None:
    """(size, modified time) of a file as an analysis of it stores them; None when it is gone."""
    try:
        st = os.stat(path)
    except (OSError, ValueError):
        return None
    return st.st_size, storable_mtime(st.st_mtime_ns)


def load_reference_set(
    data_dir: str | Path, library_name: str, engine_id: str, has_joint_conf: bool,
    tick: Callable[[], None] | None = None,
) -> ReferenceSet:
    """Read a library's membership and saved analyses of `engine_id`, `os.stat` each member, sort
    the files into groups, stack the saved people of every scorable file (the main ones first, the
    others without the much smaller ones) and work out their facing. Nothing depends on the query.
    Writes nothing. `tick` is called now and then on this thread while the files are looked at, which
    takes long on a slow drive; an exception of it ends the load.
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
        sizes = array("q")  # width, height of the picture of each analysis, 0 when not saved
        for file_id, by, size, mtime_ns, status, error, width, height in conn.execute(
            f"SELECT file_id, engine_id, size, mtime_ns, status, error, CAST(IFNULL(width, 0) AS INTEGER), "
            f"CAST(IFNULL(height, 0) AS INTEGER) FROM analyses "
            f"WHERE file_id IN ({file_ids})", (lid,),
        ):
            if by == engine_id:
                analyses[file_id] = ((size, mtime_ns), sys.intern(status), error)
                sizes.extend((width, height))
            elif status != "engine_error":
                other_by_file.setdefault(file_id, []).append((sys.intern(by), (size, mtime_ns)))
        # A box that is no number at all is read as 0.
        saved_people = (
            f"SELECT file_id, joints3d, conf, CAST(x0 AS REAL), CAST(y0 AS REAL), CAST(x1 AS REAL), "
            f"CAST(y1 AS REAL), idx FROM people WHERE engine_id = ? AND file_id IN ({file_ids}) AND idx "
        )
        first_people: dict[int, tuple[int, bytes, bytes]] = {}  # file id -> (file id, joints3d, conf)
        boxes = array("d")  # x0, y0, x1, y1 of each, in the same order
        for file_id, joints, conf, x0, y0, x1, y1, _ in conn.execute(saved_people + "= 0", (engine_id, lid)):
            first_people[file_id] = (file_id, joints, conf)
            boxes.extend((x0, y0, x1, y1))
        others = conn.execute(saved_people + "> 0", (engine_id, lid)).fetchall()
        conn.execute("COMMIT")  # ends the read transaction; nothing was written
        ask = _stamp_or_none if tick is None else with_tick(_stamp_or_none, tick)
        stamps = map_files(ask, [path for _, _, path in members])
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
    main_people = len(to_score)
    people: list[tuple[Any, ...]] = [first_people[fid] for fid, _, _ in to_score]
    ids = np.array([fid for fid, _, _ in to_score], dtype=np.int64)
    place, size = _of_files(ids, first_people, boxes, 4), _of_files(ids, analyses, sizes, 2)
    del first_people, boxes, sizes
    saved_beside = Counter(p[0] for p in others)
    row_of = {fid: i for i, (fid, _, _) in enumerate(to_score)} if others else {}
    others = _others_to_score(others, row_of, place)
    file_of = np.array([*range(main_people), *(row_of[p[0]] for p in others)], dtype=np.int32)
    persons = [0] * main_people + [p[7] for p in others]
    if others:
        people += others
        place = np.concatenate((place, np.array([p[3:7] for p in others], dtype=np.float64)))
        size = size[file_of]
    del others, row_of
    ref_joints, ref_conf = _stack_saved(people)
    del people
    places = SavedPlaces(boxes=place, sizes=size)
    del ids, place, size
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
    rows: list[ReferenceRow] = []
    each = zip(file_of.tolist(), persons, faces.valid.tolist(), faces.yaw_deg.tolist(), arms, legs)
    for i, (at, person, faces_somewhere, yaw, has_arms, has_legs) in enumerate(each):
        file_id, key, path = to_score[at]
        if i < main_people:
            name = thumb_name(key, *analyses[file_id][0])
            thumbnail = os.path.join(thumb_folder, name) if name in thumb_files else None
        else:
            thumbnail = rows[at].thumbnail
        rows.append(ReferenceRow(  # by position: with names it takes a third longer
            int(file_id), key, path, thumbnail,
            saved_beside.get(file_id, 0) + 1,  # people_in_reference
            sys.intern(facing_label(yaw)) if faces_somewhere else None,
            yaw if faces_somewhere else None,
            has_arms, has_legs, person,
        ))
    for arr in (ref_joints, ref_conf, file_of, *vars(places).values()):
        arr.flags.writeable = False  # the set is shared between threads: never written
    return ReferenceSet(
        library=library_real_name, engine_id=engine_id, has_joint_conf=has_joint_conf,
        members=member_count, groups=groups, other_engines=tuple(sorted(other_engines)),
        ref_joints=ref_joints, ref_conf=ref_conf, rows=tuple(rows),
        main_people=main_people, file_of=file_of, places=places,
    )


class LastComparison:
    """The part of the last ranking that the weights do not change, for a caller that ranks one
    set against one query again and again while a slider moves. For one thread. It keeps neither
    the set nor the query alive, and is emptied when the set is freed."""

    def __init__(self) -> None:
        self._last: tuple[weakref.ref, weakref.ref, bool, BatchComparison, bool] | None = None

    def get(
        self, refset: ReferenceSet, query: Person, allow_mirror: bool, everyone: bool = False
    ) -> BatchComparison:
        last = self._last
        if (last is not None and last[0]() is refset and last[1]() is query
                and last[2] == allow_mirror and last[4] == everyone):
            return last[3]
        last = self._last = None  # freed before the next one is made
        compared = _compare(refset, query, allow_mirror, everyone)
        self._last = (
            weakref.ref(refset, self._set_freed), weakref.ref(query), allow_mirror, compared, everyone)
        return compared

    def _set_freed(self, ref: weakref.ref) -> None:
        last = self._last
        if last is not None and last[0] is ref:
            self._last = None


def _compare(refset: ReferenceSet, query: Person, allow_mirror: bool, everyone: bool) -> BatchComparison:
    n = len(refset.rows) if everyone else refset.main_people
    return compare_batch(
        query, refset.ref_joints[:n], refset.ref_conf[:n], allow_mirror,
        has_joint_conf=refset.has_joint_conf,
        limbs=False,  # the ranking shows the totals only
    )


def best_of_each_file(entries: Iterable[RankedEntry], most: int | None = None) -> list[RankedEntry]:
    """The first entry of every file, in their order: of a ranking, each file's best person. It stops
    after `most` files."""
    best: list[RankedEntry] = []
    if most is not None and most <= 0:
        return best
    seen: set[str] = set()
    for e in entries:
        if e.path not in seen:
            seen.add(e.path)
            best.append(e)
            if len(best) == most:
                break
    return best


def rank_references(
    refset: ReferenceSet,
    query: Person,
    *,
    weights: ScoreWeights = ScoreWeights(),
    allow_mirror: bool = True,
    last: LastComparison | None = None,
    everyone: bool = False,
    enough: Callable[[list[RankedEntry]], bool] | None = None,
) -> RankResult:
    """Score a loaded ReferenceSet against `query`, best match first. Touches no database and no
    file, never changes `refset`, and may be called again with other weights from any thread.
    With `last` (one per thread) a call that changes only the weights reuses the comparison of the
    call before; the result is the same.

    With `everyone` the other people of each file are scored too, each on their own, and a file is
    ranked by its best person.

    `enough` is for a caller that shows only the top: with a big set much of the time goes into making
    an entry per person. It is called with the best people so far, more of them each time, and `people`
    and `ranked` end there once it says True. It is not called when nobody could be compared."""
    everyone = everyone and len(refset.rows) > refset.main_people  # else it is the same search
    t0 = time.perf_counter()
    compared = (_compare(refset, query, allow_mirror, everyone) if last is None
                else last.get(refset, query, allow_mirror, everyone))
    scores = weigh_batch(compared, weights)
    scoring_seconds = time.perf_counter() - t0

    groups: dict[str, list[GroupEntry]] = {
        name: list(refset.groups.get(name, ())) for name in GROUP_ORDER
    }
    file_of = refset.file_of[:len(scores.ok)]
    comparable = np.zeros(refset.main_people, dtype=bool)
    comparable[file_of[scores.ok]] = True
    for i in np.flatnonzero(~comparable).tolist():
        row = refset.rows[i]
        groups["not_enough_body"].append(GroupEntry(row.path, row.key))

    order = np.flatnonzero(scores.ok)
    if everyone:  # file by file, the more prominent person first
        order = order[np.argsort(file_of[order], kind="stable")]
    # Best first. Equal totals stay as they are: by key, and within a file by idx.
    order = order[np.argsort(-scores.total[order], kind="stable")]
    columns = [
        scores.total, scores.pose, scores.facing, scores.facing_angle_deg,
        scores.mirrored, scores.limbs_compared, scores.facing_uncertain,
    ]
    people: list[RankedEntry] = []
    places = refset.places
    size = len(order) if enough is None else _TOP_ROWS
    while len(people) < len(order):
        part = order[len(people):len(people) + size]
        size = 4 * size  # so that `enough` is asked only a few times, however many it needs
        # tolist() gives plain Python types (float, bool, int): the entries go to json.dumps.
        values = zip(part.tolist(), *(c[part].tolist() for c in columns))
        for number, total, pose, facing, angle, mirrored, limbs, uncertain in values:
            row = refset.rows[number]
            people.append(RankedEntry(  # by position: with names it takes 1.7 times as long
                row.path, row.key, total, pose, facing, angle, mirrored, limbs, uncertain,
                row.reference_facing, row.reference_yaw_deg, row.people_in_reference, row.thumbnail,
                row.file_id, row.arms_in_frame, row.legs_in_frame, row.person,
                places, places,  # type: ignore[arg-type]  # box and image_size, see _Looked
                number,
            ))
        if enough is not None and enough(people):
            break
    for entries in groups.values():
        entries.sort(key=lambda e: e.key)

    return RankResult(
        library=refset.library, engine_id=refset.engine_id,
        settings={
            "pose_weight": weights.pose, "facing_weight": weights.facing,
            "combine": weights.combine, "allow_mirror": allow_mirror,
            "has_joint_conf": refset.has_joint_conf,
        },
        members=refset.members, scored=refset.scored, scoring_seconds=scoring_seconds,
        ranked=best_of_each_file(people) if everyone else people, people=people,
        groups=groups, other_engines=list(refset.other_engines),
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
