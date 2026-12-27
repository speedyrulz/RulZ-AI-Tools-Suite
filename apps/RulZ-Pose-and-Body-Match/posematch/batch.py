"""Batch matching, the part without a window: many input images, each matched against one library
(docs/library.md section 15). Pure functions and plain records, no Qt; the window's engine thread
(``posematch.ui.engine_host``) runs them.

One input is matched by the same functions as a normal search: the person is changed by the query
options, ranked by ``rank_references`` and filtered by ``visible_entries``. So a batch of one image
gives what a search with the same settings shows. Nothing is written and no image is changed.
"""

from __future__ import annotations

import dataclasses
import os
from dataclasses import dataclass, field
from typing import Any, Callable

from posematch.contract import Person, ScoreWeights
from posematch.engine.errors import EngineAnalyseError, WorkerCrashed
from posematch.engine.prominence import sort_by_prominence
from posematch.imageio import ImageReadError
from posematch.library.grouping import GROUP_LIMIT, group_similar
from posematch.library.rank import RankedEntry, ReferenceSet, rank_references
from posematch.library.view import ViewFilters, visible_entries
from posematch.query_options import QueryOptions, adjust_query

DEFAULT_TOP_N = 3
# The statuses of a BatchRow are the names the library uses for a file.
ROW_STATUSES = ("ok", "no_person", "not_enough_body", "unreadable", "engine_error")
NO_PERSON = "No person found in this image."
NOT_ENOUGH_BODY = "Not enough of the body is visible to compare."
NOTHING_PASSES = "No match passes the filters."
_GROUP_FIRST = 64  # how many results are grouped first; more only when that gives too few groups


@dataclass(frozen=True)
class BatchSettings:
    """Everything a ranking and its filters depend on, as it was when the batch was started. Every
    part is frozen, so a slider moved later changes nothing in a running batch.

    top_n   how many matches each input keeps; with `group`, how many groups.
    group   fold near-identical matches and keep only each group's best (`group_limit`, 0 to 100).
    """

    weights: ScoreWeights = ScoreWeights()
    allow_mirror: bool = True
    everyone: bool = False
    query: QueryOptions = QueryOptions()
    filters: ViewFilters = ViewFilters()
    top_n: int = DEFAULT_TOP_N
    group: bool = False
    group_limit: float = GROUP_LIMIT

    def __post_init__(self) -> None:
        if self.top_n < 1:
            raise ValueError(f"top_n must be at least 1, got {self.top_n}")
        if not 0.0 <= self.group_limit <= 100.0:  # also NaN
            raise ValueError(f"the group limit must be from 0 to 100, got {self.group_limit}")


@dataclass(frozen=True)
class BatchRow:
    """What one input of a batch gave. It holds no decoded image and no full ranking.

    index    its position in the batch's paths.
    status   one of ROW_STATUSES.
    error    a sentence about the row, "" when there is nothing to say. An "ok" row without
             entries says NOTHING_PASSES here.
    people   the people found, most prominent first, to choose another one later.
    width    of the upright picture, 0 when it was not analysed; `height` too.
    person   which of `people` was matched.
    entries  the matches, best first, at most `top_n`.
    """

    index: int
    path: str
    status: str
    error: str = ""
    people: tuple[Person, ...] = ()
    width: int = 0
    height: int = 0
    person: int = 0
    entries: tuple[RankedEntry, ...] = ()


@dataclass(frozen=True)
class BatchSummary:
    """How a batch went. `done` is the number of rows given out and `counts` how many of each status;
    `stopped` is True when it ended before its last input."""

    total: int
    done: int = 0
    counts: dict[str, int] = field(default_factory=dict)
    stopped: bool = False
    seconds: float = 0.0


def _best_of_groups(
    refset: ReferenceSet, entries: list[RankedEntry], settings: BatchSettings,
) -> list[RankedEntry]:
    """The best entry of each of the first `top_n` groups of `entries`, as group_similar makes them.
    Only the top of the list is grouped, and more of it while that gives too few groups: whether a
    result starts a group depends only on the ones above it."""
    size = max(_GROUP_FIRST, 4 * settings.top_n)
    while True:
        part = entries[:size]
        rows = [e.row for e in part]
        found = group_similar(
            [(e.file_id, e.person, e.mirrored) for e in part], refset.ref_joints[rows], refset.ref_conf[rows],
            has_joint_conf=refset.has_joint_conf, limit=settings.group_limit, most=settings.top_n,
        )
        best = [part[g[0]] for g in found.groups] + [part[i] for i in found.singles]
        if len(best) >= settings.top_n or len(part) == len(entries):
            return best[:settings.top_n]
        size *= 4


def _match(refset: ReferenceSet, person: Person, settings: BatchSettings) -> tuple[list[RankedEntry], bool]:
    """The shown entries, and whether the person could be compared with any reference."""
    shown: list[RankedEntry] = []

    def enough(people: list[RankedEntry]) -> bool:
        """What is shown of the best people so far; whether more of them could change it."""
        nonlocal shown
        if settings.group:
            passing = visible_entries(people, settings.filters, len(people))
            shown = _best_of_groups(refset, passing, settings)
        else:
            shown = visible_entries(people, settings.filters, settings.top_n)
        return len(shown) >= settings.top_n or people[-1].total < settings.filters.min_score

    result = rank_references(
        refset, adjust_query(person, settings.query), weights=settings.weights,
        allow_mirror=settings.allow_mirror, everyone=settings.everyone, enough=enough,
    )
    return shown, bool(result.ranked)


def match_input(refset: ReferenceSet, person: Person, settings: BatchSettings) -> list[RankedEntry]:
    """The matches of one input person: best first, at most `top_n`."""
    return _match(refset, person, settings)[0]


def match_row(refset: ReferenceSet, row: BatchRow, person: int, settings: BatchSettings) -> BatchRow:
    """`row` with person number `person` of its people matched: a new row."""
    if not 0 <= person < len(row.people):
        raise ValueError(f"the row has {len(row.people)} people, no person {person}")
    entries, comparable = _match(refset, row.people[person], settings)
    if not comparable:
        status, error = "not_enough_body", NOT_ENOUGH_BODY
    else:
        status, error = "ok", "" if entries else NOTHING_PASSES
    return dataclasses.replace(row, status=status, error=error, person=person, entries=tuple(entries))


def analyse_row(
    runner: Any, index: int, path: str, next_path: str | None, *,
    should_stop: Callable[[], bool], on_event: Callable[[str], None],
    describe: Callable[[BaseException], str],
) -> tuple[BatchRow, BaseException | None]:
    """Analyse one input, by the rules of an analysis run (library.index). Returns its row, not
    matched yet (a row with people still needs `match_row`), and the exception when the engine
    failed on it, which counts toward the errors in a row that end a batch.

    A file that is not there is "unreadable" and the runner is not asked.
    A load error, NotEnoughVramError and WorkerStopped propagate: they are not this image's fault.
    When reading `next_path` ahead may be what broke this image (the worker ended, or memory ran
    out), it is tried once more on its own, unless `should_stop()`. `describe` gives the sentence of
    an engine error."""
    try:
        os.stat(path)
    except (OSError, ValueError) as exc:
        reason = getattr(exc, "strerror", None) or exc
        return BatchRow(index, path, "unreadable", f"cannot read {path}: {reason}"), None
    try:
        found = None
        try:
            found = runner.analyse_file(path, on_event=on_event, next_path=next_path)
        except EngineAnalyseError as exc:
            if (
                next_path is None
                or not (isinstance(exc, WorkerCrashed)
                        or (exc.type_name == "MemoryError" and exc.stage == "engine"))
                or should_stop()
            ):
                raise
        if found is None:  # outside the except block, which would keep the failed try's image
            found = runner.analyse_file(path, on_event=on_event)
    except ImageReadError as exc:
        # As in an analysis: a passing reason (a locked file, a network fault) is not "unreadable",
        # and the engine did not fail.
        return BatchRow(index, path, "engine_error" if exc.temporary else "unreadable", str(exc)), None
    except EngineAnalyseError as exc:
        return BatchRow(index, path, "engine_error", describe(exc)), exc.__cause__ or exc
    people = tuple(sort_by_prominence(found.people, found.width, found.height))
    row = BatchRow(
        index, path, "ok" if people else "no_person", "" if people else NO_PERSON,
        people, found.width, found.height,
    )
    return row, None
