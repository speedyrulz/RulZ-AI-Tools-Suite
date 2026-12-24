"""Group similar poses in the window: which results share a tile, the thread that compares them,
the badge of such a tile and the bar over an opened group.

The comparison is ``library/grouping.py``; the grid and the opening of a group are ``results.py``.
``SimilarView`` takes the list after the filters, best person per picture, has its first
``MAX_GROUPED`` results compared on a thread of its own, and then counts "Show top" in tiles.

While an answer is on its way, or the reference set is let go and no answer can come, what is
shown is worked out from the groups known last and the list as it is now, without comparing
anything: what no longer passes leaves at once.

One daemon thread at a time compares and only the newest request counts: an older one is
cancelled and its answer dropped. The thread is given copies of the saved poses it compares, never
the reference set, so a set that was replaced is not kept in memory and is never read with the
rows of another one.
"""

from __future__ import annotations

import threading
from typing import NamedTuple

import numpy as np
from PySide6.QtCore import QObject, QPointF, QRectF, QSizeF, Qt, QTimer, Signal
from PySide6.QtGui import QFontMetrics, QPainter
from PySide6.QtWidgets import QHBoxLayout, QWidget

from posematch.library.grouping import GROUP_LIMIT, MAX_GROUPED, GroupingCache, group_similar
from posematch.library.rank import RankedEntry, ReferenceSet
from posematch.library.view import visible_entries

from . import theme
from .widgets import Button, Label

CLOSE_WAIT_S = 2.0  # at the app's close; a cancelled run ends after the comparison it is in
BADGE_FILL_ALPHA = 0.6  # the badge: 60 percent black with white text, as the mark badges
HIT_MIN = 40  # the new look: what can be pressed is not smaller than this, in pixels
# A grid of more tiles than this takes long to redraw. It then gives the answer this long to come
# before it is redrawn without it, so that the usual quick answer costs one redraw and not two.
DERIVE_AT_ONCE = 2000
DERIVE_WAIT_MS = 100
GROUPING_FAILED = "Similar poses could not be grouped, so every result is shown"


def show_text(count: int) -> str:
    """The menu entry of a tile that stands for ``count`` results."""
    return f"Show similar ({count})"


def select_all_text(count: int) -> str:
    return f"Select all similar ({count})"


def bar_text(count: int) -> str:
    """The words over an opened group."""
    return f"{count} similar poses"


def badge_text(count: int) -> str:
    """The badge of a tile that stands for ``count`` results: how many more than the one shown."""
    return f"+{count - 1}"


def badge_tip(count: int) -> str:
    more = count - 1
    if more == 1:
        return "1 more similar pose. Click the badge to see it."
    return f"{more} more similar poses. Click the badge to see them."


def summary_words(tiles: int, results: int, scored: int) -> str:
    """"40 tiles for 120 results of 300 scored": the results are the ones the tiles stand for."""
    return (f"{tiles} {'tile' if tiles == 1 else 'tiles'} for {results} "
            f"{'result' if results == 1 else 'results'} of {scored} scored")


MORE_WORDS = f"first {MAX_GROUPED} grouped"


# -- the badge ----------------------------------------------------------------------------------
def badge_rect(picture: QRectF, count: int) -> QRectF:
    """The badge in the top left corner of the thumbnail ``picture``, as high as the mark badges."""
    height, inset, pad = theme.pick(24, 28), theme.pick(4, 6), theme.pick(6, 8)
    text = QFontMetrics(theme.font("badge")).horizontalAdvance(badge_text(count))
    return QRectF(picture.left() + inset, picture.top() + inset, max(height, text + 2 * pad), height)


def badge_hit(picture: QRectF, count: int) -> QRectF:
    """Where a click counts as on the badge: the corner of the thumbnail round it."""
    badge = badge_rect(picture, count)
    side = max(HIT_MIN, theme.px(HIT_MIN)) if theme.NEW_LOOK else 32
    width = max(side, badge.right() - picture.left() + theme.pick(4, 6))
    return QRectF(picture.topLeft(), QSizeF(width, side))


def on_badge(picture: QRectF, count: int, position: QPointF) -> bool:
    return badge_hit(picture, count).contains(position)


def paint_badge(painter: QPainter, picture: QRectF, count: int) -> None:
    area = badge_rect(picture, count)
    fill = theme.colour("shadow")  # black in both themes; faint in the light one
    fill.setAlphaF(BADGE_FILL_ALPHA)
    painter.setPen(Qt.PenStyle.NoPen)
    painter.setBrush(fill)
    painter.drawRoundedRect(area, area.height() / 2, area.height() / 2)
    painter.setFont(theme.font("badge"))
    painter.setPen(theme.colour("accent-fg"))
    painter.drawText(area, int(Qt.AlignmentFlag.AlignCenter), badge_text(count))


class _BackButton(Button):
    """A double-click is one press. The second one of a double-click that opened a group from its
    badge lands here, where the bar just appeared, and must not close the group again."""

    def mouseDoubleClickEvent(self, event) -> None:  # noqa: N802
        event.accept()


class GroupBar(QWidget):
    """Over the grid while a group is open: "Back" and how many are in it."""

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        row = QHBoxLayout(self)
        theme.set_margins(row, 0, 0, 0, 0, 12)
        self.back_button = _BackButton("Back", "secondary", "sm", icon="arrow-left")
        self.back_button.setAccessibleName("Back to all results")
        self.words = Label("", "ui", "muted")
        row.addWidget(self.back_button)
        row.addWidget(self.words)
        row.addStretch(1)
        self.setVisible(False)

    def show_count(self, count: int) -> None:
        self.words.setText(bar_text(count))


# -- the thread ---------------------------------------------------------------------------------
class Job(NamedTuple):
    """One question for the thread: copies of what is compared, never the reference set."""

    ids: list[tuple[int, int, bool]]
    joints3d: np.ndarray
    conf: np.ndarray
    has_joint_conf: bool
    limit: float
    token: object  # names the reference set the ids belong to (GroupingCache)


class Grouper(QObject):
    """Runs the comparisons. ``answered(groups, error)``: the groups as positions in ``Job.ids``,
    or None and what went wrong. Only the newest ``request`` is answered."""

    answered = Signal(object, object)
    _done = Signal(int, object, object)  # serial, groups, error, from the thread

    def __init__(self, parent: QObject | None = None) -> None:
        super().__init__(parent)
        self._lock = threading.Lock()
        self._serial = 0  # of the newest request: every older one is cancelled
        self._waiting: tuple[int, Job] | None = None
        self._thread: threading.Thread | None = None
        self._closed = False
        self._cache = GroupingCache()  # the thread's own
        self._done.connect(self._deliver, Qt.ConnectionType.QueuedConnection)

    def request(self, job: Job) -> bool:
        """Ask for the groups of ``job``. False when no thread could be started."""
        with self._lock:
            if self._closed:
                return True
            self._serial += 1
            self._waiting = (self._serial, job)
            if self._thread is None:
                thread = threading.Thread(target=self._run, name="posematch-grouping", daemon=True)
                try:
                    thread.start()
                except RuntimeError:  # no more threads
                    self._waiting = None
                    return False
                self._thread = thread
        return True

    def cancel(self) -> None:
        """Nothing asked for so far is wanted any more."""
        with self._lock:
            self._serial += 1
            self._waiting = None

    def close(self, timeout: float = CLOSE_WAIT_S) -> None:
        """For the window's end."""
        with self._lock:
            self._closed = True
            thread = self._thread
        self.cancel()
        if thread is not None:
            thread.join(timeout)

    @property
    def running(self) -> bool:
        with self._lock:
            return self._thread is not None

    def _deliver(self, serial: int, groups: object, error: object) -> None:
        if serial == self._serial and not self._closed:
            self.answered.emit(groups, error)

    def _run(self) -> None:
        while True:
            with self._lock:
                asked, self._waiting = self._waiting, None
                if asked is None:
                    self._thread = None
                    return
            serial, job = asked
            groups, error = None, None
            try:
                result = group_similar(
                    job.ids, job.joints3d, job.conf, has_joint_conf=job.has_joint_conf,
                    limit=job.limit, cache=self._cache, token=job.token,
                    cancelled=lambda s=serial: s != self._serial)
                if result.cancelled:
                    continue
                groups = result.groups + tuple((i,) for i in result.singles)
            except Exception as exc:  # noqa: BLE001 - told to the user, the plain list is shown
                error = str(exc) or type(exc).__name__
                self._cache.clear()
            with self._lock:
                if serial == self._serial and not self._closed:
                    try:
                        self._done.emit(serial, groups, error)
                    except (RuntimeError, TypeError):
                        pass  # the window was deleted while this ran


# -- what is shown ------------------------------------------------------------------------------
class _Token:
    """Names one reference set for the cache, without keeping the set."""


class SimilarView(QObject):
    """Which entries are tiles while "Group similar poses" is on. ``model`` is the grid's
    ``ResultsModel``: its scored people, filters and "Show top" are what is grouped.

    ``changed(keep_place, closed)``: ``tiles`` and ``members`` are those of the list as it is now.
    ``keep_place``: only marks or the grouping itself changed, so the grid can stay where it is.
    ``closed``: the opened group is no longer there. While ``waiting``, both are made of the
    groups known last (``_derive``).
    """

    changed = Signal(bool, bool)
    failed = Signal(str)

    def __init__(self, model, parent: QObject | None = None) -> None:
        super().__init__(parent)
        self._model = model
        self.on = False
        self.limit = int(GROUP_LIMIT)
        self._refset: ReferenceSet | None = None
        self._token: _Token | None = None
        self._released = False  # the set was let go and the next ranking is on its way
        self.grouper = Grouper(self)
        self.grouper.answered.connect(self._on_answer)
        self._later = QTimer(self)  # for a long list: see DERIVE_AT_ONCE
        self._later.setSingleShot(True)
        self._later.setInterval(DERIVE_WAIT_MS)
        self._later.timeout.connect(self._derive)
        self._reset()

    def _reset(self) -> None:
        self._later.stop()
        self.tiles: list[RankedEntry] = []
        self.members: dict[str, list[RankedEntry]] = {}  # by the path of a tile that stands for several
        self.anchor: str | None = None  # the picture whose group is open
        self.ready = False  # the tiles of this result have been worked out at least once
        self.waiting = False
        self.grouped = False  # the tiles are groups (False: the plain list, as after an error)
        self.results = 0  # how many results the tiles stand for
        self.more = False  # there are more results than are grouped
        self.plain: list[RankedEntry] = []  # the list after the filters, one person a picture
        self._asked: tuple | None = None
        self._answer: tuple | None = None  # (the question, its groups)
        self._keep_place = True  # of all changes since the last answer
        self._derive_keep = True  # of the changes since the tiles were last derived
        # The pictures of each tile as known last: every group, also those after "Show top", and
        # the results that came just after the compared ones.
        self._last: list[list[str]] = []

    # -- the window and the panel tell ------------------------------------------------------
    def set_references(self, refset: ReferenceSet | None) -> None:
        """The set the next results were ranked from."""
        if refset is None:
            self._refset, self._token = None, None
        elif refset is not self._refset:
            self._refset, self._token = refset, _Token()
        self._released = False

    def release(self) -> None:
        """The set is replaced or let go: nothing of it may be kept. The groups stay until the
        next ranking; its rows belong to the old set, so they are not compared again."""
        self._refset, self._token = None, None
        self._released = True

    def forget(self) -> None:
        """No result any more (a new input, another library or engine)."""
        self.grouper.cancel()
        self.set_references(None)
        self._reset()

    def switch_on(self) -> None:
        """The plain list shown now stays until the groups are known."""
        self.on = True
        model = self._model
        self.plain = visible_entries(model.people(), model.filters(), MAX_GROUPED + model.top_n())
        self._last = [[e.path] for e in self.plain[:2 * MAX_GROUPED]]  # each on its own so far
        self.tiles = self.plain[:model.top_n()]
        self.results = len(self.tiles)
        self.ready = True
        self.update(keep_place=True)

    def switch_off(self) -> None:
        self.on = False
        self.grouper.cancel()
        self._reset()

    def close(self) -> None:
        self.grouper.close()

    # -- the list ---------------------------------------------------------------------------
    def group_of(self, path: str) -> list[RankedEntry] | None:
        """The group the picture is in now, if its tile stands for several."""
        members = self.members.get(path)
        if members is not None:
            return members
        return next((g for g in self.members.values() if any(e.path == path for e in g)), None)

    def rows(self) -> list[RankedEntry]:
        """What the grid shows: the opened group, else the tiles."""
        if self.anchor is not None:
            return self.group_of(self.anchor) or self.tiles
        return self.tiles

    def update(self, *, keep_place: bool, rebuild: bool = True) -> None:
        """Work out the tiles of the list as it is now; ``changed`` is emitted when they are known,
        at once when nothing has to be compared, else also at once with what is known already.
        ``rebuild`` False: the filters and the ranking are as before (only the limit moved)."""
        if rebuild or not self.plain:
            model = self._model
            self.plain = visible_entries(model.people(), model.filters(), MAX_GROUPED + model.top_n())
        self._keep_place = self._keep_place and keep_place
        self._derive_keep = self._derive_keep and keep_place
        if self._released:
            self.grouper.cancel()  # an answer on its way is to the list as it was
            self.waiting = False
            self._derive()
            return
        head = self.plain[:MAX_GROUPED]
        if self._refset is None:
            self.grouper.cancel()
            self._finish(None)
            return
        if not head:
            self.grouper.cancel()
            self._finish(())
            return
        key = (self._token, self.limit, tuple((e.file_id, e.person, e.mirrored) for e in head))
        if self._answer is not None and self._answer[0] == key:  # "Show top" alone, say
            self.grouper.cancel()
            self._finish(self._answer[1])
            return
        if self.waiting and key == self._asked:  # the same question is on its way
            if rebuild and self.ready:
                self._derive_soon()  # (the scores or "Show top" may be others)
            return
        self._asked, self.waiting = key, True
        try:
            job = self._job(head, key[2])
            started = self.grouper.request(job)
        except Exception as exc:  # noqa: BLE001 - told to the user, the plain list is shown
            self.grouper.cancel()  # an answer still on its way is to an older question
            self._on_answer(None, str(exc) or type(exc).__name__)
            return
        if not started:
            self._on_answer(None, "no thread could be started")
        elif rebuild and self.ready:
            self._derive_soon()

    def _job(self, head: list[RankedEntry], ids: tuple) -> Job:
        rows = np.fromiter((e.row for e in head), dtype=np.intp, count=len(head))
        if rows.min() < 0 or rows.max() >= len(self._refset.ref_joints):
            raise ValueError("a result has no saved pose")
        return Job(list(ids), self._refset.ref_joints[rows], self._refset.ref_conf[rows],
                   self._refset.has_joint_conf, float(self.limit), self._token)

    def _on_answer(self, groups: object, error: str | None) -> None:
        self._answer = (self._asked, groups)  # also a failure: the same question is not tried again
        if error is not None:
            self.failed.emit(f"{GROUPING_FAILED} ({error}).")
        self._finish(groups)

    def _derive_soon(self) -> None:
        """``_derive`` at once; with a long list only if the answer does not come quickly."""
        if len(self.tiles) <= DERIVE_AT_ONCE:
            self._derive()
        elif not self._later.isActive():  # (else changes without end would put it off for ever)
            self._later.start()

    def _derive(self) -> None:
        """Tiles without comparing anything: the groups known last without the pictures that no
        longer pass, in the order of the list, so that the next one of a group takes the place of
        its best. A picture that was in none of them stays out until the answer comes; with the set
        released no answer comes, and it is a tile of its own. The results after the compared ones are
        shown only when no better one is left out that way."""
        place = {e.path: i for i, e in enumerate(self.plain[:MAX_GROUPED])}
        groups = []
        for paths in self._last:
            found = sorted(place.pop(path) for path in paths if path in place)
            if found:
                groups.append(found)
        if self._released:
            groups += [[i] for i in place.values()]
            place = {}
        groups.sort()  # by their first positions, which are all different
        self._later.stop()
        keep_place = self._derive_keep if self.waiting else self._keep_place
        if not self.waiting:
            self._keep_place = True
        self._show(groups, keep_place, rest=not place)

    def _finish(self, groups: tuple | None) -> None:
        """``groups`` of the first results of ``plain``; None: show the plain list."""
        plain = self.plain
        if groups is None:
            self._last = [[e.path] for e in plain[:2 * MAX_GROUPED]]
        else:
            self._last = [[plain[i].path for i in group] for group in groups]
            self._last += [[e.path] for e in plain[MAX_GROUPED:2 * MAX_GROUPED]]
        self.grouped = groups is not None
        self.waiting = False
        self._later.stop()
        keep_place, self._keep_place = self._keep_place, True
        self._show(groups, keep_place)

    def _show(self, groups: tuple | list | None, keep_place: bool, *, rest: bool = True) -> None:
        """Make the tiles of ``groups`` (positions in ``plain``) and say that they changed. ``rest``:
        also the results after the compared ones."""
        plain, top = self.plain, self._model.top_n()
        if groups is None:
            self.tiles, self.members = plain[:top], {}
            self.results = len(self.tiles)
        else:
            shown = [[plain[i] for i in group] for group in groups[:top]]
            after = plain[MAX_GROUPED:MAX_GROUPED + max(top - len(shown), 0)] if rest else []
            self.tiles = [group[0] for group in shown] + after
            self.members = {group[0].path: group for group in shown if len(group) > 1}
            self.results = sum(map(len, shown)) + len(after)
        self.more = self.grouped and len(plain) > MAX_GROUPED
        self.ready = True
        closed = self.anchor is not None and self.group_of(self.anchor) is None
        if closed:
            self.anchor = None
        self._derive_keep = True
        self.changed.emit(keep_place, closed)
