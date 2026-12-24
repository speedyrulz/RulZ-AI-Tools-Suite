"""The "Same person?" card above the People overview: two who look like one, asked about one pair at a time."""
from __future__ import annotations

from PySide6.QtCore import QEvent, Qt, Signal
from PySide6.QtGui import QFontMetrics
from PySide6.QtWidgets import QFrame, QHBoxLayout, QLabel, QVBoxLayout, QWidget

from .. import clustering
from ..db import Database, Person
from . import dialogs, theme
from .bgquery import BackgroundQuery
from .common import button, circle_pixmap, ctx_items, face_image, label


class _Side(QFrame):
    """One of the two: name, photo count and a few faces. A click opens the person."""

    clicked = Signal(int)

    FACES, FACE, GAP = 5, 52, 4
    WIDTH = FACES * FACE + (FACES - 1) * GAP

    def __init__(self):
        super().__init__()
        self.person_id: int | None = None
        self.setObjectName("FaceRow")  # the hover and focus look of the other clickable rows
        self.setAttribute(Qt.WA_StyledBackground, True)
        theme.set_style(self, "#FaceRow { border: 2px solid transparent; } #FaceRow:focus { border: 2px solid "
                              "%(accent)s; }")
        self.setCursor(Qt.PointingHandCursor)
        self.setFocusPolicy(Qt.TabFocus)
        lay = QVBoxLayout(self)
        lay.setContentsMargins(6, 4, 6, 4)
        lay.setSpacing(2)
        self.name = label()
        self.name.setStyleSheet("font-weight: 600;")
        self.count = label("", "Muted")
        top = QHBoxLayout()
        top.setSpacing(8)
        top.addWidget(self.name)
        top.addWidget(self.count)
        top.addStretch(1)
        lay.addLayout(top)
        row = QHBoxLayout()
        row.setSpacing(self.GAP)
        self.faces: list[QLabel] = []
        for _ in range(self.FACES):
            face = QLabel()
            face.setFixedSize(self.FACE, self.FACE)
            row.addWidget(face)
            self.faces.append(face)
        lay.addLayout(row)

    def show_person(self, db: Database, p: Person, count: str) -> None:
        self.person_id = p.id
        fm = QFontMetrics(self.name.font())
        # Elided by the width left beside the count: a long name would make the card wider than a small window.
        self.name.setText(fm.elidedText(p.display_name, Qt.ElideRight, self.WIDTH - 100))
        self.name.setToolTip(p.name or "")
        self.count.setText(count)
        self.setAccessibleName(f"Open {p.display_name}, {count}")
        # The profile photo first, then the largest clear faces, one from each photo.
        ids = [r[0] for r in db.q("SELECT id, MAX((id=?) * 10 + COALESCE(score * w * h, 0)) AS good FROM faces "
                                  "WHERE person_id=? AND ignored=0 GROUP BY photo_id ORDER BY good DESC, id LIMIT ?",
                                  (p.cover_face_id, p.id, self.FACES))]
        for i, face in enumerate(self.faces):
            face.setVisible(i < len(ids))
            if i < len(ids):
                face.setPixmap(circle_pixmap(face_image(ids[i]), self.FACE))

    def mouseReleaseEvent(self, e):
        if e.button() == Qt.LeftButton and self.rect().contains(e.position().toPoint()):
            self.clicked.emit(self.person_id)

    def keyPressEvent(self, e):
        if e.key() in (Qt.Key_Return, Qt.Key_Enter, Qt.Key_Space) and not e.modifiers():
            self.clicked.emit(self.person_id)
            return
        super().keyPressEvent(e)


class MergeCard(QWidget):
    """``refresh()`` when the overview is shown or the library changed. The pairs are worked out in the background and
    the card is only there when there is one to ask about. An answer shows the next pair at once; "Skip" and the close
    button are remembered until RulZ restarts, nothing is saved for them."""

    def __init__(self, ctx, open_person):
        super().__init__()
        self.ctx = ctx
        self.pairs: list[clustering.MergeSuggestion] = []
        self.pair: clustering.MergeSuggestion | None = None  # the one the card shows
        self.closed = False
        self._skipped: set[tuple[int, int]] = set()
        self._done: set[tuple[int, int]] = set()  # answered or skipped: they count in "2 of 12"
        self._version: int | None = None  # the data version the pairs were last asked for
        self._undo_seq = 0
        self._running = False
        self._again = False  # the query that runs is out of date: ask once more when it is in
        self._drawn: tuple | None = None  # (pair, data version) on the two sides
        self._query = BackgroundQuery(self, lambda: self.ctx.db.path)

        outer = QVBoxLayout(self)
        outer.setContentsMargins(24, 0, 24, 6)
        card = QFrame()
        card.setObjectName("Card")
        outer.addWidget(card)
        lay = QVBoxLayout(card)
        lay.setContentsMargins(14, 8, 10, 10)
        lay.setSpacing(4)
        head = QHBoxLayout()
        head.setSpacing(10)
        head.addWidget(label("Same person?", "H2"))
        head.addStretch(1)
        self.counter = label("", "Muted")
        head.addWidget(self.counter)
        self.close_btn = button("", "close", flat=True, tooltip="Hide these questions until RulZ restarts")
        self.close_btn.setAccessibleName("Hide these questions until RulZ restarts")
        self.close_btn.clicked.connect(self._close)
        head.addWidget(self.close_btn)
        lay.addLayout(head)
        sides = QHBoxLayout()
        sides.setSpacing(20)
        self.sides = (_Side(), _Side())
        for side in self.sides:
            side.clicked.connect(open_person)
            sides.addWidget(side)
        sides.addStretch(1)
        lay.addLayout(sides)
        row = QHBoxLayout()
        row.setContentsMargins(6, 2, 0, 0)
        row.setSpacing(8)
        self.yes_btn = button("Yes, merge", primary=True, tooltip="These are the same person")
        self.yes_btn.clicked.connect(self._yes)
        self.no_btn = button("No", tooltip="These are two different people")
        self.no_btn.setAccessibleName("No, not the same person")
        self.no_btn.clicked.connect(self._no)
        self.skip_btn = button("Skip", tooltip="Don't ask about these two until RulZ restarts")
        self.skip_btn.clicked.connect(self._skip)
        for b in (self.yes_btn, self.no_btn, self.skip_btn):
            b.installEventFilter(self)
            row.addWidget(b)
        row.addStretch(1)
        lay.addLayout(row)
        self.hide()

    def eventFilter(self, obj, e):
        # A double click is one answer: its second click would answer the next pair before it was looked at.
        return e.type() == QEvent.MouseButtonDblClick or super().eventFilter(obj, e)

    def set_primary(self, primary: bool) -> None:
        """Only one red button in a view: while people are selected it is the selection bar's Merge."""
        if bool(self.yes_btn.property("primary")) != primary:
            self.yes_btn.setProperty("primary", primary)
            self.yes_btn.style().unpolish(self.yes_btn)
            self.yes_btn.style().polish(self.yes_btn)

    # ---- the pairs ---------------------------------------------------------------
    def refresh(self) -> None:
        if self.closed:
            return
        version, undo_seq = self.ctx.data_version, getattr(self.ctx, "undo_seq", 0)
        # A scan changes the data every few seconds: the pairs are worked out again when it has ended, and after an
        # undo (which must bring its question back).
        if version != self._version and (self._version is None or undo_seq != self._undo_seq
                                         or not self.ctx.scanner.running):
            self._version, self._undo_seq = version, undo_seq
            self._ask()
        self._show()

    def _ask(self) -> None:
        if self._running:  # one at a time: clicking through the questions must not fill the thread pool
            self._again = True
            return
        self._running = True
        self._query.start(clustering.merge_suggestions, self._found, on_error=self._failed)

    def _found(self, pairs: list) -> None:
        self._running = False
        if self._again:
            self._again = False
            self._ask()
            return
        self.pairs = [s for s in pairs if (s.a, s.b) not in self._skipped]
        now = {(s.a, s.b) for s in self.pairs}
        if self.pair is not None and not now & self._done:  # an undone answer comes back in its own place
            # The two on the card stay: another pair that now ranks first must not slip under a click on "Yes, merge".
            shown = (self.pair.a, self.pair.b)
            self.pairs.sort(key=lambda s: (s.a, s.b) != shown)
        self._done -= now  # undone: it is a question again
        self._show()

    def _failed(self) -> None:
        self._running = self._again = False
        self._version = None  # asked again with the next refresh

    def _show(self) -> None:
        # People who are gone (merged, regrouped) or hidden drop out, and two told apart since (Split, another answer).
        if self.pairs:
            ids = sorted({i for s in self.pairs for i in (s.a, s.b)})
            there = {r[0] for r in self.ctx.db.q(
                "SELECT id FROM people p WHERE hidden=0 AND EXISTS(SELECT 1 FROM faces WHERE person_id=p.id AND "
                f"ignored=0) AND id IN ({','.join('?' * len(ids))})", ids)}
            apart = self.ctx.db.not_same_people()
            self.pairs = [s for s in self.pairs if s.a in there and s.b in there and (s.a, s.b) not in apart]
        if self.closed or not self.pairs:
            self.pair = self._drawn = None
            self.hide()
            return
        self.pair = self.pairs[0]
        self.counter.setText(f"{len(self._done) + 1:,} of {len(self._done) + len(self.pairs):,}")
        drawn = (self.pair.a, self.pair.b, self.ctx.data_version)
        if drawn != self._drawn:
            db = self.ctx.db
            two = [db.person(self.pair.a), db.person(self.pair.b)]
            two.sort(key=lambda p: (p.name is None, -p.photo_count))  # the named one on the left
            for side, p in zip(self.sides, two):
                side.show_person(db, p, ctx_items(self.ctx, p.photo_count))
            self._drawn = drawn
        self.show()

    # ---- answers -----------------------------------------------------------------
    def _people(self):
        """The two on the card, or None when one of them is gone (the card then moves on)."""
        if self.pair is None:
            return None
        a, b = self.ctx.db.person(self.pair.a), self.ctx.db.person(self.pair.b)
        if a is None or b is None:
            self._show()
            return None
        return a, b

    def _yes(self) -> None:
        pair, two = self.pair, self._people()
        if two is None:
            return
        db, (a, b) = self.ctx.db, two
        if a.name and b.name and a.name != b.name:  # asks which name stays
            if dialogs.merge_people(self, db, [a.id, b.id]) is None:
                return
        else:
            if not dialogs.undo_hint(self) and not dialogs.confirm(
                    self, "Merge people", f"Merge “{a.display_name}” and “{b.display_name}”? This can't be undone "
                                          "right now.", ok_text="Merge", danger=True):
                return
            target = max(two, key=lambda p: (p.name is not None, p.photo_count))
            step = "Merge 2 people" + (f" into “{target.name}”" if target.name else "")
            if not dialogs.merge_asking(self, db, [p.id for p in two if p.id != target.id], target.id, step):
                return
        self._answered(pair, changed=True)

    def _no(self) -> None:
        pair, two = self.pair, self._people()
        if two is None:
            return
        a, b = two
        with self.ctx.db.undoable(f"Say “{a.display_name}” and “{b.display_name}” are not the same person"):
            self.ctx.db.say_not_same(a.id, b.id)
        self._answered(pair, changed=True)

    def _skip(self) -> None:
        if self.pair is not None:
            self._skipped.add((self.pair.a, self.pair.b))
            self._answered(self.pair, changed=False)

    def _answered(self, pair, *, changed: bool) -> None:
        self._done.add((pair.a, pair.b))
        self.pairs = [s for s in self.pairs if (s.a, s.b) != (pair.a, pair.b)]
        self._again = self._running  # what is being worked out may not know this answer
        self._show()  # the next one at once
        if changed:
            self.ctx.data_changed(photos=False)

    def _close(self) -> None:
        self.closed = True
        self._query.cancel()
        self.pairs = []
        self._show()
