"""Split a person: the look-alike groups among their faces, one card each, to move those of someone else out."""
from __future__ import annotations

from PySide6.QtCore import Qt, QTimer
from PySide6.QtWidgets import QFrame, QHBoxLayout, QPushButton, QScrollArea, QVBoxLayout, QWidget

from .. import clustering
from . import dialogs, theme
from .bgquery import BackgroundQuery
from .common import button, face_image, label, plural
from .tilegrid import Section, Tile, TileGrid

GROUPS_AT_ONCE = 20  # a person of 20,000 faces can have hundreds of groups: cards are made this many at a time


class FaceStrip(TileGrid):
    """The faces of one group: two rows of them, or all in a box of a few rows that scrolls."""

    ROWS, ROWS_OPEN, BELOW = 2, 5, 8

    def __init__(self, tiles: list[Tile]):
        super().__init__(tile_size=72, spacing=6, selectable=False, zoomable=False)
        self.MARGIN = 10
        self.tiles, self.open = tiles, False
        self.more: QPushButton | None = None
        self.fit()

    def fit(self) -> None:
        """Show what there is room for. Only the shown faces are ever painted, so 20,000 of them cost nothing."""
        # No scroll bar for the two rows: one that came and went again changed the width, and with it the height.
        self.setVerticalScrollBarPolicy(Qt.ScrollBarAsNeeded if self.open else Qt.ScrollBarAlwaysOff)
        self._relayout()
        count = len(self.tiles) if self.open else min(len(self.tiles), self._cols * self.ROWS)
        if count != len(self.flat):
            self.set_sections([Section(None, self.tiles[:count])])
        rows = min(len(self._rows), self.ROWS_OPEN if self.open else self.ROWS)
        height = self._height if len(self._rows) <= rows else self._rows[rows - 1][0] + self._tile + self.BELOW
        if height != self.height():
            self.setFixedHeight(height)
        if self.more is not None:
            self.more.setVisible(len(self.tiles) > self._cols * self.ROWS)

    def _relayout(self) -> None:
        super()._relayout()
        if self._rows:  # the grid leaves room below its last row, which between the cards is only a gap
            self._height = self._rows[-1][0] + self._tile + self.BELOW
            self.verticalScrollBar().setRange(0, max(0, self._height - self.viewport().height()))

    def toggle(self) -> None:
        self.open = not self.open
        self.more.setText("Show fewer" if self.open else f"Show all {len(self.tiles):,}")
        self.verticalScrollBar().setValue(0)
        self.fit()

    def resizeEvent(self, e):
        super().resizeEvent(e)
        if e.size().width() != e.oldSize().width():
            # Not from in here: a height set while the viewport is being laid out doesn't reach it.
            QTimer.singleShot(0, self, self.fit)


class GroupCard(QFrame):
    def __init__(self, title: str, tiles: list[Tile], note: str = "", movable: bool = True):
        super().__init__()
        self.face_ids = [t.key for t in tiles]
        self.setObjectName("SplitCard")  # a frame only: the faces are painted on the page's own background
        theme.set_style(self, "#SplitCard { border: 1px solid %(border)s; border-radius: 12px; }")
        self.setAccessibleName(f"{title}, {plural(len(tiles), 'face')}")
        lay = QVBoxLayout(self)
        lay.setContentsMargins(6, 8, 6, 8)
        lay.setSpacing(4)
        head = QHBoxLayout()
        head.setContentsMargins(8, 0, 4, 0)
        head.setSpacing(8)
        head.addWidget(label(title, "H2"))
        head.addWidget(label(plural(len(tiles), "face"), "Muted"))
        head.addStretch(1)
        self.new_btn = self.to_btn = None
        if movable:
            self.new_btn = button("Move to a new person…", "add_person")
            self.new_btn.setAccessibleName(f"Move {title.lower()} to a new person")
            self.to_btn = button("Move to…", "person")
            self.to_btn.setAccessibleName(f"Move {title.lower()} to another person")
            head.addWidget(self.new_btn)
            head.addWidget(self.to_btn)
        lay.addLayout(head)
        if note:
            line = label(note, "Muted", wrap=True)
            line.setContentsMargins(8, 0, 8, 0)
            lay.addWidget(line)
        self.strip = FaceStrip(tiles)
        self.strip.setAccessibleName(f"Faces of {title.lower()}")
        lay.addWidget(self.strip)
        more = button(f"Show all {len(tiles):,}", flat=True)
        row = QHBoxLayout()
        row.addWidget(more)
        row.addStretch(1)
        lay.addLayout(row)
        self.strip.more = more
        more.clicked.connect(self.strip.toggle)
        self.strip.fit()

    def set_movable(self, movable: bool, why: str = "") -> None:
        for b in (self.new_btn, self.to_btn):
            if b is not None:
                b.setEnabled(movable)
                b.setToolTip(why)


class SplitPage(QWidget):
    """``open(person_id)`` when it is shown; ``refresh()`` when the library changed (False: the person is gone). The
    groups are worked out in the background, and again when the person's faces are no longer the same ones. Faces a
    running scan only adds don't take the groups away: a "Faces changed" line offers to look again."""

    def __init__(self, ctx, owner):
        super().__init__()
        self.ctx, self.owner = ctx, owner
        self.person_id: int | None = None
        self.view: clustering.SplitView | None = None  # what the cards show
        self.cards: list[GroupCard] = []
        self.busy = False
        self._step: int | None = None  # the fineness asked for; None: RulZ picks it
        self._faces: set[int] = set()  # the person's faces the groups are of
        self._videos: set[int] = set()
        self._undo_at = 0                      # the window's undo count at the last look
        self._limit = GROUPS_AT_ONCE
        self._query = BackgroundQuery(self, lambda: self.ctx.db.path)
        self.setObjectName("Page")
        lay = QVBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.setSpacing(0)

        head = QHBoxLayout()
        head.setContentsMargins(16, 16, 28, 4)
        head.setSpacing(14)
        self.back_btn = QPushButton()
        theme.set_icon(self.back_btn, "back", "text", 18)
        self.back_btn.setProperty("flat", True)
        self.back_btn.setCursor(Qt.PointingHandCursor)
        self.back_btn.setAccessibleName("Back")
        self.back_btn.clicked.connect(self._back)
        head.addWidget(self.back_btn, 0, Qt.AlignTop)
        col = QVBoxLayout()
        col.setSpacing(2)
        self.title = label("", "PageTitle")
        col.addWidget(self.title)
        self.sub = label("", "Muted", wrap=True)
        col.addWidget(self.sub)
        head.addLayout(col, 1)
        lay.addLayout(head)

        row = QHBoxLayout()
        row.setContentsMargins(28, 6, 28, 8)
        row.setSpacing(8)
        self.coarser_btn = button("Coarser", tooltip="Fewer, larger groups")
        self.coarser_btn.clicked.connect(lambda: self._change(-1))
        self.finer_btn = button("Finer", tooltip="More, smaller groups that look more alike")
        self.finer_btn.clicked.connect(lambda: self._change(1))
        row.addWidget(self.coarser_btn)
        row.addWidget(self.finer_btn)
        self.level = label("", "Muted")
        row.addWidget(self.level)
        row.addStretch(1)
        self.changed = label("Faces changed.", "Muted")
        row.addWidget(self.changed)
        self.changed_btn = button("Refresh", flat=True, tooltip="Look at the faces again")
        self.changed_btn.clicked.connect(lambda: self._load())
        row.addWidget(self.changed_btn)
        self._say_changed(False)
        lay.addLayout(row)

        msg = QHBoxLayout()
        msg.setContentsMargins(28, 0, 28, 8)
        self.message = label("", "Muted", wrap=True)
        msg.addWidget(self.message, 1)
        self.retry_btn = button("Try again", "refresh")
        self.retry_btn.clicked.connect(lambda: self._load())
        self.retry_btn.hide()
        msg.addWidget(self.retry_btn)
        lay.addLayout(msg)

        self.area = QScrollArea()
        self.area.setWidgetResizable(True)
        self.area.setFrameShape(QFrame.NoFrame)
        theme.set_style(self.area, "QScrollArea { background: %(bg)s; }")
        host = QWidget()
        host.setObjectName("Page")
        self.column = QVBoxLayout(host)
        self.column.setContentsMargins(24, 0, 24, 20)
        self.column.setSpacing(12)
        self.more_btn = button("Show more groups")
        self.more_btn.clicked.connect(self._more)
        self.more_btn.hide()
        self.column.addWidget(self.more_btn, 0, Qt.AlignLeft)
        self.column.addStretch(1)
        self.area.setWidget(host)
        lay.addWidget(self.area, 1)

    # ---- data ---------------------------------------------------------------
    def open(self, person_id: int) -> None:
        self.person_id, self._step, self._limit = person_id, None, GROUPS_AT_ONCE
        self._faces = set()
        self.view = None
        self._clear()
        self.refresh()

    def refresh(self) -> bool:
        p = self.ctx.db.person(self.person_id) if self.person_id else None
        if p is None or p.face_count == 0:
            self._query.cancel()
            return False
        who = p.name or "this person"
        self.title.setText(f"Split {who}")
        self.title.setToolTip(p.name or "")
        self.back_btn.setToolTip(f"Back to {who}")
        self.sub.setText(f"{plural(p.face_count, 'face')}. Faces that look alike are in one group. Move a group that "
                         "is someone else; what you don't move stays.")
        faces = self._face_ids()
        undo_seq = getattr(self.ctx, "undo_seq", 0)
        undone, self._undo_at = undo_seq != self._undo_at, undo_seq
        if faces == self._faces:
            self._say_changed(False)
        elif self._faces and faces > self._faces and self.ctx.scanner.running and not undone:
            # A scan adds faces every few seconds: starting over each time, nobody could look through the groups.
            self._say_changed(True)
        else:  # also the first time, and after a move or an undo
            self.view = None
            self._clear()  # the cards could offer faces that are no longer theirs
            self._load()
        return True

    def _say_changed(self, changed: bool) -> None:
        self.changed.setVisible(changed)
        self.changed_btn.setVisible(changed)

    def _face_ids(self) -> set[int]:
        return {r[0] for r in self.ctx.db.q("SELECT id FROM faces WHERE person_id=? AND ignored=0", (self.person_id,))}

    def _load(self) -> None:
        person_id, step = self.person_id, self._step
        self._faces = self._face_ids()
        self._videos = {r[0] for r in self.ctx.db.q(
            "SELECT id FROM faces WHERE person_id=? AND from_ms IS NOT NULL", (person_id,))}
        self.busy = True
        self._say_changed(False)
        self.retry_btn.hide()
        self.message.setText("Looking for look-alikes…")
        self.message.setVisible(True)
        for card in self.cards:
            card.set_movable(False)
        self._update_controls()
        self._query.start(lambda db: clustering.split_person_clusters(db, person_id, step),
                          lambda view: self._loaded(person_id, view), on_error=self._failed)

    def _failed(self) -> None:
        self.busy = False
        self.message.setText("Couldn't look through the faces. The library may be busy.")
        self.retry_btn.show()

    def _loaded(self, person_id: int, view: clustering.SplitView) -> None:
        if person_id != self.person_id:
            return
        self.busy = False
        self.view, self._step = view, view.step
        self._limit = GROUPS_AT_ONCE
        self._build()

    # ---- cards --------------------------------------------------------------
    def _clear(self) -> None:
        for card in self.cards:
            self.column.removeWidget(card)
            card.hide()
            card.deleteLater()
        self.cards = []
        self.more_btn.hide()

    def _tiles(self, face_ids: list[int]) -> list[Tile]:
        return [Tile(key=f, image=face_image(f), video=f in self._videos) for f in face_ids]

    def _add(self, card: GroupCard) -> None:
        self.column.insertWidget(len(self.cards), card)
        self.cards.append(card)
        card.strip.activated.connect(self._open_face)
        if card.new_btn is not None:
            card.new_btn.clicked.connect(lambda _=False, ids=card.face_ids: self._move_new(ids))
            card.to_btn.clicked.connect(lambda _=False, ids=card.face_ids: self._move_to(ids))
            if len(card.face_ids) >= len(self._faces):
                card.set_movable(False, "Some faces must stay with this person")

    def _build(self) -> None:
        view = self.view
        at = self.area.verticalScrollBar().value()
        self._clear()
        for i, group in enumerate(view.clusters[:self._limit], 1):
            self._add(GroupCard(f"Group {i:,}", self._tiles(group)))
        if view.unsure:
            p = self.ctx.db.person(self.person_id)
            who = p.name if p and p.name else "this person"
            self._add(GroupCard("Not sure", self._tiles(view.unsure), movable=False,
                                note=f"Too few faces look like these. They stay with {who}."))
        left = len(view.clusters) - self._limit
        self.more_btn.setVisible(left > 0)
        self.more_btn.setText(f"Show more groups ({left:,} left)")
        text = ""
        if len(view.clusters) < 2:
            text = "RulZ found no two groups of faces that look different."
            if view.step < view.steps - 1:
                text += " Finer looks more closely."
        self.message.setText(text)
        self.message.setVisible(bool(text))
        self._update_controls()
        self.area.verticalScrollBar().setValue(at)

    def _more(self) -> None:
        self._limit += GROUPS_AT_ONCE
        self._build()

    def _update_controls(self) -> None:
        steps = self.view.steps if self.view is not None else 0
        step = self._step or 0
        self.coarser_btn.setEnabled(steps > 1 and step > 0)
        self.finer_btn.setEnabled(steps > 1 and step < steps - 1)
        self.level.setText(f"Level {step + 1} of {steps}" if steps else "")

    def _change(self, by: int) -> None:
        if self.view is None:
            return
        step = max(0, min((self._step or 0) + by, self.view.steps - 1))
        if step != self._step:
            self._step = step
            self._load()

    # ---- actions ------------------------------------------------------------
    def _back(self) -> None:
        self._query.cancel()
        self.owner.show_person()

    def _open_face(self, tile: Tile) -> None:
        f = self.ctx.db.face(tile.key)
        if f:
            self.ctx.open_viewer([f.photo_id], 0, highlight_face=f.id)

    def _moving(self, face_ids: list[int]) -> list[int]:
        """Those of a card that can still be moved; [] when there are none, or none would stay."""
        theirs = self._face_ids()
        moving = [f for f in face_ids if f in theirs]
        if not moving or len(moving) == len(theirs):
            self.refresh()
            return []
        return moving

    def _move_to(self, face_ids: list[int]) -> None:
        ids = self._moving(face_ids)
        if not ids:
            return
        db, person_id = self.ctx.db, self.person_id
        with db.undoable(f"Move {plural(len(ids), 'face')}") as step:  # a new name makes a person first
            last = db.one("SELECT MAX(id) FROM people")[0]  # a higher id than this: the picker made that person
            target = dialogs.pick_person(self, db, title="Move to…", exclude={person_id},
                                         hint=f"Who is in {plural(len(ids), 'face')} of this group?")
            if target is not None:
                t = db.person(target)
                step.label = f"Move {plural(len(ids), 'face')} to {t.display_name if t else 'another person'}"
                moved = False
                try:
                    moved = self._split(ids, target)
                finally:  # also when the person who was being split is gone, which the window reports
                    if not moved and target > last:
                        with db.transaction():
                            db.rename_person(target, None)  # unnamed and without a face: cleaned up
                            db.cleanup_people()
                        step.drop()  # nothing is left of it
        if target is not None:
            self.ctx.data_changed(photos=False)

    def _move_new(self, face_ids: list[int]) -> None:
        ids = self._moving(face_ids)
        if not ids:
            return
        db, person_id = self.ctx.db, self.person_id
        name = dialogs.ask_text(self, "Move to a new person", f"Who is in {plural(len(ids), 'face')} of this group? "
                                "Leave it empty to add a name later.", ok_text="Move", placeholder="Name")
        if name is None:
            return
        other = db.person_by_name(name) if name else None
        if other is not None and other.id == person_id:
            dialogs.info(self, "Move to a new person", f"These faces are “{other.name}” already. Type the other "
                                                       "person's name, or leave it empty.")
            return
        if other is not None and not dialogs.confirm(
                self, "Same person?", f"You already have someone named “{other.name}”. Move these faces to them?",
                ok_text="Move"):
            return
        who = other.name if other else name or "a new person"
        with db.undoable(f"Move {plural(len(ids), 'face')} to {who}"):
            self._split(ids, other.id if other else None, name or None)
        self.ctx.data_changed(photos=False)

    def _split(self, face_ids: list[int], target: int | None, name: str | None = None) -> bool:
        try:
            self.ctx.db.split_person(self.person_id, face_ids, target, name)
        except ValueError as e:  # the faces changed while the question was open (a scan)
            dialogs.info(self, "Couldn't move the faces", str(e))
            return False
        return True
