"""The compare view: the input and one reference side by side with their skeletons, the scores,
a per-limb breakdown, each body's facing, a flipped view for a mirrored match, and a click on
another person in the reference to score that person instead.

A non-modal dialog: the main window calls ``show()``, never ``exec()``. Everything here is
drawing and arithmetic (``score_pair`` is pure and fast, so a re-pick is scored on the UI thread);
the two images are decoded in daemon threads (the same ``_PreviewJobs`` the input panel uses) and
a decode that finishes after a newer entry was opened is dropped by its token.

The view opens on the person the list matched. While the user has not clicked a person in the
reference, it follows the person the list has for that file when the ranking changes. A click is for
this view only: it is not saved and the grid is not changed. Hand-over actions (task 3.3) plug in
through ``context_menu_requested`` and ``drag_mime_provider``; nothing here copies, saves or opens a
file.
"""

from __future__ import annotations

import dataclasses
import itertools
import os
import sqlite3
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

from PySide6.QtCore import QMimeData, QPoint, QPointF, QRect, Qt, Signal
from PySide6.QtGui import QDrag, QFontMetrics, QImage, QPixmap
from PySide6.QtWidgets import (
    QApplication,
    QDialog,
    QFrame,
    QGridLayout,
    QHBoxLayout,
    QMenu,
    QScrollArea,
    QSizePolicy,
    QVBoxLayout,
    QWidget,
)

from posematch.contract import LIMB_NAMES, PairScore, Person, ScoreWeights, mirror_joints3d, mirror_person
from posematch.library.rank import RankedEntry
from posematch.library.store import LibraryError, connect_readonly, load_people
from posematch.query_options import FACINGS
from posematch.scoring import facing_of, score_pair
from posematch.scoring.facing import facing_label

from . import theme
from .input_panel import ImageView, _PreviewJobs
from .widgets import Badge, Button, ElidedLabel, Label, SectionHeader, Switch

# Words for a limb's score. These thresholds label the breakdown only; the scoring has none.
LIMB_AGREES_MIN = 75.0  # this score or more: "agrees"
LIMB_PARTLY_MIN = 50.0  # from here up to LIMB_AGREES_MIN: "partly"; below it: "differs"

WINDOW_MIN_SIZE = (1000, 640)
SIDE_COLUMN_WIDTH = (340, 400)  # the old look, the new look at 100%
DRAG_PIXMAP_SIDE = 96
DEGREE = chr(176)
DASH = chr(8211)
DOT = chr(183)

STATUS_WORDS = {
    "not_enough_body": "Not enough of the body is visible in both to compare.",
}
REPICK_CAPTION = "Picked here only; the list still uses the most prominent person."
REPICK_CAPTION_EVERYONE = "Picked here only; the list still uses the best matching person."
LEFT_OUT = "left out"
# The limbs that do not count when a part is left out (head turn, and the limbs of arms and legs).
PART_LIMBS = {
    part: tuple(n for n in LIMB_NAMES if any(word in n for word in words))
    for part, words in (("arms", ("arm",)), ("legs", ("thigh", "shin")), ("head", ("head",)))
}


@dataclass(frozen=True)
class CompareContext:
    """Everything the view needs to show one result."""

    entry: RankedEntry  # the result clicked
    input_path: str
    input_people: list[Person]  # every person found in the input
    query_index: int  # which input person is matched
    input_size: tuple[int, int]  # original width, height (the joints' pixel space)
    data_dir: Path
    engine_id: str
    has_joint_conf: bool
    weights: ScoreWeights
    allow_mirror: bool
    # The input panel's decoded preview of the input, when it has one: used as it is instead of
    # decoding the file again. None: the compare view decodes the file itself.
    input_image: QImage | None = None
    # The search options: the person scored in place of input_people[query_index] (None: that
    # one), the wanted facing (a key of query_options.FACINGS) and the body parts left out. The
    # pictures and skeletons always show the input as it is.
    query_person: Person | None = None
    wanted_facing: str | None = None
    left_out: frozenset[str] = frozenset()
    everyone: bool = False  # the list ranks a picture by the best matching person in it


# -- words ----------------------------------------------------------------------------------
def limb_title(name: str) -> str:
    """'left_upper_arm' as 'Left upper arm'."""
    text = name.replace("_", " ")
    return text[:1].upper() + text[1:]


def limb_verdict(score: float | None) -> tuple[str, str]:
    """(word, badge tone) for a limb score; None means the limb was not compared."""
    if score is None:
        return "not compared", "neutral"
    if score >= LIMB_AGREES_MIN:
        return "agrees", "ok"
    if score >= LIMB_PARTLY_MIN:
        return "partly", "warn"
    return "differs", "danger"


def facing_text(facing) -> str:
    """'Three-quarter, toward image left, 40°' (and ' (uncertain)'), or a plain sentence."""
    if facing is None:
        return "Cannot tell which way this body faces"
    words = facing.label[:1].upper() + facing.label[1:]
    text = f"{words}, {round(abs(facing.yaw_deg))}{DEGREE}"
    return text + " (uncertain)" if facing.uncertain else text


def _elide(text: str, font, width: int) -> str:
    return QFontMetrics(font).elidedText(text, Qt.TextElideMode.ElideMiddle, width)


# -- the reference pane ---------------------------------------------------------------------
class _ReferenceView(ImageView):
    """The reference image: optionally mirrored left to right with its skeletons mirrored the same
    way (so a click is mapped back through the flip: person ``i`` is the same person either way),
    and a press-and-move that asks for a drag."""

    drag_requested = Signal()

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__("Reference picture", parent)
        self._raw_image: QImage | None = None
        self._raw_size: tuple[int, int] | None = None
        self._raw_people: list[Person] = []
        self._raw_selected: int | None = None
        self._flipped = False
        self._flipped_image: QImage | None = None  # the mirrored copy of _raw_image, made once
        self._press: QPointF | None = None  # where a left press is held that is not a drag yet

    # -- content ----------------------------------------------------------------------------
    def show_reference(self, image: QImage | None, size: tuple[int, int] | None) -> None:
        self._raw_image, self._raw_size = image, size
        self._flipped_image = None
        self._sync()

    def show_people(self, people: list[Person], selected: int | None) -> None:
        self._raw_people, self._raw_selected = list(people), selected
        self._sync()

    def set_flipped(self, flipped: bool) -> None:
        if flipped != self._flipped:
            self._flipped = flipped
            self._sync()

    def is_flipped(self) -> bool:
        return self._flipped

    def clear_all(self) -> None:
        self._raw_image, self._raw_size, self._raw_people, self._raw_selected = None, None, [], None
        self._flipped_image = None
        self._flipped = False
        self._sync()

    def select(self, selected: int | None) -> None:
        self._raw_selected = selected
        ImageView.setSelected(self, selected)

    def shown_image(self) -> QImage | None:
        """The image as drawn (mirrored when flipped)."""
        return self._image

    def shown_people(self) -> list[Person]:
        """The people as drawn (mirrored when flipped)."""
        return list(self._people)

    def _sync(self) -> None:
        width = None if self._raw_size is None else self._raw_size[0]
        image = self._raw_image
        flip = self._flipped and image is not None and width is not None
        if flip:
            if self._flipped_image is None:
                self._flipped_image = image.flipped(Qt.Orientation.Horizontal)
            image = self._flipped_image
        ImageView.setImage(self, image, self._raw_size)  # this resets the people
        people = [mirror_person(p, width) for p in self._raw_people] if flip else self._raw_people
        ImageView.setPeople(self, people, self._raw_selected)

    # -- mouse ------------------------------------------------------------------------------
    def mousePressEvent(self, event) -> None:  # noqa: N802
        if event.button() == Qt.MouseButton.LeftButton:
            inside = self.to_image_point(event.position()) is not None
            # The person is picked on release: a drag of the image must not change the pick.
            self._press = event.position() if inside else None
            event.accept()
            return
        super().mousePressEvent(event)

    def mouseMoveEvent(self, event) -> None:  # noqa: N802
        if self._press is not None and event.buttons() & Qt.MouseButton.LeftButton:
            moved = (event.position() - self._press).toPoint().manhattanLength()
            if moved >= QApplication.startDragDistance():
                self._press = None
                self.drag_requested.emit()
                event.accept()
                return
        super().mouseMoveEvent(event)

    def mouseReleaseEvent(self, event) -> None:  # noqa: N802
        pressed, self._press = self._press, None
        if pressed is not None and event.button() == Qt.MouseButton.LeftButton:
            self.pick_at(pressed)  # a click inside a person's box picks that person
            event.accept()
            return
        super().mouseReleaseEvent(event)


# -- the window -----------------------------------------------------------------------------
class CompareWindow(QDialog):
    """The input and one reference side by side, with the scores and the breakdown."""

    # (the result, whether the flipped view is shown, an empty QMenu): a slot adds actions (task 3.3)
    context_menu_requested = Signal(object, bool, object)
    # (the input's path, the matched input person, the picture's (width, height), an empty QMenu)
    input_menu_requested = Signal(str, object, object, object)
    # Whether the flipped reference is shown, each time it is (re)applied: the window starts the
    # flipped copy a drag needs as soon as the flipped view is on.
    flipped_shown = Signal(bool)
    dragged_out = Signal(object)  # the result whose picture was dragged out and dropped
    _input_decoded = Signal(int, object, int, int)  # token, QImage or None, original width, height
    _reference_decoded = Signal(int, object, int, int)

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setWindowTitle("Compare")
        self.setModal(False)
        self.setMinimumSize(*WINDOW_MIN_SIZE)
        self.resize(1120, 720)
        self.drag_mime_provider: Callable[[RankedEntry, bool], QMimeData | None] | None = None

        self._ctx: CompareContext | None = None
        self._ref_people: list[Person] = []
        self._pick = 0
        self._picked = False  # the user clicked a person in the reference of the result shown
        self._score: PairScore | None = None
        self._tokens = itertools.count(1)
        self._token = 0  # the entry whose images may still arrive
        self._input_key: tuple | None = None  # (path, size, mtime) of the input image shown
        self._pending_input_key: tuple | None = None
        self._ref_cache: tuple | None = None  # (key, image, width, height) of the last reference decoded
        self._reference_loading = False  # the shown reference is being decoded in the background
        self._reference_unreadable = False  # its picture could not be read: the note under it says so
        self._pending_ref_key: tuple | None = None
        self._placed = False
        self._input_jobs = _PreviewJobs(self._input_decoded.emit)
        self._reference_jobs = _PreviewJobs(self._reference_decoded.emit)
        self.destroyed.connect(self._input_jobs.close)
        self.destroyed.connect(self._reference_jobs.close)
        self._input_decoded.connect(self._on_input_decoded, Qt.ConnectionType.QueuedConnection)
        self._reference_decoded.connect(self._on_reference_decoded, Qt.ConnectionType.QueuedConnection)

        pad = int(theme.SPACE["space-4"])
        gap = int(theme.SPACE["space-3"])
        outer = QVBoxLayout(self)
        outer.setContentsMargins(0, 0, 0, 0)
        outer.setSpacing(0)
        outer.addWidget(self._build_header())  # the new look only
        row = QHBoxLayout()
        row.setContentsMargins(pad, pad, pad, pad)
        row.setSpacing(gap)
        outer.addLayout(row, 1)
        self._row = row

        # Input pane
        self.input_view = ImageView("Input picture")
        self.input_view.pickable = False  # the input person is chosen in the main window
        self.input_view.setCursor(Qt.CursorShape.ArrowCursor)
        self.input_view.setContextMenuPolicy(Qt.ContextMenuPolicy.CustomContextMenu)
        self.input_view.customContextMenuRequested.connect(self._on_input_menu)
        self.input_header = SectionHeader("Input", "image")
        self.input_note = Label("", "caption", "faint")
        row.addWidget(self._pane(self.input_header, self.input_view, self.input_note), 1)

        # Reference pane
        self.reference_view = _ReferenceView()
        self.reference_view.setContextMenuPolicy(Qt.ContextMenuPolicy.CustomContextMenu)
        self.reference_header = SectionHeader("Reference", "image")
        self.reference_name = Label("", "caption", "faint")
        self.reference_header.addAction(self.reference_name)
        self.reference_note = Label("", "caption", "faint")
        row.addWidget(self._pane(self.reference_header, self.reference_view, self.reference_note), 1)

        row.addWidget(self._build_side(), 0)

        self.reference_view.person_clicked.connect(self._on_reference_clicked)
        self.reference_view.customContextMenuRequested.connect(self._on_context_menu)
        self.reference_view.drag_requested.connect(self._start_drag)
        self.flip_switch.toggled.connect(self._on_flip_toggled)
        self._show_empty("Open a result to compare it with the input.")
        self.apply_look(theme.NEW_LOOK)

    # -- building ---------------------------------------------------------------------------
    def _build_header(self) -> QWidget:
        """The new look's header: the file, the score, Mirrored, Show flipped and the hand-over
        buttons (the same actions as the right-click menu)."""
        header = QWidget()
        header.setObjectName("pageHeader")
        header.setAttribute(Qt.WidgetAttribute.WA_StyledBackground, True)
        header.setVisible(False)
        self.header = header
        row = QHBoxLayout(header)
        theme.set_margins(row, 24, 14, 24, 14, 12)
        self.header_name = ElidedLabel("", "card-title")
        self.header_score = Label("", "page-title")
        self.header_badge = Badge("Mirrored", "accent", icon="flip-horizontal-2")
        self.header_badge.setVisible(False)
        row.addWidget(self.header_name)
        row.addWidget(self.header_score)
        row.addWidget(self.header_badge)
        row.addStretch(1)
        self._header_flip = QHBoxLayout()
        self._header_flip.setSpacing(int(theme.SPACE["space-2"]))
        row.addLayout(self._header_flip)
        row.addSpacing(theme.px(8))
        self.copy_button = Button("Copy image", "secondary", "sm", icon="copy")
        self.open_button = Button("Open folder", "secondary", "sm", icon="folder-open")
        self.save_button = Button("Save copy", "secondary", "sm", icon="save")
        for button, kind in ((self.copy_button, "copy"), (self.open_button, "open"), (self.save_button, "save")):
            button.clicked.connect(lambda _checked=False, k=kind: self.hand_over(k))
            row.addWidget(button)
        return header

    def apply_look(self, new: bool) -> None:
        """The old look keeps the score and Show flipped in the side card; the new one puts them
        in the header, with buttons for the hand-over actions."""
        self.header.setVisible(new)
        self.side_card.setFixedWidth(theme.pick(*SIDE_COLUMN_WIDTH))
        target, other = (self._header_flip, self._flip_row) if new else (self._flip_row, self._header_flip)
        for widget in (self.flip_switch, self.flip_label):
            if target.indexOf(widget) < 0:
                other.removeWidget(widget)
                target.insertWidget(target.count() - (0 if new else 1), widget)
        self.total_label.setVisible(not new)
        self._sync_header(self._score)

    def hand_over(self, kind: str) -> bool:
        """Run a hand-over action of the result shown ("copy", "open" or "save"): the menu's own
        action, for the flipped picture while Show flipped is on. False when there is none."""
        entry = self.current_entry()
        if entry is None:
            return False
        flipped = self.is_flipped()
        wanted = {
            "copy": ("Copy flipped image",) if flipped else ("Copy image",),
            "open": ("Open folder",),
            "save": ("Save flipped copy to",) if flipped else ("Save copy to",),
        }[kind]
        menu = QMenu(self)
        try:
            self.context_menu_requested.emit(entry, flipped, menu)
            for action in menu.actions():
                if action.text().startswith(wanted):
                    action.trigger()
                    return True
            return False
        finally:
            menu.deleteLater()

    def _sync_header(self, score: PairScore | None) -> None:
        entry = self.current_entry() if self._ctx is not None else None
        name = os.path.basename(entry.path) if entry is not None else "Compare"
        self.header_name.setText(name)
        self.header_name.setToolTip(entry.path if entry is not None else "")
        ok = score is not None and score.status == "ok"
        self.header_score.setText(f"{round(score.total)}" if ok else (DASH if score is not None else ""))
        self.header_badge.setVisible(ok and score.mirrored)
        self.mirrored_badge.setVisible(ok and score.mirrored and not theme.NEW_LOOK)
        for button in (self.copy_button, self.open_button, self.save_button):
            button.setEnabled(entry is not None)

    @staticmethod
    def _pane(header: SectionHeader, view: QWidget, note: Label) -> QFrame:
        card = QFrame()
        card.setObjectName("card")
        col = QVBoxLayout(card)
        pad = int(theme.SPACE["space-3.5"])
        col.setContentsMargins(pad, pad, pad, pad)
        col.setSpacing(int(theme.SPACE["space-3"]))
        col.addWidget(header)
        col.addWidget(view, 1)
        note.setWordWrap(True)
        note.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Minimum)
        col.addWidget(note)
        return card

    def _build_side(self) -> QFrame:
        card = QFrame()
        card.setObjectName("card")
        card.setFixedWidth(theme.pick(*SIDE_COLUMN_WIDTH))
        self.side_card = card
        outer = QVBoxLayout(card)
        pad = int(theme.SPACE["space-3.5"])
        outer.setContentsMargins(pad, pad, 0, pad)
        outer.setSpacing(0)
        scroll = self.side_scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QFrame.Shape.NoFrame)
        scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        body = QWidget()
        body.setObjectName("compareSide")
        body.setStyleSheet("QWidget#compareSide { background: transparent; }")
        scroll.setWidget(body)
        outer.addWidget(scroll)
        # what a hand-over action did ("Saved as …", "The file is no longer there")
        self.status_note = Label("", "caption", "muted")
        self.status_note.setWordWrap(True)
        self.status_note.setContentsMargins(0, int(theme.SPACE["space-2"]), pad, 0)
        outer.addWidget(self.status_note)
        col = QVBoxLayout(body)
        col.setContentsMargins(0, 0, pad, 0)
        col.setSpacing(int(theme.SPACE["space-3"]))

        col.addWidget(SectionHeader("Score", "search"))
        self.message = Label("", "ui", "muted")
        self.message.setWordWrap(True)
        col.addWidget(self.message)

        self.score_block = QWidget()
        sb = QVBoxLayout(self.score_block)
        sb.setContentsMargins(0, 0, 0, 0)
        sb.setSpacing(int(theme.SPACE["space-2"]))
        total_row = QHBoxLayout()
        total_row.setSpacing(int(theme.SPACE["space-3"]))
        self.total_label = Label("", "page-title", "text", size_px=44)
        total_row.addWidget(self.total_label)
        self.mirrored_badge = Badge("Mirrored", "accent", icon="flip-horizontal-2")
        total_row.addWidget(self.mirrored_badge, 0, Qt.AlignmentFlag.AlignBottom)
        total_row.addStretch(1)
        sb.addLayout(total_row)
        self.parts_label = Label("", "ui", "muted")
        sb.addWidget(self.parts_label)
        flip_row = QHBoxLayout()
        flip_row.setSpacing(int(theme.SPACE["space-2"]))
        self._flip_row = flip_row
        self.flip_switch = Switch("Show flipped")
        self.flip_label = Label("Show flipped", "ui", "text")
        flip_row.addWidget(self.flip_switch)
        flip_row.addWidget(self.flip_label)
        flip_row.addStretch(1)
        sb.addLayout(flip_row)
        col.addWidget(self.score_block)

        self.facing_block = QWidget()
        fb = QVBoxLayout(self.facing_block)
        fb.setContentsMargins(0, 0, 0, 0)
        fb.setSpacing(int(theme.SPACE["space-1"]))
        fb.addWidget(Label("Facing", "card-title"))
        self.input_facing = Label("", "ui", "body")
        self.reference_facing = Label("", "ui", "body")
        self.facing_diff = Label("", "ui", "muted")
        self.wanted_facing = Label("", "ui", "body")
        self.wanted_facing.setVisible(False)
        for label in (self.input_facing, self.wanted_facing, self.reference_facing, self.facing_diff):
            label.setWordWrap(True)
            fb.addWidget(label)
        col.addWidget(self.facing_block)

        self.limb_block = QWidget()
        lb = QVBoxLayout(self.limb_block)
        lb.setContentsMargins(0, 0, 0, 0)
        lb.setSpacing(int(theme.SPACE["space-1"]))
        lb.addWidget(Label("Limbs", "card-title"))
        grid = QGridLayout()
        grid.setHorizontalSpacing(int(theme.SPACE["space-2"]))
        grid.setVerticalSpacing(int(theme.SPACE["space-1"]))
        grid.setColumnStretch(0, 1)
        for column, title in enumerate(("Limb", "Angle", "Score", "")):
            grid.addWidget(Label(title, "caption", "faint"), 0, column)
        self.limb_rows: dict[str, tuple[Label, Label, Badge]] = {}
        for r, name in enumerate(LIMB_NAMES, start=1):
            angle, score = Label("", "ui", "body"), Label("", "ui", "body")
            angle.setAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
            score.setAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
            badge = Badge("not compared", "neutral")
            grid.addWidget(Label(limb_title(name), "ui", "body"), r, 0)
            grid.addWidget(angle, r, 1)
            grid.addWidget(score, r, 2)
            grid.addWidget(badge, r, 3)
            self.limb_rows[name] = (angle, score, badge)
        lb.addLayout(grid)
        lb.addWidget(self._wrapped("Left and right are the person's own.", "faint"))
        col.addWidget(self.limb_block)
        col.addStretch(1)
        return card

    @staticmethod
    def _wrapped(text: str, token: str) -> Label:
        label = Label(text, "caption", token)
        label.setWordWrap(True)
        return label

    # -- API --------------------------------------------------------------------------------
    def is_flipped(self) -> bool:
        return self._score is not None and self._score.mirrored and self.flip_switch.isChecked()

    def current_entry(self) -> RankedEntry | None:
        return None if self._ctx is None else self._ctx.entry

    def current_score(self) -> PairScore | None:
        return self._score

    def reference_pick(self) -> int:
        """Which saved person of the reference is scored (0 is the most prominent)."""
        return self._pick

    def show_note(self, tone: str, text: str) -> None:
        """A hand-over result or error under the scores ("muted" or "error", as notify gives it)."""
        self.status_note.setText(text)
        self.status_note.setToken("danger-text" if tone == "error" else "muted")

    def show_entry(self, ctx: CompareContext) -> None:
        """(Re)fill the view for a result, on the person it matched (0, the most prominent, when
        that one is not saved any more). A click made before is forgotten."""
        self._token = next(self._tokens)
        self._ctx = ctx
        self._pick, self._picked = 0, False
        self._reference_unreadable = False
        self._score = None
        entry = ctx.entry
        self.setWindowTitle(os.path.basename(entry.path) or "Compare")
        self.reference_name.setText(_elide(os.path.basename(entry.path), self.reference_name.font(), 220))
        self.reference_name.setToolTip(entry.path)
        self.reference_note.setText("")
        self.input_note.setText("")
        self.status_note.setText("")  # an older result's note must not show on this one
        self._fill_input(ctx)
        self.reference_view.clear_all()
        self._show_reference_image(entry.path)
        self._ref_people, problem = self._read_reference_people(ctx)
        if problem is not None:
            self._show_empty(problem)
            return
        self._pick = self._saved_person(entry)
        self.reference_view.show_people(self._ref_people, self._pick)
        self._update_reference_caption()
        self._rescore(reset_flip=True)

    def update_scoring(
        self, input_people: list[Person], query_index: int, weights: ScoreWeights, allow_mirror: bool,
        query_person: Person | None = None, wanted_facing: str | None = None,
        left_out: frozenset[str] = frozenset(), everyone: bool = False,
    ) -> None:
        """The sliders, the mirror switch, the matched input person or the search options changed:
        score the current reference pick again. The flipped switch is reset only if the mirrored state changes."""
        if self._ctx is None:
            return
        self._ctx = dataclasses.replace(
            self._ctx, input_people=list(input_people), query_index=query_index,
            weights=weights, allow_mirror=allow_mirror, query_person=query_person,
            wanted_facing=wanted_facing, left_out=left_out, everyone=everyone,
        )
        self.input_view.setPeople(self._ctx.input_people, query_index)
        self.input_view.setCursor(Qt.CursorShape.ArrowCursor)
        if self._ref_people:
            self._update_reference_caption()
            self._rescore(reset_flip=False)

    def follow_ranking(self, entry: RankedEntry | None) -> None:
        """The list changed: score the person it now has for the file shown (``entry``; None when
        the file is not in it, then the most prominent one). A person the user clicked stays."""
        if self._ctx is None or self._picked or not self._ref_people:
            return
        person = 0
        if entry is not None:
            self._ctx = dataclasses.replace(self._ctx, entry=entry)  # its mirrored state, for the menus
            person = self._saved_person(entry)
        if person != self._pick:
            self._show_person(person)

    def clear(self, message: str | None = None) -> None:
        """Input, library or engine changed: show nothing of the old result."""
        self._token = next(self._tokens)  # a decode still running is dropped
        self._ctx = None
        self._reference_loading = False
        self._ref_people, self._pick, self._picked, self._score = [], 0, False, None
        self._input_key = None
        self.setWindowTitle("Compare")
        self.input_view.setImage(None)
        self.reference_view.clear_all()
        self.reference_name.setText("")
        self.reference_name.setToolTip("")
        self.input_note.setText("")
        self.reference_note.setText("")
        self.status_note.setText("")
        self._show_empty(message or "Open a result to compare it with the input.")

    # -- loading ----------------------------------------------------------------------------
    def _saved_person(self, entry: RankedEntry) -> int:
        """The entry's person, or 0 when the saved results no longer have that number."""
        return entry.person if 0 <= entry.person < len(self._ref_people) else 0

    @staticmethod
    def _read_reference_people(ctx: CompareContext) -> tuple[list[Person], str | None]:
        """Every saved person of the reference file, or (nothing, a plain message)."""
        try:
            conn = connect_readonly(ctx.data_dir)
        except (LibraryError, sqlite3.Error, OSError):
            return [], "The saved results of this reference could not be read."
        try:
            people = load_people(conn, ctx.entry.file_id, ctx.engine_id)
        except (sqlite3.Error, ValueError):
            return [], "The saved results of this reference could not be read."
        finally:
            conn.close()
        if not people:
            return [], "No saved person was found for this reference. Analyse the library again."
        return people, None

    @staticmethod
    def _file_key(path: str) -> tuple | None:
        """(path, size, mtime) of a file, or None when it cannot be read."""
        try:
            st = os.stat(path)
        except OSError:
            return None
        return (path, st.st_size, st.st_mtime_ns)

    def _show_reference_image(self, path: str) -> None:
        """The reference image: the one decoded last when it is the same file (path, size and
        mtime), else decoded in the background."""
        key = self._file_key(path)
        cached = self._ref_cache
        if key is not None and cached is not None and cached[0] == key:
            self._pending_ref_key = None
            self._reference_loading = False
            self.reference_view.show_reference(cached[1], (cached[2], cached[3]))
            return
        self._pending_ref_key = key
        self._reference_loading = True
        self._reference_jobs.submit(self._token, path)

    def _fill_input(self, ctx: CompareContext) -> None:
        self.input_view.setSourceSize(ctx.input_size)
        self.input_view.setPeople(ctx.input_people, ctx.query_index)
        self.input_view.setCursor(Qt.CursorShape.ArrowCursor)
        key = self._file_key(ctx.input_path)
        if ctx.input_image is not None:
            # the input panel already holds the decoded preview: no second decode of the file
            self._input_key = key
            self.input_view.setPreview(ctx.input_image, ctx.input_size)
            return
        if key is not None and key == self._input_key and self.input_view.hasImage():
            return  # the same file is already shown
        self._input_key = None
        self.input_view.setImage(None, ctx.input_size)
        self.input_view.setPeople(ctx.input_people, ctx.query_index)
        self.input_view.setCursor(Qt.CursorShape.ArrowCursor)
        self._pending_input_key = key
        self._input_jobs.submit(self._token, ctx.input_path)

    def _on_input_decoded(self, token: int, image, width: int, height: int) -> None:
        if token != self._token or self._ctx is None:
            return  # a newer entry (or clear) replaced this one
        if image is None:
            self.input_note.setText("The input image could not be read.")
            return
        self.input_view.setPreview(image, self._ctx.input_size)
        self._input_key = self._pending_input_key

    def _on_reference_decoded(self, token: int, image, width: int, height: int) -> None:
        if token != self._token or self._ctx is None:
            return
        self._reference_loading = False
        if self.is_flipped() and self.isVisible():  # (opened again, show_entry tells it)
            self.flipped_shown.emit(True)  # held back by _apply_flip
        if image is None:
            self._reference_unreadable = True
            self.reference_note.setText("The reference image could not be read.")
            return
        if self._pending_ref_key is not None:
            self._ref_cache = (self._pending_ref_key, image, width, height)  # (at most one is kept)
        self.reference_view.show_reference(image, (width, height))

    # -- scoring ----------------------------------------------------------------------------
    def _query_person(self) -> Person | None:
        ctx = self._ctx
        if ctx is None or not 0 <= ctx.query_index < len(ctx.input_people):
            return None
        return ctx.query_person or ctx.input_people[ctx.query_index]

    def _rescore(self, reset_flip: bool) -> None:
        ctx = self._ctx
        if ctx is None or not self._ref_people:
            return
        query = self._query_person()
        if query is None:
            self._score = None
            self._show_empty("No person was found in the input.")
            return
        was = None if self._score is None else self._score.mirrored
        try:
            score = score_pair(
                query, self._ref_people[self._pick], ctx.weights, ctx.allow_mirror,
                has_joint_conf=ctx.has_joint_conf,
            )
        except ValueError as exc:
            self._score = None
            self._show_empty(f"These settings cannot be scored: {exc}")
            return
        self._score = score
        self._show_score(score)
        blocked = self.flip_switch.blockSignals(True)
        try:
            if reset_flip or was != score.mirrored:
                self.flip_switch.setChecked(score.mirrored)
            self.flip_switch.setEnabled(score.mirrored)
            if not score.mirrored:
                self.flip_switch.setChecked(False)
        finally:
            self.flip_switch.blockSignals(blocked)
        self._apply_flip()

    def _show_score(self, score: PairScore) -> None:
        self.message.setText("")
        self.message.setVisible(False)
        self.score_block.setVisible(True)
        ok = score.status == "ok"
        self.facing_block.setVisible(ok)
        self.limb_block.setVisible(ok)
        self.mirrored_badge.setVisible(ok and score.mirrored)
        self._sync_header(score)
        if not ok:
            self.total_label.setText(DASH)
            self.parts_label.setText(STATUS_WORDS.get(score.status, f"These two cannot be compared ({score.status})."))
            return
        self.total_label.setText(f"{round(score.total)}")
        facing = DASH if score.facing is None else f"{round(score.facing)}"
        self.parts_label.setText(f"Pose {round(score.pose)} {DOT} Facing {facing}")
        for limb in score.limbs:
            angle, value, badge = self.limb_rows[limb.name]
            word, tone = limb_verdict(limb.score if limb.compared else None)
            left_out = self._ctx.left_out if self._ctx is not None else ()
            if not limb.compared and any(limb.name in PART_LIMBS[part] for part in left_out):
                word = LEFT_OUT
            angle.setText(DASH if limb.angle_deg is None else f"{limb.angle_deg:.0f}{DEGREE}")
            value.setText(DASH if limb.score is None else f"{round(limb.score)}")
            badge.setText(word)
            badge.setTone(tone)

    def _show_empty(self, message: str) -> None:
        """No scores: a plain message in their place."""
        self._score = None
        self.message.setText(message)
        self.message.setVisible(True)
        self.score_block.setVisible(False)
        self.facing_block.setVisible(False)
        self.limb_block.setVisible(False)
        blocked = self.flip_switch.blockSignals(True)
        self.flip_switch.setChecked(False)
        self.flip_switch.setEnabled(False)
        self.flip_switch.blockSignals(blocked)
        self.reference_view.set_flipped(False)
        self.flipped_shown.emit(False)
        self._sync_header(None)

    def _apply_flip(self) -> None:
        self.reference_view.set_flipped(self.is_flipped())
        self._update_facing()
        if self.is_flipped() and self._reference_loading:
            return  # told when it is decoded: the flipped copy decodes the same whole photo again
        self.flipped_shown.emit(self.is_flipped())

    def _update_facing(self) -> None:
        """Each body's facing, as shown: the reference is mirrored while the flipped view is on."""
        ctx, score = self._ctx, self._score
        if ctx is None or score is None or score.status != "ok":
            return
        query = ctx.input_people[ctx.query_index]  # the input's own facing, whatever is wanted
        own = facing_of(query, has_joint_conf=ctx.has_joint_conf)
        ref = self._ref_people[self._pick]
        if self.is_flipped():
            j3, cf = mirror_joints3d(ref.joints3d, ref.conf)
            ref = dataclasses.replace(ref, joints3d=j3, conf=cf)
        self.input_facing.setText(f"Input: {facing_text(own)}")
        wanted = ctx.wanted_facing
        self.wanted_facing.setVisible(wanted is not None)
        if wanted is not None:
            text = f"Wanted: {facing_label(FACINGS[wanted])}"
            if own is None:
                text += " (the input shows no facing to turn)"
            self.wanted_facing.setText(text)
        suffix = " (flipped)" if self.is_flipped() else ""
        self.reference_facing.setText(
            f"Reference{suffix}: {facing_text(facing_of(ref, has_joint_conf=ctx.has_joint_conf))}"
        )
        if score.facing_angle_deg is None:
            self.facing_diff.setText("")
        else:
            # The angle is the match's own: for a mirrored match, that of the flipped reference.
            flipped = score.mirrored and not self.is_flipped()
            angle = f"{round(score.facing_angle_deg)}{DEGREE}"
            if wanted is not None and own is not None:  # scored against the wanted facing
                who = "Flipped, the reference differs" if flipped else "The reference differs"
                text = f"{who} from the wanted facing by {angle}."
            else:
                who = "Flipped, the two" if flipped else "The two"
                text = f"{who} differ by {angle}."
            if score.facing_uncertain:
                text += " Front or back is uncertain for at least one of them."
            self.facing_diff.setText(text)

    def _update_reference_caption(self) -> None:
        if self._reference_unreadable:
            return  # the note says that; a slider must not take it away
        n = len(self._ref_people)
        if n < 2:
            self.reference_note.setText("One person was found in this reference.")
        else:
            everyone = self._ctx is not None and self._ctx.everyone
            caption = REPICK_CAPTION_EVERYONE if everyone else REPICK_CAPTION
            self.reference_note.setText(
                f"{n} people found. Click one to score that person, or press Tab until the picture is outlined and "
                f"use the Left and Right keys (person {self._pick + 1} of {n}). {caption}"
            )

    # -- events -----------------------------------------------------------------------------
    def _on_reference_clicked(self, index: int) -> None:
        if self._ctx is None or not 0 <= index < len(self._ref_people):
            return
        self._picked = True  # also a click on the one shown: the user wants that one
        if index != self._pick:
            self._show_person(index)

    def _show_person(self, index: int) -> None:
        self._pick = index
        self.reference_view.select(index)
        self._update_reference_caption()
        self._rescore(reset_flip=False)

    def _on_flip_toggled(self, _checked: bool) -> None:
        self._apply_flip()

    def _on_context_menu(self, pos: QPoint) -> None:
        entry = self.current_entry()
        if entry is None:
            return
        menu = QMenu(self)
        self.context_menu_requested.emit(entry, self.is_flipped(), menu)
        if menu.actions():  # nothing is shown until a slot (the hand-over actions) adds an action
            menu.aboutToHide.connect(menu.deleteLater)  # (an action runs before the deferred delete)
            menu.popup(self.reference_view.mapToGlobal(pos))
        else:
            menu.deleteLater()

    def _on_input_menu(self, pos: QPoint) -> None:
        ctx = self._ctx
        if ctx is None or not 0 <= ctx.query_index < len(ctx.input_people):
            return
        menu = QMenu(self)
        # the person as found, never the one changed by the search options
        self.input_menu_requested.emit(ctx.input_path, ctx.input_people[ctx.query_index], ctx.input_size, menu)
        if menu.actions():
            menu.aboutToHide.connect(menu.deleteLater)
            menu.popup(self.input_view.mapToGlobal(pos))
        else:
            menu.deleteLater()

    def _start_drag(self) -> None:
        entry, provider = self.current_entry(), self.drag_mime_provider
        if entry is None or provider is None:
            return
        mime = provider(entry, self.is_flipped())
        if mime is None:
            return
        drag = QDrag(self.reference_view)
        drag.setMimeData(mime)
        image = self.reference_view.shown_image()
        if image is not None and not image.isNull():
            side = DRAG_PIXMAP_SIDE
            drag.setPixmap(QPixmap.fromImage(image.scaled(side, side, Qt.AspectRatioMode.KeepAspectRatio, Qt.TransformationMode.SmoothTransformation)))
        if drag.exec(Qt.DropAction.CopyAction) != Qt.DropAction.IgnoreAction:
            self.dragged_out.emit(entry)

    def showEvent(self, event) -> None:  # noqa: N802
        super().showEvent(event)
        if not event.spontaneous():
            # Each time it is opened the arrow keys scroll the scores, not change the person, and nothing is outlined.
            self.side_scroll.setFocus()
        if not self._placed:
            self._placed = True
            self._place_beside_parent()

    def _place_beside_parent(self) -> None:
        """Open to the right of the main window if there is room, else on its right edge."""
        parent = self.parentWidget()
        if parent is None:
            return
        screen = parent.screen() or QApplication.primaryScreen()
        if screen is None:
            return
        area = screen.availableGeometry()
        outer = parent.frameGeometry()
        width, height = self.frameGeometry().width(), self.frameGeometry().height()
        x = outer.right() + 1
        if x + width > area.right():
            x = max(area.left(), area.right() - width)
        y = min(max(area.top(), outer.top()), max(area.top(), area.bottom() - height))
        self.move(QRect(x, y, width, height).topLeft())
