"""Import names: the list of what the reading found (rulz/import_names.py), to tick, and the import."""
from __future__ import annotations

import html
import sqlite3

from PySide6.QtCore import QAbstractListModel, QModelIndex, QRectF, QSize, Qt, Signal
from PySide6.QtGui import QColor, QFont, QFontMetrics, QPainter, QPainterPath, QPen, QTextLayout, QTextOption
from PySide6.QtWidgets import (QAbstractItemView, QApplication, QCheckBox, QHBoxLayout, QListView, QStyle,
                               QStyledItemDelegate)

from .. import checks, config, xmp
from .. import import_names as core
from . import dialogs, theme
from .common import button, plural
from .thumbs import ThumbLoader

FACE, GAP, FACES = 40, 4, 4   # the face pictures of a row
TEXT_X = 40 + FACES * (FACE + GAP) + 8   # where the words of a row start: after the tick and the faces
LONG_IMPORT = 20_000          # faces from which the window says that it is busy (about a second on a fast PC)

# What was left out (the keys of Found.skipped), said of one and of several
_LEFT_OUT = {
    core.AWAY: ("photo on a drive or in a folder that can't be reached",
                "photos on a drive or in a folder that can't be reached"),
    core.OUTSIDE: ("photo in a folder that is a link to another place",
                   "photos in a folder that is a link to another place"),
    checks.MISSING: ("photo whose file is missing", "photos whose file is missing"),
    checks.CHANGED: ("photo that changed since the last scan or isn't read yet",
                     "photos that changed since the last scan or aren't read yet"),
    checks.UNREADABLE: ("photo that couldn't be read at the last scan",
                        "photos that couldn't be read at the last scan"),
    xmp.UNLISTED: ("photo in a folder that can't be read", "photos in a folder that can't be read"),
    xmp.PHOTO_LINK: ("photo that is a link", "photos that are links"),
    xmp.SHARED: ("sidecar that could belong to more than one picture",
                 "sidecars that could belong to more than one picture"),
    core.BROKEN: ("file that can't be read", "files that can't be read"),
    core.RESHAPED: ("file with names for a picture of another shape",
                    "files with names for a picture of another shape"),
    core.NOT_SURE: ("photo with names that fit more than one way", "photos with names that fit more than one way"),
    core.CONFLICT: ("face with different names in different files", "faces with different names in different files"),
    core.NO_FACE: ("name without a matching face", "names without a matching face"),
    core.UNCLEAR: ("name that fits more than one face, or none clearly",
                   "names that fit more than one face, or none clearly"),
    core.NO_NAME: ("box without a name", "boxes without a name"),
    core.BAD_BOX: ("box that can't be right", "boxes that can't be right"),
}

_LOOKED_IN = ("XMP sidecar files beside your photos (.xmp), inside the JPEG files themselves and in Picasa's "
              ".picasa.ini files")

# Left out without having been read: RulZ can't say that there are no names in these
_UNREAD = (core.AWAY, core.OUTSIDE, core.BROKEN, checks.MISSING, checks.CHANGED, checks.UNREADABLE, xmp.SHARED,
           xmp.UNLISTED, xmp.PHOTO_LINK)


# ---- what is said ----------------------------------------------------------------------------------------------------
def left_out_text(skipped) -> str:
    """"Left out: 3 files that can't be read, 1 name without a matching face." ("" for nothing)."""
    parts = []
    for reason, n in skipped.items():
        if n:
            one, many = _LEFT_OUT.get(reason, (reason, reason))
            parts.append(f"{n:,} {one if n == 1 else many}")
    return f"Left out: {', '.join(parts)}." if parts else ""


def sources_text(found) -> str:
    """Where the names were: "RulZ found names in 40 XMP sidecars, inside 812 photos and in 3 Picasa files." """
    s, parts = found.sources, []
    if s[core.SIDECAR]:
        parts.append(f"in {plural(s[core.SIDECAR], 'XMP sidecar')}")
    if s[core.EMBEDDED]:
        parts.append(f"inside {plural(s[core.EMBEDDED], 'photo')}")
    if s[core.PICASA]:
        parts.append(f"in {plural(s[core.PICASA], 'Picasa file')}")
    where = ", ".join(parts[:-1]) + " and " + parts[-1] if len(parts) > 1 else "".join(parts)
    return f"RulZ looked at {plural(found.photos, 'photo')} and found names {where}."


def can_import(p) -> bool:
    """A name with a tick: it has faces to give, now or with the extra option."""
    return not p.problem and bool(p.new or p.other)


def kind_text(p) -> str:
    if p.problem:
        return ""
    if p.person_id is not None:
        return "Existing person"
    return "New person" if p.new or p.other else ""  # no faces: no person is made


def counts_text(p) -> str:
    parts = [] if p.new or p.other else ["Nothing to import"]
    if p.new:
        parts.append(plural(p.new, "face"))
    for n, what in ((p.other, "with someone else"), (p.unmatched, "without a matching face"),
                    (p.unsure, "not clear which face"), (p.already, "already named"), (p.kept, "kept as you chose")):
        if n:
            parts.append(f"{n:,} {what}")
    return " · ".join(parts)


def _problem_text(p) -> str:
    """The reason on a row, where the name stands above it: a very long name is cut in it."""
    return p.problem if len(p.name) <= 40 else p.problem.replace(p.name, p.name[:39] + "…")


def result_text(done) -> str:
    """What an import did (core.Applied)."""
    if done.faces:
        lines = [f"Imported {plural(done.names, 'name')}: {plural(done.faces, 'face')} named."]
        if done.new_people:
            lines.append(f"{done.new_people:,} new {'person' if done.new_people == 1 else 'people'}.")
        if done.moved:
            lines.append(f"{plural(done.moved, 'face')} moved from someone else.")
    else:
        lines = ["Nothing was imported."]
    lines += [f"Left out {plural(n, 'face')}: {reason}." for reason, n in done.left_out.items() if n]
    return " ".join(lines)


# ---- the list of names -----------------------------------------------------------------------------------------------
class NamesModel(QAbstractListModel):
    """The names that were found (core.FoundName), each with its tick. A model, not a widget for each: a library can
    have thousands of names."""

    ticks_changed = Signal()

    def __init__(self, people: list, parent=None):
        super().__init__(parent)
        self.people = people
        self.ticked = [can_import(p) for p in people]

    def rowCount(self, parent=QModelIndex()) -> int:
        return 0 if parent.isValid() else len(self.people)

    def flags(self, index):
        flags = Qt.ItemIsEnabled | Qt.ItemIsSelectable  # also a name without a tick: its reason has to be read
        if index.isValid() and can_import(self.people[index.row()]):
            flags |= Qt.ItemIsUserCheckable
        return flags

    def data(self, index, role=Qt.DisplayRole):
        if not index.isValid():
            return None
        p = self.people[index.row()]
        if role == Qt.DisplayRole:
            return p.name
        if role == Qt.CheckStateRole:
            return Qt.Checked if self.ticked[index.row()] else Qt.Unchecked
        if role == Qt.AccessibleTextRole:
            return ", ".join(x for x in (p.name, kind_text(p), counts_text(p).replace(" · ", ", "), p.problem) if x)
        if role == Qt.ToolTipRole:
            # A name from a file may look like formatting: escaped, and shown as rich text so that it wraps.
            lines = (p.name, kind_text(p), counts_text(p), p.problem)
            return "<qt>" + "<br>".join(html.escape(x) for x in lines if x) + "</qt>"
        return None

    def setData(self, index, value, role=Qt.EditRole) -> bool:
        if role != Qt.CheckStateRole or not self.flags(index) & Qt.ItemIsUserCheckable:
            return False
        self.ticked[index.row()] = Qt.CheckState(value) == Qt.Checked
        self.dataChanged.emit(index, index, [Qt.CheckStateRole])
        self.ticks_changed.emit()
        return True

    def toggle(self, index) -> None:
        if index.isValid():
            self.setData(index, Qt.Unchecked if self.ticked[index.row()] else Qt.Checked, Qt.CheckStateRole)

    def set_all(self, on: bool) -> None:
        self.ticked = [on and can_import(p) for p in self.people]
        if self.people:
            self.dataChanged.emit(self.index(0), self.index(len(self.people) - 1), [Qt.CheckStateRole])
        self.ticks_changed.emit()

    def chosen(self, include_other: bool) -> list:
        """The ticked names that would give at least one face."""
        return [p for p, on in zip(self.people, self.ticked) if on and p.to_import(include_other)]


def _fonts(base: QFont) -> tuple[QFont, QFont]:
    name, small = QFont(base), QFont(base)
    name.setWeight(QFont.DemiBold)
    small.setPointSizeF(max(8.0, base.pointSizeF() - 1))
    return name, small


def _wrap(text: str, font: QFont, width: int, lines: int) -> list[str]:
    """``text`` wrapped to ``width`` in at most ``lines`` lines, the last one cut with "…"."""
    layout = QTextLayout(text, font)
    option = QTextOption()
    option.setWrapMode(QTextOption.WrapAtWordBoundaryOrAnywhere)
    layout.setTextOption(option)
    layout.beginLayout()
    out: list[str] = []
    while len(out) < lines:
        line = layout.createLine()
        if not line.isValid():
            break
        line.setLineWidth(width)
        at = line.textStart()
        if len(out) == lines - 1:
            out.append(QFontMetrics(font).elidedText(text[at:], Qt.ElideRight, width))
        else:
            out.append(text[at:at + line.textLength()].rstrip())
    layout.endLayout()
    return out


class _NameDelegate(QStyledItemDelegate):
    """A row: the tick, a few faces, the name, new or existing, and how many faces."""

    def editorEvent(self, event, model, option, index) -> bool:
        return False  # the list ticks: left to itself, a click where the style puts its box would tick a second time

    def sizeHint(self, option, index) -> QSize:
        name, small = _fonts(option.font)
        return QSize(200, max(FACE + 16, QFontMetrics(name).height() + 2 * QFontMetrics(small).lineSpacing() + 12))

    def paint(self, p: QPainter, option, index) -> None:
        C = theme.C
        model = index.model()
        person = model.people[index.row()]
        on, can = model.ticked[index.row()], can_import(person)
        r = QRectF(option.rect).adjusted(1, 1, -1, -1)
        p.save()
        p.setRenderHints(QPainter.Antialiasing | QPainter.SmoothPixmapTransform)
        selected = bool(option.state & QStyle.State_Selected)
        if selected or option.state & QStyle.State_MouseOver:
            p.setPen(Qt.NoPen)
            p.setBrush(QColor(C["select" if selected else "hover"]))
            p.drawRoundedRect(r, 8, 8)
        if option.state & QStyle.State_HasFocus:  # where the keyboard is
            p.setPen(QPen(QColor(C["accent"]), 1.5))
            p.setBrush(Qt.NoBrush)
            p.drawRoundedRect(r.adjusted(0.5, 0.5, -0.5, -0.5), 8, 8)
        self._tick(p, QRectF(r.left() + 10, r.center().y() - 9, 18, 18), on, can)
        if not can:
            p.setOpacity(0.55)
        loader = ThumbLoader.instance()
        for i, face_id in enumerate(person.examples[:FACES]):
            self._face(p, QRectF(r.left() + 40 + i * (FACE + GAP), r.center().y() - FACE / 2, FACE, FACE),
                       loader.get(config.face_crop_file(face_id)))
        p.setOpacity(1.0)

        name_font, small = _fonts(option.font)
        x, width = r.left() + TEXT_X, max(40, int(r.width() - TEXT_X - 8))
        below = _wrap(_problem_text(person) if person.problem else counts_text(person), small, width, 2)
        line, step = QFontMetrics(name_font).height(), QFontMetrics(small).lineSpacing()
        top = r.center().y() - (line + len(below) * step) / 2
        kind = kind_text(person)
        kind_width = QFontMetrics(small).horizontalAdvance(kind) + 10 if kind else 0
        fm = QFontMetrics(name_font)
        shown = fm.elidedText(person.name, Qt.ElideRight, width - kind_width)
        p.setPen(QColor(C["text" if can else "muted"]))
        p.setFont(name_font)
        p.drawText(QRectF(x, top, width - kind_width, line), Qt.AlignLeft | Qt.AlignVCenter, shown)
        if kind:
            p.setPen(QColor(C["muted"]))
            p.setFont(small)
            p.drawText(QRectF(x + fm.horizontalAdvance(shown) + 10, top, kind_width, line),
                       Qt.AlignLeft | Qt.AlignVCenter, kind)
        p.setPen(QColor(C["accent_text" if person.problem else "muted"]))
        p.setFont(small)
        for i, part in enumerate(below):
            p.drawText(QRectF(x, top + line + i * step, width, step), Qt.AlignLeft | Qt.AlignVCenter, part)
        p.restore()

    @staticmethod
    def _tick(p: QPainter, box: QRectF, on: bool, can: bool) -> None:
        C = theme.C
        p.setPen(QPen(QColor(C["accent" if on else "border_strong" if can else "border"]), 1))
        p.setBrush(QColor(C["accent" if on else "card" if can else "placeholder"]))
        p.drawRoundedRect(box, 4, 4)
        if on:
            p.drawPixmap(int(box.left()) + 2, int(box.top()) + 2, theme.icon_pixmap("check", C["on_accent"], 14))

    @staticmethod
    def _face(p: QPainter, r: QRectF, picture) -> None:
        clip = QPainterPath()
        clip.addEllipse(r)
        p.save()
        p.setClipPath(clip)
        if picture is None:  # not read yet, or gone
            p.fillRect(r, QColor(theme.C["placeholder"]))
            size = int(r.width() * 0.55)
            p.drawPixmap(int(r.center().x() - size / 2), int(r.center().y() - size / 2),
                         theme.icon_pixmap("person", theme.C["muted"], size))
        else:
            side = min(picture.width(), picture.height())
            p.drawPixmap(r, picture, QRectF((picture.width() - side) / 2, (picture.height() - side) / 2, side, side))
        p.restore()


class NamesList(QListView):
    """A click on a row or Space ticks it."""

    def __init__(self, model: NamesModel):
        super().__init__()
        self.setObjectName("NameList")
        self.setAccessibleName("Names found")
        self.setUniformItemSizes(True)  # thousands of rows are laid out at once
        self.setItemDelegate(_NameDelegate(self))
        self.setVerticalScrollMode(QAbstractItemView.ScrollPerPixel)
        self.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        self.setEditTriggers(QAbstractItemView.NoEditTriggers)
        self.setMouseTracking(True)
        self.setModel(model)
        self.verticalScrollBar().setSingleStep(24)
        self.clicked.connect(model.toggle)
        ThumbLoader.instance().loaded.connect(self._picture_read)

    def _picture_read(self, _path: str) -> None:
        self.viewport().update()

    def keyPressEvent(self, e):
        if e.key() in (Qt.Key_Space, Qt.Key_Select) and not e.modifiers():
            self.model().toggle(self.currentIndex())
            return
        super().keyPressEvent(e)


# ---- the windows -----------------------------------------------------------------------------------------------------
class _DetailsModel(QAbstractListModel):
    def __init__(self, details: list, parent=None):
        super().__init__(parent)
        self.details = details

    def rowCount(self, parent=QModelIndex()) -> int:
        return 0 if parent.isValid() else len(self.details)

    def data(self, index, role=Qt.DisplayRole):
        if not index.isValid():
            return None
        path, why = self.details[index.row()]
        if role in (Qt.DisplayRole, Qt.AccessibleTextRole):
            return f"{path}\n{why}"
        if role == Qt.ToolTipRole:
            return f"<qt>{html.escape(path)}<br>{html.escape(why)}</qt>"
        return None


class _DetailsDelegate(QStyledItemDelegate):
    """The file, and under it in grey why it was left out."""

    def sizeHint(self, option, index) -> QSize:
        return QSize(200, 2 * option.fontMetrics.lineSpacing() + 10)

    def paint(self, p: QPainter, option, index) -> None:
        path, why = index.model().details[index.row()]
        fm, step = option.fontMetrics, option.fontMetrics.lineSpacing()
        r = option.rect.adjusted(8, 5, -8, -5)
        p.save()
        if option.state & (QStyle.State_Selected | QStyle.State_MouseOver):
            p.fillRect(option.rect, QColor(theme.C["select" if option.state & QStyle.State_Selected else "hover"]))
        p.setFont(option.font)
        # The path is cut in the middle: the file's name at its end stays.
        for i, (text, colour, cut) in enumerate(((path, "text", Qt.ElideMiddle), (why, "muted", Qt.ElideRight))):
            p.setPen(QColor(theme.C[colour]))
            p.drawText(QRectF(r.left(), r.top() + i * step, r.width(), step), Qt.AlignLeft | Qt.AlignVCenter,
                       fm.elidedText(text, cut, r.width()))
        p.restore()


def _height(parent, wanted: int) -> int:
    """A window over ``parent`` that isn't taller than RulZ's window."""
    while isinstance(parent, dialogs._Base):  # one of RulZ's small windows: how tall it is says nothing
        parent = parent.parentWidget()
    return min(wanted, parent.window().height() - 40) if parent is not None else wanted


class DetailsDialog(dialogs._Base):
    """The files and folders that were left out, each with why. There can be very many."""

    def __init__(self, parent, details: list):
        super().__init__(parent, "What was left out", 640)
        self.view = QListView()
        self.view.setObjectName("NameList")
        self.view.setAccessibleName("Files left out, and why")
        self.view.setUniformItemSizes(True)
        self.view.setItemDelegate(_DetailsDelegate(self.view))
        self.view.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        self.view.setEditTriggers(QAbstractItemView.NoEditTriggers)
        self.view.setModel(_DetailsModel(details, self.view))
        self.lay.addWidget(self.view, 1)
        row = QHBoxLayout()
        row.addStretch(1)
        self.close_btn = button("Close", primary=True)
        self.close_btn.clicked.connect(self.accept)
        row.addWidget(self.close_btn)
        self.lay.addLayout(row)
        self.resize(760, _height(parent, 560))
        self.view.setFocus()


class _WithLeftOut(dialogs._Base):
    """A window that says what was left out, with the list behind a button."""

    def _left_out(self, found) -> None:
        self.details = found.details
        text = left_out_text(found.skipped)
        self.left = dialogs._plain(text, muted=True)
        self.left.setVisible(bool(text))
        self.details_btn = button("Show details", flat=True)
        self.details_btn.setVisible(bool(found.details))
        self.details_btn.clicked.connect(self._show_details)

    def _show_details(self) -> None:
        dialogs.run(DetailsDialog(self, self.details))


class NamesDialog(_WithLeftOut):
    """The preview: the names that were found, to tick, and the button that imports them. ``do_import(names,
    include_other)`` returns what to say about it, or None when nothing was done and the window stays."""

    def __init__(self, parent, found, do_import):
        super().__init__(parent, "Import names", 640)
        self._import = do_import
        self.message: str | None = None
        self.intro = dialogs._plain(sources_text(found), muted=True)
        self.lay.addWidget(self.intro)
        self.model = NamesModel(found.people, self)
        self.view = NamesList(self.model)
        self.view.setMinimumHeight(160)
        self.all_btn = button("Tick all")
        self.all_btn.clicked.connect(lambda: self.model.set_all(True))
        self.none_btn = button("Tick none")
        self.none_btn.clicked.connect(lambda: self.model.set_all(False))
        row = QHBoxLayout()
        row.addWidget(self.all_btn)
        row.addWidget(self.none_btn)
        row.addStretch(1)
        self.lay.addLayout(row)
        self.lay.addWidget(self.view, 1)

        notes = []
        off = sum(1 for p in found.people if p.problem)
        if not any(can_import(p) for p in found.people):
            notes.append("There is nothing to import: the list says why for each name.")
        if off:
            notes.append(f"{plural(off, 'name')} can't be imported; the list says why.")
        self.note = dialogs._plain(" ".join(notes))
        self.note.setVisible(bool(notes))
        self.lay.addWidget(self.note)

        self.move_box = QCheckBox()
        self.move_box.setVisible(any(can_import(p) and p.other for p in found.people))
        self.move_box.toggled.connect(self._update)
        self.lay.addWidget(self.move_box)

        self._left_out(found)
        self.lay.addWidget(self.left)
        self.busy = dialogs._plain("")
        self.busy.hide()
        self.lay.addWidget(self.busy)

        row = QHBoxLayout()
        row.addWidget(self.details_btn)
        row.addStretch(1)
        self.cancel_btn = button("Cancel")
        self.cancel_btn.clicked.connect(self.reject)
        self.import_btn = button("Import names", primary=True)
        self.import_btn.clicked.connect(self._do_import)
        row.addWidget(self.cancel_btn)
        row.addWidget(self.import_btn)
        self.lay.addSpacing(6)
        self.lay.addLayout(row)
        self.model.ticks_changed.connect(self._update)
        self._update()
        order = (self.view, self.all_btn, self.none_btn, self.move_box, self.details_btn, self.cancel_btn,
                 self.import_btn)
        for a, b in zip(order, order[1:]):
            self.setTabOrder(a, b)
        self.lay.activate()
        need = self.lay.totalHeightForWidth(760)  # wrapped text isn't cut off, the list gives way
        self.resize(760, max(need, _height(parent, 700)))
        self.view.setFocus()
        if found.people:
            self.view.setCurrentIndex(self.model.index(0))

    def keyPressEvent(self, e):
        # Enter must not import by itself: this window can open while the user is typing somewhere else. A button
        # that has the focus still takes it.
        if e.key() not in (Qt.Key_Return, Qt.Key_Enter):
            super().keyPressEvent(e)

    def _update(self, *_) -> None:
        include = self.move_box.isChecked()
        n = len(self.model.chosen(include))
        self.import_btn.setText(f"Import {plural(n, 'name')}")
        self.import_btn.setEnabled(n > 0)
        other = sum(p.other for p, on in zip(self.model.people, self.model.ticked) if on)
        self.move_box.setText(f"Also move {plural(other, 'face')} that RulZ put with someone else")
        self.move_box.setEnabled(other > 0)

    def _do_import(self) -> None:
        include = self.move_box.isChecked() and self.move_box.isEnabled()
        chosen = self.model.chosen(include)
        faces = sum(p.to_import(include) for p in chosen)
        if faces >= LONG_IMPORT:  # the window waits: say so before it does
            self.busy.setText(f"Importing {plural(faces, 'face')}. This can take a while…")
            self.busy.show()
            self.lay.activate()
            self.repaint()
        self.import_btn.setEnabled(False)
        try:
            self.message = self._import([p.name for p in chosen], include)
        finally:
            self.busy.hide()
            self._update()
        if self.message is not None:
            self.accept()


class NothingDialog(_WithLeftOut):
    """No name to show: where RulZ looked, and what it had to leave out."""

    def __init__(self, parent, found):
        super().__init__(parent, "Import names", 520)
        if found.sources:
            text = "RulZ found names in files, but none that it could use."
        elif any(found.skipped[reason] for reason in _UNREAD):
            text = (f"RulZ found no face names in what it could read. It looks in {_LOOKED_IN}. Some programs only "
                    "write names to the files when you tell them to.")
        else:
            text = (f"RulZ looked for face names in {_LOOKED_IN}, and found none. Some programs only write names "
                    "to the files when you tell them to.")
        self.text = dialogs._plain(text)
        self.lay.addWidget(self.text)
        self._left_out(found)
        self.lay.addWidget(self.left)
        row = QHBoxLayout()
        row.addWidget(self.details_btn)
        row.addStretch(1)
        self.ok_btn = button("OK", primary=True)
        self.ok_btn.clicked.connect(self.accept)
        row.addWidget(self.ok_btn)
        self.lay.addSpacing(6)
        self.lay.addLayout(row)
        self.ok_btn.setDefault(True)
        self.ok_btn.setFocus()
        dialogs._fit(self)


# ---- the import ------------------------------------------------------------------------------------------------------
def import_found(ctx, parent, found, names: list[str], include_other: bool) -> str | None:
    """Give the faces their names as one undo step. Returns what to say, or None when nothing was done (a restore, a
    busy library)."""
    if ctx.refused_while_restoring():
        return None
    busy = False
    QApplication.setOverrideCursor(Qt.WaitCursor)
    try:
        with ctx.db.undoable() as step:  # a step that changed nothing is not kept
            done = core.apply_names(ctx.db, found, names, include_other)
            step.label = f"Import {plural(done.names, 'name')}"
    except sqlite3.OperationalError as e:
        if "locked" not in str(e) and "busy" not in str(e):
            raise
        busy = True
    finally:
        QApplication.restoreOverrideCursor()
    if busy:
        dialogs.info(parent, "Library is busy", "RulZ is saving scan results right now, so nothing was imported. "
                                                "Please try again in a moment.")
        return None
    ctx.data_changed(photos=False)
    text = result_text(done)
    if done.faces:
        text += dialogs.undo_hint(ctx, " This can't be undone." if ctx.db.undo_unavailable else "")
    return text


def show(ctx, found) -> None:
    """Show what a reading found (core.Found) and import what the user ticks. ``ctx``: the main window."""
    if not found.people:
        dialogs.run(NothingDialog(ctx, found))
        return
    dlg = NamesDialog(ctx, found, lambda names, other: import_found(ctx, dlg, found, names, other))
    accepted = dialogs.run(dlg)
    message = dlg.message
    dlg = None  # every match is held in memory: let go of the list once its window is closed
    if accepted and message:
        dialogs.info(ctx, "Import names", message)
