"""Dialogs: text input, confirmation, person picker, and the rename/merge flows."""
from __future__ import annotations

import os
import sqlite3
import threading
from typing import Callable

from PySide6.QtCore import QObject, QPoint, QRectF, QSize, Qt, QTimer, Signal
from PySide6.QtGui import QColor, QFont, QIcon, QPainter, QPainterPath, QPen
from PySide6.QtWidgets import (QAbstractButton, QApplication, QCheckBox, QDialog, QFileDialog, QFrame, QHBoxLayout,
                               QLabel, QLineEdit, QListWidget, QListWidgetItem, QScrollArea, QStyledItemDelegate,
                               QVBoxLayout, QWidget)

from .. import dates, export, transfer
from ..db import AlbumNameTaken, BirthdaysDiffer, Database, Person
from . import theme
from .common import Segmented, button, circle_pixmap, face_image, label, plural


def run(dlg: QDialog) -> bool:
    try:
        return dlg.exec() == QDialog.Accepted
    finally:
        dlg.deleteLater()


class _Base(QDialog):
    def __init__(self, parent: QWidget | None, title: str, width: int = 420):
        super().__init__(parent)
        self.setWindowTitle(title)
        self.setMinimumWidth(width)
        self.setWindowFlag(Qt.WindowContextHelpButtonHint, False)
        self.lay = QVBoxLayout(self)
        self.lay.setContentsMargins(24, 22, 24, 20)
        self.lay.setSpacing(12)
        h = QLabel(title)
        h.setObjectName("H2")
        self.lay.addWidget(h)

    def add_buttons(self, ok_text: str, *, danger=False, cancel_text="Cancel"):
        row = QHBoxLayout()
        row.addStretch(1)
        cancel = button(cancel_text)
        cancel.clicked.connect(self.reject)
        ok = button(ok_text, primary=not danger, danger=danger)
        (cancel if danger else ok).setDefault(True)  # Enter must not carry out what can't be taken back
        ok.clicked.connect(self.accept)
        row.addWidget(cancel)
        row.addWidget(ok)
        self.lay.addSpacing(6)
        self.lay.addLayout(row)
        if danger:
            cancel.setFocus()  # (once it is in the dialog: before, the focus would be lost)
        return ok


def ask_text(parent, title: str, prompt: str, text: str = "", ok_text: str = "Save",
             placeholder: str = "") -> str | None:
    dlg = _Base(parent, title)
    if prompt:
        lb = label(prompt, wrap=True)
        lb.setProperty("muted", True)
        dlg.lay.addWidget(lb)
    edit = QLineEdit(text)
    edit.setProperty("plain", True)
    edit.setPlaceholderText(placeholder)
    edit.selectAll()
    dlg.lay.addWidget(edit)
    dlg.add_buttons(ok_text)
    edit.returnPressed.connect(dlg.accept)
    return edit.text().strip() if run(dlg) else None


def confirm(parent, title: str, text: str, ok_text: str = "OK", danger: bool = False) -> bool:
    dlg = _Base(parent, title)
    dlg.lay.addWidget(label(text, wrap=True))
    dlg.add_buttons(ok_text, danger=danger)
    return run(dlg)


def undo_hint(parent, otherwise: str = "") -> str:
    """" You can undo this with Ctrl+Z." when the window's Undo will be able to undo the edit (undo on for this
    library and not paused by a regroup or a folder removal, which clear the history); ``otherwise`` if not."""
    try:
        blocked = getattr(parent.window(), "_undo_blocked", None)
        ok = blocked is not None and blocked() is None
    except Exception:  # noqa: BLE001 - no window (a test's stand-in): no promise
        ok = False
    return " You can undo this with Ctrl+Z." if ok else otherwise


def info(parent, title: str, text: str, *, send: tuple[str, object] | None = None) -> None:
    run(info_dialog(parent, title, text, send=send))


def info_dialog(parent, title: str, text: str, *, send: tuple[str, object] | None = None) -> QDialog:
    """The dialog `info` shows (tests drive it without exec): a message with an OK button. ``send`` is (button text,
    function) for a Send to button beside OK (a secondary one: OK stays the only primary button); the function returns
    the sentence to show once it has asked, or None."""
    dlg = _Base(parent, title)
    dlg.lay.addWidget(label(text, wrap=True))
    row = QHBoxLayout()
    row.addStretch(1)
    if send is not None:
        sent = label("", "Muted", wrap=True)
        dlg.lay.addWidget(sent)
        send_btn = button(send[0])
        dlg.send_btn = send_btn

        def clicked():
            told = send[1]()
            if told:
                sent.setText(told)
                send_btn.setEnabled(False)  # asked once; the launcher is already showing its question

        send_btn.clicked.connect(clicked)
        row.addWidget(send_btn)
    ok = button("OK", primary=True)
    ok.clicked.connect(dlg.accept)
    row.addWidget(ok)
    dlg.lay.addLayout(row)
    return dlg


class FolderCheck(QObject):
    """Looks at a folder on a thread of its own: one on a network drive that doesn't answer can take a minute, and the
    window must stay usable. ``start(look, callback)`` runs ``look()`` there and ``callback(answer)`` on the GUI thread
    (None when ``look`` failed). A folder that answers within ``QUICK`` seconds, as one on this PC does, is delivered
    before ``start`` returns, so nothing flickers. After ``cancel`` the answer is dropped."""

    QUICK = 0.2
    _done = Signal(int, object)  # which look, its answer

    def __init__(self, parent: QObject):
        super().__init__(parent)
        self.busy = False
        self._gen = 0
        self._callback: Callable[[object], None] | None = None
        self._done.connect(self._deliver)

    def start(self, look: Callable[[], object], callback: Callable[[object], None]) -> None:
        self._gen += 1
        gen, self._callback, self.busy = self._gen, callback, True
        answer: list = []

        def work():
            try:
                found = look()
            except Exception:  # a busy library, a path Windows can't read: the job itself looks again
                found = None
            answer.append(found)
            try:
                self._done.emit(gen, found)
            except RuntimeError:
                pass  # the dialog is gone

        t = threading.Thread(target=work, name="folder-look", daemon=True)
        t.start()
        t.join(self.QUICK)
        if answer:
            self._deliver(gen, answer[0])

    def cancel(self) -> None:
        self._gen += 1
        self.busy = False

    def _deliver(self, gen: int, found) -> None:
        if gen != self._gen:
            return  # cancelled, or delivered already
        self.cancel()
        self._callback(found)


LOOKING = "Looking for the folder you used last…"


class TransferDialog(_Base):
    """Choose a folder for Copy to folder, and copy or move. ``result_value`` is (folder, keep_originals)."""

    HINT_COPY = "The photos stay where they are; copies are added to the folder."
    HINT_MOVE = ("The photos are moved. Photos moved into a library folder keep their names and tags; photos "
                 "moved anywhere else leave RulZ.")

    def __init__(self, parent, db: Database, count: int, has_videos: bool = False):
        super().__init__(parent, "Copy to folder", 480)
        self.db = db
        self.count = count
        self.noun = "item" if has_videos else "photo"  # in a library with videos, a count includes them
        self.result_value = None
        start = db.get_setting("transfer_dir", "") or ""
        self.path = QLineEdit()
        self.path.setReadOnly(True)
        self.path.setProperty("plain", True)
        self.path.setPlaceholderText("Choose a folder…")
        self._check = FolderCheck(self)
        self.browse_btn = button("Browse…", "open_folder")
        self.browse_btn.clicked.connect(self._browse)
        row = QHBoxLayout()
        row.setSpacing(8)
        row.addWidget(self.path, 1)
        row.addWidget(self.browse_btn)
        self.lay.addLayout(row)
        self.keep = QCheckBox("Keep the originals where they are")
        self.keep.setChecked(db.get_setting("transfer_keep", "1") != "0")
        self.keep.toggled.connect(self._update)
        self.lay.addWidget(self.keep)
        self.hint = QLabel()
        self.hint.setWordWrap(True)
        self.hint.setProperty("muted", True)
        self.lay.addWidget(self.hint)
        self.ok = self.add_buttons("Copy")
        self.ok.clicked.disconnect()
        self.ok.clicked.connect(self._accept)
        self._update()
        if start:  # offered again when it is still there
            self.path.setPlaceholderText(LOOKING)
            self._check.start(lambda: os.path.isdir(start), lambda there: self._found(start if there else ""))

    def _found(self, folder: str):
        self.path.setPlaceholderText("Choose a folder…")
        self.path.setText(folder)
        self._update()

    def done(self, result: int):
        self._check.cancel()
        super().done(result)

    def _browse(self):
        start = self.path.text() or os.path.expanduser("~")
        folder = QFileDialog.getExistingDirectory(self, "Choose a folder for the photos", start)
        if folder:
            self._check.cancel()  # the folder of last time isn't needed any more
            self._found(os.path.normpath(folder))

    def _update(self):
        n = self.count
        verb = "Copy" if self.keep.isChecked() else "Move"
        self.ok.setText(f"{verb} {n:,} {self.noun}{'s' if n != 1 else ''}")
        self.hint.setText(self.HINT_COPY if self.keep.isChecked() else self.HINT_MOVE)
        self.ok.setEnabled(bool(self.path.text().strip()))

    def _accept(self):
        dest, keep = self.path.text().strip(), self.keep.isChecked()
        if not dest:
            return
        try:  # remembered for next time; a busy library only loses the memory
            self.db.set_setting("transfer_dir", dest)
            self.db.set_setting("transfer_keep", "1" if keep else "0")
        except sqlite3.OperationalError:
            pass
        self.result_value = (dest, keep)
        self.accept()


def ask_transfer(parent, db: Database, count: int, has_videos: bool = False) -> tuple[str, bool] | None:
    """Ask where to copy or move ``count`` photos: (folder, keep the originals) or None."""
    dlg = TransferDialog(parent, db, count, has_videos)
    return dlg.result_value if run(dlg) else None


def _has_videos(db: Database) -> bool:
    try:
        return db.one("SELECT 1 FROM photos WHERE kind=1 LIMIT 1") is not None
    except sqlite3.Error:
        return False


EXPORT_DIR = "export_dir"   # the folder the last export went into (its parent: the next default goes beside it)


def _with_library(path: str, look: Callable[[Database], object]):
    """``look(db)`` on a connection of its own: for a FolderCheck, whose thread can't use the window's."""
    db = Database(path, timeout=5)
    try:
        return look(db)
    finally:
        db.close()


def _path_problem(db: Database, folder: str) -> str:
    """Why an export can't go into ``folder``, or "": exported copies inside a library folder would be scanned in as
    new photos, so such a folder is refused (checked before anything starts)."""
    return ("That folder is part of your library: the exported copies would be added to it as new photos. "
            "Choose a folder outside your library folders.") if transfer.inside_library(db, folder) else ""


def _outside_library(db: Database, folder: str) -> bool:
    try:
        return not transfer.inside_library(db, folder)
    except sqlite3.Error:
        return True


def _export_base(db: Database) -> str:
    """Where a new export folder is made by default: the last one used, else Pictures. Never inside a library
    folder (the scan would take the exported copies in as new photos): then ``Documents\\RulZ exports``."""
    last = db.get_setting(EXPORT_DIR, "") or ""
    if last and os.path.isdir(last) and _outside_library(db, last):
        return last
    pics = os.path.expanduser("~\\Pictures")
    if os.path.isdir(pics) and _outside_library(db, pics):
        return pics
    docs = os.path.join(os.path.expanduser("~\\Documents"), "RulZ exports")
    return docs if _outside_library(db, docs) else ""


class _ExportDialog(_Base):
    """The folder row shared by the two export dialogs; the person's own folder under the last export folder is the
    default. A folder can be on an unreachable network drive, so it is looked at (is it in the library?) only when
    the dialog opens (the default, once) and when Export is pressed, never while options change, and always by a
    FolderCheck: meanwhile another folder can be chosen, or the dialog closed."""

    CHECKING = ("Checking the folder… A network folder that doesn't answer can take a minute. You can wait, choose "
                "another folder, or cancel.")

    def __init__(self, parent, db: Database, person: Person, title: str, width: int = 520):
        super().__init__(parent, title, width)
        self.db = db
        self.person = person
        self.result_value = None
        self._check = FolderCheck(self)
        self._base = ""
        self.path = QLineEdit()
        self.path.setReadOnly(True)
        self.path.setProperty("plain", True)
        self.path.setPlaceholderText("Choose a folder…")
        self.browse_btn = button("Browse…", "open_folder")
        self.browse_btn.clicked.connect(self._browse)
        self.path.textChanged.connect(lambda *_: self._path_changed())
        self.lay.addWidget(label("Save in this folder (made if it isn't there):", "Muted"))
        row = QHBoxLayout()
        row.setSpacing(8)
        row.addWidget(self.path, 1)
        row.addWidget(self.browse_btn)
        self.lay.addLayout(row)
        self.path_error = label("", "Muted", wrap=True)
        self.path_error.setStyleSheet(f"color: {theme.C['danger']};")
        self.path_error.hide()
        self.lay.addWidget(self.path_error)
        self.checking = label(self.CHECKING, "Muted", wrap=True)
        self.checking.hide()
        self.lay.addWidget(self.checking)

    def _find_default(self):
        """The last step of opening: offer the person's own folder where the last export went."""
        self.path.setPlaceholderText(LOOKING)
        library = self.db.path
        self._check.start(lambda: _with_library(library, _export_base), self._default_found)
        self._update()
        _fit(self)

    def _default_found(self, base):
        self.path.setPlaceholderText("Choose a folder…")
        self._base = base or ""
        if self._base:
            who = export.folder_name(self.person.name, "Unnamed")
            self.path.setText(os.path.normpath(os.path.join(self._base, who)))
        self._update()

    def done(self, result: int):
        self._check.cancel()
        super().done(result)

    def _has_path(self) -> bool:
        return bool(self.path.text().strip())

    def _ready(self) -> bool:
        """A folder is chosen, and it isn't being looked at right now."""
        return self._has_path() and not self._check.busy

    def _path_changed(self):
        self._check.cancel()    # whatever was being looked at is not the folder any more
        self.checking.hide()
        self.path_error.hide()  # looked at again when Export is pressed
        self._update()
        _fit(self)

    def _accept(self):
        """Export was pressed: the folder must be outside the library. Looked at once; _finish runs when it is."""
        if not self._ready():
            return
        self.path_error.hide()
        library, dest = self.db.path, self.path.text().strip()
        self._check.start(lambda: _with_library(library, lambda db: _path_problem(db, dest)),
                          lambda problem: self._checked(dest, problem))
        if self._check.busy:  # no answer yet
            self.checking.show()
            self._update()
            _fit(self)

    def _checked(self, dest: str, problem):
        self.checking.hide()
        self._update()
        self.path_error.setText(problem or "")
        self.path_error.setVisible(bool(problem))
        _fit(self)
        if not problem and self.ok.isEnabled():  # options changed meanwhile may have left nothing to export
            self._remember(dest)
            self._finish(dest)

    def _finish(self, dest: str):
        raise NotImplementedError

    def _browse(self):
        # Not at a folder that is being looked at: the folder window would wait for it too.
        start = "" if self._check.busy else self.path.text().strip() or self._base
        if not self.checking.isHidden():
            self._path_changed()  # Export was pressed: a late answer must not start it behind the folder window
        folder = QFileDialog.getExistingDirectory(self, "Choose a folder for the export",
                                                  start or os.path.expanduser("~"))
        if folder:
            self.path.setPlaceholderText("Choose a folder…")
            self.path.setText(os.path.normpath(folder))
            self._path_changed()  # also when it is the same folder again

    def _update(self):
        pass

    def _remember(self, dest: str):
        parent = os.path.dirname(os.path.normpath(dest))
        try:  # remembered for next time; a busy library only loses the memory
            if parent:
                self.db.set_setting(EXPORT_DIR, parent)
        except sqlite3.OperationalError:
            pass


class TrainingExportDialog(_ExportDialog):
    """Export training set…: a folder and the options. ``result_value`` is (folder, export.TrainingOptions)."""

    HELP = ("Captioning stays in the Training Captioner: the .txt files only hold the photo's AI tags (from "
            "Library ▸ AI tagging) and your trigger word.")

    def __init__(self, parent, db: Database, person: Person):
        super().__init__(parent, db, person, "Export training set")
        who = person.name or "this person"
        left_out = " Faces in videos are left out." if _has_videos(db) else ""
        self.lay.addWidget(label(f"One picture for each face of {who}, saved as JPEG files for LoRA training. "
                                 f"Your photos are never changed.{left_out}", "Muted", wrap=True))
        self.lay.addWidget(label("Crop"))
        self.crop = Segmented(["Face and shoulders", "Whole photo"])
        self.lay.addWidget(self.crop)
        self.lay.addWidget(label("Size (longest side, never enlarged)"))
        self.size = Segmented(["768", "1024", "1536", "Original"])
        self.size.set_current(1)
        self.lay.addWidget(self.size)
        self.only_alone = QCheckBox("Only photos where they are the only person")
        self.only_confirmed = QCheckBox("Only faces you confirmed or tagged")
        self.write_txt = QCheckBox("Write a .txt with each image")
        self.crop.changed.connect(self._update)
        for box in (self.only_alone, self.only_confirmed, self.write_txt):
            box.toggled.connect(self._update)
            self.lay.addWidget(box)
        self.trigger = QLineEdit()
        self.trigger.setProperty("plain", True)
        self.trigger.setPlaceholderText("Trigger word (optional)")
        self.lay.addWidget(self.trigger)
        self.help = label(self.HELP, "Muted", wrap=True)
        self.lay.addWidget(self.help)
        self.count = label("", "Muted", wrap=True)
        self.lay.addWidget(self.count)
        self.ok = self.add_buttons("Export")
        self.ok.clicked.disconnect()
        self.ok.clicked.connect(self._accept)
        self._find_default()

    def options(self) -> export.TrainingOptions:
        return export.TrainingOptions(
            crop="face" if self.crop.current() == 0 else "photo",
            size=export.SIZES[self.size.current()],
            only_alone=self.only_alone.isChecked(), only_confirmed=self.only_confirmed.isChecked(),
            write_txt=self.write_txt.isChecked(), trigger=self.trigger.text().strip())

    def _update(self, *_):
        self.trigger.setEnabled(self.write_txt.isChecked())
        try:
            n = export.count_training_faces(self.db, self.person.id, self.only_alone.isChecked(),
                                            self.only_confirmed.isChecked(),
                                            "face" if self.crop.current() == 0 else "photo")
        except sqlite3.Error:
            n = 0
        self.count.setText(f"About {plural(n, 'image')} will be made.")
        self.ok.setText("Export")
        self.ok.setEnabled(self._ready() and n > 0)

    def _finish(self, dest: str):
        self.result_value = (dest, self.options())
        self.accept()


def ask_training_export(parent, db: Database, person: Person) -> tuple[str, "export.TrainingOptions"] | None:
    dlg = TrainingExportDialog(parent, db, person)
    return dlg.result_value if run(dlg) else None


class FamilyExportDialog(_ExportDialog):
    """Export for family tree…: a folder. ``result_value`` is the folder."""

    HELP = ("Copies the person's photos here (the originals stay where they are), with a portrait.jpg and a "
            "photos.csv. The folder can be added to any family-tree program.")

    def __init__(self, parent, db: Database, person: Person):
        super().__init__(parent, db, person, "Export for family tree")
        self.lay.addWidget(label(self.HELP, "Muted", wrap=True))
        self.count = label("", "Muted")
        self.lay.addWidget(self.count)
        self.ok = self.add_buttons("Export")
        self.ok.clicked.disconnect()
        self.ok.clicked.connect(self._accept)
        self._find_default()

    def _update(self, *_):
        n = self.person.photo_count
        what = "item" if _has_videos(self.db) else "photo"  # the copies include the person's videos
        self.count.setText(f"{plural(n, what)} will be copied.")
        self.ok.setText(f"Copy {plural(n, what)}")
        self.ok.setEnabled(self._ready() and n > 0)

    def _finish(self, dest: str):
        self.result_value = dest
        self.accept()


def ask_family_export(parent, db: Database, person: Person) -> str | None:
    dlg = FamilyExportDialog(parent, db, person)
    return dlg.result_value if run(dlg) else None


ROW_TAIL = Qt.UserRole + 1  # what stays whole at the end of a picker row: the number of photos


class _NameRows(QStyledItemDelegate):
    """A row too long for the list shortens its name, not what comes after the name."""

    def initStyleOption(self, option, index):
        super().initStyleOption(option, index)
        tail = index.data(ROW_TAIL)
        if tail:
            fm = option.fontMetrics
            icon = max(self.parent().iconSize().width(), 24)
            room = option.rect.width() - icon - 28 - fm.horizontalAdvance(tail)
            option.text = fm.elidedText(option.text[:-len(tail)], Qt.ElideRight, max(40, room)) + tail

    def sizeHint(self, option, index):
        return QSize(0, super().sizeHint(option, index).height())  # as wide as the list, never wider


def _no_sideways(lst: QListWidget) -> None:
    lst.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)  # the theme draws none: a long row was cut off unseen


class _ListPicker(_Base):
    """Pick a row of a list, or type a name in the box above it. ``result_value`` is what was picked: (what, value).

    The dialogs fill the list in ``_fill``, each row with an id, and say what a row stands for in ``_result``."""

    NEW = -1  # the id of the row that makes what was typed

    def __init__(self, parent, db: Database, title: str, hint: str, placeholder: str, height: int):
        super().__init__(parent, title, 440)
        self.db = db
        self.result_value = None
        if hint:
            lb = label(hint, wrap=True)
            lb.setProperty("muted", True)
            self.lay.addWidget(lb)
        self.search = QLineEdit()
        self.search.setPlaceholderText(placeholder)
        self.search.setProperty("plain", True)
        self.lay.addWidget(self.search)
        self.list = QListWidget()
        self.list.setMinimumHeight(height)
        self.list.setItemDelegate(_NameRows(self.list))
        _no_sideways(self.list)
        self.lay.addWidget(self.list)
        self.search.textChanged.connect(self._fill)
        self.search.returnPressed.connect(self._enter)
        self.list.itemActivated.connect(self._choose)
        self.list.itemClicked.connect(self._choose)
        row = QHBoxLayout()
        row.addStretch(1)
        cancel = button("Cancel")
        cancel.setAutoDefault(False)  # Enter with nothing to choose must not press it
        cancel.clicked.connect(self.reject)
        row.addWidget(cancel)
        self.lay.addLayout(row)
        self.search.setFocus()

    def _fill(self, text: str):
        """The rows that go with what was typed."""
        raise NotImplementedError

    def _result(self, row_id: int):
        """What picking the row with this id gives, None for nothing."""
        raise NotImplementedError

    def _current_first(self):
        for i in range(self.list.count()):
            if self.list.item(i).flags() & Qt.ItemIsEnabled:
                self.list.setCurrentRow(i)
                break

    def _enter(self):
        it = self.list.currentItem()
        if it is not None:
            self._choose(it)

    def _choose(self, item: QListWidgetItem):
        if not item.flags() & Qt.ItemIsEnabled:
            return
        result = self._result(item.data(Qt.UserRole))
        if result is not None:
            self.result_value = result
            self.accept()


class PersonPicker(_ListPicker):
    """Pick an existing person or type a new name. ``result_value`` is ('person', id) or ('new', name)."""

    def __init__(self, parent, db: Database, title: str = "Who is this?", exclude: set[int] | None = None,
                 allow_new: bool = True, hint: str = ""):
        super().__init__(parent, db, title, hint, "Type a name…" if allow_new else "Search people…", 360)
        self.allow_new = allow_new
        self.list.setIconSize(QSize(36, 36))
        self.people = [p for p in db.people(include_hidden=True) if p.id not in (exclude or set())]
        self._covers = {p.id: p.cover_face_id for p in self.people}
        self._icons: dict[int, QIcon] = {}
        # Only the pictures of the rows in view are made, once the list shows: a big library has thousands of groups,
        # and with all their pictures the dialog was slow for seconds each time it opened.
        self._placeholder = QIcon(circle_pixmap(None, 36))
        self._icon_timer = QTimer(self, interval=0, singleShot=True)
        self._icon_timer.timeout.connect(self._show_icons)
        self.list.verticalScrollBar().valueChanged.connect(lambda _: self._icon_timer.start())
        self._fill("")
        _fit(self)

    def resizeEvent(self, e):
        super().resizeEvent(e)
        self._icon_timer.start()  # a higher list has more rows in view

    def _show_icons(self):
        """The pictures of the rows in view that don't have theirs yet."""
        items, row, height = [], self.list.indexAt(QPoint(0, 0)).row(), self.list.viewport().height()
        while (it := self.list.item(row)) is not None and self.list.visualItemRect(it).top() < height:
            items.append(it)
            row += 1
        for it in items:
            pid = it.data(Qt.UserRole)
            if pid in self._covers and pid not in self._icons:
                self._icons[pid] = QIcon(circle_pixmap(face_image(self._covers[pid]), 36))
                it.setIcon(self._icons[pid])

    def _fill(self, text: str):
        self.list.clear()
        q = text.strip().lower()
        if self.allow_new and q and not any((p.name or "").lower() == q for p in self.people):
            it = QListWidgetItem(theme.icon("add_person", theme.C["accent"], 22), f'Add new person "{text.strip()}"')
            it.setData(Qt.UserRole, self.NEW)
            self.list.addItem(it)
        elif self.allow_new and not q:
            it = QListWidgetItem(theme.icon("add_person", theme.C["accent"], 22), "New person (type a name above)")
            it.setData(Qt.UserRole, self.NEW)
            it.setFlags(it.flags() & ~Qt.ItemIsEnabled)
            self.list.addItem(it)
        for p in self.people:
            if q and q not in (p.name or "").lower():
                continue
            name = p.name or "Unnamed person"
            tail = f"   ·   {plural(p.photo_count, 'photo')}" + ("   (hidden)" if p.hidden else "")
            it = QListWidgetItem(self._icons.get(p.id, self._placeholder), name + tail)
            it.setData(ROW_TAIL, tail)
            it.setToolTip(name)
            it.setData(Qt.UserRole, p.id)
            self.list.addItem(it)
        self._icon_timer.start()
        self._current_first()

    def _result(self, row_id: int):
        if row_id != self.NEW:
            return "person", row_id
        name = self.search.text().strip()
        if not name:
            return None
        existing = self.db.person_by_name(name)
        return ("person", existing.id) if existing else ("new", name)


def pick_person(parent, db: Database, **kw) -> int | None:
    """Show the picker and return a person id (creating the person if a new name was typed)."""
    dlg = PersonPicker(parent, db, **kw)
    if not run(dlg) or not dlg.result_value:
        return None
    kind, value = dlg.result_value
    return db.create_person(value) if kind == "new" else value


def rename_person(parent, db: Database, person_id: int) -> int | None:
    """Ask for a name. Returns the person's id afterwards (another id if merged), or None if cancelled."""
    p = db.person(person_id)
    if p is None:
        return None
    name = ask_text(parent, "Name this person" if not p.name else "Rename",
                    "Names are only stored on this PC."
                    + (" If you clear the name, the birthday is removed too." if p.born else ""),
                    p.name or "", placeholder="Name")
    if name is None:
        return None
    if not name:
        with db.undoable(f"Remove the name “{p.name}”" if p.name else None):
            db.rename_person(person_id, None)
        return person_id
    other = db.person_by_name(name)
    if other and other.id != person_id:
        if confirm(parent, "Same person?",
                   f"You already have someone named “{other.name}”. Are these the same person?\n\n"
                   f"Their photos will be combined." + undo_hint(parent), ok_text="Yes, merge"):
            if merge_asking(parent, db, [person_id], other.id, f"Merge “{p.display_name}” into “{other.name}”"):
                return other.id
        return None
    with db.undoable(f"Rename “{p.name}” to “{name}”" if p.name else f"Name “{name}”"):
        db.rename_person(person_id, name)
    return person_id


def ask_birthday(parent, name: str, choices: list[str]) -> tuple[bool, str | None]:
    """Which of these different birthdays is right, or none of them: (answered, the birthday or None)."""
    dlg = _Base(parent, "Which birthday is right?", 440)
    dlg.lay.addWidget(_plain(f"These people have different birthdays. Which one is right for {name}?"))
    lst = QListWidget()
    lst.setAccessibleName("Birthdays")
    for born in (*choices, None):
        it = QListWidgetItem(dates.text(born, weekday=False) if born else "No birthday")
        it.setData(Qt.UserRole, born)
        lst.addItem(it)
    lst.setCurrentRow(0)  # the one of the person who is kept
    lst.setFixedHeight(min(lst.count(), 8) * lst.sizeHintForRow(0) + 12)
    dlg.lay.addWidget(lst)
    dlg.add_buttons("Merge")
    lst.itemDoubleClicked.connect(lambda _: dlg.accept())
    _fit(dlg)
    lst.setFocus()
    if not run(dlg):
        return False, None
    return True, lst.currentItem().data(Qt.UserRole)


def merge_asking(parent, db: Database, source_ids: list[int], target_id: int, step: str) -> bool:
    """``db.merge_people`` as one undo step. Different birthdays: asks which is right before anything is written.
    False: cancelled, nothing changed."""
    try:
        with db.undoable(step):
            db.merge_people(source_ids, target_id)
        return True
    except BirthdaysDiffer as e:
        choices = e.choices  # asked outside the step: nothing was written
    kept = db.person(target_id)
    answered, born = ask_birthday(parent, f"“{kept.display_name}”" if kept else "this person", choices)
    if not answered:
        return False
    with db.undoable(step):
        db.merge_people(source_ids, target_id, born=born)
    return True


def merge_people(parent, db: Database, person_ids: list[int]) -> int | None:
    """Merge the given people. Returns the surviving person id."""
    people = [p for p in (db.person(i) for i in person_ids) if p]
    if len(people) < 2:
        return None
    names = sorted({p.name for p in people if p.name})
    target = max(people, key=lambda p: (p.name is not None, p.photo_count))
    if len(names) > 1:
        dlg = _Base(parent, "Merge people", 420)
        lb = QLabel("These people have different names. Which name should be kept?")
        lb.setWordWrap(True)
        dlg.lay.addWidget(lb)
        lst = QListWidget()
        lst.setIconSize(QSize(32, 32))
        for p in people:
            if p.name:
                it = QListWidgetItem(QIcon(circle_pixmap(face_image(p.cover_face_id), 32)), p.name)
                it.setData(Qt.UserRole, p.id)
                it.setToolTip(p.name)
                lst.addItem(it)
        _no_sideways(lst)
        lst.setCurrentRow(0)
        dlg.lay.addWidget(lst)
        dlg.add_buttons("Merge")
        lst.itemDoubleClicked.connect(lambda _: dlg.accept())
        if not run(dlg):
            return None
        # Not read again: a person who went meanwhile makes merge_people raise Gone, which shows a message.
        target = next(p for p in people if p.id == lst.currentItem().data(Qt.UserRole))
    elif not confirm(parent, "Merge people",
                     f"Combine these {len(people)} groups into one person"
                     + (f" named “{names[0]}”" if names else "") + "?" + undo_hint(parent),
                     ok_text="Merge"):
        return None
    step = f"Merge {len(people)} people" + (f" into “{target.name}”" if target.name else "")
    if not merge_asking(parent, db, [p.id for p in people if p.id != target.id], target.id, step):
        return None
    return target.id


def merge_into(parent, db: Database, person_id: int) -> int | None:
    """Merge one person into another chosen with the picker."""
    p = db.person(person_id)
    target = pick_person(parent, db, title="Merge with…", exclude={person_id}, allow_new=False,
                         hint=f"Pick the person that “{p.display_name if p else ''}” should be combined with.")
    if target is None:
        return None
    t = db.person(target)
    a, b = (p.display_name if p else "this person"), (t.display_name if t else "this person")
    keep = (t.name if t else None) or (p.name if p else None)  # the name the merged person keeps, see below
    if not confirm(parent, "Merge people",
                   f"Merge “{a}” and “{b}”? The two become one person"
                   + (f" named “{keep}”." if keep else ".")
                   + undo_hint(parent, " This can't be undone." if db.undo_unavailable else ""),
                   ok_text="Merge", danger=True):
        return None
    source, kept = person_id, target
    if p and p.name and t and not t.name:
        source, kept = target, person_id  # keep the name when merging a named person into an unnamed group
    return kept if merge_asking(parent, db, [source], kept, f"Merge “{a}” and “{b}”") else None


class AlbumPicker(_ListPicker):
    """Pick an album, or type a name to make a new one. ``result_value`` is ('album', id) or ('new', name)."""

    def __init__(self, parent, db: Database, count: int, title: str = "Add to album"):
        super().__init__(parent, db, title,
                         f"Add {plural(count, 'photo')} to an album, or type a name to make a new album. "
                         "A photo that is already in the album stays as it is.",
                         "Filter albums, or type a new name…", 280)
        self.albums = db.albums()
        self._fill("")
        _fit(self)

    def _fill(self, text: str):
        self.list.clear()
        name = self.db.album_name(text)
        q = name.casefold()
        if q and not any(a.name.casefold() == q for a in self.albums):
            it = QListWidgetItem(theme.icon("add", theme.C["accent"], 22), f"New album “{name}”")
            it.setData(Qt.UserRole, self.NEW)
            self.list.addItem(it)
        for a in self.albums:
            if q and q not in a.name.casefold():
                continue
            tail = f"   ·   {plural(a.photo_count, 'photo')}"
            it = QListWidgetItem(theme.icon("album", theme.C["text"], 22), a.name + tail)
            it.setData(ROW_TAIL, tail)
            it.setToolTip(a.name)
            it.setData(Qt.UserRole, a.id)
            self.list.addItem(it)
        if not self.list.count():
            it = QListWidgetItem("No albums yet. Type a name above to make one.")
            it.setFlags(it.flags() & ~Qt.ItemIsEnabled)
            self.list.addItem(it)
        self._current_first()

    def _result(self, row_id: int):
        return ("new", self.db.album_name(self.search.text())) if row_id == self.NEW else ("album", row_id)


def pick_album(parent, db: Database, count: int) -> int | None:
    """Show the album picker and return an album id (making the album if a new name was typed)."""
    dlg = AlbumPicker(parent, db, count)
    if not run(dlg) or not dlg.result_value:
        return None
    kind, value = dlg.result_value
    if kind == "album":
        return value
    try:
        return db.create_album(value)
    except AlbumNameTaken:  # made by someone else while the dialog was open
        existing = db.album_by_name(value)
        return existing.id if existing else None


def ask_album_name(parent, db: Database, title: str, ok_text: str, text: str = "",
                   album_id: int | None = None) -> str | None:
    """Ask for an album name until it is a free one. Returns the name, or None if cancelled."""
    while True:
        name = ask_text(parent, title, "Pick a name for the album.", text, ok_text=ok_text, placeholder="Album name")
        if name is None:
            return None
        name = db.album_name(name)
        if not name:
            info(parent, title, "Type a name for the album.")
            continue
        other = db.album_by_name(name)
        if other is not None and other.id != album_id:
            info(parent, title, f"You already have an album called “{other.name}”. Pick another name.")
            text = name
            continue
        return name


# ---- missing photos, moved folders, backups -------------------------------------------
def _plain(text: str, muted: bool = False) -> QLabel:
    """A wrapping label for text with file names in it: shown as it is, never read as formatting."""
    lb = QLabel(text)
    lb.setTextFormat(Qt.PlainText)
    lb.setWordWrap(True)
    if muted:
        lb.setProperty("muted", True)
    return lb


def _fit(dlg: _Base) -> None:
    """Make the window as high as its wrapped text needs: Qt doesn't work that out for a window by itself, and the
    text was cut off."""
    width = dlg.width() if dlg.isVisible() else dlg.minimumWidth()
    dlg.setMinimumHeight(0)  # a line that has gone makes the window lower again
    dlg.lay.activate()
    height = dlg.lay.totalHeightForWidth(width)
    dlg.resize(width, height)
    dlg.setMinimumHeight(height)


def _button_row(dlg: _Base, *left, right=()) -> None:
    row = QHBoxLayout()
    for b in left:
        row.addWidget(b)
    row.addStretch(1)
    for b in right:
        row.addWidget(b)
    dlg.lay.addSpacing(6)
    dlg.lay.addLayout(row)


def _noun_for(n: int, noun: str) -> str:
    """"photos" or "items" as said after the number ``n``."""
    return noun[:-1] if n == 1 else noun


class HeldDialog(_Base):
    """A scan kept photos whose files are gone. ``choice``: "find", "remove" or "later" (also Esc)."""

    def __init__(self, parent, path: str, missing: int, total: int, noun: str):
        super().__init__(parent, "Photos are missing", 500)
        self.choice = "later"
        one = missing == 1
        self.text = _plain(f"{missing:,} of {total:,} {_noun_for(total, noun)} in {path} {'is' if one else 'are'} not there any more. "
                           f"RulZ kept {'its' if one else 'their'} names, albums and favourites.")
        self.lay.addWidget(self.text)
        self.remove_btn = button("Remove it" if one else "Remove them", danger=True)
        self.later_btn = button("Not now")
        self.find_btn = button("Find folder…", primary=True)
        self.remove_btn.clicked.connect(lambda: self._answer("remove"))
        self.later_btn.clicked.connect(self.reject)
        self.find_btn.clicked.connect(lambda: self._answer("find"))
        _button_row(self, self.remove_btn, right=(self.later_btn, self.find_btn))
        self.find_btn.setDefault(True)
        self.find_btn.setFocus()
        _fit(self)

    def _answer(self, choice: str) -> None:
        self.choice = choice
        self.accept()


def ask_held(parent, path: str, missing: int, total: int, noun: str) -> str:
    dlg = HeldDialog(parent, path, missing, total, noun)
    run(dlg)
    return dlg.choice


def confirm_remove_missing(parent, missing: int, noun: str) -> bool:
    one = missing == 1
    what = f"this {noun[:-1]}" if one else f"these {missing:,} {noun}"
    return confirm(parent, "Remove it for good?" if one else "Remove them for good?",
                   f"The names, albums and favourites of {what} are removed from RulZ for good, and Undo doesn't cover "
                   f"this. RulZ deletes no files: if one turns up again, it is added as a new {noun[:-1]}.",
                   ok_text="Remove it" if one else "Remove them", danger=True)


class FoundDialog(_Base):
    """What a look at the new place of a folder found (relocate.Check): use it, or not."""

    SHOWN = 10  # missing file names listed

    def __init__(self, parent, check, noun: str):
        super().__init__(parent, "Find folder", 520)
        self.text = _plain(f"{check.found:,} of {check.total:,} {_noun_for(check.total, noun)} found in {check.new}.")
        self.lay.addWidget(self.text)
        self.missing = None
        if check.missing:
            names = check.missing[:self.SHOWN]
            more = len(check.missing) - len(names)
            self.missing = _plain("\n".join(names + ([f"…and {more:,} more"] if more else [])), muted=True)
            self.lay.addWidget(self.missing)
            self.lay.addWidget(_plain("Photos that weren't found keep their names; RulZ asks before it removes them."))
        self.ok = self.add_buttons("Use this folder")
        _fit(self)


def ask_use_folder(parent, check, noun: str) -> bool:
    return run(FoundDialog(parent, check, noun))


class RestoredDialog(_Base):
    """The first start after a restore: what is on the disk, before anything scans. ``rows``: (folder id, path, found,
    total). ``choice``: "scan", "later" (also Esc) or the id of the folder to look for."""

    SCROLL_FROM = 6  # folders

    def __init__(self, parent, message: str, rows: list, noun: str):
        super().__init__(parent, "Your library was restored", 560)
        self.choice: str | int = "later"
        self.message = _plain(message)
        self.lay.addWidget(self.message)
        self.labels: list[QLabel] = []
        self.find_btns: dict[int, object] = {}
        box = QWidget()
        lay = QVBoxLayout(box)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.setSpacing(8)
        for folder_id, path, found, total in rows:
            row = QHBoxLayout()
            lb = _plain(f"{path}: {found:,} of {total:,} {_noun_for(total, noun)} found")
            self.labels.append(lb)
            row.addWidget(lb, 1)
            if found < total:
                b = button("Find folder…", "open_folder")
                b.clicked.connect(lambda _=False, f=folder_id: self._answer(f))
                self.find_btns[folder_id] = b
                row.addWidget(b)
            lay.addLayout(row)
        if len(rows) > self.SCROLL_FROM:
            area = QScrollArea()
            area.setWidgetResizable(True)
            area.setFrameShape(QFrame.NoFrame)
            area.setWidget(box)
            area.setMinimumHeight(260)
            self.lay.addWidget(area)
        else:
            self.lay.addWidget(box)
        self.lay.addWidget(_plain("Scan now checks your photos and makes the thumbnails again.", muted=True))
        self.later_btn = button("Later")
        self.scan_btn = button("Scan now", primary=True)
        self.later_btn.clicked.connect(self.reject)
        self.scan_btn.clicked.connect(lambda: self._answer("scan"))
        _button_row(self, right=(self.later_btn, self.scan_btn))
        self.scan_btn.setDefault(True)
        self.scan_btn.setFocus()
        _fit(self)

    def _answer(self, choice) -> None:
        self.choice = choice
        self.accept()


def ask_restored(parent, message: str, rows: list, noun: str):
    dlg = RestoredDialog(parent, message, rows, noun)
    run(dlg)
    return dlg.choice


def confirm_restore(parent, info_) -> bool:
    """``info_``: the backup.Info of the file the user picked."""
    text = f"Backup from {info_.date_text}: {plural(info_.photos, 'photo')}, {plural(info_.people, 'person')}."
    if not info_.has_faces:
        text += " It has no face pictures: RulZ makes them again from your photos."
    dlg = _Base(parent, "Restore this backup?", 500)
    dlg.lay.addWidget(_plain(text))
    dlg.lay.addWidget(_plain("Your library as it is now is replaced. It is kept in a folder named before-restore-… in "
                             "the library data folder, and RulZ never deletes that folder. Your photos are not "
                             "touched. RulZ restarts to finish."))
    dlg.add_buttons("Restore", danger=True)
    _fit(dlg)
    return run(dlg)


# ---- first run: choose Dark or Light -------------------------------------------------
class _ThemeCard(QAbstractButton):
    """A big selectable card with a tiny preview of one theme."""

    def __init__(self, title: str, palette: dict, parent=None):
        super().__init__(parent)
        self.title = title
        self.pal = palette
        self.setCheckable(True)
        self.setAutoExclusive(True)
        self.setCursor(Qt.PointingHandCursor)
        self.setFixedSize(236, 196)
        self.setFocusPolicy(Qt.TabFocus)

    def paintEvent(self, e):
        C, P = theme.C, self.pal
        p = QPainter(self)
        p.setRenderHints(QPainter.Antialiasing | QPainter.TextAntialiasing)
        outer = QRectF(self.rect()).adjusted(1.5, 1.5, -1.5, -1.5)
        sel = self.isChecked()
        p.setPen(QPen(QColor(C["accent"] if sel else C["border"]), 2.5 if sel else 1))
        p.setBrush(QColor(C["select"] if sel else C["card"]) if sel or self.underMouse() else QColor(C["card"]))
        p.drawRoundedRect(outer, 14, 14)

        # mini window
        win = QRectF(16, 16, self.width() - 32, 122)
        p.setPen(QPen(QColor(P["border"]), 1))
        p.setBrush(QColor(P["bg"]))
        p.drawRoundedRect(win, 8, 8)
        side = QRectF(win.left() + 1, win.top() + 1, 52, win.height() - 2)
        path = QPainterPath()
        path.addRoundedRect(side, 7, 7)
        p.setPen(Qt.NoPen)
        p.setBrush(QColor(P["sidebar"]))
        p.drawPath(path)
        p.setBrush(QColor(P["accent"]))
        p.drawRoundedRect(QRectF(side.left() + 8, side.top() + 10, 14, 6), 2, 2)
        p.setBrush(QColor(P["side_text"]))
        p.drawRoundedRect(QRectF(side.left() + 24, side.top() + 10, 20, 6), 2, 2)
        for i in range(3):
            p.setBrush(QColor(P["side_select"] if i == 0 else P["side_hover"]))
            p.drawRoundedRect(QRectF(side.left() + 6, side.top() + 28 + i * 14, side.width() - 12, 10), 3, 3)
        x0 = side.right() + 10
        p.setBrush(QColor(P["text"]))
        p.drawRoundedRect(QRectF(x0, win.top() + 12, 54, 8), 3, 3)
        p.setBrush(QColor(P["accent"]))
        p.drawRoundedRect(QRectF(win.right() - 42, win.top() + 10, 32, 12), 6, 6)
        tw = (win.right() - 10 - x0 - 3 * 6) / 4
        for r in range(2):
            for c in range(4):
                p.setBrush(QColor(P["placeholder"]))
                p.drawRoundedRect(QRectF(x0 + c * (tw + 6), win.top() + 34 + r * (tw + 6), tw, tw), 3, 3)

        # radio + title
        cy = 166
        p.setPen(QPen(QColor(C["accent"] if sel else C["muted"]), 2))
        p.setBrush(Qt.NoBrush)
        p.drawEllipse(QRectF(20, cy - 8, 16, 16))
        if sel:
            p.setPen(Qt.NoPen)
            p.setBrush(QColor(C["accent"]))
            p.drawEllipse(QRectF(24, cy - 4, 8, 8))
        f = QFont(self.font())
        f.setPixelSize(15)
        f.setWeight(QFont.DemiBold)
        p.setFont(f)
        p.setPen(QColor(C["text"]))
        p.drawText(QRectF(44, cy - 12, 160, 24), Qt.AlignVCenter | Qt.AlignLeft, self.title)

    def enterEvent(self, e):
        self.update()

    def leaveEvent(self, e):
        self.update()


class ThemeChoiceDialog(QDialog):
    """First launch: pick Dark (preselected) or Light. The pick previews live and is saved on Continue;
    closing the dialog keeps Dark."""

    def __init__(self, parent: QWidget | None = None):
        super().__init__(parent)
        self.setWindowTitle("Choose your look")
        self.setWindowFlag(Qt.WindowContextHelpButtonHint, False)
        lay = QVBoxLayout(self)
        lay.setContentsMargins(28, 24, 28, 22)
        lay.setSpacing(10)
        h = QLabel("Choose your look")
        h.setObjectName("PageTitle")
        lay.addWidget(h)
        sub = QLabel("How should RulZ Image Organizer look? You can change this any time with the "
                     "Light mode / Dark mode button at the bottom of the sidebar, or in Library ▸ Appearance.")
        sub.setWordWrap(True)
        sub.setObjectName("Muted")
        sub.setMaximumWidth(500)
        lay.addWidget(sub)
        lay.addSpacing(8)
        row = QHBoxLayout()
        row.setSpacing(16)
        self.dark_card = _ThemeCard("Dark", theme.DARK)
        self.light_card = _ThemeCard("Light", theme.LIGHT)
        self.dark_card.setChecked(True)
        for c in (self.dark_card, self.light_card):
            c.toggled.connect(self._preview)
            row.addWidget(c)
        lay.addLayout(row)
        lay.addSpacing(10)
        btns = QHBoxLayout()
        btns.addStretch(1)
        self.ok = button("Continue", primary=True)
        self.ok.setDefault(True)
        self.ok.clicked.connect(self.accept)
        btns.addWidget(self.ok)
        lay.addLayout(btns)
        self.setFixedSize(self.sizeHint())

    def chosen_dark(self) -> bool:
        return not self.light_card.isChecked()

    def _preview(self, on: bool):
        if on:
            theme.apply(QApplication.instance(), self.chosen_dark())
            theme.retheme_widgets(self)
            for c in (self.dark_card, self.light_card):
                c.update()


def choose_theme_first_run() -> bool:
    """Shows the "Choose your look" dialog, saves and applies the result. Closing it = Dark."""
    dlg = ThemeChoiceDialog()
    dark = dlg.chosen_dark() if run(dlg) else True
    theme.save_choice(dark)
    theme.apply(QApplication.instance(), dark)
    return dark
