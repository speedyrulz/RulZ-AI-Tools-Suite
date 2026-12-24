"""Restore points: the captions written by each run or bulk change, to look through and put back. A point is picked
on the left; the table shows what it changed and what each caption holds now. Points and captions are read off the
UI thread. Every write goes through the window's host, which makes a restore point of its own."""
import html
import os
import threading

from PySide6.QtCore import QAbstractTableModel, QDateTime, QLocale, QModelIndex, QObject, Qt, Signal
from PySide6.QtGui import QColor
from PySide6.QtWidgets import (QAbstractItemView, QApplication, QDialog, QHBoxLayout, QHeaderView, QLabel,
                               QListWidget, QListWidgetItem, QMessageBox, QPushButton, QSplitter, QStackedWidget,
                               QTableView, QVBoxLayout, QWidget)

from . import restore, theme
from .review_window import ReviewWindow

LABEL = "restore captions"  # the name of the undo step and of the restore point a restore makes
TICK, FILE, BEFORE, NOW, NOTE = range(5)
HEADERS = ("", "File", "Before", "Now", "Note")
SHOWN_CHARS = 300      # of a caption in a cell; the whole of it is in the tooltip
PROGRESS_EVERY = 200   # captions read between two updates of the "Reading" line
PROBLEMS_SHOWN = 10
EMPTY_TEXT = ("No restore points yet. One is made whenever captions are written by a run or changed in bulk.")
NOTES = {"other": "Changed since", "gone": "Image is gone", "unreadable": "Can't be read"}


def _plural(n, word="caption"):
    return f"{n:,} {word}{'' if n == 1 else 's'}"


def _one_line(text):
    text = " ".join(text[:SHOWN_CHARS * 2].split())
    return text if len(text) <= SHOWN_CHARS else text[:SHOWN_CHARS] + "…"


def _tick_style():
    """The table's tick boxes: neither look's stylesheet draws them, and an empty one can't be seen on the dark."""
    c = theme.colors()
    check = theme.asset("check.png").replace("\\", "/")
    return (f'QTableView::indicator {{ width: 16px; height: 16px; border: 1px solid {c["MUTED"]}; border-radius: 4px;'
            f' background: transparent; }}'
            f'QTableView::indicator:checked {{ background: {c["RED"]}; border-color: {c["RED"]};'
            f' image: url("{check}"); }}')


def _wrapped(text):
    """A tooltip that wraps: Qt wraps only rich text."""
    return "<qt>" + html.escape(text).replace("\n", "<br>") + "</qt>"


class CaptionRows(QAbstractTableModel):
    """One row per caption of a point. A row is a dict: change, state, text, exists (read now) and ticked."""

    ticks_changed = Signal()

    def __init__(self, parent=None):
        super().__init__(parent)
        self.rows = []

    def set_rows(self, rows):
        self.beginResetModel()
        self.rows = rows
        self.endResetModel()
        self.ticks_changed.emit()

    def rowCount(self, parent=QModelIndex()):
        return 0 if parent.isValid() else len(self.rows)

    def columnCount(self, parent=QModelIndex()):
        return 0 if parent.isValid() else len(HEADERS)

    def headerData(self, section, orientation, role=Qt.DisplayRole):
        if orientation == Qt.Horizontal and role == Qt.DisplayRole:
            return HEADERS[section]
        return None

    @staticmethod
    def tickable(row):
        return row["state"] in (restore.CHANGED, restore.OTHER)

    def flags(self, index):
        flags = Qt.ItemIsEnabled | Qt.ItemIsSelectable
        if index.isValid() and index.column() == TICK and self.tickable(self.rows[index.row()]):
            flags |= Qt.ItemIsUserCheckable
        return flags

    def data(self, index, role=Qt.DisplayRole):
        if not index.isValid():
            return None
        row, col = self.rows[index.row()], index.column()
        change, state = row["change"], row["state"]
        if role == Qt.CheckStateRole and col == TICK:
            if not self.tickable(row):
                return None
            return Qt.Checked if row["ticked"] else Qt.Unchecked
        if role not in (Qt.DisplayRole, Qt.ToolTipRole) or col == TICK:
            return None
        tip = role == Qt.ToolTipRole
        if col == FILE:
            return _wrapped(change.path) if tip else os.path.basename(change.path)
        if col == BEFORE:
            text = change.before if change.had_file else "(no caption file)"
        elif col == NOW:
            if state in (restore.GONE, restore.UNREADABLE):
                return None if tip else ""
            text = row["text"] if row["exists"] else "(no caption file)"
        else:
            note = NOTES["other"] if state == restore.OTHER else NOTES["gone"] if state == restore.GONE else (
                NOTES["unreadable"] if state == restore.UNREADABLE else "")
            return note or None
        return _wrapped(text) if tip else _one_line(text)

    def setData(self, index, value, role=Qt.EditRole):
        if role != Qt.CheckStateRole or not index.isValid() or not self.tickable(self.rows[index.row()]):
            return False
        self.rows[index.row()]["ticked"] = value in (Qt.Checked, Qt.Checked.value)
        self.dataChanged.emit(index, index, [Qt.CheckStateRole])
        self.ticks_changed.emit()
        return True

    def tick_changed_rows(self, on):
        """Tick or untick every caption that still holds what was written; the others stay as the user set them."""
        for row in self.rows:
            if row["state"] == restore.CHANGED:
                row["ticked"] = on
        if self.rows:
            self.dataChanged.emit(self.index(0, TICK), self.index(len(self.rows) - 1, TICK), [Qt.CheckStateRole])
        self.ticks_changed.emit()

    def ticked(self):
        return [row for row in self.rows if row["ticked"]]


class _Signals(QObject):
    points = Signal(int, object, str)    # request number, [restore.Info] (or None), error
    reading = Signal(int, int, int)      # request number, captions read, of how many
    rows = Signal(int, object, str)      # request number, ([changes], [rows], already as before) (or None), error


class RestoreDialog(QDialog):
    """`host.put_many([(path, text, has_file, expect, expect_file)], label)` does a restore and returns None when it
    was cancelled, else (captions written, [problems]). The host is also what "Step through…" reviews with."""

    def __init__(self, host, parent=None):
        super().__init__(parent)
        self.host = host
        self.infos = []
        self.info = None          # the point whose captions are asked for or shown
        self.changes = []         # all of its changes, for "Step through…"
        self.same = 0             # of them, already as they were before (not listed)
        self._kept_ticks = (None, {})  # what was ticked when the same point is read again, see _keep_ticks
        self._points_gen = 0      # numbers of the latest requests: older answers are ignored
        self._rows_gen = 0
        self._points_busy = False
        self._rows_busy = False
        self._cancel = threading.Event()
        self._done_message = ""   # what the last restore did, shown until another point is picked
        self._sig = _Signals()
        self._sig.points.connect(self._points_ready)
        self._sig.reading.connect(self._reading)
        self._sig.rows.connect(self._rows_ready)
        self.setWindowTitle("Restore points")
        self.setModal(True)
        self.setSizeGripEnabled(True)
        self.setWindowFlag(Qt.WindowMaximizeButtonHint, True)
        self._build()
        self.setMinimumSize(900, 520)
        w, h = 1100, 680
        if parent is not None:
            top = parent.window()
            w, h = int(top.width() * 0.85), int(top.height() * 0.8)
        self.resize(max(1100, w), max(600, h))
        self.splitter.setSizes([270, self.width() - 270])
        self.reload()

    # -- building
    def _build(self):
        head = QLabel("RESTORE POINTS")
        head.setObjectName("section")
        self.list = QListWidget()
        self.list.setMinimumWidth(240)
        self.list.setSpacing(2)
        left = QWidget()
        ll = QVBoxLayout(left)
        ll.setContentsMargins(0, 0, 0, 0)
        ll.addWidget(head)
        ll.addWidget(self.list, 1)

        self.status = QLabel()
        self.status.setWordWrap(True)
        self.model = CaptionRows(self)
        self.table = QTableView()
        self.table.setModel(self.model)
        self.table.setStyleSheet(_tick_style())
        self.table.setSelectionBehavior(QAbstractItemView.SelectRows)
        self.table.setSelectionMode(QAbstractItemView.SingleSelection)
        self.table.setEditTriggers(QAbstractItemView.NoEditTriggers)
        self.table.setWordWrap(False)
        self.table.setTextElideMode(Qt.ElideRight)
        self.table.verticalHeader().hide()
        columns = self.table.horizontalHeader()
        columns.setHighlightSections(False)
        columns.setMinimumSectionSize(30)
        columns.setSectionResizeMode(TICK, QHeaderView.Fixed)
        columns.setSectionResizeMode(FILE, QHeaderView.Interactive)
        columns.setSectionResizeMode(BEFORE, QHeaderView.Stretch)
        columns.setSectionResizeMode(NOW, QHeaderView.Stretch)
        columns.setSectionResizeMode(NOTE, QHeaderView.Fixed)
        self.table.setColumnWidth(TICK, 40)
        self.table.setColumnWidth(FILE, 170)
        self.table.setColumnWidth(NOTE, self.fontMetrics().horizontalAdvance("Image is gone") + 40)
        self.tick_btn = QPushButton("Tick all")
        self.untick_btn = QPushButton("Untick all")
        ticks = QHBoxLayout()
        ticks.addWidget(self.tick_btn)
        ticks.addWidget(self.untick_btn)
        ticks.addStretch(1)
        right = QWidget()
        rl = QVBoxLayout(right)
        rl.setContentsMargins(8, 0, 0, 0)
        rl.addWidget(self.status)
        rl.addWidget(self.table, 1)
        rl.addLayout(ticks)

        self.splitter = QSplitter(Qt.Horizontal)
        self.splitter.addWidget(left)
        self.splitter.addWidget(right)
        self.splitter.setStretchFactor(1, 1)
        self.splitter.setChildrenCollapsible(False)
        self.empty = QLabel(EMPTY_TEXT)
        self.empty.setWordWrap(True)
        self.empty.setAlignment(Qt.AlignCenter)
        self.stack = QStackedWidget()
        self.stack.addWidget(self.splitter)
        self.stack.addWidget(self.empty)

        hint = QLabel(f"Kept for {restore.KEEP_DAYS} days, and always the last {restore.KEEP_LAST}. Restoring can be "
                      "undone, and makes its own restore point.")
        hint.setObjectName("hint")
        hint.setWordWrap(True)
        self.restore_btn = QPushButton("Restore captions")
        self.restore_btn.setObjectName("primary")
        self.step_btn = QPushButton("Step through…")
        self.delete_btn = QPushButton("Delete all…")
        self.delete_btn.setObjectName("danger")
        self.close_btn = QPushButton("Close")
        buttons = QHBoxLayout()
        buttons.addWidget(self.delete_btn)
        buttons.addStretch(1)
        for b in (self.step_btn, self.restore_btn, self.close_btn):
            buttons.addWidget(b)
        for b in (self.tick_btn, self.untick_btn, self.restore_btn, self.step_btn, self.delete_btn, self.close_btn):
            b.setAutoDefault(False)  # Enter in the list or the table must not restore or delete anything
            b.setDefault(False)

        lay = QVBoxLayout(self)
        lay.addWidget(self.stack, 1)
        lay.addWidget(hint)
        lay.addLayout(buttons)

        self.list.currentItemChanged.connect(self._picked)
        self.model.ticks_changed.connect(self._update_buttons)
        self.tick_btn.clicked.connect(lambda: self.model.tick_changed_rows(True))
        self.untick_btn.clicked.connect(lambda: self.model.tick_changed_rows(False))
        self.restore_btn.clicked.connect(self.restore_ticked)
        self.step_btn.clicked.connect(self.step_through)
        self.delete_btn.clicked.connect(self.delete_all)
        self.close_btn.clicked.connect(self.close)

    def busy(self):
        """True while points or captions are being read."""
        return self._points_busy or self._rows_busy

    # -- the points
    def reload(self):
        """Read the list of points again, off the UI thread. The picked point stays picked, and so do its ticks."""
        self._keep_ticks()
        self._points_gen += 1
        gen, sig = self._points_gen, self._sig
        self._points_busy = True
        self._drop_rows()
        self.status.setText("Reading the restore points…")
        self._update_buttons()

        def work():
            try:
                result = (restore.points(), "")
            except Exception as e:  # noqa: BLE001
                result = (None, str(e))
            try:
                sig.points.emit(gen, *result)
            except RuntimeError:  # the window is gone
                pass

        threading.Thread(target=work, daemon=True).start()

    @staticmethod
    def _when(info):
        return QLocale().toString(QDateTime.fromSecsSinceEpoch(int(info.created)), QLocale.ShortFormat)

    @staticmethod
    def _name(info):
        return info.label[:1].upper() + info.label[1:]

    def _points_ready(self, gen, infos, error):
        if gen != self._points_gen:
            return
        self._points_busy = False
        wanted = self.info.id if self.info is not None else None
        self.infos = list(infos or [])
        self.info = None
        self.list.blockSignals(True)
        self.list.clear()
        pick = first = None
        for info in self.infos:
            text = f"{self._when(info)}\n{self._name(info)}\n{_plural(info.count)}"
            if info.active:
                text += " · in use"
            item = QListWidgetItem(text)
            item.setData(Qt.UserRole, info.id)
            if info.active:  # another window is writing it: it can't be opened
                item.setFlags(Qt.NoItemFlags)
                item.setForeground(QColor(theme.colors()["MUTED"]))  # the new look's disabled text colour is black
                item.setToolTip("In use: captions are still being written, here or in another window.")
            self.list.addItem(item)
            if not info.active:
                first = first or item
                if info.id == wanted:
                    pick = item
        self.list.blockSignals(False)
        self.stack.setCurrentWidget(self.empty if not self.infos and not error else self.splitter)
        self.empty.setText(f"{self._done_message}\n\n{EMPTY_TEXT}".strip())
        pick = pick or first
        if pick is not None:
            self.list.setCurrentItem(pick)
            if self.info is None:  # it was current already, so no signal came
                self._picked(pick)
        else:
            self.status.setText(f"The restore points can't be read: {error}" if error else
                                "Every restore point is in use." if self.infos else "")
        self._update_buttons()

    # -- the captions of one point
    def _drop_rows(self):
        self._cancel.set()  # stops reading for a point that is no longer looked at
        self._rows_gen += 1
        self._rows_busy = False
        self.changes, self.same = [], 0
        self.model.set_rows([])

    def _keep_ticks(self):
        """Remember the ticks, with what each caption held: they count again only for one that still holds that."""
        if self.info is not None and self.model.rows:
            self._kept_ticks = (self.info.id, {r["change"].path: (r["state"], r["text"], r["exists"], r["ticked"])
                                               for r in self.model.rows})

    def _put_ticks_back(self, rows):
        (id, kept), self._kept_ticks = self._kept_ticks, (None, {})
        if id != self.info.id:
            return
        for r in rows:
            *held, ticked = kept.get(r["change"].path, (None, None))
            if held == [r["state"], r["text"], r["exists"]]:
                r["ticked"] = ticked

    def _picked(self, item, previous=None):
        if previous is not None:
            self._done_message = ""  # the user moved to another point
        info = next((i for i in self.infos if item is not None and i.id == item.data(Qt.UserRole)), None)
        self.info = info
        self._drop_rows()
        if info is None or info.active:
            self.status.setText("")
            self._update_buttons()
            return
        cancel = self._cancel = threading.Event()
        gen, sig = self._rows_gen, self._sig
        self._rows_busy = True
        self.status.setText(f"Reading {_plural(info.count)}…")
        self._update_buttons()

        def work():
            try:
                changes, rows, same = restore.load(info.id), [], 0
                for n, change in enumerate(changes):
                    if cancel.is_set():
                        return
                    if n and n % PROGRESS_EVERY == 0:
                        sig.reading.emit(gen, n, len(changes))
                    state, text, exists = restore.state(change)
                    if state == restore.SAME:
                        same += 1
                        continue
                    rows.append({"change": change, "state": state, "text": text, "exists": exists,
                                 "ticked": state == restore.CHANGED})
                result = ((changes, rows, same), "")
            except RuntimeError:  # the window is gone
                return
            except Exception as e:  # noqa: BLE001
                result = (None, str(e))
            try:
                sig.rows.emit(gen, *result)
            except RuntimeError:
                pass

        threading.Thread(target=work, daemon=True).start()

    def _reading(self, gen, done, total):
        if gen == self._rows_gen:
            self.status.setText(f"Reading captions: {done:,} of {total:,}…")

    def _rows_ready(self, gen, result, error):
        if gen != self._rows_gen:
            return  # another point was picked meanwhile
        self._rows_busy = False
        if result is None:
            self.status.setText(f"This restore point can't be read: {error}")
            self._update_buttons()
            return
        self.changes, rows, self.same = result
        self._put_ticks_back(rows)
        self.model.set_rows(rows)
        self._show_status()
        self._update_buttons()

    def _show_status(self):
        rows = self.model.rows
        changed = sum(r["state"] == restore.CHANGED for r in rows)
        since = sum(r["state"] == restore.OTHER for r in rows)
        other = len(rows) - changed - since
        parts = [self._done_message] if self._done_message else []
        parts.append(f"{_plural(changed)} can be restored." if changed else "No caption is left to restore.")
        if since:
            by_hand = sum(r["state"] == restore.OTHER and r["ticked"] for r in rows)  # kept from before a reload
            parts.append(f"{since:,} changed since: {f'{by_hand:,} ticked by you' if by_hand else 'not ticked'}.")
        if other:
            parts.append(f"{other:,} can't be restored.")
        if self.same:
            parts.append(f"{self.same:,} already as before: not listed.")
        self.status.setText(" ".join(parts))

    def _update_buttons(self):
        n = len(self.model.ticked())
        self.restore_btn.setText(f"Restore {_plural(n)}" if n else "Restore captions")
        self.restore_btn.setEnabled(n > 0 and not self.busy())
        self.step_btn.setEnabled(bool(self.changes) and not self.busy())
        self.delete_btn.setEnabled(bool(self.infos) and not self._points_busy)
        can_tick = any(r["state"] == restore.CHANGED for r in self.model.rows)
        self.tick_btn.setEnabled(can_tick)
        self.untick_btn.setEnabled(can_tick)

    # -- doing
    def restore_ticked(self):
        rows = self.model.ticked()
        if not rows or self.busy():
            return
        since = sum(r["state"] == restore.OTHER for r in rows)
        question = f"Put {_plural(len(rows))} back to how {'it was' if len(rows) == 1 else 'they were'} before?"
        if since:
            question += (f"\n\n{since:,} of them {'was' if since == 1 else 'were'} changed since. What "
                         f"{'it holds' if since == 1 else 'they hold'} now will be replaced.")
        if QMessageBox.question(self, "Restore captions", question, QMessageBox.Yes | QMessageBox.No,
                                QMessageBox.No) != QMessageBox.Yes:
            return
        # expect is what the table showed: a caption that changes from here on is refused, not written over
        items = [(r["change"].path, r["change"].before, r["change"].had_file, r["text"], r["exists"]) for r in rows]
        result = self.host.put_many(items, LABEL)
        if result is None:  # cancelled: nothing was changed, the table and its ticks stay
            return
        done, problems = result
        self._done_message = f"{_plural(done)} restored."
        if problems:
            shown = "\n".join(problems[:PROBLEMS_SHOWN])
            if len(problems) > PROBLEMS_SHOWN:
                shown += f"\n… and {len(problems) - PROBLEMS_SHOWN:,} more"
            self._done_message += f" {len(problems):,} left as {'it was' if len(problems) == 1 else 'they were'}."
            QMessageBox.warning(self, "Restore captions",
                                f"{_plural(done)} restored. {len(problems):,} could not be:\n\n{shown}")
        self.reload()

    def step_through(self):
        if self.info is None or not self.changes or self.busy():
            return
        window = ReviewWindow(self.changes, f"{self._name(self.info)}, {self._when(self.info)}", self.host,
                              parent=self)
        window.exec()
        window.deleteLater()
        self.reload()  # captions may have changed there

    def delete_all(self):
        if QMessageBox.question(self, "Delete all restore points",
                                "Delete all restore points? The captions themselves are not touched. Without the "
                                "points, earlier captions can't be brought back after the app is closed.",
                                QMessageBox.Yes | QMessageBox.No, QMessageBox.No) != QMessageBox.Yes:
            return
        self._drop_rows()
        QApplication.setOverrideCursor(Qt.WaitCursor)
        try:
            deleted, kept = restore.delete_all()
        finally:
            QApplication.restoreOverrideCursor()
        self._done_message = f"{_plural(deleted, 'restore point')} deleted."
        if kept:
            self._done_message += f" {kept:,} in use or not deletable: kept."
        self.info = None
        self.reload()

    # -- closing
    def done(self, result):
        self._cancel.set()
        self._points_gen += 1
        self._rows_gen += 1
        self._points_busy = self._rows_busy = False
        super().done(result)
