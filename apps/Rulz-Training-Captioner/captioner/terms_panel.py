"""The "Tags and words" panel: every tag or word of the loaded captions with how many captions use it.
Click one to show just those images; rename or delete one in all captions in one step (one undo).

The window gives the panel two callables: get_captions() -> [(row, caption)] for ALL images (the counts
don't shrink when the grid is filtered) and apply(changes, label) -> (changed, errors, skipped), which is
MainWindow._apply_changes. Counting runs only while the panel is visible.
"""
from PySide6.QtCore import QAbstractTableModel, QModelIndex, QSortFilterProxyModel, Qt, Signal
from PySide6.QtGui import QFont
from PySide6.QtWidgets import (QAbstractItemView, QCheckBox, QComboBox, QHBoxLayout, QHeaderView, QInputDialog,
                               QLabel, QLineEdit, QMenu, QMessageBox, QPushButton, QTableView, QVBoxLayout,
                               QWidget)

from . import terms, theme

PREVIEW_ROWS = 50


class TermsModel(QAbstractTableModel):
    HEADERS = ["Term", "Captions", "Share"]

    def __init__(self):
        super().__init__()
        self.rows, self.total = [], 0
        self.order = (1, Qt.DescendingOrder)  # (column, order) the rows are kept in
        self.num_font = QFont()
        try:  # tabular figures, so the digits line up (Qt 6.7+)
            self.num_font.setFeature(QFont.Tag("tnum"), 1)
        except Exception:
            pass

    def set_rows(self, rows, total):
        self.beginResetModel()
        self.rows, self.total = self._sorted(rows), max(total, 1)
        self.endResetModel()

    def _sorted(self, rows):
        column, order = self.order
        return sorted(rows, key=lambda r: r[1 if column else 0], reverse=order == Qt.DescendingOrder)  # ties stay put

    def sort(self, column, order=Qt.AscendingOrder):
        """Sorted here and not by the proxy, which asks data() twice for every comparison: 35,000 terms took 3 s, on
        every count, so the window froze after each caption of a running job."""
        self.order = (column, order)
        self.layoutAboutToBeChanged.emit()
        old = self.persistentIndexList()
        held = [self.rows[i.row()][0] for i in old]
        self.rows = self._sorted(self.rows)
        if old:
            row_of = {term: n for n, (term, _count) in enumerate(self.rows)}
            self.changePersistentIndexList(old, [self.index(row_of[t], i.column()) for t, i in zip(held, old)])
        self.layoutChanged.emit()

    def rowCount(self, parent=QModelIndex()):
        return 0 if parent.isValid() else len(self.rows)

    def columnCount(self, parent=QModelIndex()):
        return 0 if parent.isValid() else 3

    def headerData(self, section, orientation, role=Qt.DisplayRole):
        if orientation == Qt.Horizontal and role == Qt.DisplayRole:
            return self.HEADERS[section]

    def data(self, index, role=Qt.DisplayRole):
        if not index.isValid():
            return None
        term, count = self.rows[index.row()]
        col = index.column()
        if role == Qt.DisplayRole:
            return (term, str(count), f"{100 * count / self.total:.1f}%")[col]
        if role == Qt.TextAlignmentRole and col:
            return int(Qt.AlignRight | Qt.AlignVCenter)
        if role == Qt.FontRole and col:
            return self.num_font
        return None


class TermsProxy(QSortFilterProxyModel):
    """The search box's filter. The order is the model's own."""

    def sort(self, column, order=Qt.AscendingOrder):
        self.sourceModel().sort(column, order)


class TermsPanel(QWidget):
    filter_requested = Signal(str, str)  # (term, mode); "" for the term clears the filter

    def __init__(self, get_captions, apply, parent=None):
        super().__init__(parent)
        self.get_captions, self.apply = get_captions, apply
        self.active = ""      # the term the grid is filtered by
        self._dirty = True    # the counts are out of date (or never made)
        self._counter = terms.TermCounter()

        self.mode_box = QComboBox()
        for key, label in terms.MODES:
            self.mode_box.addItem(label, key)
        self.hide_common = QCheckBox("Hide common words")
        self.hide_common.setEnabled(False)
        self.search = QLineEdit()
        self.search.setPlaceholderText("Search terms")
        self.search.setClearButtonEnabled(True)
        self.total_label = QLabel("")
        self.total_label.setObjectName("hint")

        self.model = TermsModel()
        self.proxy = TermsProxy(self)
        self.proxy.setSourceModel(self.model)
        self.proxy.setFilterKeyColumn(0)
        self.proxy.setFilterCaseSensitivity(Qt.CaseInsensitive)
        self.view = QTableView()
        self.view.setModel(self.proxy)
        self.view.setSelectionBehavior(QAbstractItemView.SelectRows)
        self.view.setSelectionMode(QAbstractItemView.SingleSelection)
        self.view.setEditTriggers(QAbstractItemView.NoEditTriggers)
        self.view.setSortingEnabled(True)
        self.view.sortByColumn(1, Qt.DescendingOrder)
        self.view.verticalHeader().hide()
        self.view.verticalHeader().setDefaultSectionSize(24)
        self.view.setShowGrid(False)
        head = self.view.horizontalHeader()
        head.setSectionResizeMode(0, QHeaderView.Stretch)
        head.setSectionResizeMode(1, QHeaderView.ResizeToContents)
        head.setSectionResizeMode(2, QHeaderView.ResizeToContents)
        head.setResizeContentsPrecision(100)  # not 1,000 rows measured on every count: the headers are the widest
        self.view.setContextMenuPolicy(Qt.CustomContextMenu)

        self.filter_label = QLabel("")
        self.filter_label.setTextFormat(Qt.PlainText)  # a tag such as <lora:x> is text
        self.clear_btn = QPushButton("Clear")
        self.clear_btn.setToolTip("Show all images again")
        self.filter_row = QWidget()
        row = QHBoxLayout(self.filter_row)
        row.setContentsMargins(0, 0, 0, 0)
        row.addWidget(self.filter_label, 1)
        row.addWidget(self.clear_btn)
        self.filter_row.hide()

        self.rename_btn = QPushButton("Rename…")
        self.delete_btn = QPushButton("Delete…")
        buttons = QHBoxLayout()
        buttons.addWidget(self.rename_btn)
        buttons.addWidget(self.delete_btn)
        buttons.addStretch(1)

        top = QHBoxLayout()
        top.addWidget(self.mode_box, 1)
        lay = QVBoxLayout(self)
        lay.setContentsMargins(8, 8, 8, 8)
        lay.addLayout(top)
        lay.addWidget(self.hide_common)  # its own row: beside the mode box, the mode was cut off
        lay.addWidget(self.search)
        lay.addWidget(self.total_label)
        lay.addWidget(self.view, 1)
        lay.addWidget(self.filter_row)
        lay.addLayout(buttons)

        self.mode_box.currentIndexChanged.connect(self._mode_changed)
        self.hide_common.toggled.connect(lambda _: self.refresh(force=True))
        self.search.textChanged.connect(self.proxy.setFilterFixedString)
        self.view.clicked.connect(self._clicked)
        self.view.activated.connect(self._clicked)
        self.view.customContextMenuRequested.connect(self._menu)
        self.clear_btn.clicked.connect(self.clear_filter)
        self.rename_btn.clicked.connect(self.rename_selected)
        self.delete_btn.clicked.connect(self.delete_selected)
        self._update_buttons()
        self.view.selectionModel().selectionChanged.connect(lambda *_: self._update_buttons())

    # ------------------------------------------------------------------ state
    @property
    def mode(self):
        return self.mode_box.currentData()

    def selected_term(self):
        idx = self.view.currentIndex()
        if not idx.isValid() or not self.view.selectionModel().isRowSelected(idx.row(), QModelIndex()):
            return None
        return self.proxy.index(idx.row(), 0).data(Qt.DisplayRole)

    def _update_buttons(self):
        has = self.selected_term() is not None
        self.rename_btn.setEnabled(has)
        self.delete_btn.setEnabled(has)

    def _noun(self):
        return "tag" if self.mode == terms.TAGS else "word"

    # ------------------------------------------------------------------ counting
    def showEvent(self, event):
        super().showEvent(event)
        if self._dirty:
            self.refresh()

    def refresh(self, force=False):  # always looks again when visible; `force` is kept for callers that pass it
        """Count again. While the panel is hidden nothing is counted: it happens when it is shown."""
        if not self.isVisible():
            self._dirty = True
            self._counter.clear()
            return
        selected = self.selected_term()
        captions = [c for _row, c in self.get_captions()]
        rows, filled = self._counter.count(captions, self.mode, self.hide_common.isChecked())
        self.model.set_rows(rows, filled)
        self._dirty = False
        self.total_label.setText(f"{len(rows):,} terms in {filled:,} captions")
        if selected is not None:
            row = next((n for n, r in enumerate(self.model.rows) if r[0] == selected), -1)
            index = self.proxy.mapFromSource(self.model.index(row, 0))
            if index.isValid():  # still counted, and not hidden by the search
                self.view.selectRow(index.row())
        self._update_buttons()

    def _mode_changed(self):
        self.hide_common.setEnabled(self.mode == terms.WORDS)
        if self.active:
            self.clear_filter()
        self.refresh(force=True)

    # ------------------------------------------------------------------ the grid filter
    def _clicked(self, index):
        if not index.isValid():
            return
        self.set_active(self.proxy.index(index.row(), 0).data(Qt.DisplayRole))

    def set_active(self, term):
        """Show (or, with "", stop showing) the images with `term`, and tell the window."""
        if term == self.active:
            return
        self.active = term
        self.filter_label.setText(f"Showing images with \u201c{term}\u201d \u00b7" if term else "")
        self.filter_row.setVisible(bool(term))
        self.filter_requested.emit(term, self.mode)

    def clear_filter(self):
        self.set_active("")

    # ------------------------------------------------------------------ rename and delete
    def _menu(self, pos):
        if self.selected_term() is None:
            return
        menu = QMenu(self)
        menu.addAction("Rename…", self.rename_selected)
        menu.addAction("Delete…", self.delete_selected)
        menu.exec(self.view.viewport().mapToGlobal(pos))
        menu.deleteLater()

    def _confirm(self, title, summary, preview):
        """Ask before changing captions. `preview` is [(row, before, after)]; the first 50 are listed."""
        box = QMessageBox(QMessageBox.Question, title, summary, QMessageBox.NoButton, self)
        shown = preview[:PREVIEW_ROWS]
        text = "\n\n".join(f"{before}\n  ->  {after}" for _row, before, after in shown)
        if len(preview) > len(shown):
            text += f"\n\n... and {len(preview) - len(shown):,} more"
        box.setDetailedText(text)
        go = box.addButton("Apply", QMessageBox.AcceptRole)
        box.addButton("Cancel", QMessageBox.RejectRole)
        box.exec()
        box.deleteLater()
        return box.clickedButton() is go

    def rename_selected(self):
        term = self.selected_term()
        if term is None:
            return
        noun = self._noun()
        new, ok = QInputDialog.getText(self, f"Rename {noun}", f"New text for \u201c{term}\u201d:", text=term)
        new = " ".join(new.split()) if self.mode == terms.WORDS else new.strip()
        if not ok or not new or new == term:
            return
        changes, preview = terms.plan_rename(self.get_captions(), term, new, self.mode)
        if not changes:
            QMessageBox.information(self, f"Rename {noun}", "No caption changes.")
            return
        summary = f"Rename \u201c{term}\u201d to \u201c{new}\u201d in {theme.plural(len(changes), 'caption')}?"
        if self._confirm(f"Rename {noun}", summary, preview):
            self._run(changes, preview, f"rename {noun}", term, new)

    def delete_selected(self):
        term = self.selected_term()
        if term is None:
            return
        noun = self._noun()
        changes, preview, empty = terms.plan_delete(self.get_captions(), term, self.mode)
        if not changes and not empty:
            QMessageBox.information(self, f"Delete {noun}", "No caption changes.")
            return
        summary = f"Delete \u201c{term}\u201d from {theme.plural(len(changes), 'caption')}?"
        if empty:
            summary += (f"\n\n{theme.plural(len(empty), 'caption')} would be left empty, so left as is.")
        if not changes:
            QMessageBox.information(self, f"Delete {noun}", summary)
            return
        if self._confirm(f"Delete {noun}", summary, preview):
            self._run(changes, preview, f"delete {noun}", term, "")

    def _run(self, changes, preview, label, old, new):
        # the plan was made before the dialog: a caption that changed meanwhile (a job saved it) is not
        # written over, so only rows that still have the text the plan started from go on
        now = dict(self.get_captions())
        before = {row: text for row, text, _after in preview}
        fresh = [(row, text) for row, text in changes if now.get(row) == before.get(row)]
        stale = len(changes) - len(fresh)
        result = self.apply(fresh, label) if fresh else None
        if fresh and result is None:  # cancelled, nothing was changed: the panel and its filter stay as they are
            return
        errors, skipped = (result[1], result[2]) if result and len(result) >= 3 else ([], [])
        if self.active == old:  # the grid showed the old term: follow the rename, or stop after a delete
            self.active = ""
            self.filter_row.hide()
            self.filter_requested.emit("", self.mode)
            if self.mode == terms.TAGS:  # a tag as it is counted; the first one of a tag split into several
                new = next((t for t in map(terms.norm_tag, terms.split_tags(new)) if t), "")
            if new:
                self.set_active(new)
        self.refresh(force=True)
        if stale:
            QMessageBox.information(self, label.capitalize(), f"{theme.plural(stale, 'caption')} changed while the dialog "
                                    "was open: left as is.")
        if errors or skipped:
            msg = "\n".join(f"{theme.plural(n, 'caption file')} {what}" for n, what in
                            ((len(errors), f"couldn't be written (see {theme.where('View ▸ Log', 'the Log panel')})."),
                             (len(skipped), "changed by another program, so left as is."))
                            if n)
            QMessageBox.warning(self, label.capitalize(), msg)
