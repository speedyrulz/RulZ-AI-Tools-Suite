"""Folder settings: a system prompt, user message, caption prefix, suffix and trigger word for one folder of the
list. Anything a folder does not override comes from the main settings. Kept in the app's own settings."""
import os
from collections import Counter

from PySide6.QtCore import Qt
from PySide6.QtWidgets import (QCheckBox, QDialog, QDialogButtonBox, QGridLayout, QHBoxLayout, QLabel, QLineEdit,
                               QListWidget, QListWidgetItem, QMessageBox, QPlainTextEdit, QPushButton, QVBoxLayout,
                               QWidget)

from . import folder_settings as fs

MULTILINE = ("system", "user")
HINT = ("Placeholders work here too: {folder} {filename} {trigger}. A folder's settings also cover its "
        "subfolders, unless a subfolder has its own.")


class FolderSettingsDialog(QDialog):
    """`table`: the current folder_settings (never changed here); `folders`: [(folder path, image count)] of the
    images in the list; `main`: the main settings' values {system, user, prefix, suffix, trigger}, shown for
    the fields a folder does not override. `result_table()` is the new table, after OK."""

    def __init__(self, table, folders, main, parent=None):
        super().__init__(parent)
        self.setWindowTitle("Folder settings")
        self.setMinimumSize(820, 0)  # the height is what the contents need
        self.main = {k: str((main or {}).get(k, "") or "") for k in fs.FIELDS}
        self.table = table if isinstance(table, dict) else {}
        self.order, self.shown, self.counts, self.work = [], {}, {}, {}
        direct = {}  # images directly in each listed folder
        for folder, n in folders:
            k = fs.key_of(folder)
            if k not in direct:
                self.order.append(k)
                self.shown[k] = str(folder)
            direct[k] = direct.get(k, 0) + int(n)
        for parent in fs.common_parents([self.shown[k] for k in self.order]):  # a folder above several of them
            k = fs.key_of(parent)
            if k not in self.shown:
                self.order.append(k)
                self.shown[k] = parent
        for k, entry in self.table.items():  # folders with settings but no images in the list now
            if isinstance(entry, dict) and k not in self.shown and fs.overrides(entry):
                self.order.append(k)
                self.shown[k] = entry.get("path") if isinstance(entry.get("path"), str) else k
        self.order.sort(key=fs.parts_of)  # a folder is followed by what is inside it
        below = Counter()  # path parts -> images in that folder and everything below it, in one pass
        for k, n in direct.items():
            parts = fs.parts_of(k)
            for i in range(len(parts) + 1):
                below[parts[:i]] += n
        for k in self.order:
            self.counts[k] = below[fs.parts_of(k)]
            self.work[k] = fs.overrides(self.table.get(k))
        self._set_depths()
        self.current = None
        self._loading = False
        self._kept = {}  # (folder, field) -> the text of an Override that was unticked, for ticking it again

        intro = QLabel("Give a folder its own prompts, prefix, suffix or trigger word. A field you do not "
                       "override uses the main setting.")
        intro.setWordWrap(True)
        self.list = QListWidget()
        self.list.setMinimumWidth(280)
        self.remove_btn = QPushButton("Remove settings")
        self.remove_btn.setAutoDefault(False)  # Save is the only default (red) button
        self.remove_btn.setToolTip("Forget this folder's settings, so it uses the main settings again")
        self.remove_btn.clicked.connect(self.remove_current)
        left = QVBoxLayout()
        left.addWidget(QLabel("Folders"))
        left.addWidget(self.list, 1)
        left.addWidget(self.remove_btn)

        self.checks, self.edits = {}, {}
        grid = QGridLayout()
        grid.setColumnStretch(1, 1)
        for row, f in enumerate(fs.FIELDS):
            box = QCheckBox("Override")
            box.setAccessibleName(f"Override {fs.LABELS[f].lower()}")
            box.toggled.connect(lambda on, f=f: self._toggled(f, on))
            ed = QPlainTextEdit() if f in MULTILINE else QLineEdit()
            if f in MULTILINE:
                ed.setMinimumHeight(90)
                ed.setTabChangesFocus(True)
                ed.textChanged.connect(lambda f=f: self._edited(f))
            else:
                ed.textChanged.connect(lambda _t, f=f: self._edited(f))
            self.checks[f], self.edits[f] = box, ed
            name = QLabel(fs.LABELS[f])
            name.setObjectName("section")
            grid.addWidget(name, row * 2, 0, 1, 2)
            grid.addWidget(box, row * 2 + 1, 0, Qt.AlignTop)
            grid.addWidget(ed, row * 2 + 1, 1)
        hint = QLabel(HINT)
        hint.setObjectName("hint")
        hint.setWordWrap(True)
        self.empty = QLabel("The list has no images yet, so there is no folder to pick.")
        self.empty.setObjectName("hint")
        self.empty.setWordWrap(True)
        right = QVBoxLayout()
        self.folder_label = QLabel()
        self.folder_label.setWordWrap(True)
        self.folder_label.setTextInteractionFlags(Qt.TextSelectableByMouse)
        right.addWidget(self.folder_label)
        self.fields = QWidget()
        self.fields.setLayout(grid)
        right.addWidget(self.fields, 1)
        right.addWidget(hint)
        right.addWidget(self.empty)

        body = QHBoxLayout()
        body.addLayout(left, 2)
        body.addLayout(right, 3)
        self.buttons = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel)
        ok = self.buttons.button(QDialogButtonBox.Ok)
        ok.setText("Save")
        ok.setObjectName("primary")
        ok.setDefault(True)
        self.buttons.accepted.connect(self.accept)
        self.buttons.rejected.connect(self.reject)
        lay = QVBoxLayout(self)
        lay.addWidget(intro)
        lay.addLayout(body, 1)
        lay.addWidget(self.buttons)

        self._fill_list()
        self.list.currentRowChanged.connect(self._select)
        if self.order:
            self.list.setCurrentRow(0)
        else:
            self._select(-1)
        self._opened_with = self.result_table()

    def _fit_height(self):
        """No smaller than the contents: Qt's own minimum leaves wrapped texts out, and the fields overlapped."""
        need = self.layout().totalMinimumHeightForWidth(self.width())
        if need > 0:
            self.setMinimumHeight(need)

    def resizeEvent(self, e):
        super().resizeEvent(e)
        self._fit_height()

    # ------------------------------------------------------------------ closing
    def reject(self):
        """Esc, Cancel and the close button: ask before edits are dropped."""
        if self.isVisible() and self.result_table() != self._opened_with and not self._ask_discard():
            return
        super().reject()

    def _ask_discard(self):
        box = QMessageBox(QMessageBox.Question, "Discard your changes?",
                          "The changes to the folder settings are not saved yet.", parent=self)
        keep = box.addButton("Keep editing", QMessageBox.RejectRole)
        discard = box.addButton("Discard", QMessageBox.DestructiveRole)
        box.setDefaultButton(keep)
        box.setEscapeButton(keep)
        box.exec()
        box.deleteLater()
        return box.clickedButton() is discard

    # ------------------------------------------------------------------ list
    def _text_of(self, k):
        n = self.counts[k]
        name = os.path.basename(self.shown[k].rstrip("\\/")) or self.shown[k]
        text = "    " * self.depth[k] + name + (f"  ({n:,} image{'s' if n != 1 else ''})" if n else "  (not in the list)")
        return text + ("  - custom" if self.work[k] else "")

    def _set_depths(self):
        """How many of the listed folders each one lies in (itself not counted)."""
        listed = Counter(map(fs.parts_of, self.order))
        self.depth = {}
        for k in self.order:
            parts = fs.parts_of(k)
            self.depth[k] = sum(listed[parts[:i]] for i in range(len(parts) + 1)) - 1

    def _fill_list(self):
        self.list.clear()
        for k in self.order:
            it = QListWidgetItem(self._text_of(k))
            it.setToolTip(self.shown[k])
            self._style(it, k)
            self.list.addItem(it)

    def _style(self, item, k):
        f = item.font()
        f.setBold(bool(self.work[k]))
        item.setFont(f)

    def _refresh_row(self, k):
        row = self.order.index(k)
        item = self.list.item(row)
        item.setText(self._text_of(k))
        self._style(item, k)

    def _select(self, row):
        self.current = self.order[row] if 0 <= row < len(self.order) else None
        self._loading = True
        try:
            k = self.current
            self.fields.setVisible(k is not None)
            self.empty.setVisible(k is None)
            self.remove_btn.setEnabled(k is not None and bool(self.work[k]))
            self.folder_label.setText(self.shown[k] if k else "")
            if self.isVisible():
                self._fit_height()
            for f in fs.FIELDS:
                on = k is not None and f in self.work[k]
                self.checks[f].setChecked(on)
                self._show(f, self.work[k][f] if on else self.main[f], on)
        finally:
            self._loading = False

    def _show(self, f, text, editable):
        ed = self.edits[f]
        (ed.setPlainText if f in MULTILINE else ed.setText)(text)
        ed.setReadOnly(not editable)
        ed.setEnabled(editable)

    # ------------------------------------------------------------------ editing
    def _text(self, f):
        ed = self.edits[f]
        return ed.toPlainText() if f in MULTILINE else ed.text()

    def _toggled(self, f, on):
        if self._loading or self.current is None:
            return
        k = self.current
        self._loading = True
        try:
            if on:  # starts as the main value, so the user changes what they want different; or as it was unticked
                value = self.work[k][f] = self._kept.get((k, f), self.main[f])
                self._show(f, value, True)
            else:
                if f in self.work[k]:
                    self._kept[k, f] = self.work[k].pop(f)
                self._show(f, self.main[f], False)
        finally:
            self._loading = False
        self._after_change(k)

    def _edited(self, f):
        if self._loading or self.current is None or not self.checks[f].isChecked():
            return
        self.work[self.current][f] = self._text(f)

    def _after_change(self, k):
        self._refresh_row(k)
        self.remove_btn.setEnabled(bool(self.work[k]))

    def remove_current(self):
        """Forget the settings of the picked folder; a folder that is no longer in the list leaves the list."""
        k = self.current
        if k is None:
            return
        self.work[k] = {}
        for f in fs.FIELDS:
            self._kept.pop((k, f), None)
        row = self.order.index(k)
        if self.counts[k] == 0:  # no longer in the list and no settings: it leaves
            self.order.pop(row)
            self._set_depths()
            row = min(row, len(self.order) - 1)
        # rebuild the list (the indentation can change) and select the same folder, or the one that took its place
        self.list.blockSignals(True)
        self._fill_list()
        self.list.blockSignals(False)
        if self.order:
            self.list.setCurrentRow(row)
        self._select(row if self.order else -1)

    # ------------------------------------------------------------------ result
    def result_table(self):
        """The folder settings after the edits: a new table (the one given is not changed). A folder with no
        field overridden has no entry."""
        new = {}
        for k, entry in self.table.items():  # entries of folders this dialog did not list stay as they are
            if k not in self.work and fs.overrides(entry):
                new[k] = dict(entry)
        for k in self.work:
            if self.work[k] and k in self.order:
                old = self.table.get(k)
                path = old.get("path") if isinstance(old, dict) and isinstance(old.get("path"), str) else self.shown[k]
                new[k] = fs.new_entry(path, **self.work[k])
        return new
