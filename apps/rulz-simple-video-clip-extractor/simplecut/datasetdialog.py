"""The windows of the dataset export: a clip's note, and the folder, names and trigger text."""
from __future__ import annotations

import os

from PySide6.QtCore import QTimer
from PySide6.QtGui import QKeySequence, QShortcut, QTextCursor
from PySide6.QtWidgets import (QDialog, QDialogButtonBox, QFileDialog, QFormLayout, QHBoxLayout, QLabel, QLineEdit,
                               QMessageBox, QPlainTextEdit, QPushButton, QVBoxLayout)

from .dataset import caption, file_stem, folder_names, next_number, prefix_problem
from .export import bad_name_chars

LOOK_AFTER = 250      # ms without typing before the folder is looked into (it can be on a slow network)
MOST_SHOWN = 300      # characters of a caption


def _note(text: str = "") -> QLabel:
    lab = QLabel(text)
    lab.setObjectName("note")
    lab.setWordWrap(True)
    return lab


class NoteDialog(QDialog):
    """Clip list > Note…: the text of one clip, or of several at once."""

    def __init__(self, text: str, clips: int = 1, differ: bool = False, parent=None):
        """differ: the clips have different notes now, which OK replaces."""
        super().__init__(parent)
        self.setWindowTitle("Note")
        lay = QVBoxLayout(self)
        what = "What is seen or heard in this clip." if clips == 1 else f"This note goes to all {clips} selected clips."
        if differ:
            what += " They have different notes now; OK replaces them."
        lay.addWidget(_note(f"{what} It becomes the clip's caption in a dataset export."))
        self.edit = QPlainTextEdit(text)
        self.edit.setAccessibleName("Note")
        self._before = text.strip()
        self.edit.setTabChangesFocus(True)
        self.edit.moveCursor(QTextCursor.MoveOperation.End)
        lay.addWidget(self.edit, 1)
        buttons = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel)
        buttons.button(QDialogButtonBox.Ok).setToolTip("Ctrl+Enter")
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)
        lay.addWidget(buttons)
        for key in ("Ctrl+Return", "Ctrl+Enter"):   # (Enter alone is a new line)
            QShortcut(QKeySequence(key), self, activated=self.accept)
        self.edit.setFocus()
        self.resize(460, 220)

    def text(self) -> str:
        return self.edit.toPlainText().strip()

    def reject(self):
        """Esc, Cancel and the close box: a changed note is only thrown away after asking."""
        if self.text() != self._before and QMessageBox.question(
                self, "Note", "Close without saving the changes to this note?",
                QMessageBox.Discard | QMessageBox.Cancel, QMessageBox.Cancel) != QMessageBox.Discard:
            return
        super().reject()


class DatasetDialog(QDialog):
    """Export as dataset: where to, what the files are called, and what stands in front of every note. `notes` are
    those of the clips, in the order they are written; a folder typed without a path counts from `base`."""

    def __init__(self, notes: list[str], folder: str, prefix: str, trigger: str, base: str, parent=None):
        super().__init__(parent)
        self.setWindowTitle("Export as dataset")
        self._notes, self._base = notes, base
        self._names: list[str] = []       # what is in the folder
        self._folder_problem = ""

        lay = QVBoxLayout(self)
        form = QFormLayout()
        self.folder = QLineEdit(folder)
        self.folder.setAccessibleName("Folder")
        self.browse = QPushButton("Browse…")
        self.browse.setAutoDefault(False)
        self.browse.clicked.connect(self._browse)
        row = QHBoxLayout()
        row.addWidget(self.folder, 1)
        row.addWidget(self.browse)
        form.addRow("Folder", row)
        self.prefix = QLineEdit(prefix)
        self.prefix.setToolTip("The files are called <prefix>_0001.mp4, <prefix>_0001.txt and so on")
        form.addRow("Name prefix", self.prefix)
        self.trigger = QLineEdit(trigger)
        self.trigger.setPlaceholderText("optional")
        self.trigger.setToolTip("Stands in front of every clip's note in its caption")
        form.addRow("Trigger text", self.trigger)
        lay.addLayout(form)

        self.summary = QLabel("")
        self.summary.setWordWrap(True)
        lay.addWidget(self.summary)
        self.first = _note()
        lay.addWidget(self.first)
        self.problem = QLabel("")
        self.problem.setObjectName("accent")
        self.problem.setWordWrap(True)
        lay.addWidget(self.problem)
        lay.addStretch(1)

        self.buttons = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel)
        self.ok_btn = self.buttons.button(QDialogButtonBox.Ok)
        self.ok_btn.setText("Export")
        self.buttons.accepted.connect(self.accept)
        self.buttons.rejected.connect(self.reject)
        lay.addWidget(self.buttons)

        self._look_timer = QTimer(self, singleShot=True, interval=LOOK_AFTER, timeout=self._look)
        self.folder.textChanged.connect(lambda _: self._look_timer.start())
        self.prefix.textChanged.connect(self._update)
        self.trigger.textChanged.connect(self._update)
        self._look()
        self.resize(560, max(self.sizeHint().height(), 300))

    def choice(self) -> tuple[str, str, str]:
        """(folder, name prefix, trigger text)"""
        folder = self.folder.text().strip()
        return (os.path.abspath(os.path.join(self._base, folder)) if folder else "", self.prefix.text(),
                self.trigger.text().strip())

    def _browse(self):
        d = self.choice()[0]
        while d and not os.path.isdir(d) and os.path.dirname(d) != d:   # (the folder may not exist yet)
            d = os.path.dirname(d)
        d = QFileDialog.getExistingDirectory(self, "Folder for the dataset", d or self._base)
        if d:
            self.folder.setText(os.path.normpath(d))
            self._look()

    def _look(self):
        """Read the folder again: its files decide the numbers."""
        self._look_timer.stop()
        folder = self.choice()[0]
        self._names, self._folder_problem = [], ""
        if not folder:
            self._folder_problem = "Choose a folder."
        elif os.name == "nt" and bad_name_chars(folder):
            self._folder_problem = 'A folder name can\'t contain any of these characters:  <  >  :  "  |  ?  *'
        elif os.path.exists(folder) and not os.path.isdir(folder):
            self._folder_problem = "This is a file, not a folder."
        else:
            try:
                self._names = folder_names(folder)
            except OSError as e:
                self._folder_problem = f"This folder can't be read: {e.strerror or e}"
        self._update()

    def _update(self):
        _, prefix, trigger = self.choice()
        n = len(self._notes)
        texts = [caption(trigger, note) for note in self._notes]
        with_text = sum(1 for t in texts if t)
        problem = self._folder_problem or prefix_problem(prefix)
        lines = []
        many = f"{n} clip{'s' if n != 1 else ''}"
        if problem:
            lines.append(many)
        else:
            number = next_number(self._names, prefix)
            names = [f"{file_stem(prefix, i)}.mp4" for i in (number, number + n - 1)]
            lines.append(f"{many}: {names[0]}" + (f" to {names[1]}" if n > 1 else ""))
        if with_text == n:
            lines.append("With a caption file for each clip" if n > 1 else "With a caption file")
        elif with_text:
            lines.append(f"{with_text} with a caption file, {n - with_text} without one (no text)")
        else:
            lines.append("No caption files: there is no trigger text" + (", and no clip has a note" if n > 1 else
                                                                         " and no note"))
        self.summary.setText("\n".join(lines))
        first = texts[0] if len(texts[0]) <= MOST_SHOWN else texts[0][:MOST_SHOWN].rstrip() + "…"
        self.first.setText(f"First clip's caption: {first or '(none)'}")
        self.problem.setText(problem)
        self.ok_btn.setEnabled(not problem)

    def accept(self):
        self._look()             # (a folder typed just now, or changed since)
        if self.ok_btn.isEnabled():
            super().accept()
