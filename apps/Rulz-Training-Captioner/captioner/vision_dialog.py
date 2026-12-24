"""Captions > Check against image: which captions the model is asked about. Nothing is written by the check itself."""
from typing import NamedTuple

from PySide6.QtWidgets import (QButtonGroup, QCheckBox, QDialog, QDialogButtonBox, QLabel, QRadioButton, QVBoxLayout)

SELECTED, SHOWN, UNCHECKED = "selected", "shown", "unchecked"
LABELS = {SELECTED: "Selected images ({:,})", SHOWN: "Images shown in the grid ({:,})",
          UNCHECKED: "Images you haven't marked as checked ({:,})"}


class Scope(NamedTuple):
    """The images one choice stands for."""
    paths: tuple = ()  # those with a caption to check, in the order they are asked about
    seen: frozenset = frozenset()  # of these: checked already, and the caption is still the same
    left_out: int = 0  # no caption, a caption file that couldn't be read, or typed text that isn't saved

    @property
    def total(self):
        return len(self.paths) + self.left_out


class VisionCheckDialog(QDialog):
    """`scopes`: {SELECTED, SHOWN, UNCHECKED: Scope}. `where` says in a few words which server is asked. `selected`: opened for the
    selected images. `flags`: what is found goes to Needs review (Settings, Caption check)."""

    def __init__(self, scopes, where, parent=None, selected=False, flags=True):
        super().__init__(parent)
        self.setWindowTitle("Check against image")
        self.setMinimumWidth(480)
        self.scopes = scopes
        lay = QVBoxLayout(self)
        intro = QLabel("The model looks at each image and its caption, and lists details it thinks don't match and things "
                       "the caption leaves out. No caption is changed.")
        intro.setWordWrap(True)
        lay.addWidget(intro)
        self.group = QButtonGroup(self)
        self.radio = {}
        for key, text in LABELS.items():
            b = self.radio[key] = QRadioButton(text.format(scopes[key].total))
            b.setEnabled(scopes[key].total > 0)
            self.group.addButton(b)
            lay.addWidget(b)
        # more than one selected: that is what is meant. One may be left over from a click
        want = SELECTED if selected or scopes[SELECTED].total > 1 else SHOWN
        self.radio[want if scopes[want].total else next((k for k in LABELS if scopes[k].total), SHOWN)].setChecked(True)
        self.skip = QCheckBox()
        self.skip.setChecked(True)
        self.skip.setToolTip("Captions whose last check gave an answer, and that haven't changed since")
        lay.addSpacing(6)
        lay.addWidget(self.skip)
        self.count = QLabel()
        self.count.setWordWrap(True)
        self.count.setMinimumHeight(self.count.fontMetrics().lineSpacing() * 2)
        lay.addSpacing(6)
        lay.addWidget(self.count)
        shown = ("A caption with a detail it doubts goes to Needs review under \"Doesn't match\", and Mark as checked "
                 "takes it off. What is only left out is listed in the preview and the card's tooltip." if flags else
                 "What it finds is listed in the preview and the card's tooltip. Needs review leaves it out, as set in "
                 "Settings, Caption check.")
        note = QLabel(f"The model can be wrong. {shown} {where}")
        note.setObjectName("hint")
        note.setWordWrap(True)
        lay.addWidget(note)
        lay.addStretch(1)
        self.buttons = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel)
        self.ok = self.buttons.button(QDialogButtonBox.Ok)
        self.ok.setObjectName("primary")
        self.ok.setDefault(True)
        self.buttons.accepted.connect(self.accept)
        self.buttons.rejected.connect(self.reject)
        lay.addWidget(self.buttons)
        for b in (*self.radio.values(), self.skip):
            b.toggled.connect(self._update)
        self._update()

    def scope(self):
        return next(k for k, b in self.radio.items() if b.isChecked())

    def paths(self):
        """The images to check."""
        s = self.scopes[self.scope()]
        return [p for p in s.paths if p not in s.seen] if self.skip.isChecked() else list(s.paths)

    def _update(self, *_):
        s, n = self.scopes[self.scope()], len(self.paths())
        self.skip.setText(f"Skip captions already checked this way ({len(s.seen):,})")
        self.skip.setEnabled(bool(s.seen))
        text = f"{n:,} caption{'' if n == 1 else 's'} will be checked." if n else (
            "All of these were checked already, and their captions haven't changed since." if s.seen else
            "There is no caption to check here.")
        if s.left_out:
            text += f" Left out: {s.left_out:,} with no caption, or one that couldn't be read or saved."
        self.count.setText(text)
        self.ok.setText(f"Check {n:,} caption{'' if n == 1 else 's'}" if n else "Check")
        self.ok.setEnabled(n > 0)
