"""What Save all and Auto crop share on screen: the File types box and the question before files are replaced."""
from __future__ import annotations

from pathlib import Path

from PySide6.QtWidgets import QComboBox, QMessageBox

from .. import batch, config

FILE_TYPES_KEY = "file_types"
_CHOICES = ((batch.TRAINING, "Training-ready"), (batch.KEEP, "Keep each picture's type"))


def stored_file_types() -> str:
    """The saved File types choice; Training-ready when there is none, or it is damaged."""
    return batch.KEEP if config.settings().value(FILE_TYPES_KEY) == batch.KEEP else batch.TRAINING


def left_out_text(n: int) -> str:
    """For the closing message: the pictures that weren't saved because their files weren't there."""
    if not n:
        return ""
    return "\n\n" + ("1 picture was left out: its file wasn't there." if n == 1 else
                     f"{n} pictures were left out: their files weren't there.")


def say_none_there(parent, title: str) -> None:
    QMessageBox.information(parent, title, "None of these pictures can be found now, so there is nothing to save.\n"
                                           "Their settings are kept. They are being looked for again.")


class FileTypesBox(QComboBox):
    """The File types choice. It is saved as soon as it is picked; refresh() shows one picked elsewhere."""

    def __init__(self, parent=None):
        super().__init__(parent)
        for value, label in _CHOICES:
            self.addItem(label, value)
        self.setToolTip("Training-ready: TIFF is saved as PNG, and .jpe and .jfif become .jpg, because RulZ Trainer "
                        "skips those types.\nKeep each picture's type: every picture keeps its own type.")
        self.refresh()
        self.currentIndexChanged.connect(lambda _: config.settings().setValue(FILE_TYPES_KEY, self.value()))

    def wheelEvent(self, e):
        e.ignore()  # it is a saved choice: scrolling past must not change it

    def value(self) -> str:
        return self.currentData()

    def refresh(self):
        self.setCurrentIndex(self.findData(stored_file_types()))


def confirm_replace(parent, dests: list[Path], captions: batch.Captions) -> bool:
    """Ask before anything in the output folder is replaced. False: don't save. When captions there have other
    text than the ones that would come, they can be kept, which is noted in `captions`."""
    pictures = sum(1 for d in dests if d.exists())
    if not captions.differ:
        return not pictures or QMessageBox.question(
            parent, "Replace files?",
            f"{pictures} file(s) with the same name already exist in that folder. Replace them?",
        ) == QMessageBox.Yes
    texts = f"{len(captions.differ)} caption file(s) with other text"
    what = f"{pictures} picture file(s) and {texts}" if pictures else texts
    box = QMessageBox(QMessageBox.Question, "Replace files?",
                      f"{what} are already in that folder.\nCaptions edited there would be lost by replacing them.",
                      parent=parent)
    both = box.addButton("Replace both", QMessageBox.YesRole)
    keep = box.addButton("Keep the captions there", QMessageBox.AcceptRole)
    cancel = box.addButton(QMessageBox.Cancel)
    box.setDefaultButton(keep)  # Enter never throws edited captions away
    box.setEscapeButton(cancel)
    box.exec()
    clicked = box.clickedButton()
    box.deleteLater()
    captions.keep_differing = clicked is keep
    return clicked is keep or clicked is both
