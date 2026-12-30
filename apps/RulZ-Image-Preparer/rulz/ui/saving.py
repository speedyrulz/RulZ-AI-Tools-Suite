"""What Save all and Auto crop share on screen: the File types box and the question before files are replaced."""
from __future__ import annotations

from pathlib import Path

from PySide6.QtWidgets import QComboBox, QMessageBox

from .. import batch, config
from .receive import plural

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
                        "skips those types.\nKeep each picture's type: every picture keeps its own type.\nWith either "
                        "choice, HEIC and AVIF pictures are saved as JPG, or as PNG when they have transparency.")
        self.refresh()
        self.currentIndexChanged.connect(lambda _: config.settings().setValue(FILE_TYPES_KEY, self.value()))

    def wheelEvent(self, e):
        e.ignore()  # it is a saved choice: scrolling past must not change it

    def value(self) -> str:
        return self.currentData()

    def refresh(self):
        self.setCurrentIndex(self.findData(stored_file_types()))


def hidden_too_text(total: int, hidden: int) -> str:
    """Said before Save all saves pictures that the Show filter hides."""
    if not hidden:
        return ""
    if total == 1:
        return "The filter hides the picture that is saved."
    return f"All {total} pictures are saved, also the {f'{hidden} ' if hidden > 1 else 'one '}the filter hides."


def confirm_replace(parent, dests: list[Path], captions: batch.Captions, note: str = "") -> bool:
    """Ask before anything in the output folder is replaced. False: don't save. When captions there have other
    text than the ones that would come, they can be kept, which is noted in `captions`. A `note` is said before the
    question, or asked about by itself when nothing is replaced."""
    pictures = sum(1 for d in dests if d.exists())
    if not captions.differ:
        if not pictures:
            them = "it" if len(dests) == 1 else "them"
            return not note or QMessageBox.question(parent, "Save all", f"{note} Save {them}?") == QMessageBox.Yes
        return QMessageBox.question(
            parent, "Replace files?", (f"{note}\n\n" if note else "")
            + ("1 file with the same name already exists in that folder. Replace it?" if pictures == 1 else
               f"{pictures} files with the same name already exist in that folder. Replace them?"),
            QMessageBox.Yes | QMessageBox.No, QMessageBox.No,  # Enter never replaces files
        ) == QMessageBox.Yes
    differ = len(captions.differ)
    texts = f"{plural(differ, 'caption file')} with other text"
    what = f"{plural(pictures, 'picture file')} and {texts}" if pictures else texts
    are = "is" if differ + pictures == 1 else "are"
    lost = ("A caption edited there would be lost by replacing it." if differ == 1 else
            "Captions edited there would be lost by replacing them.")
    box = QMessageBox(QMessageBox.Question, "Replace files?",
                      (f"{note}\n\n" if note else "")
                      + f"{what} {are} already in that folder.\n{lost}",
                      parent=parent)
    both = box.addButton("Replace both", QMessageBox.YesRole)
    # with pictures in the way, keeping the captions still replaces those: the button says so
    keep = box.addButton("Replace pictures, keep captions" if pictures else "Keep the captions there",
                         QMessageBox.AcceptRole)
    cancel = box.addButton(QMessageBox.Cancel)
    box.setDefaultButton(cancel if pictures else keep)  # Enter never replaces a picture or an edited caption
    box.setEscapeButton(cancel)
    box.exec()
    clicked = box.clickedButton()
    box.deleteLater()
    captions.keep_differing = clicked is keep
    return clicked is keep or clicked is both
