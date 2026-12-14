"""A short message at the bottom of the window that goes away by itself, with an optional Undo button."""
from __future__ import annotations

from PySide6.QtCore import Qt, QTimer, Signal
from PySide6.QtGui import QFontMetrics
from PySide6.QtWidgets import QFrame, QHBoxLayout, QLabel, QPushButton

from . import theme

TOAST_MS = 6000
_PAST = {
    "add": "Added", "change": "Changed", "confirm": "Confirmed", "create": "Created", "delete": "Deleted",
    "hide": "Hid", "mark": "Marked", "merge": "Merged", "move": "Moved", "name": "Named", "remove": "Removed",
    "rename": "Renamed", "say": "Said", "tag": "Tagged", "take": "Took", "unhide": "Unhid", "ungroup": "Ungrouped",
}


def past_tense(label: str) -> str:
    """ "Merge 3 people into Mom" -> "Merged 3 people into Mom" (labels start with what was done)."""
    first, _, rest = label.partition(" ")
    done = _PAST.get(first.lower())
    return f"{done} {rest}".rstrip() if done else label


class Toast(QFrame):
    """Floats over the bottom of its parent; not a window, so it never takes the keyboard focus."""

    undo_clicked = Signal()

    def __init__(self, parent):
        super().__init__(parent)
        self.setObjectName("Toast")
        self.setAttribute(Qt.WA_StyledBackground, True)
        theme.set_style(self, "#Toast { background: %(card)s; border: 1px solid %(border_strong)s; "
                              "border-radius: 10px; } #Toast QLabel { color: %(text)s; background: transparent; }")
        lay = QHBoxLayout(self)
        lay.setContentsMargins(16, 8, 8, 8)
        lay.setSpacing(10)
        self.text = QLabel()
        self.text.setTextFormat(Qt.PlainText)
        lay.addWidget(self.text)
        self.undo_btn = QPushButton("Undo (Ctrl+Z)")
        self.undo_btn.setObjectName("ToastUndo")
        self.undo_btn.setCursor(Qt.PointingHandCursor)
        self.undo_btn.setFocusPolicy(Qt.NoFocus)
        theme.set_style(self.undo_btn, "#ToastUndo { color: %(accent_text)s; background: transparent; border: none; "
                                       "font-weight: 600; padding: 4px 8px; border-radius: 6px; } "
                                       "#ToastUndo:hover { background: %(hover)s; }")
        self.undo_btn.clicked.connect(self._undo)
        lay.addWidget(self.undo_btn)
        self._timer = QTimer(self, singleShot=True, interval=TOAST_MS)
        self._timer.timeout.connect(self.hide)
        self.hide()

    def show_message(self, text: str, undo: bool = False) -> None:
        width = max(200, self.parentWidget().width() // 2)
        self.text.setText(QFontMetrics(self.text.font()).elidedText(text, Qt.ElideRight, width))
        self.text.setToolTip(text)
        self.undo_btn.setVisible(undo)
        self.adjustSize()
        self.place()
        self.show()
        self.raise_()
        self._timer.start()

    def place(self) -> None:
        p = self.parentWidget()
        left = getattr(p, "toast_left", lambda: 0)()
        x = left + max(0, (p.width() - left - self.width()) // 2)
        self.move(x, p.height() - self.height() - 24)

    def _undo(self):
        self.hide()
        self.undo_clicked.emit()
