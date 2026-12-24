"""The questions before a server that is rendering is stopped, and the line that shows a waiting stop."""
from __future__ import annotations

from PySide6.QtCore import Qt, Signal
from PySide6.QtWidgets import QHBoxLayout, QLabel, QMessageBox, QPushButton, QSizePolicy, QWidget

from . import theme
from .widgets import ElidedLabel, plain

NOW = "now"
LATER = "later"
CANCEL = "cancel"

LATER_TEXT = "When the queue is done"


def ask_when(parent, title: str, text: str, details: str, now_text: str, can_wait: bool = True) -> str:
    """Now, when the queue is done, or not at all. The safe answer is the default and the one red button.
    ``can_wait`` False: only now or not at all."""
    box = QMessageBox(QMessageBox.Icon.Question, title, text, QMessageBox.StandardButton.NoButton, parent)
    box.setTextFormat(Qt.TextFormat.PlainText)   # a configuration's name is never read as HTML
    box.setInformativeText(details)
    now = box.addButton(now_text, QMessageBox.ButtonRole.DestructiveRole)
    theme.set_role(now, primary=False, danger=True)
    later = None
    if can_wait:
        later = box.addButton(LATER_TEXT, QMessageBox.ButtonRole.AcceptRole)
        theme.set_role(later, primary=True)
    cancel = box.addButton(QMessageBox.StandardButton.Cancel)
    box.setDefaultButton(later if later is not None else cancel)
    box.setEscapeButton(cancel)
    box.exec()
    clicked = box.clickedButton()
    box.deleteLater()   # a child of the window: it would stay until the launcher closes
    return NOW if clicked is now else LATER if later is not None and clicked is later else CANCEL


def name_list(names: list[str]) -> str:
    quoted = [f"'{name}'" for name in names]
    return quoted[0] if len(quoted) == 1 else f"{', '.join(quoted[:-1])} and {quoted[-1]}"


def stop_all_details(rendering: list[str], stopping: list[str], waiting: list[str], silent: list[str]) -> str:
    """Which servers do what. ``rendering`` has the reason with each name; the others are names."""
    lines = ["Rendering:\n" + "\n".join(f"  {entry}" for entry in rendering)]
    if silent:
        lines.append("A server that does not answer may be busy loading a model.")
    if stopping:
        lines.append(f"Not rendering, stops now either way: {name_list(stopping)}.")
    if waiting:
        lines.append(f"Not started yet, will not start: {name_list(waiting)}.")
    lines.append("Stopping a server now ends its running job and drops the jobs that wait.")
    return "\n\n".join(lines)


def switch_details(target: str, rendering: list[str], idle: list[str], waiting: list[str], silent: bool) -> str:
    """For the question before a switch. ``rendering`` has the reason with each name; the others are names."""
    lines = ["Rendering:\n" + "\n".join(f"  {entry}" for entry in rendering)]
    if silent:
        lines.append("A server that does not answer may be busy loading a model.")
    if idle:
        lines.append(f"Not rendering, will be stopped too: {name_list(idle)}.")
    if waiting:
        lines.append(f"Not started yet, will not start: {name_list(waiting)}.")
    lines.append("Stopping a server now ends its running job and drops the jobs that wait. When the queue is "
                 f"done, each rendering server stops after its own queue. '{target}' starts once all have "
                 "stopped, with its settings as they are now.")
    return "\n\n".join(lines)


def closing_details(lost: list[str], kept: list[str], dropped: list[tuple[str, str]]) -> str:
    """For the question when the launcher closes. ``lost``: rendering, and they end with the launcher.
    ``kept``: rendering, but they keep running after a plain Exit. ``dropped``: (name, "stop" or "restart")
    of servers that keep running and had something waiting for their queue."""
    lines = []
    if lost:
        lines.append(f"{name_list(lost)} {'are' if len(lost) > 1 else 'is'} rendering and would lose "
                     f"{'their jobs' if len(lost) > 1 else 'its job'}.")
    if kept:
        many = len(kept) > 1
        lines.append(f"{name_list(kept)} {'are' if many else 'is'} rendering{' too' if lost else ''}. Exit leaves "
                     f"{'them' if many else 'it'} running; Stop all and exit ends "
                     f"{'their jobs' if many else 'its job'}.")
    for name, kind in dropped:
        lines.append(f"'{name}' was going to {kind} when its queue is done. That needs the launcher.")
    return "\n\n".join(lines)


class PendingLine(QWidget):
    """An icon, "Stops when the queue is done", and Cancel. Hidden while nothing waits."""
    cancel_clicked = Signal()

    def __init__(self, parent=None):
        super().__init__(parent)
        layout = QHBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(6)
        self._icon = QLabel()
        self._icon.setFixedSize(14, 14)
        self._label = ElidedLabel()
        self._label.setObjectName("notice")
        self.cancel = QPushButton("Cancel")
        self.cancel.setProperty("controlSize", "sm")
        self.cancel.setToolTip("Do not wait for the queue any more. The server keeps running.")
        self.cancel.clicked.connect(self.cancel_clicked)
        layout.addWidget(self._icon)
        layout.addWidget(self._label)
        layout.addWidget(self.cancel)
        layout.addStretch(1)
        self.setSizePolicy(QSizePolicy.Policy.Preferred, QSizePolicy.Policy.Fixed)
        self.retheme()
        self.setVisible(False)

    def text(self) -> str:
        return self._label.text()

    def set_cancel_tip(self, tip: str = "") -> None:
        self.cancel.setToolTip(tip or "Do not wait for the queue any more. The server keeps running.")

    def set_pending(self, text: str, tip: str = "") -> bool:
        """Show ``text`` ("" hides the line). True when the line appeared or went."""
        changed = bool(text) == self.isHidden()
        self._label.setText(text)
        self._label.setToolTip(plain(tip or text))
        self.setVisible(bool(text))
        return changed

    def retheme(self) -> None:
        self._icon.setPixmap(theme.lucide_pixmap("loader-circle", theme.C["warn"], 14))
