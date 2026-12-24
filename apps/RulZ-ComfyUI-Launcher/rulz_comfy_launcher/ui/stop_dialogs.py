"""The questions before a server that is rendering is stopped, and the line that shows a waiting stop."""
from __future__ import annotations

from PySide6.QtCore import QEvent, Qt, Signal
from PySide6.QtWidgets import (QCheckBox, QDialog, QHBoxLayout, QLabel, QMessageBox, QPushButton, QScrollArea,
                               QSizePolicy, QWidget)

from . import theme
from .widgets import ElidedLabel, plain

NOW = "now"
LATER = "later"
CANCEL = "cancel"
RESCUE = "rescue"

LATER_TEXT = "When the queue is done"
RESCUE_TEXT = "Now, and queue the jobs again"
RUNNING_TEXT = "Also queue the running job again. It starts from the beginning."


NOTE_ROOM = 240        # points kept free below the box when it opens, for a note that gets longer
NOTE_LEAST = 60
EDGE = 12              # between the box and the end of the screen


class _WideBox(QMessageBox):
    """Qt limits the width of a message box, on a screen of about 1100 points (1920 pixels at 175 %) to less than
    four buttons need: they overlapped. It does so when it is shown and at each change of its content.

    It can have a note below its buttons whose text changes while it is open. Only the lower end of the box moves
    then: every button stays where it is. A note that is too long for the screen scrolls."""

    def __init__(self, *args):
        super().__init__(*args)
        self.note: QLabel | None = None
        self._area: QScrollArea | None = None
        self._width = 0                    # with a note: kept from the moment it is shown

    def add_note(self, text: str) -> None:
        """The last step before it is shown: Qt makes the layout again when anything else is added."""
        self.note = QLabel(text)
        self.note.setTextFormat(Qt.TextFormat.PlainText)
        self.note.setWordWrap(True)
        self.note.setContentsMargins(0, 6, 0, 0)
        self.note.setAlignment(Qt.AlignmentFlag.AlignTop | Qt.AlignmentFlag.AlignLeft)
        self._area = QScrollArea()
        self._area.setWidgetResizable(True)
        self._area.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self._area.setWidget(self.note)
        self._area.setFixedHeight(NOTE_LEAST)      # until it is fitted; always fixed, see ``_fit``
        self._area.viewport().setAutoFillBackground(False)
        self.note.setAutoFillBackground(False)
        grid = self.layout()
        grid.addWidget(self._area, grid.rowCount(), 0, 1, grid.columnCount())

    def set_note(self, text: str) -> None:
        self.note.setText(text)
        self._fit()

    def event(self, event) -> bool:
        if self._width and event.type() == QEvent.Type.LayoutRequest:
            result = QDialog.event(self, event)      # not QMessageBox's own: it would choose a new width
            self._fit()
            return result
        result = super().event(event)
        if event.type() in (QEvent.Type.LayoutRequest, QEvent.Type.ShowToParent, QEvent.Type.Show):
            self.keep_width()
        return result

    def keep_width(self) -> None:
        if not self.isVisible() or self._width:
            return
        layout, screen = self.layout(), self.screen().availableGeometry()
        need = min(layout.totalMinimumSize().width(), screen.width())
        if self.note is not None:
            self._width = max(self.width(), need)
            self._fit()
            top = screen.bottom() - EDGE - NOTE_ROOM - self.height()
            if self.y() > top:
                self.move(self.x(), max(top, screen.top() + EDGE))
                self._fit()
        elif self.width() < need:
            self.setFixedSize(need, layout.totalHeightForWidth(need) if layout.hasHeightForWidth() else self.height())

    def _fit(self) -> None:
        """The height that the note needs, as far as the screen has room below the buttons."""
        if not self._width:
            return
        layout = self.layout()
        margins = layout.contentsMargins()
        need = self.note.heightForWidth(self._width - margins.left() - margins.right())
        # Its height is set once, to the final value: each change asks for another fit, and one that changes nothing
        # ends that.
        rest = self._height() - self._area.minimumHeight()
        room = self.screen().availableGeometry().bottom() - EDGE - self.geometry().top() - rest
        self._area.setFixedHeight(min(need, max(room, NOTE_LEAST)))
        self.setFixedSize(self._width, self._height())

    def _height(self) -> int:
        layout = self.layout()
        return (layout.totalHeightForWidth(self._width) if layout.hasHeightForWidth()
                else layout.totalMinimumSize().height())


def ask_when(parent, title: str, text: str, details: str, now_text: str, can_wait: bool = True,
             offer=None) -> str:
    """Now, when the queue is done, or not at all. The safe answer is the default and the one red button.
    ``can_wait`` False: only now or not at all. ``offer`` (queue_rescue.Offer), before a restart: now, with the
    jobs queued again. The box opens at once; that button can be used when the offer has looked at the queue."""
    box = _WideBox(QMessageBox.Icon.Question, title, text, QMessageBox.StandardButton.NoButton, parent)
    box.setTextFormat(Qt.TextFormat.PlainText)   # a configuration's name is never read as HTML
    box.setInformativeText(details)
    now = box.addButton(now_text, QMessageBox.ButtonRole.DestructiveRole)
    theme.set_role(now, primary=False, danger=True)
    later = None
    if can_wait:
        later = box.addButton(LATER_TEXT, QMessageBox.ButtonRole.AcceptRole)
        theme.set_role(later, primary=True)
    rescue = running = None
    if offer is not None:
        rescue = box.addButton(RESCUE_TEXT, QMessageBox.ButtonRole.ActionRole)
        running = QCheckBox(RUNNING_TEXT)
        box.setCheckBox(running)
    cancel = box.addButton(QMessageBox.StandardButton.Cancel)
    if offer is not None:
        def show() -> None:
            # The buttons and the tick box are there from the start, and the text that changes is below them:
            # nothing moves or appears under the mouse when the look ends.
            box.set_note(offer.text())
            rescue.setEnabled(offer.can_offer)
            running.setEnabled(offer.can_save_running)

        box.add_note("")
        show()
        offer.changed.connect(show)
        offer.begin()
    box.setDefaultButton(later if later is not None else cancel)
    box.setEscapeButton(cancel)
    box.exec()
    clicked = box.clickedButton()
    if offer is not None:
        offer.changed.disconnect(show)
        offer.with_running = running.isChecked()
    box.deleteLater()   # a child of the window: it would stay until the launcher closes
    if rescue is not None and clicked is rescue:
        return RESCUE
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

    def set_cancel_tip(self, tip: str = "", enabled: bool = True) -> None:
        self.cancel.setToolTip(tip or "Do not wait for the queue any more. The server keeps running.")
        self.cancel.setEnabled(enabled)

    def set_pending(self, text: str, tip: str = "") -> bool:
        """Show ``text`` ("" hides the line). True when the line appeared or went."""
        changed = bool(text) == self.isHidden()
        self._label.setText(text)
        self._label.setToolTip(plain(tip or text))
        self.setVisible(bool(text))
        return changed

    def retheme(self) -> None:
        self._icon.setPixmap(theme.lucide_pixmap("loader-circle", theme.C["warn"], 14))
