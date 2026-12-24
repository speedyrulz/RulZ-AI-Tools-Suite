"""The mouse wheel must not change a value the user only scrolls past."""
from PySide6.QtCore import QEvent, QObject, Qt


class NoWheel(QObject):
    """The wheel over a number or list scrolls the page instead of changing the value: without the focus, or always."""

    def __init__(self, parent=None, always=False):
        super().__init__(parent)
        self.always = always

    def eventFilter(self, obj, ev):
        if ev.type() == QEvent.Wheel and (self.always or not obj.hasFocus()):
            ev.ignore()  # goes on to the scroll area
            return True
        return False


def guard_combo(combo):
    """For a list whose choice replaces text being typed: the wheel never picks another entry. It keeps the focus
    after a choice, so looking at the focus would not be enough."""
    combo.setFocusPolicy(Qt.StrongFocus)
    combo.installEventFilter(NoWheel(combo, always=True))
