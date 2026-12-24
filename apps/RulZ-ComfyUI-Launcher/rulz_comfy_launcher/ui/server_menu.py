"""The commands for one configuration as a menu: on a row of the list, and in the tray menu.

Each entry runs the very code of the buttons (with their questions) and is enabled by the same rules. A menu
acts on the configuration it was opened for, not on the selected one, and leaves the ticks alone.
"""
from __future__ import annotations

from PySide6.QtCore import QEvent, QObject, Qt
from PySide6.QtGui import QAction, QContextMenuEvent
from PySide6.QtWidgets import QMenu

from ..instance import State

NAME_WIDTH = 320    # pixels of a configuration's name in the tray menu before it is shortened


def _escaped(text: str) -> str:
    return text.replace("&", "&&")   # in a menu a single & marks a shortcut letter and is not shown


def fill(menu: QMenu, window, profile_id: str) -> None:
    """Add Start, Stop, Restart, Open in browser and Switch to this server."""
    profile = window.store.find(profile_id)
    if profile is None:
        return
    menu.setToolTipsVisible(True)
    state = window.manager.state(profile_id)
    idle = state in (State.STOPPED, State.FAILED)
    external = window._display_state(profile)[2]

    def add(text: str, enabled: bool, run, why: str = "") -> QAction:
        action = QAction(text, menu)
        action.setEnabled(enabled)
        if why:
            action.setToolTip(why)
            action.setStatusTip(why)

        def triggered(_checked=False):
            current = window.store.find(profile_id)
            if current is not None:   # it may have been deleted while the menu was open
                run(current)

        action.triggered.connect(triggered)
        menu.addAction(action)
        return action

    add("Start", idle and not external, lambda p: window._start_profiles([p]))
    add("Force stop" if state == State.STOPPING else "Stop", not idle, lambda p: window._on_row_stop(p.id))
    add("Restart", state in (State.STARTING, State.RUNNING), window._restart_profile)
    add("Open in browser", state == State.RUNNING or external, window._open_profile)
    why = window.switch.refusal(profile)
    add("Switch to this server", not why, window.switch.switch_to, why)


class RowMenu(QObject):
    """The menu of a list row: right click, the menu key and Shift+F10."""

    def __init__(self, window, view):
        super().__init__(view)
        self._window, self._view = window, view
        self.menu: QMenu | None = None
        view.installEventFilter(self)
        view.viewport().installEventFilter(self)

    def eventFilter(self, watched, event) -> bool:
        if event.type() == QEvent.Type.ContextMenu:
            if event.reason() == QContextMenuEvent.Reason.Keyboard:
                self._open(self._view.currentItem(), None)
            else:
                self._open(self._view.itemAt(self._view.viewport().mapFromGlobal(event.globalPos())),
                           event.globalPos())
            return True
        if (event.type() == QEvent.Type.KeyPress and event.key() == Qt.Key.Key_F10
                and event.modifiers() == Qt.KeyboardModifier.ShiftModifier):
            self._open(self._view.currentItem(), None)
            return True
        return False

    def _open(self, item, position) -> None:
        if item is None or (self.menu is not None and self.menu.isVisible()):
            return
        if self.menu is not None:
            self.menu.deleteLater()
        self.menu = QMenu(self._window)
        fill(self.menu, self._window, item.data(Qt.ItemDataRole.UserRole))
        if position is None:
            position = self._view.viewport().mapToGlobal(self._view.visualItemRect(item).center())
        self.menu.popup(position)


def add_to_tray(menu: QMenu, window, before: QAction) -> None:
    """One submenu for each configuration, and a switch that waits, above ``before``. Built each time the tray
    menu opens."""
    added: list = []
    menu.setStyleSheet("QMenu { menu-scrollable: 1; }")   # many configurations: scroll, not columns

    def build() -> None:
        for thing in added:
            menu.removeAction(thing.menuAction() if isinstance(thing, QMenu) else thing)
            thing.deleteLater()
        added.clear()
        menu.setToolTipsVisible(True)

        def put(action: QAction) -> None:
            menu.insertAction(before, action)
            added.append(action)

        def line() -> None:
            added.append(menu.insertSeparator(before))

        status = window.switch.status()
        if status is not None:
            text = f"{status.text} (switch to {status.target_name})"
            waiting = QAction(_escaped(menu.fontMetrics().elidedText(text, Qt.TextElideMode.ElideMiddle,
                                                                     NAME_WIDTH * 2)), menu)
            waiting.setEnabled(False)
            put(waiting)
            cancel = QAction("Cancel switch", menu)
            cancel.triggered.connect(lambda _checked=False: window.switch.cancel_by_user())
            put(cancel)
            line()
        for profile in window.store.profiles:
            name = profile.name or "(no name)"
            short = menu.fontMetrics().elidedText(name, Qt.TextElideMode.ElideMiddle, NAME_WIDTH)
            sub = QMenu(_escaped(short), menu)
            sub.menuAction().setToolTip(name)
            fill(sub, window, profile.id)
            menu.insertMenu(before, sub)
            added.append(sub)
        line()

    menu.aboutToShow.connect(build)
