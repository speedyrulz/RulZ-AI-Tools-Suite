"""The UI audit of 2026-12-27: Tab leaves the variables table, and controls without text of their own have a name for
a screen reader. Offscreen Qt; no WSL, GPU or sockets."""
from __future__ import annotations

import pytest
from PySide6.QtCore import Qt
from PySide6.QtGui import QAccessible
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QApplication, QCheckBox, QLineEdit, QPushButton, QToolButton, QVBoxLayout, QWidget

from rulz_comfy_launcher.model import Profile
from rulz_comfy_launcher.ui import theme
from rulz_comfy_launcher.ui.widgets import EnvTable
from ui_support import close_window, make_window


@pytest.fixture(scope="module")
def qapp():
    app = QApplication.instance() or QApplication([])
    theme.apply_theme(app, theme.DARK)
    return app


def spoken(widget) -> str:
    return QAccessible.queryAccessibleInterface(widget).text(QAccessible.Text.Name)


@pytest.fixture
def env(qapp):
    page = QWidget()
    page.before, page.env, page.after = QLineEdit(), EnvTable(), QLineEdit()
    layout = QVBoxLayout(page)
    for widget in (page.before, page.env, page.after):
        layout.addWidget(widget)
    page.env.set_rows([["A", "1"], ["B", "2"]])
    page.show()
    page.activateWindow()
    qapp.processEvents()
    yield page
    page.close()
    page.deleteLater()


def test_tab_goes_through_the_variables_table_to_the_next_controls(qapp, env):
    env.before.setFocus()
    seen = []
    for _ in range(8):
        QTest.keyClick(qapp.focusWidget(), Qt.Key.Key_Tab)
        seen.append(qapp.focusWidget())
    assert seen[0] is env.env.table
    assert seen[1] is not env.env.table and isinstance(seen[1], QPushButton)
    assert env.after in seen


def test_the_arrow_keys_still_move_between_the_cells(qapp, env):
    table = env.env.table
    table.setFocus()
    table.setCurrentCell(0, 0)
    QTest.keyClick(table, Qt.Key.Key_Right)
    assert (table.currentRow(), table.currentColumn()) == (0, 1)
    QTest.keyClick(table, Qt.Key.Key_Down)
    assert (table.currentRow(), table.currentColumn()) == (1, 1)


def test_tab_from_a_name_being_typed_opens_its_value(qapp, env):
    table = env.env.table
    table.setFocus()
    table.setCurrentCell(0, 0)
    table.editItem(table.item(0, 0))
    editor = table.findChild(QLineEdit)
    QTest.keyClicks(editor, "NAME")
    QTest.keyClick(editor, Qt.Key.Key_Tab)
    qapp.processEvents()
    assert env.env.rows()[0] == ["NAME", "1"]
    assert (table.currentRow(), table.currentColumn()) == (0, 1)


def test_the_settings_fields_and_the_list_buttons_say_what_they_are(qapp, tmp_path, monkeypatch):
    window = make_window(tmp_path, monkeypatch, profiles=[Profile(name="First", port=8188),
                                                          Profile(name="Second", port=8189)])
    try:
        editor = window.editor
        names = {spoken(getattr(editor, field)): field for field in
                 ("backend", "name", "port", "distro", "listen", "comfy_dir", "user", "python")}
        assert names == {"Runs in": "backend", "Name": "name", "Port": "port", "WSL distro": "distro",
                         "Listen on": "listen", "ComfyUI folder": "comfy_dir", "Linux user": "user",
                         "Python": "python"}
        ticks = [spoken(box) for box in window.list.findChildren(QCheckBox)]
        assert sorted(ticks) == ["Start First with Start checked", "Start Second with Start checked"]
        arrows = {b.toolTip(): spoken(b) for b in window.findChildren(QToolButton) if b.toolTip().startswith("Move ")}
        assert arrows == {"Move up": "Move up", "Move down": "Move down"}
    finally:
        close_window(window)
