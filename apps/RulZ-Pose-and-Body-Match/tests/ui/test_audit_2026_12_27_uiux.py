"""The UI audit of 2026-12-27: Enter works in the dialogs, Tab leaves the lists of files that cannot be ranked, and the
person to match can be chosen with the keyboard. Offscreen, with the fake engine."""

from __future__ import annotations

import pytest
from PySide6.QtCore import QEvent, QPoint, Qt
from PySide6.QtGui import QAccessible, QContextMenuEvent
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QApplication, QMenu

from posematch.engine.fake import make_fake_image
from posematch.library.store import list_libraries
from posematch.ui.dialogs import ConfirmDialog, LibraryDialog, MessageDialog
from qtutil import pump
from test_ui_compare import env, load_images, make_window  # noqa: F401 - fixtures
from test_ui_flow import build, ready, search, windows  # noqa: F401 - fixtures

ENTER = (Qt.Key.Key_Return, Qt.Key.Key_Enter)


def spoken(widget) -> str:
    return QAccessible.queryAccessibleInterface(widget).text(QAccessible.Text.Name)


def shown(qapp, dialog):
    dialog.open()
    dialog.activateWindow()
    qapp.processEvents()
    return dialog


def outlined(view) -> bool:
    """Is the picture's edge drawn in one bright colour (the focus ring)?"""
    image = view.grab().toImage()
    colours = {image.pixelColor(1, y).name() for y in range(5, view.height() - 5, 7)}
    return len(colours) == 1 and image.pixelColor(1, 9).red() > 150


# -- Enter ----------------------------------------------------------------------------------------
@pytest.mark.parametrize("key", ENTER)
def test_enter_in_the_name_box_creates_the_library(qapp, tmp_path, key):
    folder = tmp_path / "refs"
    make_fake_image(folder / "a.png", 0)
    dialog = shown(qapp, LibraryDialog(tmp_path / "data"))
    saved = []
    dialog.library_saved.connect(saved.append)
    dialog.name_edit.setFocus()
    QTest.keyClick(dialog.name_edit, key)
    assert dialog.isVisible() and "name" in dialog.error_label.text() and not saved
    dialog.add_path(folder)
    QTest.keyClicks(dialog.name_edit, "Poses")
    QTest.keyClick(dialog.name_edit, key)
    assert saved == ["Poses"] and not dialog.isVisible()
    assert [lib.name for lib in list_libraries(tmp_path / "data")] == ["Poses"]


@pytest.mark.parametrize("key", ENTER)
def test_enter_presses_the_button_that_has_the_focus(qapp, key):
    message = shown(qapp, MessageDialog("Title", "Text"))
    message.ok_button.setFocus(Qt.FocusReason.TabFocusReason)
    modifier = Qt.KeyboardModifier.KeypadModifier if key == Qt.Key.Key_Enter else Qt.KeyboardModifier.NoModifier
    QTest.keyClick(message.ok_button, key, modifier)
    assert not message.isVisible()
    for name, confirmed in (("cancel_button", []), ("confirm_button", [True])):
        ask = shown(qapp, ConfirmDialog("Delete?", "Gone.", "Delete", danger=True))
        got = []
        ask.confirmed.connect(lambda got=got: got.append(True))
        button = getattr(ask, name)
        button.setFocus(Qt.FocusReason.TabFocusReason)
        QTest.keyClick(button, key)
        assert not ask.isVisible() and got == confirmed


def test_enter_alone_deletes_nothing(qapp):
    ask = shown(qapp, ConfirmDialog("Delete?", "Gone.", "Delete", danger=True))
    got = []
    ask.confirmed.connect(lambda: got.append(True))
    QTest.keyClick(ask.focusWidget() or ask, Qt.Key.Key_Return)
    assert not got
    ask.reject()


# -- the lists of files that cannot be ranked -----------------------------------------------------
def test_tab_leaves_the_list_of_files(qapp, tmp_path, ready):  # noqa: F811
    window = ready
    search(qapp, window, make_fake_image(tmp_path / "query.png", 30))
    table = window.results.group_table
    window.results._chips["no_person"].click()
    qapp.processEvents()
    assert table.isVisible() and table.rowCount() == 1
    window.activateWindow()
    qapp.processEvents()
    table.setFocus(Qt.FocusReason.TabFocusReason)
    assert table.hasFocus()
    QTest.keyClick(table, Qt.Key.Key_Tab)
    assert not table.hasFocus() and qapp.focusWidget() is not None


# -- the person to match --------------------------------------------------------------------------
def test_the_arrow_keys_choose_the_person_to_match(qapp, tmp_path, ready):  # noqa: F811
    window = ready
    view = window.input_panel.image_view
    search(qapp, window, make_fake_image(tmp_path / "one.png", 30))
    pump(qapp, view.hasImage, what="the preview")
    assert view.focusPolicy() == Qt.FocusPolicy.NoFocus  # nobody to choose
    search(qapp, window, make_fake_image(tmp_path / "two.png", 30, second_person=True))
    pump(qapp, lambda: window._analysis is not None and len(window._analysis.people) == 2 and view.hasImage(),
         what="two people")
    window.activateWindow()
    qapp.processEvents()
    window.input_panel.batch_button.setFocus(Qt.FocusReason.TabFocusReason)
    assert spoken(view) == "Input picture, person 1 of 2" and not outlined(view)
    QTest.keyClick(window.input_panel.batch_button, Qt.Key.Key_Tab)
    assert view.hasFocus() and outlined(view)
    QTest.keyClick(view, Qt.Key.Key_Left)  # the first one already
    assert window._person == 0
    QTest.keyClick(view, Qt.Key.Key_Right)
    assert window._person == 1 and view.selected() == 1 and spoken(view) == "Input picture, person 2 of 2"
    QTest.keyClick(view, Qt.Key.Key_Right)
    assert window._person == 1 and view.hasFocus()


def test_the_compare_view_works_with_the_keyboard(qapp, env, make_window):  # noqa: F811
    window = make_window()
    assert window.input_view.focusPolicy() == window.reference_view.focusPolicy() == Qt.FocusPolicy.NoFocus
    window.show_entry(env.ctx(env.entry("e_p90.png")))
    load_images(qapp, window)
    window.activateWindow()
    qapp.processEvents()
    seen = []
    for _ in range(4):
        QTest.keyClick(qapp.focusWidget() or window, Qt.Key.Key_Tab)
        seen.append(qapp.focusWidget())
    assert window.input_view in seen and window.reference_view in seen
    view = window.reference_view
    view.setFocus(Qt.FocusReason.TabFocusReason)
    first = window.reference_pick()
    QTest.keyClick(view, Qt.Key.Key_Right if first == 0 else Qt.Key.Key_Left)
    assert window.reference_pick() == 1 - first
    assert spoken(view) == f"Reference picture, person {2 - first} of 2"
    # the input's person is chosen in the main window: no key and no promise here
    window.input_view.setFocus(Qt.FocusReason.TabFocusReason)
    QTest.keyClick(window.input_view, Qt.Key.Key_Right)
    assert window.input_view.selected() == 0 and spoken(window.input_view) == "Input picture"


def test_compare_opens_again_with_nothing_outlined(qapp, env, make_window):  # noqa: F811
    window = make_window()
    window.show_entry(env.ctx(env.entry("e_p90.png")))
    load_images(qapp, window)
    window.show()
    window.activateWindow()
    qapp.processEvents()
    assert window.focusWidget() is window.side_scroll
    window.reference_view.setFocus(Qt.FocusReason.TabFocusReason)
    assert outlined(window.reference_view)
    window.close()
    window.show()
    window.activateWindow()
    qapp.processEvents()
    assert window.focusWidget() is window.side_scroll and not outlined(window.reference_view)


def test_the_menu_key_opens_the_pictures_menus(qapp, env, make_window):  # noqa: F811
    window = make_window()
    window.show_entry(env.ctx(env.entry("c_m60.png")))  # one person
    load_images(qapp, window)
    window.context_menu_requested.connect(lambda _entry, _flipped, menu: menu.addAction("Reference"))
    window.input_menu_requested.connect(lambda _path, _person, _size, menu: menu.addAction("Input"))
    for view, text in ((window.reference_view, "Reference"), (window.input_view, "Input")):
        assert view.focusPolicy() == Qt.FocusPolicy.TabFocus
        view.setFocus(Qt.FocusReason.TabFocusReason)
        centre = view.rect().center()
        qapp.sendEvent(view, QContextMenuEvent(QContextMenuEvent.Reason.Keyboard, centre, view.mapToGlobal(centre)))
        menu = QApplication.activePopupWidget()
        assert isinstance(menu, QMenu) and [a.text() for a in menu.actions()] == [text]
        menu.close()
        qapp.processEvents()
