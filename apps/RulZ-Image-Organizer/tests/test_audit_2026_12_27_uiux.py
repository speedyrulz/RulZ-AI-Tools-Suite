"""The UI audit of 2026-12-27: Enter never carries out a destructive question, and the arrow beside Undo has a name."""
from __future__ import annotations

from types import SimpleNamespace

import pytest
from PySide6.QtCore import Qt, QTimer
from PySide6.QtGui import QAccessible
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QApplication, QPushButton

from rulz.ui import dialogs
from test_undo_gui import window  # noqa: F401 - the fixture


def answer(ask, *keys):
    """Run ``ask`` and press ``keys`` in the dialog it opens: (what had the focus at first, the answer)."""
    seen = []

    def press():
        dlg = QApplication.activeModalWidget()
        seen.append(dlg.focusWidget().text() if isinstance(dlg.focusWidget(), QPushButton) else None)
        for key in keys:
            if dlg.isVisible():
                QTest.keyClick(dlg.focusWidget() or dlg, key)
        if dlg.isVisible():
            dlg.reject()

    QTimer.singleShot(0, press)
    result = ask()
    return seen[0], result


@pytest.mark.parametrize("key", [Qt.Key_Return, Qt.Key_Enter])
def test_enter_answers_a_destructive_question_with_cancel(qapp, key):
    ask = lambda: dialogs.confirm(None, "Remove them for good?", "Gone.", ok_text="Remove them", danger=True)
    assert answer(ask, key) == ("Cancel", False)


def test_enter_never_replaces_the_library_with_a_backup(qapp):
    info = SimpleNamespace(date_text="1 May", photos=4, people=1, has_faces=True)
    assert answer(lambda: dialogs.confirm_restore(None, info), Qt.Key_Return) == ("Cancel", False)


def test_the_destructive_button_works_once_it_is_chosen(qapp):
    ask = lambda: dialogs.confirm(None, "Delete album?", "Gone.", ok_text="Delete", danger=True)
    assert answer(ask, Qt.Key_Tab, Qt.Key_Return) == ("Cancel", True)


def test_enter_still_answers_a_harmless_question_with_yes(qapp):
    ask = lambda: dialogs.confirm(None, "Merge?", "They become one.", ok_text="Merge")
    assert answer(ask, Qt.Key_Return)[1] is True


def test_the_arrow_beside_undo_has_a_name(window):  # noqa: F811
    spoken = QAccessible.queryAccessibleInterface(window.undo_menu_btn).text(QAccessible.Name)
    assert spoken == "Undo several steps"
