"""The UI audit of 2026-12-27: Enter never clears the list or replaces files, the switches in the editor work with the
arrow keys, and controls without text of their own have a name for a screen reader. Offscreen; settings go to a
temporary file, never the registry."""
import os
import tempfile
import unittest
from pathlib import Path
from unittest import mock

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
os.environ["RULZ_SEND_DIR"] = ""

import numpy as np
from PIL import Image
from PySide6.QtCore import QCoreApplication, QEvent, QSettings, Qt, QTimer
from PySide6.QtGui import QAccessible
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QApplication, QMessageBox

from rulz import batch, config
from rulz.ui.controls import BALANCED, BEST

_tmp = tempfile.TemporaryDirectory()
_settings = QSettings(str(Path(_tmp.name) / "settings.ini"), QSettings.IniFormat)
config.settings = lambda: _settings  # never the real registry

from rulz.ui import main_window, saving, theme  # noqa: E402

app = QApplication.instance() or QApplication([])
theme.apply(app)


def tearDownModule():
    import shiboken6

    for w in QApplication.topLevelWidgets():
        if shiboken6.isValid(w):
            shiboken6.delete(w)
    QCoreApplication.sendPostedEvents(None, QEvent.DeferredDelete)


def spoken(widget):
    return QAccessible.queryAccessibleInterface(widget).text(QAccessible.Name)


def press(key):
    """Press a key in the message box that opens next; what it answers on is in the list returned."""
    focus = []

    def now():
        box = QApplication.activeModalWidget()
        focus.append(box.standardButton(box.focusWidget()))
        QTest.keyClick(box.focusWidget() or box, key)

    QTimer.singleShot(0, now)
    return focus


class Window(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.dir = Path(tmp.name)
        for name in ("a.png", "b.png"):
            Image.fromarray(np.full((40, 60, 3), 90, np.uint8)).save(self.dir / name)
        self.win = main_window.MainWindow()
        self.addCleanup(self.win.close)
        self.win.show()
        self.win.activateWindow()
        self.win.add_paths([str(self.dir / "a.png"), str(self.dir / "b.png")])
        for _ in range(200):
            app.processEvents()
            if len(self.win.items) == 2:
                break
            QTest.qWait(10)
        self.assertEqual(len(self.win.items), 2)

    def test_enter_keeps_the_list(self):
        for key in (Qt.Key_Return, Qt.Key_Enter):
            focus = press(key)
            self.win._clear()
            self.assertEqual((focus, len(self.win.items)), ([QMessageBox.No], 2))
        press(Qt.Key_Y)
        self.win._clear()
        self.assertEqual(self.win.items, [])

    def test_enter_replaces_no_file(self):
        captions = batch.Captions()
        dests = [self.dir / "a.png"]
        focus = press(Qt.Key_Return)
        self.assertFalse(saving.confirm_replace(self.win, dests, captions))
        self.assertEqual(focus, [QMessageBox.No])
        press(Qt.Key_Y)
        self.assertTrue(saving.confirm_replace(self.win, dests, captions))

    def test_controls_without_text_have_a_name(self):
        ed = self.win.editor
        for rows in (self.win.global_rows, ed.rows, ed.shadow_rows):
            for row in rows.values():
                self.assertEqual((spoken(row.slider), spoken(row.value)), (row.label.text(),) * 2)
                if row.reset_btn is not None:
                    self.assertEqual(spoken(row.reset_btn), f"Use the global value for {row.label.text()} again")
        self.assertEqual([spoken(w) for w in (ed.prev_btn, ed.next_btn, ed.brush)],
                         ["Previous image", "Next image", "Brush size"])

    def editor(self):
        self.win._open(0)
        ed, moved = self.win.editor, []
        ed.navigate.disconnect()
        ed.navigate.connect(moved.append)
        app.processEvents()
        return ed, moved

    def test_the_arrow_keys_choose_the_jpeg_mode(self):
        ed, moved = self.editor()
        switch, asked = ed.mode_switch, []
        ed.modeRequested.disconnect()
        ed.modeRequested.connect(asked.append)
        switch.balanced.setFocus(Qt.TabFocusReason)
        QTest.keyClick(switch.balanced, Qt.Key_Right)
        # refused so far: the switch, and the keyboard with it, stay on Balanced
        self.assertEqual((asked, moved), ([BEST], []))
        self.assertTrue(switch.balanced.isChecked() and switch.balanced.hasFocus())
        ed.modeRequested.connect(switch.set_mode)
        QTest.keyClick(switch.balanced, Qt.Key_Right)
        self.assertTrue(switch.best.isChecked() and switch.best.hasFocus())
        QTest.keyClick(switch.best, Qt.Key_Right)  # the last one: nothing, and no other picture
        QTest.keyClick(switch.best, Qt.Key_Left)
        self.assertEqual((asked, moved), ([BEST, BEST, BALANCED], []))
        self.assertTrue(switch.balanced.hasFocus())

    def test_the_arrow_keys_choose_the_view(self):
        ed, moved = self.editor()
        ed._set_mode("side", save=False)
        ed.side_btn.setFocus(Qt.TabFocusReason)
        QTest.keyClick(ed.side_btn, Qt.Key_Right)
        self.assertEqual((ed.view.mode, moved), ("slider", []))
        self.assertTrue(ed.slider_btn.hasFocus())

    def test_the_arrow_keys_open_the_next_picture_elsewhere(self):
        ed, moved = self.editor()
        ed._set_mode("side", save=False)
        QTest.mouseClick(ed.slider_btn, Qt.LeftButton)  # a click leaves the keyboard with the picture
        self.assertEqual(ed.view.mode, "slider")
        QTest.keyClick(app.focusWidget(), Qt.Key_Right)
        self.assertEqual(moved, [1])
        for button in (ed.paint_btn, ed.kind_btns["shadow"], ed.next_btn):  # Tab stops of their own
            button.setFocus(Qt.TabFocusReason)
            QTest.keyClick(button, Qt.Key_Right)
        self.assertEqual(moved, [1] * 4)


if __name__ == "__main__":
    unittest.main()
