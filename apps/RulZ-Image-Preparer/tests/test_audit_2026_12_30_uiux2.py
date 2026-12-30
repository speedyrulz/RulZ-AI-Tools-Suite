"""The second UI audit of 2026-12-30: removing edited pictures and replacing pictures ask first, a screen reader has
names, the keyboard reaches what the mouse does, and text stays readable. Offscreen; settings go to a temporary file,
never the registry."""
import os
import tempfile
import unittest
from pathlib import Path
from unittest import mock

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
os.environ["RULZ_SEND_DIR"] = ""

import numpy as np
from PIL import Image
from PySide6.QtCore import QCoreApplication, QEvent, QSettings, Qt
from PySide6.QtGui import QAccessible, QColor, QImage, QPainter
from PySide6.QtTest import QTest
from PySide6.QtWidgets import (
    QApplication, QMessageBox, QProgressBar, QProgressDialog, QStyle, QStyleOptionViewItem,
)

from rulz import batch, config

_tmp = tempfile.TemporaryDirectory()
_settings = QSettings(str(Path(_tmp.name) / "settings.ini"), QSettings.IniFormat)
config.settings = lambda: _settings  # never the real registry

from rulz.ui import auto_crop, cards, compare_view, main_window, saving, theme  # noqa: E402
from rulz.ui.workers import ImageItem  # noqa: E402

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


def contrast(a: str, b: str) -> float:
    def lum(c):
        v = [x / 12.92 if x <= 0.04045 else ((x + 0.055) / 1.055) ** 2.4 for x in QColor(c).getRgbF()[:3]]
        return 0.2126 * v[0] + 0.7152 * v[1] + 0.0722 * v[2]

    hi, lo = sorted((lum(a), lum(b)), reverse=True)
    return (hi + 0.05) / (lo + 0.05)


class _Window(unittest.TestCase):
    def setUp(self):
        folder = Path(tempfile.mkdtemp(dir=_tmp.name))
        self.paths = []
        for name in ("one.png", "two.png", "three.png"):
            Image.fromarray(np.full((60, 80, 3), 90, np.uint8)).save(folder / name)
            self.paths.append(str(folder / name))
        self.win = main_window.MainWindow()
        self.win.resize(1320, 900)
        self.win.show()
        self.addCleanup(self.win.close)
        self.win.add_paths(self.paths)
        app.processEvents()

    def select(self, *rows):
        self.win.grid.clearSelection()
        for row in rows:
            self.win.grid.item(row).setSelected(True)


class Remove(_Window):
    def ask(self, answer):
        asked = []

        def question(_parent, title, text, buttons, default):
            asked.append((title, text, default))
            return answer

        p = mock.patch.object(QMessageBox, "question", staticmethod(question))
        p.start()
        self.addCleanup(p.stop)
        return asked

    def test_edited_picture_is_asked_about_and_kept(self):
        self.win.items[0].custom["color"] = 40
        asked = self.ask(QMessageBox.No)
        self.select(0, 1)
        QTest.keyClick(self.win.grid, Qt.Key_Delete)
        self.win._remove_selected()
        self.assertEqual(len(self.win.items), 3)
        title, text, default = asked[-1]
        self.assertEqual((title, default), ("Remove from list", QMessageBox.No))
        self.assertIn("Remove 2 pictures from the list?", text)
        self.assertIn("1 picture has painted areas, a crop box or its own values. These are lost.", text)

    def test_yes_removes(self):
        self.win.items[0].custom["color"] = 40
        self.ask(QMessageBox.Yes)
        self.select(0)
        self.win._remove_selected()
        self.assertEqual([it.path.name for it in self.win.items], ["two.png", "three.png"])

    def test_untouched_pictures_go_without_a_question(self):
        asked = self.ask(QMessageBox.No)
        self.select(0, 1)
        self.win._remove_selected()
        self.assertEqual((len(self.win.items), asked), (1, []))


class Replace(unittest.TestCase):
    def box(self, pictures: int, captions: int):
        """The box of confirm_replace for that many files already there: (text, buttons, default, escape)."""
        out = Path(tempfile.mkdtemp(dir=_tmp.name))
        dests = [out / f"p{i}.png" for i in range(max(pictures, captions, 1))]
        for d in dests[:pictures]:
            d.write_bytes(b"x")
        cap = batch.Captions()
        cap.differ = {d for d in dests[:captions]}
        seen = []

        def exec_(box):
            seen.append((box.text(), [b.text().lstrip("&") for b in box.buttons()],
                         box.defaultButton().text().lstrip("&"), box.escapeButton().text().lstrip("&")))
            return 0

        def question(_parent, _title, text, *a):
            seen.append((text, [], "", ""))
            return QMessageBox.No

        with mock.patch.object(QMessageBox, "exec", exec_), \
                mock.patch.object(QMessageBox, "question", staticmethod(question)):
            self.assertFalse(saving.confirm_replace(None, dests, cap))
        return seen[0]

    def test_enter_never_replaces_a_picture(self):
        text, buttons, default, escape = self.box(1, 1)
        self.assertEqual((default, escape), ("Cancel", "Cancel"))
        self.assertIn("Replace pictures, keep captions", buttons)
        self.assertIn("Replace both", buttons)

    def test_captions_alone_keep_is_still_the_default(self):
        _text, _buttons, default, _escape = self.box(0, 1)
        self.assertEqual(default, "Keep the captions there")

    def test_one_and_many(self):
        self.assertEqual(self.box(1, 0)[0], "1 file with the same name already exists in that folder. Replace it?")
        self.assertEqual(self.box(2, 0)[0], "2 files with the same name already exist in that folder. Replace them?")
        self.assertTrue(self.box(0, 1)[0].startswith("1 caption file with other text is already in that folder."))
        self.assertTrue(self.box(0, 2)[0].startswith("2 caption files with other text are already in that folder."))
        self.assertTrue(self.box(1, 1)[0].startswith(
            "1 picture file and 1 caption file with other text are already in that folder."))

    def test_the_caption_lines_have_real_plurals(self):
        cap = batch.Captions()
        cap.copied = cap.kept = cap.left = 1
        one = cap.summary()
        cap.copied = cap.kept = cap.left = 2
        two = cap.summary()
        self.assertNotIn("(s)", one + two)
        self.assertIn("Copied 1 caption file too.", one)
        self.assertIn("Copied 2 caption files too.", two)
        self.assertIn("1 picture had no caption of its own", one)
        self.assertIn("2 pictures had no caption of their own", two)


class Names(_Window):
    def test_cards_and_grid_have_names(self):
        self.assertEqual(spoken(self.win.grid), "Pictures")
        face = QAccessible.queryAccessibleInterface(self.win.grid)
        names = [face.child(i).text(QAccessible.Name) for i in range(face.childCount())]
        self.assertEqual(names, ["one.png", "two.png", "three.png"])

    def test_editor_and_auto_crop_have_names(self):
        self.assertEqual(spoken(self.win.editor.view), "Before and after")
        with mock.patch.object(auto_crop, "ensure_crop_ready", lambda *a: False):
            dlg = auto_crop.AutoCropDialog(list(self.win.items), dict.fromkeys(("color", "jpeg", "detail"), 0),
                                           "balanced")
        self.addCleanup(dlg.deleteLater)
        self.addCleanup(dlg.reject)
        self.assertEqual(spoken(dlg.prompt), "What to crop")
        self.assertEqual(spoken(dlg.strip), "Pictures")
        dlg.show()
        app.processEvents()
        self.assertIs(dlg.focusWidget(), dlg.prompt)


class CurrentCard(_Window):
    def drawn(self, state) -> QImage:
        image = QImage(cards.CARD_W, cards.CARD_H, QImage.Format_ARGB32)
        image.fill(QColor(theme.C["bg"]))
        option = QStyleOptionViewItem()
        option.rect = image.rect()
        option.state = state
        p = QPainter(image)
        self.win.grid.itemDelegate().paint(p, option, self.win.grid.model().index(0, 0))
        p.end()
        return image

    def test_the_current_card_that_is_not_selected_is_marked(self):
        self.assertNotEqual(self.drawn(QStyle.State_Enabled),
                            self.drawn(QStyle.State_Enabled | QStyle.State_HasFocus))


class Divider(_Window):
    def test_shift_arrows_move_it_and_arrows_still_change_picture(self):
        self.win._open(0)
        app.processEvents()
        editor, view = self.win.editor, self.win.editor.view
        editor._set_mode(compare_view.SLIDER, save=False)
        view.setFocus()
        QTest.keyClick(view, Qt.Key_Right, Qt.ShiftModifier)
        self.assertAlmostEqual(view._split, 0.55)
        QTest.keyClick(view, Qt.Key_Left, Qt.ShiftModifier)
        QTest.keyClick(view, Qt.Key_Left, Qt.ShiftModifier)
        self.assertAlmostEqual(view._split, 0.45)
        self.assertEqual(editor.item.path.name, "one.png")
        QTest.keyClick(view, Qt.Key_Right)
        self.assertEqual(editor.item.path.name, "two.png")

    def test_shift_arrows_move_it_from_the_slider_button_too(self):
        self.win._open(0)
        app.processEvents()
        editor, view = self.win.editor, self.win.editor.view
        button = editor.slider_btn
        button.click()
        button.setFocus()
        QTest.keyClick(button, Qt.Key_Right, Qt.ShiftModifier)
        self.assertAlmostEqual(view._split, 0.55)
        editor._set_mode(compare_view.SIDE, save=False)
        QTest.keyClick(button, Qt.Key_Right, Qt.ShiftModifier)
        self.assertAlmostEqual(view._split, 0.55)  # no divider to move
        self.assertEqual(editor.item.path.name, "one.png")


class Looks(unittest.TestCase):
    def tearDown(self):
        theme.apply(app)

    def test_white_on_the_primary_button_under_the_pointer(self):
        for dark in (True, False):
            theme.apply(app, dark)
            rule = app.styleSheet().split('QPushButton[primary="true"]:hover {')[1].split("}")[0]
            fill = rule.split("background:")[1].split(";")[0].strip()
            self.assertGreaterEqual(contrast("#ffffff", fill), 4.5, f"dark={dark}")

    def test_the_drop_down_arrow_is_the_theme_s_own(self):
        seen = set()
        for dark in (True, False):
            theme.apply(app, dark)
            sheet = app.styleSheet()
            self.assertIn("QComboBox::drop-down", sheet)
            path = sheet.split("QComboBox::down-arrow {")[1].split('url("')[1].split('"')[0]
            self.assertFalse(QImage(path).isNull())
            seen.add(path)
        self.assertEqual(len(seen), 2)  # a switch of theme must not show the other one's arrow


class Progress(_Window):
    def test_save_all_says_the_percentage_in_text_not_on_the_red_bar(self):
        class Saver(main_window.SaveAll):
            def start(self):
                pass

            def isRunning(self):
                return False

            def wait(self, *a):
                return True

        out = tempfile.mkdtemp(dir=_tmp.name)
        with mock.patch.object(main_window, "SaveAll", Saver), \
                mock.patch.object(main_window.QFileDialog, "getExistingDirectory", staticmethod(lambda *a, **k: out)):
            self.win._save_all()
        dlg = self.win.findChild(QProgressDialog)
        self.win._saver.progress.emit(2, "three.png")
        self.assertFalse(dlg.findChild(QProgressBar).isTextVisible())
        self.assertIn("Saving three.png… 66%", dlg.labelText())
        self.win._saver.progress.emit(3, "")
        self.assertNotIn("100%", dlg.labelText())  # 100 only when it is done, and then the window has gone
        self.win._closing = True  # no "Saved…" box
        self.win._saver.finished_all.emit(3, [])
        self.win._closing = False


if __name__ == "__main__":
    unittest.main()
