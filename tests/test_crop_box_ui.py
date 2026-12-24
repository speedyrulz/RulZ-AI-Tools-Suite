"""The crop box set by hand, in the window: the mouse and the keys on Auto crop's picture (rulz/ui/crop_view.py), that
screen without the AI, and what the rest of the app does with such a box. Offscreen; settings and data folder are
temporary ones, and SAM is never there."""
import json
import os
import subprocess
import sys
import tempfile
import threading
import time
import unittest
from pathlib import Path
from unittest import mock

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
os.environ["RULZ_SEND_DIR"] = ""  # Send to looks nowhere: never the real %APPDATA%\RulZ AI Tools Suite folder
os.environ["RULZ_EVENTS_DIR"] = ""
_tmp = tempfile.TemporaryDirectory()
os.environ["LOCALAPPDATA"] = str(Path(_tmp.name) / "local")  # never the real data folder
os.environ.pop("RULZ_BACKGROUND", None)  # an agent's shell sets it, and it turns the remembered list off
os.environ.pop("RULZ_SESSION", None)

import cv2  # noqa: E402
import numpy as np  # noqa: E402
from PySide6.QtCore import QEvent, QPointF, QSettings, Qt  # noqa: E402
from PySide6.QtGui import QFont, QMouseEvent, QPixmap  # noqa: E402
from PySide6.QtTest import QTest  # noqa: E402
from PySide6.QtWidgets import QApplication, QFileDialog, QMessageBox  # noqa: E402

from rulz import ai_mask, config, session  # noqa: E402

_settings = QSettings(str(Path(_tmp.name) / "settings.ini"), QSettings.IniFormat)
config.settings = lambda: _settings  # never the real registry

from rulz.handbox import HandBox, snapped  # noqa: E402
from rulz.shadows import ShadowEdit, Stroke  # noqa: E402
from rulz.ui import auto_crop, theme  # noqa: E402
from rulz.ui.crop_view import MaskPreview  # noqa: E402
from rulz.ui.main_window import MainWindow  # noqa: E402
from rulz.ui.showing import OWN  # noqa: E402
from rulz.ui.workers import CHANGED, CHECKING, ImageItem  # noqa: E402

app = QApplication.instance() or QApplication([])
theme.apply(app)
G = {"color": 0, "jpeg": 0, "detail": 0}
H, W = 1200, 1600  # of the pictures here


def tearDownModule():
    """Free every window while the QApplication is still there (see test_ui.tearDownModule)."""
    import shiboken6
    from PySide6.QtCore import QCoreApplication

    for w in QApplication.topLevelWidgets():
        if shiboken6.isValid(w):
            shiboken6.delete(w)
    QCoreApplication.sendPostedEvents(None, QEvent.DeferredDelete)


def _wait(cond, timeout=20.0):
    end = time.time() + timeout
    while not cond():
        if time.time() > end:
            raise TimeoutError
        app.processEvents()
        time.sleep(0.005)


def _mouse(view, kind, pos, buttons=Qt.LeftButton, button=Qt.LeftButton):
    button = Qt.NoButton if kind == QEvent.MouseMove else button
    app.sendEvent(view, QMouseEvent(kind, pos, view.mapToGlobal(pos), button, buttons, Qt.NoModifier))


def _screen(view, x, y) -> QPointF:
    """Where a pixel of the full picture is on the screen."""
    t, (h, w) = view.target(), view._full
    return QPointF(t.left() + x * t.width() / w, t.top() + y * t.height() / h)


def _drag(view, start, end, release=True):
    """Drag from one place to another, both in pixels of the full picture."""
    a, b = _screen(view, *start), _screen(view, *end)
    _mouse(view, QEvent.MouseButtonPress, a)
    _mouse(view, QEvent.MouseMove, (a + b) / 2)
    _mouse(view, QEvent.MouseMove, b)
    if release:
        _mouse(view, QEvent.MouseButtonRelease, b, Qt.NoButton)


class ViewTests(unittest.TestCase):
    """The picture alone. It is shown as a copy of a quarter of its size."""

    BOX = (400, 300, 800, 700)

    def setUp(self):
        self.view = MaskPreview()
        self.view.resize(600, 500)
        self.changes = []
        self.view.changed.connect(lambda *a: self.changes.append(a))
        self.pix = QPixmap(W // 4, H // 4)
        self.show(self.BOX)

    def show(self, box, size=(H, W), **more):
        self.view.show_picture(self.pix, None, box, "", size, **{"editable": True, **more})

    def near(self, box, want, off=2):  # a screen pixel is about 2.8 of the picture's
        self.assertTrue(all(abs(a - b) <= off for a, b in zip(box, want)), (box, want))

    def test_every_side_corner_and_the_middle(self):
        for start, end, want in (((800, 500), (900, 550), (400, 300, 900, 700)),
                                 ((400, 500), (300, 500), (300, 300, 800, 700)),
                                 ((600, 300), (600, 200), (400, 200, 800, 700)),
                                 ((600, 700), (700, 900), (400, 300, 800, 900)),
                                 ((400, 300), (500, 350), (500, 350, 800, 700)),
                                 ((800, 700), (1000, 800), (400, 300, 1000, 800)),
                                 ((600, 500), (700, 400), (500, 200, 900, 600))):
            with self.subTest(start=start):
                _drag(self.view, start, end)
                (box, whole, again), = self.changes
                self.near(box, want)
                self.assertEqual((whole, again), ("", False))
                self.changes.clear()

    def test_at_any_size_of_the_view(self):
        for size in ((360, 300), (1500, 500), (700, 1400)):
            self.view.resize(*size)
            _drag(self.view, (800, 700), (1100, 900))
            per_pixel = W / self.view.target().width()
            self.near(self.changes.pop()[0], (400, 300, 1100, 900), off=per_pixel)
            _drag(self.view, (1500, 1100), (1000, 100))  # drawn from outside the box
            self.near(self.changes.pop()[0], (1000, 100, 1500, 1100), off=per_pixel)

    def test_it_never_leaves_the_picture(self):
        _drag(self.view, (600, 500), (5000, -5000))
        self.assertEqual(self.changes.pop()[0], (W - 400, 0, W, 400))
        _drag(self.view, (800, 700), (9000, 9000))
        self.assertEqual(self.changes.pop()[0], (400, 300, W, H))
        self.show(None)
        t = self.view.target()
        a, b = t.topLeft() - QPointF(6, 6), t.bottomRight() + QPointF(200, 200)  # begun just outside the picture
        for kind, at in ((QEvent.MouseButtonPress, a), (QEvent.MouseMove, b), (QEvent.MouseButtonRelease, b)):
            _mouse(self.view, kind, at)
        self.assertEqual(self.changes.pop()[0], (0, 0, W, H))

    def test_it_snaps_while_it_is_dragged(self):
        self.show((400, 300, 784, 684), multiple=64)
        seen = []
        self.view.moving.connect(seen.append)
        _drag(self.view, (784, 684), (900, 1000))
        for x0, y0, x1, y1 in (*seen, self.changes[-1][0]):
            self.assertEqual(((x0, y0), (x1 - x0) % 64, (y1 - y0) % 64), ((400, 300), 0, 0))

    def test_a_click_or_a_drag_back_changes_nothing(self):
        for at in ((600, 500), (800, 700), (1200, 100)):
            p = _screen(self.view, *at)
            for kind, pos in ((QEvent.MouseButtonPress, p), (QEvent.MouseMove, p + QPointF(2, 1)),
                              (QEvent.MouseButtonRelease, p + QPointF(2, 1))):
                _mouse(self.view, kind, pos)
        a, b = _screen(self.view, 600, 500), _screen(self.view, 700, 600)
        for kind, pos in ((QEvent.MouseButtonPress, a), (QEvent.MouseMove, b), (QEvent.MouseMove, a),
                          (QEvent.MouseButtonRelease, a)):
            _mouse(self.view, kind, pos)
        self.assertEqual(self.changes, [])
        self.assertFalse(self.view.dragging)

    def test_draw_mode_draws_over_the_box(self):
        modes = []
        self.view.draw_mode.connect(modes.append)
        self.view.set_draw_mode(True)
        self.assertEqual(self.view.handle_at(_screen(self.view, 600, 500)), "draw")
        _drag(self.view, (500, 400), (700, 600))
        self.near(self.changes.pop()[0], (500, 400, 700, 600))
        self.assertEqual(modes, [True, False])  # once: the next drag moves again
        self.assertEqual(self.view.handle_at(_screen(self.view, 600, 500)), "move")

    def test_escape_calls_a_drag_and_the_draw_mode_off(self):
        seen = []
        self.view.moving.connect(seen.append)
        _drag(self.view, (600, 500), (700, 600), release=False)
        self.assertTrue(self.view.dragging)
        QTest.keyClick(self.view, Qt.Key_Escape)
        self.assertIsNone(seen[-1])
        _mouse(self.view, QEvent.MouseButtonRelease, _screen(self.view, 700, 600), Qt.NoButton)
        self.view.set_draw_mode(True)
        QTest.keyClick(self.view, Qt.Key_Escape)
        self.assertFalse(self.view._draw)
        self.assertEqual(self.changes, [])

    def test_a_release_that_never_came(self):
        _drag(self.view, (600, 500), (700, 600), release=False)
        _mouse(self.view, QEvent.MouseMove, _screen(self.view, 900, 900), Qt.NoButton)  # no button is down any more
        self.assertFalse(self.view.dragging)
        self.assertEqual(self.changes, [])

    def test_a_box_that_changes_during_the_drag_does_not_move_it(self):
        _drag(self.view, (600, 500), (700, 600), release=False)
        self.show((0, 0, 100, 100))  # a search found something meanwhile
        _mouse(self.view, QEvent.MouseMove, _screen(self.view, 720, 600))
        _mouse(self.view, QEvent.MouseButtonRelease, _screen(self.view, 720, 600), Qt.NoButton)
        self.near(self.changes[0][0], (520, 400, 920, 800))

    def test_a_drag_ends_when_the_picture_turns_out_to_have_another_size(self):
        self.show(None)
        _drag(self.view, (100, 100), (1500, 1100), release=False)
        self.show(None, (600, 800))
        self.assertFalse(self.view.dragging)
        _mouse(self.view, QEvent.MouseButtonRelease, QPointF(300, 300), Qt.NoButton)
        self.assertEqual(self.changes, [])

    def test_a_tiny_box_moves_from_inside_and_resizes_from_outside(self):
        self.show((800, 600, 840, 640))  # 14 screen pixels
        r = self.view.to_screen(self.view._box)
        for pos in (r.center(), r.topLeft() + QPointF(1, 1), r.bottomRight() - QPointF(1, 1)):
            self.assertEqual(self.view.handle_at(pos), "move")
        self.assertEqual(self.view.handle_at(r.bottomRight() + QPointF(4, 4)), "se")
        self.show((200, 600, 1400, 640))  # flat: its ends still work from inside
        r = self.view.to_screen(self.view._box)
        self.assertEqual(self.view.handle_at(QPointF(r.right() - 2, r.center().y())), "e")
        self.assertEqual(self.view.handle_at(QPointF(r.center().x(), r.top() + 1)), "move")

    def test_the_cursor_says_what_a_press_does(self):
        for at, shape in (((600, 500), Qt.SizeAllCursor), ((800, 500), Qt.SizeHorCursor),
                          ((600, 300), Qt.SizeVerCursor), ((400, 300), Qt.SizeFDiagCursor),
                          ((800, 300), Qt.SizeBDiagCursor),
                          ((1300, 1000), Qt.CrossCursor)):
            _mouse(self.view, QEvent.MouseMove, _screen(self.view, *at), Qt.NoButton)
            self.assertEqual(self.view.cursor().shape(), shape, at)
        self.show(self.BOX, editable=False)
        _mouse(self.view, QEvent.MouseMove, _screen(self.view, 600, 500), Qt.NoButton)
        self.assertEqual(self.view.cursor().shape(), Qt.ArrowCursor)
        _drag(self.view, (600, 500), (700, 600))
        self.assertEqual(self.changes, [])

    def test_the_keys(self):
        self.show((384, 256, 768, 640), multiple=64)
        for key, mods, want in ((Qt.Key_Right, Qt.NoModifier, (385, 256, 769, 640)),
                                (Qt.Key_Up, Qt.ControlModifier, (384, 246, 768, 630)),
                                (Qt.Key_Right, Qt.ShiftModifier, (384, 256, 832, 640)),
                                (Qt.Key_Up, Qt.ShiftModifier, (384, 256, 768, 576))):
            QTest.keyClick(self.view, key, mods)
            self.assertEqual(self.changes.pop()[0], want)
        self.show((0, 0, 64, 64), multiple=64)
        QTest.keyClick(self.view, Qt.Key_Left)  # at the border already
        self.assertEqual(self.changes, [])

    def test_the_keys_make_a_box_only_when_asked(self):
        self.show(None)
        QTest.keyClick(self.view, Qt.Key_Right)
        self.assertEqual(self.changes, [])
        self.view.set_draw_mode(True)
        QTest.keyClick(self.view, Qt.Key_Right)
        self.assertEqual(self.changes, [((400, 300, 1200, 900), "", False)])
        self.assertFalse(self.view._draw)

    def test_a_whole_axis_of_a_found_box_stays_until_it_is_touched(self):
        size = (100, 400)
        self.pix = QPixmap(400, 100)
        self.show((64, 0, 192, 100), size, whole="y", multiple=64)
        _drag(self.view, (192, 50), (256, 50))
        self.assertEqual(self.changes.pop(), ((64, 0, 256, 100), "y", False))
        _drag(self.view, (128, 0), (128, 30))
        self.assertEqual(self.changes.pop(), ((64, 36, 192, 100), "", False))

    def test_drawn_in_both_themes(self):
        self.addCleanup(theme.apply, app, theme.is_dark())
        self.pix.fill(Qt.white)
        for dark in (True, False):
            theme.apply(app, dark)
            self.show(self.BOX, by_hand=True)
            image = self.view.grab().toImage()
            ratio = image.devicePixelRatio()
            for x, y in ((400, 300), (600, 300), (800, 500), (800, 700)):  # the handles, on a white picture
                p = _screen(self.view, x, y) * ratio
                self.assertEqual(image.pixelColor(p.toPoint()).name(), theme.C["on_accent"])
                edge = [image.pixelColor(round(p.x() + d * ratio), round(p.y())).name() for d in (-5, 5)]
                self.assertIn(theme.C["accent"], edge)


class _Screen(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.tmp = Path(tmp.name)
        self.out = self.tmp / "out"
        self.out.mkdir()
        self.patch(mock.patch.dict(os.environ, {"LOCALAPPDATA": str(self.tmp / "local")}))
        config.settings().clear()
        self.searched, self.setups, self.boxes = [], [], []
        self.answer, self.ready = QMessageBox.Yes, True

        def find(img, prompt, *_a, **_k):
            self.searched.append(img.shape[:2])
            mask = np.zeros((300, 400), bool)
            mask[100:200, 100:200] = True
            return mask, [0.9]

        def question(_parent, title, text, *_a, **_k):
            self.boxes.append((title, text))
            return self.answer

        for target, name, new in (
                (ai_mask, "find", find), (QMessageBox, "question", question),
                (auto_crop, "ensure_crop_ready", lambda _parent: (self.setups.append(1), self.ready)[1]),
                (QMessageBox, "exec", lambda box: self.boxes.append((box.windowTitle(), box.text())) or 0),
                (QFileDialog, "getExistingDirectory", lambda *_: self.asked_folder.append(1) or str(self.out))):
            self.patch(mock.patch.object(target, name, new))
        self.asked_folder = []

    def patch(self, patcher):
        self.addCleanup(patcher.stop)
        return patcher.start()

    def write(self, name, size=(H, W), seed=1):
        path = self.tmp / name
        small = np.random.default_rng(seed).integers(0, 256, (size[0] // 8, size[1] // 8, 3), dtype=np.uint8)
        cv2.imwrite(str(path), cv2.resize(small, size[::-1], interpolation=cv2.INTER_NEAREST))
        return path

    def items(self, n=3):
        return [ImageItem(self.write(f"{i}.png", seed=i)) for i in range(n)]

    def dialog(self, items, words=""):
        dlg = auto_crop.AutoCropDialog(items, G, "balanced")
        self.addCleanup(lambda: dlg._open and dlg.done(0))
        dlg.resize(1100, 800)
        dlg.show()
        dlg.prompt.setText(words)
        dlg.aspect.setCurrentIndex(0)
        dlg.cleanup.setChecked(False)
        _wait(lambda: dlg.preview.editable)
        return dlg

    def go(self, dlg, row):
        dlg.strip.setCurrentRow(row)
        _wait(lambda: dlg.preview.editable and dlg._shown[0] is dlg.items[row] and dlg._shown[2] == "full")

    def search(self, dlg):
        dlg._preview()
        _wait(lambda: dlg._finder is None)

    def crop(self, dlg):
        dlg._crop()
        _wait(lambda: dlg._cropper is None)
        return {p.name: cv2.imread(str(p)).shape[:2] for p in self.out.iterdir()}


class HandTests(_Screen):
    BOX = HandBox((100, 200, 500, 800), (H, W))

    def test_draw_adjust_and_crop_without_the_ai(self):
        self.ready = False
        its = self.items(3)
        dlg = self.dialog(its)
        self.assertFalse(dlg.crop_btn.isEnabled())
        self.assertIn("Drag on the picture", dlg.note.text())
        dlg.divisible.setValue(64)
        _drag(dlg.preview, (200, 200), (900, 900))
        box = its[0].box
        self.assertEqual(box.size, (H, W))
        x0, y0, x1, y1 = box.box
        self.assertEqual(((x1 - x0) % 64, (y1 - y0) % 64), (0, 0))
        self.assertIn(f"Set by hand · crop {x1 - x0} × {y1 - y0}", dlg.preview._message)
        self.assertTrue(dlg.crop_btn.isEnabled())
        self.assertFalse(dlg.preview_btn.isEnabled())
        self.assertIn("1 of 3 with a box set by hand. With no words typed, only these are cropped.", dlg.info.text())
        self.assertEqual(self.crop(dlg), {"0.png": (y1 - y0, x1 - x0)})
        np.testing.assert_array_equal(cv2.imread(str(self.out / "0.png")), cv2.imread(str(its[0].path))[y0:y1, x0:x1])
        self.assertEqual((self.setups, self.searched), ([], []))
        self.assertIn("2 pictures have no crop box", self.boxes[0][1])  # said before anything is saved
        self.assertIn("Crop the picture that has one?", self.boxes[0][1])
        self.assertIn("Saved 1 of 1", self.boxes[-1][1])
        self.assertIn("2 pictures were skipped", self.boxes[-1][1])

    def test_no_to_the_skipped_ones_saves_nothing(self):
        its = self.items(2)
        its[0].box = self.BOX
        self.answer = QMessageBox.No
        dlg = self.dialog(its)
        dlg._crop()
        self.assertIsNone(dlg._cropper)
        self.assertEqual((self.asked_folder, list(self.out.iterdir())), ([], []))

    def test_none_skipped_is_not_asked(self):
        its = self.items(2)
        its[0].box = its[1].box = self.BOX
        self.crop(self.dialog(its))
        self.assertEqual(len(self.boxes), 1)
        self.assertNotIn("skipped", self.boxes[0][1])

    def test_a_picture_with_a_box_is_never_searched(self):
        its = self.items(3)
        its[1].box = self.BOX
        dlg = self.dialog(its, "dog")
        self.search(dlg)
        self.assertEqual(len(self.searched), 2)
        self.assertEqual(dlg.info.text(), "Checked 2 of 2 · 1 of 3 with a box set by hand.")
        self.assertEqual(len(self.crop(dlg)), 3)
        self.assertEqual(cv2.imread(str(self.out / "1.png")).shape[:2], (600, 400))
        self.assertEqual((len(self.searched), len(self.setups)), (2, 1))
        dlg.prompt.setText("cat")
        self.crop(dlg)
        self.assertEqual((len(self.searched), len(self.setups)), (4, 2))  # Crop all searched the other two itself

    def test_a_box_set_during_the_search_saves_its_picture_the_search(self):
        its = self.items(3)
        gate, started, real = threading.Event(), [], ai_mask.find
        self.addCleanup(gate.set)

        def held(*a, **k):
            started.append(1)
            gate.wait(10)
            return real(*a, **k)

        self.patch(mock.patch.object(ai_mask, "find", held))
        dlg = self.dialog(its, "dog")
        dlg._preview()
        _wait(lambda: started)
        self.go(dlg, 2)
        _drag(dlg.preview, (100, 100), (600, 600))
        gate.set()
        _wait(lambda: dlg._finder is None)
        self.assertEqual(len(self.searched), 2)
        self.assertIsNotNone(its[2].box)

    def test_nothing_to_search_offers_no_setup(self):
        its = self.items(2)
        its[0].box = its[1].box = self.BOX
        dlg = self.dialog(its, "dog")
        self.search(dlg)
        self.assertEqual(self.setups, [])
        self.assertIn("every picture has a box set by hand", dlg.info.text())
        self.assertEqual(len(self.crop(dlg)), 2)
        self.assertEqual((self.setups, self.searched), ([], []))

    def test_the_setup_turned_down(self):
        self.ready = False
        its = self.items(2)
        its[0].box = self.BOX
        dlg = self.dialog(its, "dog")
        self.search(dlg)
        self.assertEqual((len(self.setups), dlg._finder), (1, None))
        dlg._crop()
        self.assertEqual((len(self.setups), dlg._cropper, self.asked_folder), (2, None, []))
        self.assertIn("Clear the words", dlg.info.text())
        dlg.prompt.setText("")
        self.assertEqual(list(self.crop(dlg)), ["0.png"])

    def test_a_found_box_adjusted_and_given_back(self):
        its = self.items(1)
        dlg = self.dialog(its, "dog")
        self.search(dlg)
        found = dlg.preview._box
        self.assertFalse(dlg.back_btn.isEnabled())
        QTest.mouseClick(dlg.preview, Qt.LeftButton, pos=dlg.preview.to_screen(found).center().toPoint())
        self.assertIsNone(its[0].box)  # a click alone changes nothing
        x0, y0, x1, y1 = found
        _drag(dlg.preview, (x1, y1), (x1 + 200, y1 + 100))
        self.assertIsNotNone(its[0].box)
        self.assertEqual(its[0].box.box[:2], found[:2])
        self.assertEqual(dlg.back_btn.text(), "Back to found box")
        by_hand = its[0].box
        for change in (lambda: dlg.padding.setValue(30), lambda: dlg.confidence.setValue(0.8),
                       lambda: dlg.prompt.setText("cat"), lambda: dlg.prompt.setText("dog"),
                       lambda: dlg.confidence.setValue(0.5), lambda: dlg.padding.setValue(10)):
            change()
            self.assertEqual((its[0].box, dlg.preview._box), (by_hand, by_hand.box))
        dlg.back_btn.click()
        self.assertEqual((its[0].box, dlg.preview._box), (None, found))
        self.assertTrue(dlg.preview.hasFocus())
        QTest.keyClick(dlg.preview, Qt.Key_Z, Qt.ControlModifier)
        self.assertEqual(its[0].box, by_hand)
        QTest.keyClick(dlg.preview, Qt.Key_Delete)
        self.assertIsNone(its[0].box)
        self.assertEqual(len(self.searched), 1)

    def test_divisible_by_there_and_back_gives_the_first_box_again(self):
        its = self.items(1)
        its[0].box = box = HandBox((101, 203, 511, 799), (H, W))
        dlg = self.dialog(its)
        self.assertEqual(dlg.preview._box, box.box)
        dlg.divisible.setValue(64)
        self.assertEqual(dlg.preview._box, snapped(box.box, box.size, 64))
        QTest.mouseClick(dlg.preview, Qt.LeftButton, pos=dlg.preview.to_screen(box.box).center().toPoint())
        dlg.divisible.setValue(1)
        self.assertEqual((dlg.preview._box, its[0].box), (box.box, box))

    def test_undo_goes_step_by_step_and_a_held_key_is_one(self):
        its = self.items(2)
        its[0].box = self.BOX
        dlg = self.dialog(its)
        view = dlg.preview
        view.setFocus()
        QTest.keyClick(view, Qt.Key_Down)
        one = its[0].box
        from PySide6.QtGui import QKeyEvent

        for again in (False, True, True):
            app.sendEvent(view, QKeyEvent(QEvent.KeyPress, Qt.Key_Right, Qt.NoModifier, "", again))
        self.assertEqual(its[0].box.box, (103, 201, 503, 801))
        self.go(dlg, 1)
        _drag(dlg.preview, (100, 100), (600, 600))
        self.go(dlg, 0)
        QTest.keyClick(view, Qt.Key_Z, Qt.ControlModifier)
        self.assertEqual(its[0].box, one)
        QTest.keyClick(view, Qt.Key_Z, Qt.ControlModifier)
        self.assertEqual(its[0].box, self.BOX)
        QTest.keyClick(view, Qt.Key_Z, Qt.ControlModifier)  # nothing more
        self.assertEqual(its[0].box, self.BOX)
        self.assertIsNotNone(its[1].box)  # each picture has its own steps

    def test_escape_calls_the_draw_mode_off_first_and_then_closes(self):
        dlg = self.dialog(self.items(1))
        dlg.draw_btn.click()
        self.assertTrue(dlg.draw_btn.isChecked())
        self.assertIn("Esc cancels", dlg.note.text())
        QTest.keyClick(dlg.preview, Qt.Key_Escape)
        self.assertTrue(dlg._open)
        self.assertFalse(dlg.draw_btn.isChecked())
        QTest.keyClick(dlg.preview, Qt.Key_Escape)
        self.assertFalse(dlg._open)

    def test_going_to_another_picture_ends_the_draw_mode(self):
        its = self.items(2)
        dlg = self.dialog(its)
        dlg.draw_btn.click()
        self.go(dlg, 1)
        self.assertFalse(dlg.draw_btn.isChecked())
        _drag(dlg.preview, (100, 100), (600, 600), release=False)
        self.go(dlg, 0)
        _mouse(dlg.preview, QEvent.MouseButtonRelease, QPointF(300, 300), Qt.NoButton)
        self.assertEqual([it.box for it in its], [None, None])

    def test_the_note_about_shape_limit(self):
        its = self.items(1)
        its[0].box = HandBox((0, 0, 1600, 200), (H, W))
        dlg = self.dialog(its)
        self.assertNotIn("Shape limit", dlg.note.text())
        dlg.aspect.setCurrentIndex(dlg.aspect.findData("1:1"))
        self.assertIn("This box is outside Shape limit (1:1). It is cropped as it is.", dlg.note.text())
        self.assertTrue(dlg.note.property("warn"))
        self.assertEqual(self.crop(dlg), {"0.png": (200, 1600)})
        _drag(dlg.preview, (1600, 100), (200, 100), release=False)
        self.assertNotIn("Shape limit", dlg.note.text())  # while it is dragged too
        dlg.preview.cancel()
        self.assertIn("Shape limit", dlg.note.text())

    def test_it_is_there_when_the_screen_opens_again_and_marked_in_the_strip(self):
        its = self.items(2)
        for it in its:
            it.thumb = np.full((90, 120, 3), 128, np.uint8)
            it.size = (W, H)
        dlg = self.dialog(its)
        _wait(lambda: not dlg.strip.item(0).icon().isNull())
        corner = lambda: dlg.strip.item(0).icon().pixmap(96, 96).toImage()  # noqa: E731

        def red(image):
            return image.pixelColor(image.width() - 3, image.height() - 9).name() == theme.C["accent"]

        self.assertFalse(red(corner()))
        _drag(dlg.preview, (100, 100), (600, 600))
        _wait(lambda: red(corner()))
        self.assertIn("set by hand", dlg.strip.item(0).toolTip())
        box = its[0].box
        dlg.done(0)
        dlg = self.dialog(its)
        self.assertEqual((its[0].box, dlg.preview._box), (box, box.box))
        self.assertEqual(dlg.back_btn.text(), "Remove box")  # nothing was searched: there is no found one
        dlg.back_btn.click()
        self.assertIsNone(dlg.preview._box)

    def test_a_picture_turned_by_exif(self):
        from PIL import Image

        path = self.tmp / "turned.jpg"
        rows = np.repeat(np.repeat(np.random.default_rng(2).integers(0, 256, (150, 200, 3), np.uint8), 8, 0), 8, 1)
        exif = Image.Exif()
        exif[0x0112] = 6
        Image.fromarray(rows).save(path, exif=exif, quality=95)
        it = ImageItem(path)
        dlg = self.dialog([it])
        self.assertEqual(it.size, (H, W))  # upright: 1200 wide
        _drag(dlg.preview, (100, 900), (900, 1500))
        x0, y0, x1, y1 = it.box.box
        self.assertTrue(abs(x0 - 100) < 4 and abs(y1 - 1500) < 4, it.box)
        self.crop(dlg)
        upright = np.rot90(rows, -1)[y0:y1, x0:x1, ::-1].astype(int)
        self.assertLess(np.abs(cv2.imread(str(self.out / "turned.jpg")).astype(int) - upright).mean(), 12)

    def test_a_box_for_another_size_goes_and_the_user_is_told(self):
        its = self.items(2)
        for it in its:
            it.box = HandBox((0, 0, 50, 50), (100, 100))
        gone = []
        dlg = auto_crop.AutoCropDialog(its, G, "balanced")
        self.addCleanup(lambda: dlg._open and dlg.done(0))
        dlg.boxChanged.connect(gone.append)
        _wait(lambda: gone)
        self.assertEqual(([it.box for it in its], gone), ([None, HandBox((0, 0, 50, 50), (100, 100))], [its[0]]))
        self.assertEqual(dlg.note.text(), "The picture's size changed, so its crop box was removed.")
        self.assertIn("The size of 1 picture changed, so its crop box was removed.", dlg.info.text())
        out = self.crop(dlg)  # the other one is only found out now
        self.assertEqual(out, {})
        self.assertIn("1.png now has another size", self.boxes[-1][1])
        self.assertIsNone(its[1].box)
        self.assertIn("The size of 2 pictures changed, so their crop boxes were removed.", dlg.info.text())
        dlg.done(0)
        self.assertNotIn("changed", self.dialog(its).info.text())  # said once

    def test_no_step_goes_back_to_a_box_of_the_old_size(self):
        its = self.items(1)
        its[0].box = self.BOX
        dlg = self.dialog(its, "dog")
        dlg.preview.setFocus()
        QTest.keyClick(dlg.preview, Qt.Key_Right)
        dlg._found_for = dlg.find_settings()
        dlg._found[id(its[0])] = auto_crop.Found.of(np.ones((30, 40), bool), [0.9], (H, W))
        dlg._learn_size(its[0], (800, 800))
        QTest.keyClick(dlg.preview, Qt.Key_Z, Qt.ControlModifier)
        self.assertEqual((its[0].box, dlg._found), (None, {}))  # what was found in the old file goes too

    def test_nor_after_the_box_was_given_up(self):
        its = self.items(1)
        its[0].box = self.BOX
        dlg = self.dialog(its)
        dlg._back()
        dlg._learn_size(its[0], (800, 800))
        dlg._undo()
        self.assertIsNone(its[0].box)

    def test_a_box_that_goes_while_the_folder_is_asked_for_is_never_searched(self):
        its = self.items(2)
        for it in its:
            it.box = self.BOX
        dlg = self.dialog(its)

        def folder(*_):
            self.write("0.png", (600, 800))
            dlg._learn_size(its[0], (600, 800))
            return str(self.out)

        with mock.patch.object(QFileDialog, "getExistingDirectory", folder):
            out = self.crop(dlg)
        self.assertEqual((list(out), self.searched), (["1.png"], []))
        self.assertIn("0.png now has another size", self.boxes[-1][1])

    def test_escape_calls_the_draw_mode_off_from_the_strip_too(self):
        dlg = self.dialog(self.items(2))
        dlg.draw_btn.click()
        QTest.keyClick(dlg.strip, Qt.Key_Escape)
        self.assertEqual((dlg.isVisible(), dlg.draw_btn.isChecked()), (True, False))
        QTest.keyClick(dlg.strip, Qt.Key_Escape)
        self.assertFalse(dlg.isVisible())

    def test_a_search_that_ends_during_a_drag_leaves_the_texts(self):
        its = self.items(1)
        its[0].box = self.BOX
        dlg = self.dialog(its)
        _drag(dlg.preview, (600, 500), (700, 600), release=False)
        text = dlg.preview._message
        self.assertIn("Set by hand", text)
        dlg._show_current()
        self.assertEqual(dlg.preview._message, text)
        dlg.preview.cancel()

    def test_closing_does_not_wait_for_a_preview(self):
        go, began = threading.Event(), threading.Event()
        self.addCleanup(go.set)
        real = auto_crop.imageio.load_sized

        def slow(*a):
            began.set()
            go.wait(20)
            return real(*a)

        with mock.patch.object(auto_crop.imageio, "load_sized", slow):
            dlg = auto_crop.AutoCropDialog(self.items(1), G, "balanced")
            self.assertTrue(began.wait(10))
            start = time.time()
            dlg.done(0)
            self.assertLess(time.time() - start, 2)
            go.set()
            auto_crop.QThreadPool.globalInstance().waitForDone()
        app.processEvents()

    def test_the_smallest_screen_shows_the_whole_picture(self):
        its = self.items(2)
        font = app.font()
        self.addCleanup(app.setFont, font)
        for percent in (100, 150):  # also in a wide font, where the note takes three lines
            wide = QFont(font)
            wide.setLetterSpacing(QFont.PercentageSpacing, percent)
            app.setFont(wide)
            dlg = self.dialog(its)
            dlg.draw_btn.click()  # the longest note
            dlg.resize(dlg.minimumSizeHint())
            for _ in range(5):
                app.processEvents()
            self.assertGreaterEqual(dlg.panel.height(), dlg.preview.height())
            self.assertGreaterEqual(dlg.preview.height(), dlg.preview.minimumHeight())
            self.assertGreaterEqual(dlg.note.height(), dlg.note.heightForWidth(dlg.note.width()))
            self.assertLess(dlg.note.geometry().bottom(), dlg.strip.geometry().top())

    def test_a_file_marked_changed_says_check_the_box(self):
        its = self.items(1)
        its[0].box, its[0].state = self.BOX, CHANGED
        dlg = self.dialog(its)
        self.assertIn("This file changed", dlg.note.text())
        dlg.preview.setFocus()
        QTest.keyClick(dlg.preview, Qt.Key_Right)
        self.assertNotIn("This file changed", dlg.note.text())

    def test_a_picture_that_cannot_be_read_has_no_box_to_draw(self):
        (self.tmp / "bad.png").write_bytes(b"nothing")
        dlg = auto_crop.AutoCropDialog([ImageItem(self.tmp / "bad.png")], G, "balanced")
        self.addCleanup(lambda: dlg.done(0))
        _wait(lambda: dlg._unreadable)
        self.assertIn("can't be shown", dlg.preview._message)
        self.assertFalse(dlg.draw_btn.isEnabled() or dlg.preview.editable)

    def test_the_real_release_without_pytorch(self):
        """Closing lets SAM go, and here that is so also when PyTorch isn't installed."""
        with mock.patch.dict(sys.modules, {"torch": None}):
            dlg = self.dialog(self.items(1))
            dlg.done(0)


class WindowTests(_Screen):
    PAINTED = ShadowEdit((Stroke(((0.1, 0.2), (0.3, 0.4)), 0.05),), 60, 30)

    def window(self, *paths):
        w = MainWindow()
        self.addCleanup(w.close)
        w.open_session()
        if paths:
            w.add_paths(paths)
        _wait(lambda: all(it.state != CHECKING and it.thumb is not None for it in w.items))
        return w

    def screen(self, w, do):
        """Open Auto crop, and do this on it."""
        def exec_(dlg):
            dlg.show()
            _wait(lambda: dlg.preview.editable)
            do(dlg)
            dlg.done(0)

        with mock.patch.object(auto_crop.AutoCropDialog, "exec", exec_):
            w._auto_crop()

    def test_it_opens_without_the_ai_and_the_box_is_remembered(self):
        paths = [self.write(f"{i}.png", seed=i) for i in range(2)]
        w = self.window(*paths)
        started = []
        self.assertNotEqual(ai_mask.status(), ai_mask.READY)
        with mock.patch.object(ai_mask, "warm_up_task", lambda: started.append(1)):
            self.screen(w, lambda dlg: _drag(dlg.preview, (100, 100), (700, 500)))
        self.assertEqual((started, self.setups), ([], []))
        box = w.items[0].box
        w.close()
        doc = json.loads((config.data_path() / session.FILE_NAME).read_bytes())
        self.assertEqual((doc["format"], doc["pictures"][0]["crop"]), (2, box.to_dict()))
        self.assertNotIn("crop", doc["pictures"][1])
        w = self.window()
        self.assertEqual([it.box for it in w.items], [box, None])

    def test_a_change_is_written_while_the_screen_is_open(self):
        w = self.window(self.write("a.png"))
        with mock.patch.object(w.remember, "changed") as changed:
            self.screen(w, lambda dlg: (_drag(dlg.preview, (100, 100), (700, 500)), changed.assert_called()))

    def test_another_size_at_the_next_start(self):
        a, b = self.write("a.png"), self.write("b.png")
        w = self.window(a, b)
        w.items[0].box = w.items[1].box = HandBox((0, 0, 500, 500), (H, W))
        w._edited()
        w.close()
        self.write("a.png", (800, 800))
        w = self.window()
        self.assertEqual([it.box is None for it in w.items], [True, False])
        self.assertEqual(w.statusBar().currentMessage(), "The size of 1 picture changed, so its crop box was removed.")
        w.close()
        doc = json.loads((config.data_path() / session.FILE_NAME).read_bytes())
        self.assertEqual(["crop" in d for d in doc["pictures"]], [False, True])

    def test_the_message_counts_and_keeps_an_earlier_one(self):
        w = self.window(self.write("a.png"))
        w.statusBar().showMessage("The remembered list was damaged.")
        w.remember.box_dropped()
        w.remember.box_dropped()
        self.assertEqual(w.statusBar().currentMessage(), "The remembered list was damaged.  "
                         "The size of 2 pictures changed, so their crop boxes were removed.")
        w.statusBar().clearMessage()
        w.remember.box_dropped()
        self.assertEqual(w.statusBar().currentMessage(), "The size of 1 picture changed, so its crop box was removed.")

    def test_a_thumbnail_that_comes_while_the_screen_is_open(self):
        w = self.window(self.write("a.png"), self.write("b.png"))
        it = w.items[1]
        it.box = HandBox((0, 0, 50, 50), (100, 100))

        def do(dlg):
            w._on_thumb(it, it.thumb)
            self.assertIsNone(it.box)
            self.assertIn("The size of 1 picture changed", dlg.info.text())
            self.assertFalse(dlg.crop_btn.isEnabled())

        self.screen(w, do)
        self.assertIsNone(w._crop_screen)

    def test_it_counts_as_the_users_work(self):
        w = self.window(*(self.write(f"{i}.png") for i in range(3)))
        w.items[1].box = HandBox((0, 0, 500, 500), (H, W))
        w.showing.choose(OWN)
        self.assertEqual([it.hidden for it in w.items], [True, False, True])
        w._reset_all()  # the values only: painted areas and boxes stay
        self.assertIsNotNone(w.items[1].box)
        self.answer = QMessageBox.No
        w._clear()
        self.assertIn("1 picture has painted areas, a crop box or its own values. These are lost.", self.boxes[-1][1])
        marks = w.grid.itemDelegate()._marks(w.items[1])
        self.assertEqual(marks, [("Crop box", False)])
        self.assertEqual(w.grid.itemDelegate()._marks(w.items[0]), [])
        self.assertEqual(w.count_label.text(), "3 images")  # "custom" counts own values, as before

    def test_own_settings_brings_a_picture_in_that_got_a_box(self):
        w = self.window(*(self.write(f"{i}.png") for i in range(2)))
        w.showing.choose(OWN)
        w.grid.clearSelection()
        w.items[0].box = HandBox((0, 0, 500, 500), (H, W))
        w._on_box(w.items[0])
        _wait(lambda: not w.items[0].hidden)

    def test_copy_settings_never_copies_a_box(self):
        w = self.window(self.write("a.png"), self.write("b.png"))
        a, b = w.items
        a.box = HandBox((0, 0, 500, 500), (H, W))
        for shadow, words in ((None, "Its crop box is not copied: it stays with its picture."),
                              (self.PAINTED, "Its painted areas and its crop box are not copied")):
            a.shadow = shadow
            w.grid.setCurrentRow(0)
            w._copy_settings()
            self.assertIn(words, w.statusBar().currentMessage())
        w.grid.setCurrentRow(1)
        w._paste_settings()
        self.assertEqual((bool(b.custom), b.box), (True, None))

    def test_a_removed_picture_takes_its_box_with_it(self):
        a = self.write("a.png")
        w = self.window(a, self.write("b.png"))
        w.items[0].box = HandBox((0, 0, 500, 500), (H, W))
        w.grid.setCurrentRow(0)
        w._remove_selected()
        w.add_paths([a])
        self.assertIsNone(w.items[-1].box)

    def test_the_model_is_loaded_ahead_only_when_a_search_can_come(self):
        w = self.window(self.write("a.png"))
        started = []
        with mock.patch.object(ai_mask, "status", return_value=ai_mask.READY), \
                mock.patch.object(ai_mask, "warm_up_task", lambda: lambda: started.append(1)):
            self.screen(w, lambda dlg: None)
            _wait(lambda: started)
            w.items[0].box = HandBox((0, 0, 500, 500), (H, W))
            self.screen(w, lambda dlg: None)
        self.assertEqual(started, [1])


class ScalingTests(unittest.TestCase):
    @unittest.skipIf(os.environ.get("QT_SCALE_FACTOR"), "this is the run at another scaling")
    def test_the_same_at_150_percent_screen_scaling(self):
        env = {**os.environ, "QT_SCALE_FACTOR": "1.5", "QT_QPA_PLATFORM": "offscreen"}
        done = subprocess.run([sys.executable, "-m", "unittest", "tests.test_crop_box_ui.ViewTests"], env=env,
                              cwd=Path(__file__).resolve().parents[1], capture_output=True, text=True, timeout=80)
        self.assertEqual(done.returncode, 0, done.stderr[-3000:])


if __name__ == "__main__":
    unittest.main()
