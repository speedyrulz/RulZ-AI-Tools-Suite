"""Matches: "Each match separately" in the window: a numbered box for each match on Auto crop's picture, what the mouse
and the keys do with them, and the crop: search first, then names and questions, then the files (rulz/ui/each_crop.py).
Offscreen; settings and data folder are temporary ones, and SAM is never there: a stand-in finds what a test says."""
import json
import os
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

import cv2  # noqa: E402
import numpy as np  # noqa: E402
from PySide6.QtCore import QEvent, QPoint, QPointF, QSettings, Qt  # noqa: E402
from PySide6.QtGui import QHelpEvent, QKeyEvent, QMouseEvent, QPixmap  # noqa: E402
from PySide6.QtTest import QTest  # noqa: E402
from PySide6.QtWidgets import QApplication, QFileDialog, QMessageBox, QProgressDialog  # noqa: E402

from rulz import ai_mask, batch, config, imageio  # noqa: E402

_settings = QSettings(str(Path(_tmp.name) / "settings.ini"), QSettings.IniFormat)
config.settings = lambda: _settings  # never the real registry

from rulz.handbox import HandBox  # noqa: E402
from rulz.matches import Match, shapes_of  # noqa: E402
from rulz.matchset import Tile  # noqa: E402
from rulz.ui import auto_crop, each_crop, theme  # noqa: E402
from rulz.ui.crop_view import MaskPreview  # noqa: E402
from rulz.ui.workers import MISSING, ImageItem  # noqa: E402

app = QApplication.instance() or QApplication([])
theme.apply(app)
G = {"color": 0, "jpeg": 0, "detail": 0}
H, W = 1200, 1600  # of the pictures; the masks are a quarter of that
# In the mask's pixels, in SAM's order. Numbers on screen: the second is 1, the third 2, the first 3
THREE = [(250, 50, 350, 250), (10, 50, 110, 250), (130, 50, 230, 250)]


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


def _found(boxes):
    """(union, matches) as ai_mask.find_each gives them. A box can have a score as its fifth number."""
    union, out = np.zeros((H // 4, W // 4), bool), []
    for i, (x0, y0, x1, y1, *score) in enumerate(boxes):
        mask = np.zeros_like(union)
        mask[y0:y1, x0:x1] = True
        union |= mask
        out.append(Match(score[0] if score else 0.9 - i / 100, (x0, y0, x1, y1), shapes_of(mask[None])[0]))
    return union, out


def _full(box):
    return tuple(4 * v for v in box[:4])


def _screen(view, x, y) -> QPointF:
    t, (h, w) = view.target(), view._full
    return QPointF(t.left() + x * t.width() / w, t.top() + y * t.height() / h)


def _mouse(view, kind, pos, buttons=Qt.LeftButton):
    button = Qt.NoButton if kind == QEvent.MouseMove else Qt.LeftButton
    app.sendEvent(view, QMouseEvent(kind, pos, view.mapToGlobal(pos), button, buttons, Qt.NoModifier))


def _click(view, x, y):
    _mouse(view, QEvent.MouseButtonPress, _screen(view, x, y))
    _mouse(view, QEvent.MouseButtonRelease, _screen(view, x, y), Qt.NoButton)


def _drag(view, start, end, release=True):
    a, b = _screen(view, *start), _screen(view, *end)
    _mouse(view, QEvent.MouseButtonPress, a)
    _mouse(view, QEvent.MouseMove, (a + b) / 2)
    _mouse(view, QEvent.MouseMove, b)
    if release:
        _mouse(view, QEvent.MouseButtonRelease, b, Qt.NoButton)


class ViewTests(unittest.TestCase):
    """The picture alone, with a big match (5) that has a small one (7) in it, and one that is left out (9)."""

    BIG, SMALL, OUT = (100, 100, 900, 1100), (300, 200, 600, 500), (1100, 100, 1500, 500)

    def setUp(self):
        self.view = MaskPreview()
        self.view.resize(700, 600)
        self.got = []
        for name in ("picked", "toggled", "stepped", "adjusted", "changed", "undo", "back"):
            getattr(self.view, name).connect(lambda *a, name=name: self.got.append((name, *a)))
        self.pix = QPixmap(W // 4, H // 4)
        self.show()

    def show(self, selected=None, **more):
        tiles = [Tile(5, 1, self.BIG), Tile(7, 2, self.SMALL, "", True), Tile(9, 0, self.OUT)]
        self.view.show_picture(self.pix, None, None, "", (H, W),
                               **{"editable": True, "tiles": tiles, "selected": selected, **more})

    def take(self):
        got, self.got[:] = list(self.got), []
        return got

    def test_a_click_selects_and_only_one_on_the_selected_leaves_out(self):
        _click(self.view, 200, 900)
        self.assertEqual(self.take(), [("picked", 5)])
        self.show(5)
        _click(self.view, 200, 900)
        self.assertEqual(self.take(), [("toggled",)])
        _click(self.view, 1300, 300)
        self.assertEqual(self.take(), [("picked", 9)])
        self.show(9)
        _click(self.view, 1300, 300)
        self.assertEqual(self.take(), [("toggled",)])  # taken back
        _click(self.view, 1000, 1150)  # beside all of them
        self.assertEqual(self.take(), [("picked", None)])

    def test_a_double_click_is_one_click(self):
        for selected, want in ((None, [("picked", 5)]), (5, [("toggled",)])):
            self.show(selected)
            pos = _screen(self.view, 200, 900)
            _click(self.view, 200, 900)
            self.show(5)
            _mouse(self.view, QEvent.MouseButtonDblClick, pos)
            _mouse(self.view, QEvent.MouseButtonRelease, pos, Qt.NoButton)
            self.assertEqual(self.take(), want)
        _click(self.view, 200, 900)
        self.assertEqual(self.take(), [("toggled",)])  # the next one counts again

    def test_a_line_without_room_is_in_a_tooltip(self):
        for text, cut in (("short", False), ("long " * 80, True)):
            self.view.set_message(text)
            self.view.grab()
            self.assertEqual(self.view._cut_off, cut)
            pos = QPoint(300, self.view.height() - 10)
            with mock.patch("rulz.ui.crop_view.QToolTip.showText") as shown:
                app.sendEvent(self.view, QHelpEvent(QEvent.ToolTip, pos, self.view.mapToGlobal(pos)))
            self.assertEqual([c.args[1] for c in shown.call_args_list], [text] * cut)

    def test_the_smallest_box_under_the_mouse_is_taken(self):
        for selected in (None, 5, 9):
            self.show(selected)
            _click(self.view, 450, 350)
            self.assertEqual(self.take(), [("picked", 7)])
        self.show(7)
        _click(self.view, 450, 350)
        self.assertEqual(self.take(), [("toggled",)])

    def test_a_click_on_a_handle_does_not_leave_out(self):
        self.show(5)
        for at in ((100, 100), (900, 600), (898, 1098)):
            _click(self.view, *at)
        self.assertEqual(self.take(), [])

    def test_a_drag_takes_the_selected_box_also_under_a_smaller_one(self):
        self.show(5)
        _drag(self.view, (450, 350), (550, 350))
        (name, key, box, whole, again), = self.take()
        self.assertEqual((name, key, whole, again), ("adjusted", 5, "", False))
        self.assertTrue(abs(box[0] - 200) < 4 and box[2] - box[0] == 800, box)

    def test_a_drag_of_another_box_selects_it_first(self):
        _drag(self.view, (450, 350), (450, 450))
        picked, adjusted = self.take()
        self.assertEqual((picked, adjusted[:2]), (("picked", 7), ("adjusted", 7)))
        _drag(self.view, (900, 600), (1000, 600))  # by its right side
        self.assertTrue(abs(self.take()[1][2][2] - 1000) < 4)

    def test_one_that_is_left_out_and_the_empty_part_cannot_be_dragged(self):
        self.show(9)
        for start in ((1300, 300), (1000, 1150)):
            _drag(self.view, start, (1200, 600))
            self.assertFalse(self.view.dragging)
        self.assertEqual([g[0] for g in self.take()], ["toggled", "picked"])
        self.show(9)
        QTest.keyClick(self.view, Qt.Key_Right)
        self.assertEqual(self.take(), [])

    def test_the_keys(self):
        for key in (Qt.Key_Space, Qt.Key_Right, Qt.Key_Delete):  # nothing is selected
            QTest.keyClick(self.view, key)
        self.assertEqual(self.take(), [])
        QTest.keyClick(self.view, Qt.Key_PageDown)
        QTest.keyClick(self.view, Qt.Key_PageUp)
        self.assertEqual(self.take(), [("stepped", 1), ("stepped", -1)])
        self.show(7)
        QTest.keyClick(self.view, Qt.Key_Space)
        app.sendEvent(self.view, QKeyEvent(QEvent.KeyPress, Qt.Key_Space, Qt.NoModifier, " ", True))  # held down
        QTest.keyClick(self.view, Qt.Key_Right)
        QTest.keyClick(self.view, Qt.Key_Delete)
        self.assertEqual(self.take(), [("toggled",), ("adjusted", 7, (301, 200, 601, 500), "", False), ("back",)])

    def test_no_new_box_over_matches(self):
        self.view.set_draw_mode(True)
        self.assertFalse(self.view.can_draw or self.view._draw)
        self.assertIsNone(self.view.handle_at(_screen(self.view, 1000, 1150)))
        self.view.show_picture(self.pix, None, None, "", (H, W), editable=True)
        self.view.set_draw_mode(True)
        self.assertTrue(self.view._draw)
        self.show()  # a search found something meanwhile
        self.assertFalse(self.view._draw)

    def test_a_box_that_is_being_drawn_when_matches_come_is_finished(self):
        self.view.show_picture(self.pix, None, None, "", (H, W), editable=True)
        _drag(self.view, (100, 100), (600, 600), release=False)
        self.show()
        _mouse(self.view, QEvent.MouseButtonRelease, _screen(self.view, 600, 600), Qt.NoButton)
        self.assertEqual([g[0] for g in self.take()], ["changed"])

    def test_a_drag_ends_when_its_match_is_gone(self):
        _drag(self.view, (200, 900), (300, 900), release=False)
        self.assertTrue(self.view.dragging)
        self.view.set_box(None, tiles=[Tile(9, 1, self.OUT)], editable=True)
        self.assertFalse(self.view.dragging)
        self.take()
        _mouse(self.view, QEvent.MouseButtonRelease, _screen(self.view, 300, 900), Qt.NoButton)
        self.assertEqual(self.take(), [])

    def test_drawn_in_both_themes(self):
        self.addCleanup(theme.apply, app, theme.is_dark())
        self.pix.fill(Qt.white)
        for dark in (True, False):
            theme.apply(app, dark)
            self.show(5)
            image = self.view.grab().toImage()
            ratio = image.devicePixelRatio()

            def at(x, y, image=image, ratio=ratio):
                return image.pixelColor((_screen(self.view, x, y) * ratio).toPoint())

            self.assertEqual(at(100, 100).name(), theme.C["on_accent"])  # a handle of the selected one
            self.assertEqual((at(750, 900).name(), at(500, 400).name()), ("#ffffff", "#ffffff"))  # kept: bright
            self.assertLess(at(1300, 400).lightness(), 128)  # left out: as dark as what is in no box
            self.assertEqual(at(1300, 400), at(1000, 1150))
            tag = _screen(self.view, 100, 100) + QPointF(11, 14)
            self.assertEqual(image.pixelColor((tag * ratio).toPoint()).name(), theme.C["accent"])

    def test_numbers_never_lie_over_each_other(self):
        from PySide6.QtCore import QRectF

        target, room = QRectF(0, 0, 400, 300), []
        for i in range(40):  # all at one place, in a corner
            room.append(MaskPreview._tag_place(QRectF(380, 5, 60, 60), 24, target, room))
        for i, a in enumerate(room[:10]):
            self.assertTrue(target.contains(a))
            self.assertFalse(any(a.intersects(b) for b in room[:i]))


class _Screen(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.tmp = Path(tmp.name).resolve()  # as the app knows it: Windows can hand out a short name (RUNNER~1)
        self.out = self.tmp / "out"
        self.out.mkdir()
        self.patch(mock.patch.dict(os.environ, {"LOCALAPPDATA": str(self.tmp / "local")}))
        config.settings().clear()
        self.each, self.one, self.boxes, self.asked_folder = [], [], [], []
        self.hits = {}  # which search -> what it finds, or an error; THREE for the others
        self.no = ()  # words in a question that is answered with No

        def find_each(img, prompt, *_a, **_k):
            self.each.append(prompt)
            hits = self.hits.get(len(self.each) - 1, THREE)
            if isinstance(hits, Exception):
                raise hits
            return _found(hits)

        def find(img, prompt, _confidence, _threshold, best_only=False):
            self.one.append((prompt, best_only))
            mask, found = _found(THREE[:1] if best_only else THREE)
            return mask, [m.score for m in found]

        def question(_parent, title, text, *_a, **_k):
            self.boxes.append((title, text))
            return QMessageBox.No if any(word in title + text for word in self.no) else QMessageBox.Yes

        for target, name, new in (
                (ai_mask, "find", find), (ai_mask, "find_each", find_each), (QMessageBox, "question", question),
                (auto_crop, "ensure_crop_ready", lambda _parent: True),
                (QMessageBox, "exec", lambda box: self.boxes.append((box.windowTitle(), box.text())) or 0),
                (QFileDialog, "getExistingDirectory", lambda *_: self.asked_folder.append(1) or str(self.out))):
            self.patch(mock.patch.object(target, name, new))

    def patch(self, patcher):
        self.addCleanup(patcher.stop)
        return patcher.start()

    def write(self, name, size=(H, W), seed=1):
        path = self.tmp / name
        path.parent.mkdir(exist_ok=True)
        small = np.random.default_rng(seed).integers(0, 256, (size[0] // 8, size[1] // 8, 3), dtype=np.uint8)
        cv2.imwrite(str(path), cv2.resize(small, size[::-1], interpolation=cv2.INTER_NEAREST))
        return path

    def items(self, n=3):
        return [ImageItem(self.write(f"{i}.png", seed=i)) for i in range(n)]

    def dialog(self, items, words="dog", **more):
        dlg = auto_crop.AutoCropDialog(items, G, "balanced", **more)
        self.addCleanup(lambda: dlg._open and dlg.done(0))
        dlg.resize(1100, 800)
        dlg.show()
        dlg.matches.setCurrentIndex(auto_crop.EACH)
        dlg.prompt.setText(words)
        dlg.aspect.setCurrentIndex(0)
        dlg.padding.setValue(0)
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
        """Press Crop and wait for the end. The files that are there then, and their sizes."""
        before = len(self.boxes)
        dlg._crop()
        _wait(lambda: dlg._finder is None and dlg._cropper is None)
        self.said = self.boxes[before:]
        return self.files()

    def files(self):
        return {p.name: cv2.imread(str(p)).shape[:2] for p in sorted(self.out.iterdir()) if p.suffix != ".txt"}

    @staticmethod
    def numbers(dlg):
        return [t.number for t in dlg.preview.tiles]


class ChoiceTests(_Screen):
    def test_the_limits_show_only_with_it_and_all_is_remembered(self):
        dlg = self.dialog(self.items(1))
        for w in (dlg.at_most, dlg.smallest, dlg.each_note, dlg.leave_btn):
            self.assertTrue(w.isVisibleTo(dlg))
        self.assertEqual((dlg.at_most.value(), dlg.smallest.value()), (20, 64))
        self.assertIn("Captions are not copied", dlg.each_note.text())
        dlg.at_most.setValue(7)
        dlg.smallest.setValue(0)
        self.assertEqual(dlg.smallest.text(), "Off")
        dlg.done(0)
        dlg = auto_crop.AutoCropDialog(self.items(1), G, "balanced")
        self.addCleanup(lambda: dlg.done(0))
        self.assertEqual((dlg.matches.currentText(), dlg.at_most.value(), dlg.smallest.value()),
                         ("Each match separately", 7, 0))
        for choice in (auto_crop.ALL, auto_crop.BEST_ONLY):
            dlg.matches.setCurrentIndex(choice)
            for w in (dlg.at_most, dlg.smallest, dlg.each_note, dlg.leave_btn, dlg.near_box):
                self.assertFalse(w.isVisibleTo(dlg))

    def test_damaged_and_older_settings(self):
        for stored, index, at_most, smallest in (
                ({"best_only": True}, 1, 20, 64), ({}, 0, 20, 64), ({"matches": "what"}, 0, 20, 64),
                ({"matches": ["each"], "best_only": 1}, 1, 20, 64),
                ({"matches": "each", "at_most": "x", "smallest": None}, 2, 20, 64),
                ({"matches": "each", "at_most": 0, "smallest": -5}, 2, 1, 0),
                ({"matches": "each", "at_most": 1e300, "smallest": float("inf")}, 2, 200, 64)):
            config.settings().setValue(auto_crop.SETTINGS_KEY, json.dumps(stored))
            dlg = auto_crop.AutoCropDialog(self.items(1), G, "balanced")
            with self.subTest(stored):
                self.assertEqual((dlg.matches.currentIndex(), dlg.at_most.value(), dlg.smallest.value()),
                                 (index, at_most, smallest))
            dlg.done(0)

    def test_the_other_choices_never_look_at_the_matches(self):
        its = self.items(2)
        dlg = self.dialog(its)
        for choice, best in ((auto_crop.ALL, False), (auto_crop.BEST_ONLY, True)):
            dlg.matches.setCurrentIndex(choice)
            self.search(dlg)
            self.assertEqual((self.one, dlg.preview.tiles), ([("dog", best)] * 2, []))
            self.assertIsNotNone(dlg.preview._box)
            self.assertEqual(list(self.crop(dlg)), ["0.png", "1.png"])
            self.one.clear()
        self.assertEqual(self.each, [])

    def test_going_to_another_choice_and_back_keeps_all(self):
        dlg = self.dialog(self.items(2))
        self.search(dlg)
        self.assertEqual(self.numbers(dlg), [1, 2, 3])
        dlg._select(dlg.preview.tiles[1].key)
        dlg._toggle()
        dlg.matches.setCurrentIndex(auto_crop.ALL)
        self.assertEqual((dlg.preview._box, dlg.preview.tiles), ((40, 200, 1400, 1000), []))  # around all, at once
        self.assertIn("3 matches", dlg.preview._message)
        self.search(dlg)
        self.assertEqual((len(self.each), self.one), (2, []))
        dlg.matches.setCurrentIndex(auto_crop.BEST_ONLY)
        self.search(dlg)
        self.assertEqual(len(self.one), 2)
        dlg.matches.setCurrentIndex(auto_crop.EACH)
        self.assertEqual(self.numbers(dlg), [1, 0, 2])
        self.search(dlg)
        self.crop(dlg)
        self.assertEqual((len(self.each), len(self.one)), (2, 2))
        self.assertEqual(sorted(self.files()), ["0_1.png", "0_2.png", "1_1.png", "1_2.png", "1_3.png"])

    def test_from_all_matches_to_each_searches(self):
        dlg = self.dialog(self.items(1))
        dlg.matches.setCurrentIndex(auto_crop.ALL)
        self.search(dlg)
        dlg.matches.setCurrentIndex(auto_crop.EACH)
        self.assertEqual((dlg.preview.tiles, dlg.preview._box), ([], None))
        self.assertIn("Press Preview", dlg.preview._message)
        self.search(dlg)
        self.assertEqual((len(self.each), self.numbers(dlg)), (1, [1, 2, 3]))

    def test_a_search_for_all_matches_is_stopped_for_each_one_and_not_the_other_way(self):
        gate, began, real = threading.Event(), threading.Event(), ai_mask.find
        self.addCleanup(gate.set)
        self.patch(mock.patch.object(ai_mask, "find", lambda *a, **k: (began.set(), gate.wait(10), real(*a, **k))[2]))
        dlg = self.dialog(self.items(3))
        dlg.matches.setCurrentIndex(auto_crop.ALL)
        dlg._preview()
        self.assertTrue(began.wait(10))
        dlg.matches.setCurrentIndex(auto_crop.EACH)
        self.assertTrue(dlg._finder.stopped)
        dlg._preview()  # wanted: it starts when that one has ended
        gate.set()
        _wait(lambda: dlg._finder is None)
        self.assertEqual((len(self.one), len(self.each)), (1, 3))
        dlg.prompt.setText("cat")
        dlg._preview()
        dlg.matches.setCurrentIndex(auto_crop.ALL)
        self.assertFalse(dlg._finder.stopped)
        _wait(lambda: dlg._finder is None)
        self.assertEqual((len(self.one), len(self.each)), (1, 6))
        self.assertIsNotNone(dlg.preview._box)

    def test_other_words_forget_the_matches_and_a_typed_one_alone_does_not(self):
        dlg = self.dialog(self.items(1))
        self.search(dlg)
        dlg._step(1)
        dlg._toggle()
        dlg.prompt.setText("cat")
        self.assertEqual(dlg.preview.tiles, [])
        dlg.prompt.setText("dog")
        self.assertEqual(self.numbers(dlg), [0, 1, 2])
        dlg.prompt.setText("cat")
        dlg.matches.setCurrentIndex(auto_crop.ALL)
        self.search(dlg)
        self.assertEqual(dlg._each, {})
        dlg.matches.setCurrentIndex(auto_crop.EACH)
        dlg.prompt.setText("dog")
        self.search(dlg)
        self.assertEqual(self.numbers(dlg), [1, 2, 3])
        dlg._undo()  # those steps were for the matches from before
        self.assertEqual(self.numbers(dlg), [1, 2, 3])

    def test_a_crop_without_words_keeps_what_was_done_to_the_matches(self):
        its = self.items(2)
        its[1].box = HandBox((0, 0, 400, 400), (H, W))
        dlg = self.dialog(its)
        self.search(dlg)
        dlg._step(1)
        dlg._toggle()
        before = self.numbers(dlg)
        self.assertIn(0, before)
        dlg.prompt.setText("")
        self.assertEqual(list(self.crop(dlg)), ["1_1.png"])
        dlg.prompt.setText("dog")
        self.assertEqual(self.numbers(dlg), before)

    def test_limits_padding_and_divisible_by_never_search(self):
        dlg = self.dialog(self.items(1))
        self.search(dlg)
        for change in (lambda: dlg.at_most.setValue(2), lambda: dlg.smallest.setValue(300),
                       lambda: dlg.padding.setValue(10), lambda: dlg.divisible.setValue(64),
                       lambda: dlg.aspect.setCurrentIndex(1)):
            change()
            self.assertTrue(dlg.preview.tiles)
            self.search(dlg)
        self.assertEqual(len(self.each), 1)


class PictureTests(_Screen):
    def test_the_line_and_the_buttons_say_what_is(self):
        self.hits[0] = [*THREE, (131, 50, 231, 250, 0.5), (0, 0, 10, 10), (380, 0, 390, 200)]
        dlg = self.dialog(self.items(1))
        self.search(dlg)
        self.assertEqual(dlg.preview._message, "3 matches · 3 will be saved · not counted: 2 too small, 1 found twice")
        self.assertFalse(dlg.leave_btn.isEnabled() or dlg.back_btn.isEnabled() or dlg.draw_btn.isVisible())
        self.assertIn("Click a match to select it", dlg.note.text())
        _click(dlg.preview, 100, 300)
        self.assertIn("crop 1: 400 × 800", dlg.preview._message)
        self.assertEqual((dlg.leave_btn.isEnabled(), dlg.leave_btn.text()), (True, "Leave out"))
        dlg.leave_btn.click()
        self.assertEqual((self.numbers(dlg), dlg.leave_btn.text()), ([0, 1, 2], "Take back"))
        self.assertIn("3 matches · 2 will be saved · selected: left out", dlg.preview._message)
        self.assertIn("Not saved", dlg.note.text())
        dlg.leave_btn.click()
        self.assertEqual(self.numbers(dlg), [1, 2, 3])

    def test_clicks_and_keys(self):
        dlg = self.dialog(self.items(1))
        self.search(dlg)
        view = dlg.preview
        _click(view, 1200, 600)
        self.assertEqual((view.selected.number, self.numbers(dlg)), (3, [1, 2, 3]))  # selecting leaves nothing out
        _click(view, 1200, 600)
        self.assertEqual(self.numbers(dlg), [1, 2, 0])
        view.setFocus()
        QTest.keyClick(view, Qt.Key_PageUp)
        QTest.keyClick(view, Qt.Key_PageUp)
        QTest.keyClick(view, Qt.Key_PageUp)
        self.assertEqual(view.selected.number, 1)
        QTest.keyClick(view, Qt.Key_Space)
        self.assertEqual(self.numbers(dlg), [0, 1, 0])
        for want in ([1, 2, 0], [1, 2, 3], [1, 2, 3]):
            QTest.keyClick(view, Qt.Key_Z, Qt.ControlModifier)
            self.assertEqual(self.numbers(dlg), want)

    def test_a_box_adjusted_undone_and_given_back(self):
        dlg = self.dialog(self.items(1))
        self.search(dlg)
        view = dlg.preview
        _drag(view, (440, 600), (500, 600))  # the right side of the first, not selected before
        t = view.selected
        self.assertEqual((t.number, t.by_hand, t.box[:2]), (1, True, (40, 200)))
        self.assertTrue(abs(t.box[2] - 500) < 4)
        self.assertIn("set by hand", view._message)
        self.assertIsNone(dlg.items[0].box)  # the picture has no box of its own, and the session gets none
        view.setFocus()
        for again in (False, True, True):
            app.sendEvent(view, QKeyEvent(QEvent.KeyPress, Qt.Key_Down, Qt.NoModifier, "", again))
        self.assertEqual(view.selected.box[1], 203)
        QTest.keyClick(view, Qt.Key_Z, Qt.ControlModifier)
        self.assertEqual(view.selected, t)  # a held key is one step
        self.assertTrue(dlg.back_btn.isEnabled())
        QTest.keyClick(view, Qt.Key_Delete)
        self.assertEqual((view.selected.box, view.selected.by_hand), ((40, 200, 440, 1000), False))
        self.assertFalse(dlg.back_btn.isEnabled())
        QTest.keyClick(view, Qt.Key_Z, Qt.ControlModifier)
        self.assertEqual(view.selected, t)
        dlg.aspect.setCurrentIndex(dlg.aspect.findData("1:1"))
        self.assertIn("outside Shape limit (1:1)", dlg.note.text())
        dlg.back_btn.click()
        self.assertNotIn("outside", dlg.note.text())

    def test_a_selection_that_does_not_count_any_more_is_gone(self):
        self.hits[0] = [*THREE, (360, 0, 390, 60, 0.3)]
        dlg = self.dialog(self.items(1))
        self.search(dlg)
        self.assertEqual(self.numbers(dlg), [1, 2, 3, 4])
        dlg._step(-1)
        self.assertEqual(dlg.preview.selected.number, 4)
        dlg.at_most.setValue(3)
        self.assertEqual((dlg._selected, dlg.preview.selected, dlg.leave_btn.isEnabled()), (None, None, False))
        QTest.keyClick(dlg.preview, Qt.Key_Space)
        dlg._toggle()
        dlg.at_most.setValue(20)
        self.assertEqual((self.numbers(dlg), dlg.preview.selected), ([1, 2, 3, 4], None))

    def test_near_duplicates(self):
        self.hits[0] = [*THREE, (131, 50, 231, 250, 0.5)]
        dlg = self.dialog(self.items(2))
        self.search(dlg)
        self.assertTrue(dlg.near_box.isVisibleTo(dlg))
        dlg.near_box.click()
        self.assertEqual((self.numbers(dlg), dlg.near_box.isChecked()), ([1, 2, 3, 4], True))
        self.go(dlg, 1)
        self.assertFalse(dlg.near_box.isVisibleTo(dlg))  # nothing was found twice here
        self.go(dlg, 0)
        self.assertTrue(dlg.near_box.isChecked())
        dlg._undo()
        self.assertEqual((self.numbers(dlg), dlg.near_box.isChecked()), ([1, 2, 3], False))

    def test_going_to_another_picture_selects_nothing(self):
        dlg = self.dialog(self.items(2))
        self.search(dlg)
        dlg._step(1)
        dlg._toggle()
        self.go(dlg, 1)
        self.assertEqual((dlg.preview.selected, self.numbers(dlg)), (None, [1, 2, 3]))
        self.go(dlg, 0)
        self.assertEqual((dlg.preview.selected, self.numbers(dlg)), (None, [0, 1, 2]))

    def test_a_new_box_can_be_drawn_where_nothing_counts(self):
        self.hits = {0: [], 1: [(0, 0, 10, 10)]}
        its = self.items(2)
        dlg = self.dialog(its)
        self.search(dlg)
        self.assertIn("Nothing found for “dog”. You can draw a box.", dlg.preview._message)
        self.assertEqual(dlg.info.text(), "Checked 2 of 2 · nothing found in 1.")
        self.go(dlg, 1)
        self.assertIn("1 match, but too small (see Smallest match)", dlg.preview._message)
        self.assertTrue(dlg.draw_btn.isEnabled())
        _drag(dlg.preview, (100, 100), (600, 600))
        self.assertIsNotNone(its[1].box)
        self.assertEqual(list(self.crop(dlg)), ["1_1.png"])

    def test_its_own_box_counts_instead_of_the_matches_until_it_is_given_back(self):
        its = self.items(2)
        its[0].box = own = HandBox((100, 200, 500, 800), (H, W))
        dlg = self.dialog(its)
        self.search(dlg)
        self.assertEqual((len(self.each), dlg.preview.tiles, dlg.preview._box), (1, [], own.box))
        self.assertTrue(dlg.draw_btn.isEnabled())
        self.assertEqual(self.crop(dlg)["0_1.png"], (600, 400))
        self.assertNotIn("0_2.png", self.files())
        dlg.back_btn.click()
        self.search(dlg)
        self.assertEqual(self.numbers(dlg), [1, 2, 3])
        dlg._step(1)
        dlg._toggle()
        dlg._undo()
        self.assertEqual((self.numbers(dlg), its[0].box), ([1, 2, 3], None))
        dlg._undo()
        self.assertEqual((dlg.preview.tiles, its[0].box), ([], own))

    def test_undo_in_another_choice_leaves_the_matches_steps(self):
        its = self.items(1)
        dlg = self.dialog(its)
        self.search(dlg)
        dlg._step(1)
        dlg._toggle()
        dlg.matches.setCurrentIndex(auto_crop.ALL)
        dlg._undo()
        self.assertIsNone(its[0].box)
        dlg.matches.setCurrentIndex(auto_crop.EACH)
        self.assertEqual(self.numbers(dlg), [0, 1, 2])
        dlg._undo()
        self.assertEqual(self.numbers(dlg), [1, 2, 3])

    def test_the_smallest_screen_shows_all_of_it(self):
        self.hits[0] = [*THREE, (131, 50, 231, 250, 0.5)]
        dlg = self.dialog(self.items(2))
        self.search(dlg)
        dlg._step(1)
        dlg.preview.setFocus()
        dlg.resize(dlg.minimumSizeHint())
        for _ in range(5):
            app.processEvents()
        self.assertGreaterEqual(dlg.preview.height(), dlg.preview.minimumHeight())
        self.assertGreaterEqual(dlg.note.height(), dlg.note.heightForWidth(dlg.note.width()))
        self.assertLess(dlg.note.geometry().bottom(), dlg.strip.geometry().top())
        for w in (dlg.leave_btn, dlg.back_btn, dlg.near_box):
            self.assertGreaterEqual(w.width(), w.minimumSizeHint().width())
            self.assertTrue(dlg.rect().contains(w.geometry()))


class CropTests(_Screen):
    def test_numbers_on_screen_are_those_of_the_files(self):
        its = self.items(1)
        dlg = self.dialog(its)
        self.search(dlg)
        dlg._step(1)
        dlg._toggle()
        dlg._step(1)
        dlg.preview.setFocus()
        QTest.keyClick(dlg.preview, Qt.Key_Down, Qt.ShiftModifier)
        dlg.divisible.setValue(16)
        tiles = [t for t in dlg.preview.tiles if t.number]
        self.crop(dlg)
        self.assertEqual(sorted(self.files()), ["0_1.png", "0_2.png"])
        picture = cv2.imread(str(its[0].path))
        for t in tiles:
            x0, y0, x1, y1 = t.box
            np.testing.assert_array_equal(cv2.imread(str(self.out / f"0_{t.number}.png")), picture[y0:y1, x0:x1])
        self.assertEqual([title for title, _ in self.said], ["Auto crop"])
        self.assertIn("Saved 2 crops from 1 picture to\n", self.said[0][1])
        self.assertTrue(dlg.cropped)

    def test_all_are_searched_before_anything_is_named_or_saved(self):
        its = self.items(3)
        self.hits = {0: [], 1: RuntimeError("no room"), 2: THREE[:2]}
        dlg = self.dialog(its)
        seen = []
        real = each_crop.plan_names
        self.patch(mock.patch.object(auto_crop, "plan_names",
                                     lambda *a: (seen.append((len(self.each), self.files())), real(*a))[1]))
        self.assertEqual(list(self.crop(dlg)), ["2_1.png", "2_2.png"])
        self.assertEqual((seen, len(self.asked_folder)), ([(3, {})], 1))
        text = self.said[-1][1]
        self.assertIn("Saved 2 crops from 1 picture to", text)
        self.assertIn("No crop from 1 picture:\n• 0.png: nothing found", text)
        self.assertIn("Problems:\n• 1.png: no room", text)
        self.crop(dlg)  # only the one that failed is searched again
        self.assertEqual(len(self.each), 4)
        self.assertIn("1_3.png", self.files())

    def test_no_crop_at_all(self):
        self.hits = {0: [], 1: [(0, 0, 10, 10)]}
        dlg = self.dialog(self.items(3))
        self.search(dlg)
        self.go(dlg, 2)
        for _ in range(3):
            dlg._step(1)
            dlg._toggle()
        self.assertEqual(self.crop(dlg), {})
        (_, text), = self.said
        self.assertIn("No crop was saved.", text)
        self.assertIn("No crop from 3 pictures:\n• 0.png: nothing found\n• 1.png: every match is too small\n"
                      "• 2.png: you left every match out", text)
        self.assertFalse(dlg.cropped)

    def test_cancel_during_the_search_saves_nothing(self):
        its = self.items(3)
        real, dlg = ai_mask.find_each, self.dialog(its)

        def cancel(*a, **k):
            if len(self.each) == 1:
                began.set()
                gate.wait(10)
            return real(*a, **k)

        gate, began = threading.Event(), threading.Event()
        self.addCleanup(gate.set)
        self.patch(mock.patch.object(ai_mask, "find_each", cancel))
        dlg._crop()
        progress = dlg.findChild(QProgressDialog)
        _wait(lambda: began.is_set() and "Looking in 1.png (2 of 3)" in progress.labelText())
        progress.canceled.emit()  # as its button does
        self.assertEqual(dlg.info.text(), "Stopping…")
        self.assertFalse(dlg.crop_btn.isEnabled())
        dlg._crop()  # not a second one beside it
        gate.set()
        _wait(lambda: dlg._finder is None)
        self.assertEqual((len(self.each), self.files(), dlg.info.text()), (2, {}, "Stopped. Nothing was saved."))
        self.assertEqual((self.boxes, len(self.asked_folder)), ([], 1))
        self.assertFalse(any(d.isVisible() for d in dlg.findChildren(QProgressDialog)))
        self.assertTrue(dlg.crop_btn.isEnabled())
        self.crop(dlg)
        self.assertEqual(len(self.each), 3)  # what was found stays

    def test_cancel_during_the_crops_keeps_what_is_written(self):
        dlg = self.dialog(self.items(3))
        real = imageio.save

        def save(dst, *a):
            real(dst, *a)
            if dst.name == "1_2.png":
                dlg._cropper.cancel()

        with mock.patch.object(imageio, "save", save):
            self.crop(dlg)
        self.assertEqual(sorted(self.files()), ["0_1.png", "0_2.png", "0_3.png", "1_1.png", "1_2.png"])
        self.assertIn("Stopped. Saved 5 crops from 2 pictures to", self.said[-1][1])

    def test_nothing_goes_on_inside_the_progress_window(self):
        """QProgressDialog.setValue() handles waiting signals: the end of a search was handled in there, and deleted
        that very window."""
        real = ai_mask.find_each
        self.patch(mock.patch.object(ai_mask, "find_each", lambda *a, **k: (time.sleep(0.07), real(*a, **k))[1]))
        dlg = self.dialog(self.items(3))
        with mock.patch.object(QProgressDialog, "setValue", side_effect=AssertionError) as set_value:
            dlg._crop()
            progress, seen = dlg._following[0], set()
            _wait(lambda: (seen.add(progress.value()), dlg._cropper is not None)[1])
            self.assertTrue(seen > {0, 1}, seen)  # it does show how far it is
            _wait(lambda: dlg._cropper is None)
        set_value.assert_not_called()
        self.assertEqual(len(self.files()), 9)

    def test_closing_during_the_search(self):
        its = self.items(3)
        gate, began, real = threading.Event(), threading.Event(), ai_mask.find_each
        self.addCleanup(gate.set)
        self.patch(mock.patch.object(ai_mask, "find_each",
                                     lambda *a, **k: (began.set(), gate.wait(10), real(*a, **k))[2]))
        dlg = self.dialog(its)
        dlg._crop()
        self.assertTrue(began.wait(10))
        finder, progress = dlg._finder, dlg._following[0]
        start = time.time()
        dlg.done(0)
        self.assertLess(time.time() - start, 2)
        self.assertFalse(progress.isVisible())
        gate.set()
        finder.wait()
        for _ in range(5):
            app.processEvents()
        self.assertEqual((len(self.each), self.files(), self.boxes, dlg._each), (1, {}, [], {}))
        auto_crop.finish_searches()

    def test_closing_when_the_search_has_just_ended(self):
        dlg = self.dialog(self.items(2))
        dlg._crop()
        dlg._finder.wait()  # its last signals are waiting
        dlg.done(0)
        for _ in range(5):
            app.processEvents()
        self.assertEqual((self.files(), self.boxes, dlg._cropper), ({}, [], None))

    def test_closing_during_the_crops(self):
        dlg = self.dialog(self.items(2))
        self.search(dlg)
        gate, began, real = threading.Event(), threading.Event(), imageio.save
        self.addCleanup(gate.set)

        def save(dst, *a):
            if dst.name == "0_2.png":
                began.set()
                gate.wait(10)
            real(dst, *a)

        with mock.patch.object(imageio, "save", save):
            dlg._crop()
            _wait(began.is_set)
            cropper = dlg._cropper
            dlg.done(0)
            self.assertTrue(dlg.cropped)  # a file is there
            gate.set()
            cropper.wait()
        for _ in range(5):
            app.processEvents()
        self.assertEqual((sorted(self.files()), self.boxes), (["0_1.png", "0_2.png"], []))
        auto_crop.finish_searches()

    def test_a_picture_that_has_another_size_now(self):
        its = self.items(3)
        its[2].box = HandBox((100, 200, 500, 800), (H, W))
        dlg = self.dialog(its)
        self.search(dlg)
        for i in (0, 2):
            self.write(f"{i}.png", (800, 800), seed=i)
        self.assertEqual(sorted(self.crop(dlg)), ["1_1.png", "1_2.png", "1_3.png"])
        text = self.said[-1][1]
        self.assertIn("0.png now has another size than when its matches were found. Crop it again.", text)
        self.assertIn("2.png now has another size than when its crop box was set", text)
        self.assertIsNone(its[2].box)
        self.assertNotIn(id(its[0]), dlg._each)
        self.crop(dlg)
        self.assertEqual(len(self.each), 4)  # that one, again; now also the one that had a box
        self.assertIn("0_3.png", self.files())

    def test_a_file_that_is_gone_or_unreadable(self):
        its = self.items(3)
        dlg = self.dialog(its)
        self.search(dlg)
        its[0].path.unlink()
        its[1].path.write_bytes(b"nothing")
        self.assertEqual(sorted(self.crop(dlg)), ["2_1.png", "2_2.png", "2_3.png"])
        self.assertIn("0.png: The file is not there any more.", self.said[-1][1])
        self.assertIn("Saved 3 crops from 1 picture", self.said[-1][1])

    def test_without_words_only_own_boxes(self):
        its = self.items(3)
        its[1].box = HandBox((100, 200, 500, 800), (H, W))
        self.assertEqual(self.crop(self.dialog(its, "")), {"1_1.png": (600, 400)})
        self.assertEqual(self.each, [])
        self.assertIn("2 pictures were skipped", self.said[-1][1])

    def test_the_cleanup_and_the_choices_go_to_the_crops(self):
        dlg = self.dialog(self.items(1))
        dlg.cleanup.setChecked(True)
        with mock.patch.object(batch, "crop_each", side_effect=batch.crop_each) as each:
            self.crop(dlg)
        args = each.call_args.args
        self.assertEqual((args[3], args[4], args[8], args[9]), ("balanced", G, False, (H, W)))

    def test_thousands_that_fail_at_once(self):
        its = [ImageItem(self.tmp / "gone" / f"{i}.png") for i in range(3000)]
        dlg = auto_crop.AutoCropDialog(its, G, "balanced")
        self.addCleanup(lambda: dlg._open and dlg.done(0))
        dlg.matches.setCurrentIndex(auto_crop.EACH)
        dlg.prompt.setText("dog")
        start = time.time()
        dlg._crop()
        _wait(lambda: dlg._finder is None and dlg._cropper is None, 60)
        self.assertLess(time.time() - start, 40)
        self.assertIn("and 2990 more", self.boxes[-1][1])


class NameTests(_Screen):
    """What the numbered files are called, and what is asked about those that are there."""

    def names(self, wanted, **more):
        return each_crop.plan_names(wanted, self.out, **more)

    @staticmethod
    def called(names):
        return [[p.name for p in files] for files in names.paths]

    def put(self, *names):
        for name in names:
            (self.out / name).write_bytes(b"x")

    def test_a_second_run_offers_to_replace_the_first(self):
        dlg = self.dialog(self.items(2))
        first = self.crop(dlg)
        self.assertEqual(len(self.said), 1)
        self.assertEqual(self.crop(dlg), first)
        self.assertEqual([t for t, _ in self.said], ["Replace files?", "Auto crop"])
        self.assertIn("6 file(s) with the same name already exist", self.said[0][1])
        self.no = ("Replace",)
        stamps = [p.stat().st_mtime_ns for p in self.out.iterdir()]
        self.crop(dlg)
        self.assertEqual(([p.stat().st_mtime_ns for p in self.out.iterdir()], len(self.said)), (stamps, 1))

    def test_files_of_an_earlier_run(self):
        its = self.items(2)
        dlg = self.dialog(its)
        self.crop(dlg)
        (self.out / "0_3.txt").write_text("old")
        dlg._step(1)
        dlg._toggle()  # two now
        self.go(dlg, 1)
        for _ in range(3):
            dlg._step(1)
            dlg._toggle()  # none of the second picture
        self.no = ("earlier run",)
        before = {p: p.stat().st_mtime_ns for p in self.out.iterdir()}
        self.crop(dlg)
        title, text = self.said[-1]
        self.assertEqual(title, "Files from an earlier run?")
        self.assertIn("5 files in that folder may be from an earlier run", text)
        self.assertIn("• 0_3.png\n• 0_3.txt\n• 1_1.png\n• 1_2.png\n• 1_3.png\n", text)
        self.assertEqual({p: p.stat().st_mtime_ns for p in self.out.iterdir()}, before)
        self.no = ()
        self.crop(dlg)
        self.assertEqual(len(list(self.out.iterdir())), 7)  # nothing is deleted
        self.assertIn("Saved 2 crops from 1 picture", self.said[-1][1])

    def test_the_first_crops_are_told_when_the_names_move_on(self):
        it = ImageItem(self.write("photo.png"))
        dlg = self.dialog([it])
        self.crop(dlg)
        (self.out / "photo_2.png").rename(self.out / "photo_2.txt")  # its caption is left: no new crop may get it
        self.assertEqual(len(self.crop(dlg)), 5)
        self.assertEqual([t for t, _ in self.said], ["Files from an earlier run?", "Auto crop"])
        self.assertIn("• photo_1.png\n• photo_2.txt\n• photo_3.png\n", self.said[0][1])
        names = self.names([(it, 3)], file_types="png")
        self.assertEqual(names.leftovers, ["photo_1.png", "photo_2.txt", "photo_3.png"])
        self.put("photo_prepared_2.txt")
        (self.out / "photo_prepared_2.png").unlink()
        names = self.names([(it, 3)])
        self.assertEqual((names.paths[0][0].name, len(names.leftovers)), ("photo_prepared_2_1.png", 6))

    def test_the_lists_own_pictures_are_no_leftovers_and_never_replaced(self):
        for i, name in enumerate(("photo.png", "photo_1.png", "photo_7.png")):
            self.write(f"out/{name}", seed=i)
        self.put("photo_7.txt", "photo_9.png")
        library = [ImageItem(self.out / name) for name in ("photo.png", "photo_1.png", "photo_7.png")]
        names = self.names([(library[0], 2)], others=library)
        self.assertEqual((self.called(names), names.leftovers),
                         ([["photo_prepared_1.png", "photo_prepared_2.png"]], ["photo_9.png"]))
        names = self.names([(library[1], 2)], others=library)
        self.assertEqual(self.called(names), [["photo_1_1.png", "photo_1_2.png"]])
        names = self.names([(library[0], 2)], others=[library[0]])  # photo_1 is not in the list: it is replaced
        self.assertEqual((self.called(names), names.leftovers),
                         ([["photo_1.png", "photo_2.png"]], ["photo_7.png", "photo_7.txt", "photo_9.png"]))

    def test_a_picture_whose_file_is_not_there_keeps_its_name(self):
        gone = ImageItem(self.out / "photo_2.jpg", state=MISSING)
        it = ImageItem(self.tmp / "photo.png")
        names = self.names([(it, 2)], others=[it, gone])
        self.assertEqual(self.called(names), [["photo_prepared_1.png", "photo_prepared_2.png"]])
        self.put("photo_5.txt")
        gone.path = self.out / "photo_5.jpg"
        self.assertEqual(self.names([(it, 1)], others=[it, gone]).leftovers, [])

    @unittest.skipUnless(hasattr(os, "symlink") and os.name != "nt", "needs links")
    def test_a_link_to_a_picture_of_the_list_is_not_written_through(self):
        it = ImageItem(self.write("photo.png"))
        os.symlink(it.path, self.out / "photo_1.png")
        self.assertEqual(self.called(self.names([(it, 1)])), [["photo_prepared_1.png"]])

    def test_captions_that_are_there(self):
        it = ImageItem(self.write("photo.png"))
        self.put("photo_2.txt")  # no picture beside it: a new crop would get it
        names = self.names([(it, 2)])
        self.assertEqual((self.called(names), names.captioned), ([["photo_prepared_1.png", "photo_prepared_2.png"]], 0))
        self.put("photo_2.png", "photo_1.png")
        names = self.names([(it, 2)])
        self.assertEqual((self.called(names), names.captioned), ([["photo_1.png", "photo_2.png"]], 1))
        (self.tmp / "photo.txt").write_text("mine")
        dlg = self.dialog([it])
        dlg.at_most.setValue(2)
        self.crop(dlg)
        self.assertIn("1 of the crops there has a caption. It stays as it is, and may not fit the new crop.\n\n"
                      "2 file(s) with the same name already exist", self.said[0][1])
        self.assertIn("Check that they fit", self.said[-1][1])
        self.assertEqual((self.out / "photo_2.txt").read_bytes(), b"x")
        self.assertEqual([p.name for p in self.out.glob("*.txt")], ["photo_2.txt"])  # none copied

    def test_the_same_picture_twice_and_two_of_one_name(self):
        it = ImageItem(self.write("a/photo.png"))
        twice, other = ImageItem(it.path), ImageItem(self.write("b/Photo.png", seed=5))
        dlg = self.dialog([it, twice, other])
        dlg.at_most.setValue(1)
        self.assertEqual(sorted(self.crop(dlg)), ["Photo_prepared_2_1.png", "photo_1.png", "photo_prepared_1.png"])

    def test_the_type_of_the_files(self):
        its = [ImageItem(self.tmp / name) for name in ("a.tif", "b.jfif", "c.heic", "d.avif")]
        wanted = [(it, 1) for it in its]
        self.assertEqual(self.called(self.names(wanted, file_types=batch.TRAINING, as_png={its[3]})),
                         [["a_1.png"], ["b_1.jpg"], ["c_1.jpg"], ["d_1.png"]])
        self.assertEqual(self.called(self.names(wanted, file_types=batch.KEEP))[0], ["a_1.tif"])
        self.put("a_1.png")  # from a run with the other choice: both would share a caption
        self.assertEqual(self.called(self.names(wanted, file_types=batch.KEEP))[0], ["a_prepared_1.tif"])

    def test_thousands_are_fast_and_a_folder_that_is_not_there_is_no_problem(self):
        self.put(*(f"p{i}_{n}.jpg" for i in range(1000) for n in (1, 2, 5)))
        its = [ImageItem(self.tmp / f"p{i}.jpg") for i in range(3000)]
        start = time.perf_counter()
        names = self.names([(it, 3) for it in its], others=its)
        self.assertLess(time.perf_counter() - start, 3)
        self.assertEqual((names.paths[5][2].name, len(names.leftovers)), ("p5_3.jpg", 1000))
        self.assertEqual(each_crop.plan_names([(its[0], 1)], self.out / "no").leftovers, [])


if __name__ == "__main__":
    unittest.main()
