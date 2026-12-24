"""Choosing among the pictures of the list (rulz/ui/showing.py, cards.py): the sizes and prints that come with the
thumbnails, the Show filter, look-alikes, Copy and Paste settings, Save selected. Offscreen; settings and folders are
temporary ones."""
import os
import tempfile
import threading
import time
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
os.environ["RULZ_SEND_DIR"] = ""  # Send to looks nowhere: never the real %APPDATA%\RulZ AI Tools Suite folder
os.environ["RULZ_EVENTS_DIR"] = ""
_tmp = tempfile.TemporaryDirectory()
os.environ["LOCALAPPDATA"] = str(Path(_tmp.name) / "local")  # never the real data folder

import cv2  # noqa: E402
import numpy as np  # noqa: E402
from PySide6.QtCore import QEvent, QPoint, QSettings, Qt  # noqa: E402
from PySide6.QtTest import QTest  # noqa: E402
from PySide6.QtWidgets import QApplication, QMessageBox, QToolTip  # noqa: E402

from rulz import checks, config  # noqa: E402

_settings = QSettings(str(Path(_tmp.name) / "settings.ini"), QSettings.IniFormat)
config.settings = lambda: _settings  # never the real registry

from rulz.shadows import ShadowEdit, Stroke  # noqa: E402
from rulz.ui import cards, main_window, receive, showing, theme, workers  # noqa: E402
from rulz.ui.main_window import MainWindow, _thumb_key  # noqa: E402
from rulz.ui.showing import ALIKE, ALL, OWN, SMALL, UNOPENED  # noqa: E402
from rulz.ui.workers import MISSING, ImageItem, ThumbLoad  # noqa: E402

app = QApplication.instance() or QApplication([])
theme.apply(app)

PAINTED = ShadowEdit((Stroke(((0.1, 0.2), (0.3, 0.4)), 0.05),), 60, 30)
BIG, LITTLE = (2000, 1500), (640, 480)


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


def _settle(seconds=0.3):
    end = time.time() + seconds
    while time.time() < end:
        app.processEvents()
        time.sleep(0.005)


def _picture(seed, width=800, height=600):
    small = np.random.default_rng(seed).integers(30, 226, (6, 8, 3), dtype=np.uint8)
    return cv2.resize(small, (width, height), interpolation=cv2.INTER_CUBIC)


def _hash(n):
    """64 bits that differ from those of any other n in far more than the few bits of a look-alike."""
    return int(np.random.default_rng(n).integers(0, 2 ** 63))


class _Base(unittest.TestCase):
    def setUp(self):
        config.settings = lambda: _settings
        config.settings().clear()
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.tmp = Path(tmp.name)
        self.boxes, self.answer = [], QMessageBox.Yes
        for name in ("question", "information", "warning"):
            self.patch(mock.patch.object(QMessageBox, name, self._box))
        self.patch(mock.patch.object(QMessageBox, "exec",
                                     lambda box: self.boxes.append((box.windowTitle(), box.text())) or 0))
        self.win = self.window()

    def patch(self, patcher):
        self.addCleanup(patcher.stop)
        return patcher.start()

    def _box(self, _parent, title, text, *_a, **_k):
        self.boxes.append((title, text))
        return self.answer

    def window(self):
        w = MainWindow()
        w.resize(1000, 800)
        w.show()
        self.addCleanup(w.close)
        return w

    def fill(self, n, start=0, **values):
        """n pictures without files: each value is the same for all, or a function of the number."""
        thumb = np.zeros((30, 40, 3), np.uint8)
        out = []
        for i in range(start, start + n):
            it = ImageItem(Path(f"/none/p{i:04d}.jpg"), key=f"/none/p{i:04d}.jpg", thumb=thumb, size=BIG)
            for name, v in values.items():
                setattr(it, name, v(i) if callable(v) else v)
            self.win.add_item(it)
            out.append(it)
        self.win.showing._stale = True
        self.win.list_changed()
        return out

    def files(self, *names, folder="pics", size=(80, 60)):
        where = self.tmp / folder
        where.mkdir(parents=True, exist_ok=True)
        for i, name in enumerate(names):
            ok, data = cv2.imencode(Path(name).suffix, _picture(hash((folder, name)) % 9999, *size))
            (where / name).write_bytes(data.tobytes())
        return [where / name for name in names]

    def load(self, paths):
        self.win.add_paths(paths)
        _wait(lambda: all(it.thumb is not None or it.error for it in self.win.items))

    def shown(self):
        """Rows of the cards that show, as the grid has it; the window's own idea must be the same."""
        grid = self.win.grid
        rows = [row for row in range(grid.count()) if not grid.isRowHidden(row)]
        self.assertEqual(rows, list(self.win.showing.rows()))
        self.assertEqual(rows, [i for i, it in enumerate(self.win.items) if not it.hidden])
        self.assertEqual([grid.item(i).data(main_window.ITEM_ROLE) for i in range(grid.count())], self.win.items)
        return rows

    def select(self, *rows):
        self.win.grid.select_rows(sorted(rows))

    def selected(self):
        return sorted(i.row() for i in self.win.grid.selectionModel().selectedIndexes())

    def status(self):
        return self.win.statusBar().currentMessage()

    def groups(self, *groups, n):
        """n pictures of which those in each group (its largest first) look alike."""
        prints = {}
        for g, group in enumerate(groups):
            for place, row in enumerate(group):
                prints[row] = checks.Print(_hash(g), 2000 - 100 * place, 1000 - 50 * place)
        return self.fill(n, fingerprint=lambda i: prints.get(i, checks.Print(_hash(100 + i), 900, 900)))


# ---- what comes with a thumbnail -----------------------------------------------------------------------------
class ThumbTests(_Base):
    def job(self, path, side=100):
        got = []
        it = ImageItem(path)
        ThumbLoad(it, SimpleNamespace(done=SimpleNamespace(emit=lambda *a: got.append(a))), side).run()
        self.assertIsInstance(got[0][1], np.ndarray, got[0][1])
        return it, got[0][1]

    def test_the_full_size_comes_along_also_of_a_turned_or_reduced_jpeg(self):
        path = self.tmp / "a.jpg"
        cv2.imwrite(str(path), _picture(1, 1600, 1200))
        it, thumb = self.job(path)
        self.assertEqual((it.size, thumb.shape), ((1600, 1200), (75, 100, 3)))
        data = path.read_bytes()
        exif = b"Exif\0\0MM\0*\0\0\0\x08\0\x01\x01\x12\0\x03\0\0\0\x01\0\x06\0\0\0\0\0\0"
        path.write_bytes(data[:2] + b"\xff\xe1" + (len(exif) + 2).to_bytes(2, "big") + exif + data[2:])
        it, thumb = self.job(path)
        self.assertEqual((it.size, thumb.shape), ((1200, 1600), (100, 75, 3)))
        self.assertEqual((it.fingerprint.width, it.fingerprint.height), (1200, 1600))

    def test_a_picture_that_cannot_be_read_has_neither(self):
        bad = self.tmp / "bad.jpg"
        bad.write_bytes(b"no picture")
        it, got = ImageItem(bad), []
        ThumbLoad(it, SimpleNamespace(done=SimpleNamespace(emit=lambda *a: got.append(a)))).run()
        self.assertIsInstance(got[0][1], Exception)
        self.assertEqual((it.size, it.fingerprint), (None, None))

    def cut_out(self, name, hidden, dtype=np.uint8):
        """One cut-out of thin strands; only the colors in its clear areas differ."""
        rng = np.random.default_rng(5)
        color = _picture(5, 1200, 900)
        alpha = np.zeros((900, 1200), np.uint8)
        for _ in range(160):
            a, b = (tuple(int(v) for v in rng.integers(0, (1200, 900))) for _ in range(2))
            cv2.line(alpha, a, b, 255, 3)
        color[alpha == 0] = hidden if hidden is not None else 0
        if hidden is None:  # a loud pattern
            clear = _picture(77, 1200, 900)
            color[alpha == 0] = clear[alpha == 0]
        img = np.dstack([color, alpha])
        if dtype == np.uint16:
            img = img.astype(np.uint16) * 257
        path = self.tmp / name
        cv2.imwrite(str(path), img)
        return path

    def test_colors_hidden_in_clear_areas_do_not_change_the_print(self):
        jobs = [self.job(self.cut_out(f"{i}.png", hidden, dtype)) for i, (hidden, dtype) in enumerate(
            ((0, np.uint8), (255, np.uint8), ((0, 0, 255), np.uint8), (None, np.uint8), (255, np.uint16)))]
        prints = [it.fingerprint for it, _ in jobs]
        self.assertIsNotNone(prints[0])
        self.assertLessEqual(max((p.hash ^ prints[0].hash).bit_count() for p in prints), 1)
        self.assertEqual(checks.look_alikes(prints), [[0, 1, 2, 3, 4]])
        # made from the thumbnail itself they differ: the hidden colors are in its edges
        plain = [checks.fingerprint(thumb, 1200, 900) for _, thumb in jobs]
        self.assertGreater(max((p.hash ^ plain[0].hash).bit_count() for p in plain), checks.MAX_DISTANCE)
        self.assertEqual(jobs[0][1].shape, (75, 100, 4))  # the thumbnail that shows stays as it was

    def test_no_memory_for_the_print_leaves_the_thumbnail(self):
        path = self.cut_out("a.png", 0)
        with mock.patch.object(workers.checks, "to_gray", side_effect=MemoryError):
            it, thumb = self.job(path)
        self.assertEqual((it.fingerprint, it.size, thumb.shape), (None, (1200, 900), (75, 100, 4)))

    def test_what_a_picture_keeps_is_small(self):
        import sys
        it, _ = self.job(self.files("a.jpg", size=(1600, 1200))[0])
        parts = [it.size, *it.size, it.fingerprint, it.fingerprint.hash]  # the numbers are shared
        self.assertLess(sum(map(sys.getsizeof, parts)) + 4 * 8, 300)


# ---- the marks -----------------------------------------------------------------------------------------------
class MarkTests(_Base):
    def test_small_follows_the_training_size_which_is_kept(self):
        a, b, c = self.fill(3, size=lambda i: ((1024, 819), (1024, 820), None)[i])
        show = self.win.showing
        self.assertEqual((show.target, [show.is_small(it) for it in (a, b, c)]), (1024, [True, False, False]))
        self.assertEqual([show.target_box.itemData(i) for i in range(show.target_box.count())], list(checks.TARGETS))
        show.target_box.setCurrentIndex(show.target_box.findData(2048))
        show.target_box.activated.emit(show.target_box.currentIndex())
        self.assertEqual([show.is_small(it) for it in (a, b, c)], [True, True, False])
        self.assertEqual(self.window().showing.target, 2048)
        for damaged in ("x", 1000, -5, [1]):
            config.settings().setValue(showing.TARGET_KEY, damaged)
            self.assertEqual(showing.stored_target(), 1024)

    def test_the_marks_of_a_card(self):
        a, b, c = self.fill(3, size=LITTLE, fingerprint=lambda i: checks.Print(_hash(0), 900 - i, 900 - i))
        b.state = workers.CHANGED
        marks = self.win.grid.itemDelegate()._marks
        self.assertEqual(marks(a), [("Small", True)])
        self.assertEqual(marks(b), [("Changed", True), ("Small", True)])
        self.win.showing.choose(ALIKE)
        self.assertEqual(marks(a), [("Small", True), ("Alike 1 · 1 of 3", False)])
        self.assertEqual(marks(b), [("Changed", True), ("Small", True), ("Alike 1 · 2 of 3", False)])
        self.win.showing.choose(ALL)
        self.assertEqual(marks(a), [("Small", True)])

    def test_no_mark_leaves_the_picture_or_covers_another(self):
        """Whatever the picture's shape: inside the picture's room, so never on the name or the badge."""
        a, b = self.fill(2, size=LITTLE, state=workers.CHANGED, custom={"color": 9},
                         fingerprint=checks.Print(_hash(0), 640, 480))
        self.win.showing.choose(ALIKE)
        delegate = self.win.grid.itemDelegate()
        shapes = (600, 800), (800, 600), (4, 800), (800, 4), (300, 800)
        for shape, wide in [(shape, wide) for shape in shapes for wide in (False, True)]:  # also in a very wide font
            it_thumb = np.full((shape[1] // 4 or 1, shape[0] // 4 or 1, 3), 90, np.uint8)
            for it in (a, b):
                it.preview = main_window.QPixmap.fromImage(workers.imageio.to_qimage(it_thumb))
            drawn = []
            with mock.patch.object(delegate, "_paint_mark", lambda p, text, mark, warning: drawn.append((text, mark))), \
                    mock.patch.object(delegate, "_mark_width", (lambda *_: 250) if wide else delegate._mark_width):
                self.win.grid.viewport().grab()
            card = drawn[:3]
            self.assertEqual([t for t, _ in card], ["Changed", "Small", "Alike 1 · 1 of 2"], shape)
            r = self.win.grid.visualItemRect(self.win.grid.item(0)).adjusted(5, 5, -5, -5)
            room = r.adjusted(cards.PAD, cards.PAD, -cards.PAD, -cards.PAD - 44)
            for i, (_, mark) in enumerate(card):
                self.assertTrue(room.contains(mark.toAlignedRect()), (shape, mark, room))
                self.assertFalse(any(mark.intersects(other) for _, other in card[i + 1:]), shape)

    def test_the_marks_leave_not_found_free(self):
        it, = self.fill(1, size=LITTLE, state=MISSING)
        it.preview = main_window.QPixmap.fromImage(workers.imageio.to_qimage(np.zeros((40, 190, 3), np.uint8)))
        delegate, drawn = self.win.grid.itemDelegate(), {}
        with mock.patch.object(delegate, "_paint_mark", lambda p, text, mark, warning: drawn.update({text: mark})):
            self.win.grid.viewport().grab()
        self.assertEqual(set(drawn), {"Not found", "Small"})
        self.assertFalse(drawn["Not found"].intersects(drawn["Small"]))

    def test_the_card_shows_the_size_and_its_tooltip_says_what_the_marks_mean(self):
        a, b = self.fill(2, size=LITTLE, fingerprint=checks.Print(_hash(0), 640, 480))
        self.assertEqual(cards.size_text(a), "640 × 480")
        self.win.showing.choose(ALIKE)
        told = []
        with mock.patch.object(QToolTip, "showText", lambda pos, text, *_: told.append(text)):
            view = self.win.grid
            at = view.visualItemRect(view.item(1)).center()
            from PySide6.QtGui import QHelpEvent
            app.sendEvent(view.viewport(), QHelpEvent(QEvent.ToolTip, at, view.viewport().mapToGlobal(at)))
        self.assertEqual(len(told), 1)
        self.assertTrue(told[0].startswith(str(b.path)))
        self.assertIn("training at 1024", told[0])
        self.assertIn("look before you remove", told[0])


# ---- the filter ----------------------------------------------------------------------------------------------
class FilterTests(_Base):
    def test_each_filter_shows_its_pictures_in_the_lists_order(self):
        its = self.fill(8, size=lambda i: LITTLE if i in (1, 6) else BIG)
        its[2].custom["color"] = 5
        its[4].shadow = PAINTED
        its[3].error, its[5].state = "no", MISSING
        for value, rows in ((SMALL, [1, 6]), (OWN, [2, 4]), (UNOPENED, [3, 5]), (ALIKE, []), (ALL, list(range(8)))):
            self.win.showing.choose(value)
            self.assertEqual(self.shown(), rows, value)
        self.assertEqual(self.win.items, its)

    def test_the_counter_and_the_box(self):
        self.fill(5, size=lambda i: LITTLE if i < 2 else BIG)
        show = self.win.showing
        self.assertEqual(show.count.text(), "")
        self.assertEqual([show.box.itemText(i) for i in range(show.box.count())],
                         ["All", "Too small", "Look-alikes", "Own settings", "Could not open"])
        show.box.setCurrentIndex(show.box.findData(SMALL))
        show.box.activated.emit(show.box.currentIndex())
        self.assertEqual(show.count.text(), "2 of 5 shown")
        self.assertIn("5 images", self.win.count_label.text())
        self.win.items[4].thumb = None
        show.update_count()
        self.assertEqual(show.count.text(), "2 of 5 shown  ·  1 still loading")

    def test_the_filter_is_not_remembered(self):
        self.fill(2)
        self.win.showing.choose(SMALL)
        self.assertEqual(self.window().showing.filter, ALL)

    def test_the_bar_does_not_change_its_size(self):
        self.fill(4, fingerprint=checks.Print(_hash(0), 640, 480))
        _settle(0.1)
        w = self.win
        before = (w.minimumSizeHint().width(), w.grid.mapTo(w, QPoint(0, 0)), w.global_rows["color"].width())
        for value, _ in showing.FILTERS:
            w.showing.choose(value)
            w.showing.count.setText("12345 of 54321 shown  ·  54321 still loading")
            _settle(0.05)
            self.assertEqual((w.minimumSizeHint().width(), w.grid.mapTo(w, QPoint(0, 0)),
                              w.global_rows["color"].width()), before, value)

    def test_hidden_pictures_are_deselected_and_the_current_card_shows(self):
        self.fill(10, size=lambda i: LITTLE if i in (2, 3, 8) else BIG)
        w = self.win
        w.grid.setCurrentRow(5)
        self.select(1, 2, 5, 8)
        w.showing.choose(SMALL)
        self.assertEqual((self.selected(), w.grid.currentRow()), ([2, 8], 8))
        w.showing.choose(ALL)
        self.assertEqual(self.selected(), [2, 8])  # nothing comes back selected unseen
        w.grid.setCurrentRow(9)
        w.showing.choose(SMALL)
        self.assertEqual(w.grid.currentRow(), 8)
        w.showing.choose(UNOPENED)  # none
        self.assertEqual((self.selected(), w.grid.currentRow(), self.shown()), ([], -1, []))

    def test_keys_go_to_shown_cards_only(self):
        self.fill(40, size=lambda i: LITTLE if i % 7 == 3 else BIG)
        w = self.win
        w.showing.choose(SMALL)
        rows = self.shown()
        w.grid.setCurrentRow(rows[0])
        w.grid.setFocus()
        for key, row in ((Qt.Key_Right, rows[1]), (Qt.Key_End, rows[-1]), (Qt.Key_Left, rows[-2]),
                         (Qt.Key_Home, rows[0])):
            QTest.keyClick(w.grid, key)
            self.assertEqual(w.grid.currentRow(), row, key)
        QTest.keyClick(w.grid, Qt.Key_End, Qt.ShiftModifier)
        self.assertEqual(self.selected(), rows)
        w.grid.clearSelection()
        QTest.keyClick(w.grid, Qt.Key_A, Qt.ControlModifier)
        self.assertEqual(self.selected(), rows)
        w.showing.choose(ALL)
        QTest.keyClick(w.grid, Qt.Key_A, Qt.ControlModifier)
        self.assertEqual(self.selected(), list(range(40)))

    def test_new_pictures_wait_until_they_match(self):
        self.fill(3, size=LITTLE)
        w = self.win
        w.showing.choose(SMALL)
        paths = self.files("small.png") + self.files("big.png", size=(1500, 1100))
        w.add_paths(paths)
        self.assertEqual(self.shown(), [0, 1, 2])
        self.assertIn("The filter shows only the pictures that match it.", self.status())
        _wait(lambda: all(it.thumb is not None for it in w.items))
        _wait(lambda: len(w.showing.rows()) == 4)
        _settle(0.2)
        self.assertEqual(self.shown(), [0, 1, 2, 3])
        self.assertEqual(w.showing.count.text(), "4 of 5 shown")

    def test_one_that_no_longer_matches_stays_until_the_filter_is_chosen_again(self):
        its = self.fill(4, custom=lambda i: {"color": 5} if i < 3 else {})
        w = self.win
        w.showing.choose(OWN)
        w._reset_rows([w.grid.item(1)])
        its[3].custom["detail"] = 4  # as from a paste
        w._update_counts()
        _settle(0.2)
        self.assertEqual(self.shown(), [0, 1, 2, 3])
        w.showing.box.activated.emit(w.showing.box.currentIndex())  # the same choice once more
        self.assertEqual(self.shown(), [0, 2, 3])

    def test_a_picture_reset_in_the_editor_stays_until_the_editor_is_left(self):
        its = self.fill(5, custom=lambda i: {"color": 5} if i in (0, 2, 4) else {})
        w = self.win
        w.showing.choose(OWN)
        w._open(2)
        self.assertEqual(w.editor.counter.text(), "2 / 3")
        w.editor._reset_all()
        _settle(0.2)
        self.assertEqual((self.shown(), w.editor.item, w.editor.counter.text()), ([0, 2, 4], its[2], "2 / 3"))
        w._show_library()
        self.assertEqual((self.shown(), w.grid.currentRow(), self.selected()), ([0, 4], 4, []))

    def test_the_editor_goes_through_the_shown_pictures(self):
        self.fill(9, size=lambda i: LITTLE if i in (1, 4, 7) else BIG)
        w = self.win
        w.showing.choose(SMALL)
        w.items[4].state = MISSING  # shown, but there is nothing to open
        w._open(1)
        self.assertEqual((w.editor.counter.text(), w.editor.prev_btn.isEnabled()), ("1 / 3", False))
        w._navigate(1)
        self.assertEqual((w.editor.item, w.editor.counter.text()), (w.items[7], "3 / 3"))
        self.assertFalse(w.editor.next_btn.isEnabled())
        w._navigate(1)
        self.assertIs(w.editor.item, w.items[7])

    def test_the_view_does_not_jump_when_cards_come_in(self):
        its = self.fill(200, size=lambda i: LITTLE if i % 2 else BIG)
        w = self.win
        w.showing.choose(SMALL)
        bar = w.grid.verticalScrollBar()
        bar.setValue(bar.maximum() // 2 + 30)
        top = w.grid.indexAt(QPoint(0, 0)).row()
        y = w.grid.visualItemRect(w.grid.item(top)).top()
        for it in its[:21]:
            it.size = LITTLE  # above the view
        w.showing.soon()
        _wait(lambda: len(w.showing.rows()) == 111)
        self.assertEqual(w.grid.visualItemRect(w.grid.item(top)).top(), y)
        top = w.grid.indexAt(QPoint(0, 0)).row()  # another card is the first of that line now
        w.showing.choose(ALL)
        self.assertEqual(w.grid.visualItemRect(w.grid.item(top)).top(), y)
        bar.setValue(0)
        w.showing.choose(SMALL)
        self.assertEqual((bar.value(), w.grid.indexAt(QPoint(0, 0)).row()), (0, 0))

    def test_what_could_not_open_and_is_found_again_loses_its_error(self):
        path, = self.files("a.png")
        self.load([path])
        it, = self.win.items
        self.win._on_thumb(it, ValueError("x"))
        self.assertTrue(it.error)
        self.win.load_thumbs([it])
        _wait(lambda: it.error is None)

    def test_clear_says_what_is_hidden_and_a_new_list_shows_whole(self):
        self.fill(5, size=lambda i: LITTLE if i else BIG)
        w = self.win
        w.showing.choose(SMALL)
        self.answer = QMessageBox.No
        w._clear()
        self.assertIn("Also the one the filter hides.", self.boxes[-1][1])
        self.assertEqual(len(w.items), 5)
        self.answer = QMessageBox.Yes
        w._clear()
        self.assertEqual((w.items, w.showing.filter, w.showing.box.currentData()), ([], ALL, ALL))
        self.fill(5, start=10)
        self.assertEqual(self.shown(), [0, 1, 2, 3, 4])

    def test_pictures_from_another_app_say_the_filter_is_on(self):
        self.fill(2)
        w = self.win
        w.showing.choose(OWN)
        w._on_listed(receive.Incoming("X", self.files("n.png")))
        _wait(lambda: len(w.items) == 3 and not w._adding)
        self.assertIn(showing.FILTER_NOTE, self.status())


class ActionTests(_Base):
    """What is done to pictures is done to the shown ones, except Save all."""

    def setUp(self):
        super().setUp()
        self.its = self.fill(6, size=lambda i: LITTLE if i % 2 else BIG, custom=lambda i: {"color": 5})
        self.win.showing.choose(SMALL)

    def test_remove(self):
        w = self.win
        w.grid.setCurrentRow(5)
        self.select(0, 1, 5)  # row 0 is hidden, whoever selected it
        w._remove_selected()
        self.assertEqual(w.items, [self.its[i] for i in (0, 2, 3, 4)])
        self.assertEqual((self.shown(), w.showing.count.text()), ([2], "1 of 4 shown"))
        self.assertEqual(w.grid.currentRow(), 2)

    def test_reset_all(self):
        w = self.win
        self.assertEqual(w.reset_all.text().strip(), "Reset shown to global")
        w._reset_all()
        self.assertEqual([bool(it.custom) for it in self.its], [True, False] * 3)
        self.assertFalse(w.reset_all.isEnabled())  # nothing left to reset among those shown
        w.showing.choose(ALL)
        self.assertEqual((w.reset_all.text().strip(), w.reset_all.isEnabled()), ("Reset all to global", True))

    def test_reset_all_can_be_pressed_when_something_comes_into_view(self):
        w = self.win
        w.showing.set_target(512)
        self.assertEqual((self.shown(), w.reset_all.isEnabled()), ([], False))
        w.showing.set_target(1024)
        self.assertEqual((self.shown(), w.reset_all.isEnabled()), ([1, 3, 5], True))

    def test_the_menu_leaves_what_was_hidden_while_it_was_open(self):
        w = self.win
        w.showing.choose(ALL)
        self.select(0, 1)
        menu = w._card_menu(w.grid.item(1))
        w.showing.choose(SMALL)
        next(a for a in menu.actions() if a.text() == "Use global settings").trigger()
        self.assertEqual([bool(it.custom) for it in self.its[:2]], [True, False])

    def test_remove_many_keeps_the_others_hidden(self):
        w = self.win
        self.fill(60, start=6, size=lambda i: LITTLE if i % 2 else BIG)
        w.showing.choose(SMALL)
        keep = self.its[1]
        self.select(*range(3, 66, 2))
        w._remove_selected()
        self.assertEqual(len(w.items), 66 - 32)
        self.assertEqual([w.items[row] for row in self.shown()], [keep])

    def test_auto_crop_with_nothing_shown_says_so(self):
        w = self.win
        w.showing.set_target(512)
        w._auto_crop()
        self.assertIn("No picture shows", self.status())

    def test_auto_crop_takes_the_shown_ones(self):
        w = self.win
        taken = []

        class Dialog:
            cropped = False

            def __init__(self, items, *_a, library, **_k):
                taken.append((items, library))

            exec = deleteLater = lambda self: None

        with mock.patch.object(main_window, "AutoCropDialog", Dialog), \
                mock.patch.object(main_window, "ensure_crop_ready", lambda _: True), \
                mock.patch.object(main_window.QThreadPool, "globalInstance"):
            w._auto_crop()
            self.select(3)
            w._auto_crop()
        self.assertEqual([t[0] for t in taken], [self.its[1::2], [self.its[3]]])
        self.assertTrue(all(t[1] is w.items for t in taken))  # the hidden ones' names are kept free


class PreviewTests(_Base):
    """The previews and their limit go by the cards that show."""

    def settle(self):
        w = self.win
        _settle(0.15)
        _wait(lambda: not w._in_flight and not w._render_queue)
        _settle(0.1)

    def on_view(self):
        w = self.win
        view = w.grid.viewport().rect()
        return [it for row, it in enumerate(w.items)
                if not it.hidden and view.intersects(w.grid.visualItemRect(w.grid.item(row)))]

    def test_every_shown_card_gets_its_preview_and_the_limit_holds(self):
        self.fill(600, size=lambda i: LITTLE if i % 3 == 0 else BIG)
        w = self.win
        bar = w.grid.verticalScrollBar()
        self.settle()
        limit = None
        for value in (SMALL, ALL, SMALL):
            w.showing.choose(value)
            for at in (0, bar.maximum() // 2, bar.maximum()):
                bar.setValue(at)
                self.settle()
                on_view = self.on_view()
                self.assertGreater(len(on_view), 3)
                for it in on_view:
                    self.assertIsNotNone(it.preview, (value, at, it.path))
                    self.assertEqual(it.preview_key, _thumb_key(it, w.globals))
                held = [it for it in w.items if it.preview is not None]
                self.assertFalse([it for it in held if it.hidden])
                limit = limit or (len(on_view) + 8) * (2 * main_window.NEAR_SCREENS + 2)
                self.assertLess(len(held), limit)

    def test_a_few_far_apart_cards_all_get_theirs(self):
        self.fill(500, size=lambda i: LITTLE if i in (0, 250, 499) else BIG)
        w = self.win
        self.settle()
        w.showing.choose(SMALL)
        self.settle()
        self.assertEqual([i for i, it in enumerate(w.items) if it.preview is not None], [0, 250, 499])
        w._on_global("color", 30)
        self.settle()
        self.assertTrue(all(w.items[i].preview_key == _thumb_key(w.items[i], w.globals) for i in (0, 250, 499)))

    def test_nothing_is_made_when_no_card_shows(self):
        self.fill(300)
        w = self.win
        self.settle()
        w.showing.choose(OWN)
        w._queue_render(w.items)
        self.settle()
        self.assertEqual([it for it in w.items if it.preview is not None], [])


# ---- look-alikes ---------------------------------------------------------------------------------------------
class AlikeTests(_Base):
    def test_the_groups_and_their_marks(self):
        self.groups([4, 1, 7], [2, 3], n=9)
        w = self.win
        w.showing.choose(ALIKE)
        self.assertEqual(self.shown(), [1, 2, 3, 4, 7])
        self.assertEqual([w.showing.alike_text(w.items[i]) for i in self.shown()],
                         ["Alike 1 · 2 of 3", "Alike 2 · 1 of 2", "Alike 2 · 2 of 2", "Alike 1 · 1 of 3",
                          "Alike 1 · 3 of 3"])
        self.assertTrue(w.showing.select_btn.isVisible())
        w.showing.choose(ALL)
        self.assertFalse(w.showing.select_btn.isVisible())

    def test_all_but_the_largest_and_then_remove(self):
        its = self.groups([4, 1, 7], [2, 3], n=9)
        w = self.win
        w.showing.choose(ALIKE)
        w.showing.select_btn.click()
        self.assertEqual(self.selected(), [1, 3, 7])
        self.assertIn("Selected 3 pictures", self.status())
        self.assertIn("never deletes files", self.status())
        w._remove_selected()
        self.assertEqual(w.items, [its[i] for i in (0, 2, 4, 5, 6, 8)])
        self.assertFalse(w.showing.select_btn.isEnabled())
        self.assertEqual(self.shown(), [1, 2])  # the largest ones stay in view until the filter is chosen again
        w.showing.choose(ALIKE)
        self.assertEqual(self.shown(), [])

    def test_it_says_when_work_would_go_too(self):
        its = self.groups([4, 1, 7], n=9)
        its[7].shadow = PAINTED
        its[4].custom = {"color": 5}  # the largest stays
        w = self.win
        w.showing.choose(ALIKE)
        w.showing.select_btn.click()
        self.assertIn("painted areas of 1 of them would go", self.status())

    def test_a_picture_that_changed_leaves_its_group(self):
        """Its new file has no print (a flat picture), or can't be read."""
        its = self.groups([4, 1, 7], n=9)
        w = self.win
        w.showing.choose(ALIKE)
        its[4].fingerprint = None
        w.showing.learnt(its[4])
        _wait(lambda: its[4].alike is None)
        w.showing.select_all_but_largest()
        self.assertEqual(self.selected(), [7])
        gone = its[1]
        ThumbLoad(gone, w._emitter).run()  # there is no such file
        self.assertEqual((gone.size, gone.fingerprint), (None, None))
        _wait(lambda: not w.showing.groups)

    def test_a_group_without_its_largest_is_never_selected_whole(self):
        """The rest may not even look like each other; and with the largest gone, one of them must stay."""
        self.groups([4, 1, 7], [2, 3], n=9)
        w = self.win
        w.showing.choose(ALIKE)
        self.select(4)
        w._remove_selected()
        w.showing.select_all_but_largest()
        self.assertEqual(self.selected(), [3])
        _wait(lambda: len(w.showing.groups) == 2)  # looked at again a moment later
        w.showing.select_all_but_largest()
        self.assertEqual(self.selected(), [3, 6])
        self.assertEqual(w.showing.alike_text(w.items[1]), "Alike 1 · 1 of 2")

    def test_the_marks_are_right_at_once_when_one_goes(self):
        self.groups([4, 1, 7], n=9)
        w = self.win
        w.showing.choose(ALIKE)
        self.select(1)
        w._remove_selected()
        self.assertEqual([w.showing.alike_text(w.items[i]) for i in (3, 6)], ["Alike 1 · 1 of 2", "Alike 1 · 2 of 2"])

    def test_a_new_picture_joins_its_group(self):
        self.groups([1, 2], n=4)
        w = self.win
        w.showing.choose(ALIKE)
        self.fill(1, start=4, fingerprint=checks.Print(_hash(0), 3000, 1500))
        _wait(lambda: len(w.showing.rows()) == 3)
        self.assertEqual(w.showing.alike_text(w.items[4]), "Alike 1 · 1 of 3")

    def test_files_end_to_end(self):
        big, small, other = self.tmp / "big.png", self.tmp / "small.jpg", self.tmp / "other.jpg"
        cv2.imwrite(str(big), _picture(1, 1600, 1200))
        cv2.imwrite(str(small), cv2.resize(_picture(1, 1600, 1200), (640, 480), interpolation=cv2.INTER_AREA))
        cv2.imwrite(str(other), _picture(2, 1600, 1200))
        self.load([small, other, big])
        w = self.win
        w.showing.choose(ALIKE)
        self.assertEqual(self.shown(), [0, 2])
        w.showing.select_all_but_largest()
        w._remove_selected()
        self.assertEqual([it.path for it in w.items], [other, big])
        self.assertTrue(small.exists())

    def test_many_are_compared_off_the_windows_thread(self):
        self.groups([40, 10], n=showing.LOOK_HERE + 1)
        w = self.win
        threads, gate, real = [], threading.Event(), checks.look_alikes
        self.addCleanup(gate.set)

        def slow(prints):
            threads.append(threading.get_ident())
            gate.wait(20)
            return real(prints)

        with mock.patch.object(checks, "look_alikes", slow):
            w.showing.choose(ALIKE)
            self.assertEqual((len(self.shown()), w.showing.count.text()), (len(w.items), showing.LOOKING))
            self.select(40)
            w._remove_selected()  # while they are compared
            gate.set()
            _wait(lambda: not w.showing._choosing)
            self.assertEqual(self.shown(), [])  # its group has lost its largest
            self.assertNotIn(threading.get_ident(), threads)

    def test_another_choice_while_they_are_compared_wins(self):
        self.groups([40, 10], n=showing.LOOK_HERE + 1)
        w = self.win
        gate, real = threading.Event(), checks.look_alikes
        self.addCleanup(gate.set)
        with mock.patch.object(checks, "look_alikes", lambda prints: (gate.wait(20), real(prints))[1]):
            w.showing.choose(ALIKE)
            w.showing.choose(OWN)
            gate.set()
            _wait(lambda: not w.showing._looking)
            self.assertEqual((w.showing.filter, self.shown()), (OWN, []))
            w.showing.choose(ALIKE)
            self.assertEqual(self.shown(), [10, 40])  # known already

    def test_closing_waits_for_the_thread(self):
        self.groups([40, 10], n=showing.LOOK_HERE + 1)
        self.win.showing.choose(ALIKE)
        self.win.close()
        _settle(0.1)
        self.assertEqual(self.win.showing._pool.activeThreadCount(), 0)


# ---- the card's menu -----------------------------------------------------------------------------------------
class SettingsTests(_Base):
    def actions(self, row):
        menu = self.win._card_menu(self.win.grid.item(row))
        self.addCleanup(menu.deleteLater)
        return {a.text().split("\t")[0]: a for a in menu.actions() if a.text()}

    def test_the_menu(self):
        self.fill(4, custom=lambda i: {"color": 3} if i == 1 else {})
        self.select(0)
        self.assertEqual(list(self.actions(0)), [
            "Open", "Copy settings", "Paste settings (1)", "Auto crop (1)…", "Save selected (1)…",
            "Remove from list (1)"])
        self.assertFalse(self.actions(0)["Paste settings (1)"].isEnabled())
        self.actions(0)["Copy settings"].trigger()
        self.select(1, 2)
        actions = self.actions(1)
        self.assertIn("Use global settings", actions)
        self.assertEqual((actions["Copy settings"].isEnabled(), actions["Paste settings (2)"].isEnabled()),
                         (False, True))

    def test_copy_takes_the_values_as_they_are_now_and_paste_makes_them_own(self):
        a, b, c, d = self.fill(4)
        w = self.win
        w._on_global("jpeg", 30)
        a.custom["color"] = 12
        a.shadow = b.shadow = PAINTED
        b.custom["detail"] = 99
        self.select(0)
        w._copy_settings()
        self.assertEqual(self.status(), "Copied the settings of p0000.jpg: Noise 12, JPEG 30, Detail 0. Its painted "
                                        "areas are not copied: they stay with their picture.")
        a.custom.clear()
        w._on_global("jpeg", 70)  # the copy is of before
        self.select(1, 2)
        with mock.patch.object(w.remember, "changed") as changed:
            w._paste_settings()
        changed.assert_called()  # it is written down
        wanted = {"color": 12, "jpeg": 30, "detail": 0}
        self.assertEqual([it.custom for it in (a, b, c, d)], [{}, wanted, wanted, {}])
        self.assertEqual([it.shadow for it in (a, b, c, d)], [PAINTED, PAINTED, None, None])
        self.assertEqual(self.status(), "Pasted on 2 pictures: Noise 12, JPEG 30, Detail 0.")
        b.custom["color"] = 1
        self.assertEqual(c.custom["color"], 12)  # each has its own

    def test_the_keys_work_on_the_grid_only_and_leave_the_clipboard(self):
        a, b = self.fill(2, custom=lambda i: {"color": 8} if i == 0 else {})
        w = self.win
        QApplication.clipboard().setText("mine")
        w.activateWindow()
        self.assertTrue(QTest.qWaitForWindowActive(w))
        w.grid.setFocus()
        self.select(1)
        QTest.keyClick(w.grid, Qt.Key_V, Qt.ControlModifier)
        self.assertIn("Copy the settings of a picture first", self.status())
        self.select(0)
        QTest.keyClick(w.grid, Qt.Key_C, Qt.ControlModifier)
        self.select(1)
        box = w.global_rows["color"].value
        box.setFocus()
        QTest.keyClick(box, Qt.Key_V, Qt.ControlModifier)
        self.assertEqual(b.custom, {})
        w.grid.setFocus()
        QTest.keyClick(w.grid, Qt.Key_V, Qt.ControlModifier)
        self.assertEqual(b.custom["color"], 8)
        self.assertEqual(QApplication.clipboard().text(), "mine")

    def test_what_is_not_possible_is_said(self):
        self.fill(3)
        w = self.win
        for rows in ((), (0, 1)):
            self.select(*rows)
            w._copy_settings()
            self.assertEqual((self.status(), w._copied), ("Select one picture to copy its settings.", None))
        self.select(0)
        w._copy_settings()
        w.grid.clearSelection()
        w._paste_settings()
        self.assertEqual(self.status(), "Select the pictures to paste the settings on.")
        self.assertFalse(any(it.custom for it in w.items))


# ---- saving --------------------------------------------------------------------------------------------------
class SaveTests(_Base):
    def setUp(self):
        super().setUp()
        self.out = self.tmp / "out"
        self.out.mkdir()
        self.asked = []
        self.patch(mock.patch.object(main_window.QFileDialog, "getExistingDirectory",
                                     lambda _p, text, *a, **k: self.asked.append(text) or str(self.out)))

    def saved(self):
        return sorted(p.name for p in self.out.iterdir())

    def save(self, do):
        self.boxes.clear()
        do()
        _wait(lambda: self.win._saver is None)

    def test_save_selected_saves_only_those(self):
        self.load(self.files("a.png", "b.png", "c.tif"))
        self.select(0, 2)
        self.save(self.win._save_selected)
        self.assertEqual((self.saved(), self.asked), (["a.png", "c.png"], ["Save the 2 selected images to…"]))
        self.assertEqual(self.boxes[-1][0], "Save selected")
        self.assertIn("Saved 2 of 2", self.boxes[-1][1])
        self.assertNotIn("left out", self.boxes[-1][1])  # b wasn't asked for

    def test_it_never_writes_over_a_picture_that_is_not_selected(self):
        """Nor over its caption: into the folder of the others, with the same names."""
        here = self.files("a.png", "b.jpg", folder="here")
        there = self.files("a.png", "b.png", "c.png", folder="out")
        (self.out / "b.txt").write_text("of out/b.png")
        (self.tmp / "here" / "b.txt").write_text("of here/b.jpg")
        before = {p: p.read_bytes() for p in [*there, self.out / "b.txt"]}
        self.load(here + there)
        self.select(0, 1)
        self.save(self.win._save_selected)
        self.assertEqual({p: p.read_bytes() for p in before}, before)
        self.assertEqual(self.saved(), ["a.png", "a_prepared.png", "b.png", "b.txt", "b_prepared.jpg",
                                        "b_prepared.txt", "c.png"])
        self.assertEqual([t for t, _ in self.boxes], ["Save selected"])  # nothing was in the way

    def test_a_name_of_one_that_is_not_there_now_stays_free(self):
        a, b = self.files("a.png", folder="here")[0], self.files("a.png", folder="out")[0]
        self.load([a, b])
        self.win.items[1].state = MISSING
        b.unlink()
        self.select(0)
        self.save(self.win._save_selected)
        self.assertEqual(self.saved(), ["a_prepared.png"])
        self.assertNotIn("left out", self.boxes[-1][1])

    def test_a_selected_one_that_is_not_there_is_said(self):
        self.load(self.files("a.png", "b.png", "c.png"))
        self.win.items[1].state = MISSING
        self.select(0, 1)
        self.save(self.win._save_selected)
        self.assertEqual(self.saved(), ["a.png"])
        self.assertIn("1 picture was left out", self.boxes[-1][1])
        self.select(1)
        self.save(self.win._save_selected)
        self.assertIn("nothing to save", self.boxes[-1][1])

    def test_with_nothing_selected_nothing_happens(self):
        self.load(self.files("a.png"))
        self.win._save_selected()
        self.assertEqual((self.asked, self.boxes, self.win._saver), ([], [], None))

    def filtered(self):
        self.load(self.files("a.png", "b.png") + self.files("c.png", size=(1500, 1100)))
        self.win.showing.choose(SMALL)
        self.assertEqual(self.shown(), [0, 1])

    def test_save_all_ignores_the_filter_and_says_so(self):
        self.filtered()
        self.save(self.win._save_all)
        self.assertEqual(self.saved(), ["a.png", "b.png", "c.png"])
        self.assertEqual(self.boxes[0], ("Save all", "All 3 pictures are saved, also the one the filter hides. "
                                                     "Save them?"))
        self.assertEqual(len(self.boxes), 2)

        self.save(self.win._save_all)  # and again: in the question that comes anyway
        self.assertEqual(self.boxes[0], ("Replace files?", "All 3 pictures are saved, also the one the filter hides."
                                         "\n\n3 file(s) with the same name already exist in that folder. "
                                         "Replace them?"))
        self.assertEqual(len(self.boxes), 2)

    def test_one_picture_that_is_hidden(self):
        self.assertEqual(main_window.hidden_too_text(1, 1), "The filter hides the picture that is saved.")

    def test_no_means_no(self):
        self.filtered()
        self.answer = QMessageBox.No
        self.save(self.win._save_all)
        self.assertEqual((self.saved(), len(self.boxes)), ([], 1))

    def test_no_word_of_it_when_nothing_is_hidden(self):
        self.filtered()
        self.win.showing.choose(ALL)
        self.save(self.win._save_all)
        self.assertEqual([t for t, _ in self.boxes], ["Save all"])
        self.assertIn("Saved 3 of 3", self.boxes[0][1])

    def test_the_captions_question_says_it_too(self):
        self.filtered()
        (self.tmp / "pics" / "a.txt").write_text("new")
        (self.out / "a.txt").write_text("old")
        with mock.patch.object(QMessageBox, "clickedButton", lambda box: box.escapeButton()):
            self.save(self.win._save_all)
        self.assertEqual((self.boxes[0][0], self.saved()), ("Replace files?", ["a.txt"]))
        self.assertTrue(self.boxes[0][1].startswith("All 3 pictures are saved, also the one the filter hides.\n\n"))


# ---- speed ---------------------------------------------------------------------------------------------------
class BigListTests(_Base):
    N = 5000

    def test_filters_and_look_alikes_stay_quick(self):
        """Far under the limits here (about 10, 20 and 100 ms); the numbers leave room for a busy computer."""
        self.fill(self.N, size=lambda i: LITTLE if i % 3 else BIG,
                  fingerprint=lambda i: checks.Print(_hash(i // 2), 1500 - i % 2, 1000))
        w = self.win
        _settle(0.3)
        for value in (SMALL, OWN, ALL, UNOPENED, ALL):
            began = time.perf_counter()
            w.showing.choose(value)
            app.processEvents()
            self.assertLess(time.perf_counter() - began, 0.2, value)
        w.showing.choose(ALIKE)
        slowest, end = 0.0, time.time() + 30
        while w.showing._choosing and time.time() < end:
            began = time.perf_counter()
            app.processEvents()
            slowest = max(slowest, time.perf_counter() - began)
        self.assertEqual(len(w.showing.groups), self.N // 2)
        self.assertLess(slowest, 0.15)
        w.showing.select_all_but_largest()
        began = time.perf_counter()
        w._remove_selected()
        self.assertLess(time.perf_counter() - began, 2.0)
        self.assertEqual(len(w.items), self.N // 2)


if __name__ == "__main__":
    unittest.main()
