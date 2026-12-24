"""The Remove brush in the rest of the app: whatever shows, searches, saves or crops a picture of the list fills its
strokes first, and when that can't be done nothing of it is saved. Every picture here has a magenta mark under its
strokes, and no saved file may have any of it. With a stand-in for the model; settings and folders are temporary."""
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
from PySide6.QtCore import QEvent, QSettings, QThreadPool  # noqa: E402
from PySide6.QtWidgets import QApplication, QFileDialog, QMessageBox  # noqa: E402

from rulz import ai_jpeg, ai_mask, batch, config, imageio, remove  # noqa: E402

_settings = QSettings(str(Path(_tmp.name) / "settings.ini"), QSettings.IniFormat)
config.settings = lambda: _settings  # never the real registry

from rulz.ai_jpeg import Cancelled  # noqa: E402
from rulz.batch import FindSettings, Found  # noqa: E402
from rulz.crop import CropSettings  # noqa: E402
from rulz.handbox import HandBox  # noqa: E402
from rulz.matches import Match, shapes_of  # noqa: E402
from rulz.remove import NotReady, RemoveEdit  # noqa: E402
from rulz.shadows import ShadowEdit, Stroke  # noqa: E402
from rulz.ui import ai_setup, auto_crop, cards, each_crop, filling, main_window, theme, workers  # noqa: E402
from rulz.ui.main_window import MainWindow, _thumb_key  # noqa: E402
from rulz.ui.showing import OWN  # noqa: E402
from rulz.ui.workers import ImageItem  # noqa: E402

app = QApplication.instance() or QApplication([])
theme.apply(app)

H, W = 240, 320
MARK = (slice(196, 212), slice(100, 220))
EDIT = RemoveEdit((Stroke(((0.3, 0.85), (0.7, 0.85)), 0.05),))
ERASED = RemoveEdit((*EDIT.strokes, Stroke(((0.3, 0.85), (0.7, 0.85)), 0.1, True)))
ALL_OF_IT = RemoveEdit((Stroke(((0.0, 0.5), (1.0, 0.5)), 0.5),))
ZERO = {"color": 0, "jpeg": 0, "detail": 0}
CLEAN = {"color": 40, "jpeg": 30, "detail": 20}
PLAIN = CropSettings(aspect_limit="off", padding_percent=0)
BOX = (80, 150, 240, 230)  # has the mark in it
SHADOW = ShadowEdit((Stroke(((0.2, 0.3), (0.4, 0.3)), 0.05),))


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


def _picture(seed=0, h=H, w=W, marked=True):
    small = np.random.default_rng(seed).integers(80, 140, (4, 5, 3), dtype=np.uint8)
    img = cv2.resize(small, (w, h), interpolation=cv2.INTER_CUBIC)
    if marked:
        f = h / H
        img[tuple(slice(round(s.start * f), round(s.stop * f)) for s in MARK)] = (255, 0, 255)
    return img


def _marked(img) -> int:
    """How many pixels look like the mark."""
    img = imageio.to_8bit(img)[..., :3].astype(int)
    return int(((img[..., 0] - img[..., 1] > 90) & (img[..., 2] - img[..., 1] > 90)).sum())


class _Fills(unittest.TestCase):
    """The model is there, as a stand-in that fills with the mean color of what it is shown."""

    def setUp(self):
        config.settings = lambda: _settings
        _settings.clear()
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.tmp = Path(tmp.name)
        self.patch(mock.patch.dict(os.environ, LOCALAPPDATA=str(self.tmp / "data")))
        self.patch(mock.patch.object(remove, "patches", remove.Patches()))
        self.out = self.tmp / "out"
        self.out.mkdir()
        self.runs, self.problem = 0, None
        self.gate = threading.Event()
        self.gate.set()
        self.began = threading.Event()
        self.addCleanup(self.gate.set)
        self.status = remove.READY
        self.patch(mock.patch.object(remove, "status", lambda: self.status))
        self.patch(mock.patch.object(remove, "_load", self._load))
        self.addCleanup(self._ended)

    def _ended(self):
        """A job still going would keep what it fills for the next test, whose model then never runs."""
        self.gate.set()
        self.assertTrue(QThreadPool.globalInstance().waitForDone(20000))
        remove.release()

    def patch(self, patcher):
        self.addCleanup(patcher.stop)
        return patcher.start()

    def _load(self):
        if self.problem is not None:
            raise self.problem
        if self.status != remove.READY:
            raise NotReady(remove.NOT_SET_UP)
        return self._model

    def _model(self, rgb, hole):
        self.runs += 1
        self.began.set()
        self.gate.wait(20)
        out = rgb.copy()
        out[hole] = rgb[~hole].mean(axis=0)
        return out

    def write(self, name="a.png", seed=0, **more):
        path = self.tmp / name
        ok, data = cv2.imencode(path.suffix, _picture(seed, **more))
        path.write_bytes(data.tobytes())
        return path

    def check(self, path, box=None, exact=True):
        """The saved file has nothing of the mark, and (`exact`) every other pixel as it was."""
        got = imageio.load(path)
        self.assertEqual(_marked(got), 0, path)
        if exact:
            x0, y0, x1, y1 = box or (0, 0, W, H)
            painted = remove.painted_area(EDIT, H, W)[y0:y1, x0:x1]
            want = imageio.load(self.tmp / "a.png")[y0:y1, x0:x1]
            np.testing.assert_array_equal(got[~painted], want[~painted])

    def saved(self):
        return sorted(p.name for p in self.out.iterdir())


class BatchTests(_Fills):
    """Every function that writes a file, without a window."""

    def setUp(self):
        super().setUp()
        self.src = self.write()
        self.data = imageio.read(self.src)
        self.searched = []
        self.patch(mock.patch.object(ai_mask, "find", self._find))

    def _find(self, img, *_):
        self.searched.append(img.copy())
        mask = np.zeros(img.shape[:2], bool)
        x0, y0, x1, y1 = BOX
        mask[y0:y1, x0:x1] = True
        return mask, [0.9]

    def ways(self, edit=EDIT, cancel=None):
        """(name, whether pixels outside are exact, box, the call) of every way to write a file."""
        found = Found.of(self._find(np.zeros((H, W, 3), np.uint8))[0], [0.9], (H, W))
        self.searched.clear()
        hand = HandBox(BOX, (H, W))
        for title, settings, shadow in (("nothing", ZERO, None), ("clean", CLEAN, None), ("shadow", ZERO, SHADOW)):
            yield f"save, {title}", title == "nothing", None, lambda dst, s=settings, sh=shadow: batch.save_one(
                self.data, "a.png", dst, s, sh, "balanced", cancel, removed=edit)
        for title, cleanup, shadow in (("no", None, None), ("zero", ZERO, None), ("clean", CLEAN, None),
                                       ("shadow", ZERO, SHADOW)):
            exact = title in ("no", "zero")
            for how, more in (("hand", {"box": hand}), ("found", {"found": found}), ("search", {})):
                yield f"crop {how}, {title}", exact, BOX, lambda dst, m=more, c=cleanup, sh=shadow: batch.crop_one(
                    self.data, "a.png", dst, FindSettings("x"), PLAIN, "balanced", c, sh, cancel=cancel,
                    removed=edit, **m)
            yield f"each, {title}", exact, BOX, lambda dst, c=cleanup, sh=shadow: batch.crop_each(
                self.data, "a.png", [(dst, BOX)], "balanced", c, sh, cancel=cancel, removed=edit)

    def test_the_mark_is_in_no_file(self):
        for name, exact, box, write in self.ways():
            with self.subTest(name):
                dst = self.out / "x.png"
                write(dst)
                self.check(dst, box, exact)
                dst.unlink()
        self.assertEqual(len(self.searched), 4)  # and not in what was searched
        self.assertEqual([_marked(img) for img in self.searched], [0] * 4)

    def test_without_strokes_the_mark_stays(self):
        """That is what the checks here look for."""
        for name, _, _, write in self.ways(None):
            with self.subTest(name):
                write(self.out / "x.png")
                self.assertGreater(_marked(imageio.load(self.out / "x.png")), 1000)
        self.assertEqual(self.runs, 0)

    def test_when_it_cannot_be_filled_nothing_is_written(self):
        dst = self.out / "x.png"
        for problem, edit in ((NotReady("no model"), EDIT), (None, ALL_OF_IT), (ValueError("odd"), EDIT)):
            self.problem = problem
            for name, _, _, write in self.ways(edit):
                for before in (None, b"what was there"):
                    with self.subTest(name, problem=problem, before=before):
                        dst.unlink(missing_ok=True)
                        if before:
                            dst.write_bytes(before)
                        with self.assertRaises(type(problem or ValueError())):
                            write(dst)
                        self.assertEqual(dst.read_bytes() if dst.exists() else None, before)
                        self.assertEqual(len(self.saved()), 1 if before else 0)
        self.assertEqual(self.searched, [])

    def test_cancel_before_and_during_the_fill(self):
        for name, _, _, write in self.ways(cancel=lambda: True):
            with self.subTest(name), self.assertRaises(Cancelled):
                write(self.out / "x.png")
        self.assertEqual((self.saved(), self.runs), ([], 0))

    def test_strokes_that_were_all_erased_change_nothing(self):
        self.status = remove.NO_MODEL
        dst = self.out / "x.png"
        for edit in (ERASED, RemoveEdit(), RemoveEdit(EDIT.strokes[:0])):
            self.assertTrue(batch.save_one(self.data, "a.png", dst, ZERO, None, "balanced", removed=edit))
            self.assertEqual(dst.read_bytes(), self.src.read_bytes())

    def test_a_jpeg_is_not_copied_either(self):
        """A JPEG that is copied is only looked at in a small size."""
        src = self.write("b.jpg", h=4 * H, w=4 * W)
        dst = self.out / "b.jpg"
        self.assertTrue(batch.save_one(imageio.read(src), "b.jpg", dst, ZERO, None, "balanced"))
        self.assertGreater(_marked(imageio.load(dst)), 1000)
        self.assertFalse(batch.save_one(imageio.read(src), "b.jpg", dst, ZERO, None, "balanced", removed=EDIT))
        got = imageio.load(dst)
        self.assertEqual((got.shape[:2], _marked(got)), ((4 * H, 4 * W), 0))
        # a thin ring that is left over: nothing of it shows in the small size
        ring = RemoveEdit((Stroke(((0.5, 0.5),), 0.05), Stroke(((0.5, 0.5),), 0.048, True)))
        self.assertTrue(remove.painted_area(ring, 4 * H, 4 * W).any())
        self.assertFalse(remove.painted_area(ring, H // 2, W // 2).any())
        self.assertFalse(batch.save_one(imageio.read(src), "b.jpg", dst, ZERO, None, "balanced", removed=ring))

    def test_16_bits_and_transparency(self):
        img = np.dstack([_picture().astype(np.uint16) * 257, np.full((H, W), 65535, np.uint16)])
        img[:30, :, 3] = 0
        cv2.imwrite(str(self.tmp / "deep.png"), img)
        batch.save_one(imageio.read(self.tmp / "deep.png"), "deep.png", self.out / "d.png", ZERO, None, "balanced",
                       removed=EDIT)
        got = imageio.load(self.out / "d.png")
        painted = remove.painted_area(EDIT, H, W)
        self.assertEqual((got.dtype, got.shape, _marked(got)), (np.uint16, img.shape, 0))
        np.testing.assert_array_equal(got[~painted], img[~painted])
        np.testing.assert_array_equal(got[..., 3], img[..., 3])

    def test_another_size_than_the_box_is_said_before_filling(self):
        with self.assertRaises(batch.BoxMisfit):
            batch.crop_one(self.data, "a.png", self.out / "x.png", FindSettings(""), PLAIN, "balanced",
                           box=HandBox(BOX, (H + 1, W)), removed=EDIT)
        with self.assertRaises(batch.BoxMisfit):
            batch.crop_each(self.data, "a.png", [(self.out / "x.png", BOX)], "balanced", size=(H, W + 1), removed=EDIT)
        self.assertEqual(self.runs, 0)


class ItemTests(_Fills):
    def test_what_counts_as_work(self):
        it = ImageItem(Path("a.png"))
        self.assertEqual((it.edited, it.painted, it.remove_edit()), (False, False, None))
        it.remove = RemoveEdit()
        self.assertEqual((it.edited, it.remove_edit()), (False, None))
        it.remove = RemoveEdit((Stroke(((0.5, 0.5),), 0.1, True),))
        self.assertEqual((it.edited, it.painted, it.remove_edit()), (True, True, None))
        it.remove = EDIT
        self.assertEqual((it.edited, it.remove_edit()), (True, EDIT))

    def test_the_thumbnail_belongs_to_the_strokes_it_was_made_with(self):
        it = ImageItem(self.write(), thumb=np.zeros((60, 80, 3), np.uint8))
        self.assertEqual((it.fill_pending(), it.shown_thumb() is it.thumb), (False, True))
        it.remove = EDIT
        self.assertTrue(it.fill_pending() and it.shown_thumb() is it.thumb)
        full = workers.load_filled(it, EDIT)
        self.assertEqual((full.shape, _marked(full)), ((H, W, 3), 0))
        self.assertEqual((it.fill_pending(), it.shown_thumb().shape, _marked(it.shown_thumb())),
                         (False, (60, 80, 3), 0))
        it.not_filled(EDIT, NotReady("why"))
        self.assertEqual(it.fill_problem(), "")  # it is filled
        it.remove = more = RemoveEdit(EDIT.strokes * 2)
        self.assertTrue(it.fill_pending() and it.shown_thumb() is it.thumb)
        self.assertEqual(it.fill_problem(), "")  # said of other strokes
        it.not_filled(more, NotReady("why"))
        self.assertEqual((it.fill_problem(), it.unfilled[2]), ("why", True))
        it.not_filled(more, Cancelled())
        self.assertEqual((it.fill_problem(), it.unfilled[2]), (workers.STOPPED, False))
        it.remove = None
        self.assertEqual((it.fill_pending(), it.fill_problem()), (False, ""))

    def test_the_editors_job(self):
        it = ImageItem(self.write())
        it.remove = EDIT
        emitter, done, told = workers.make_fill_emitter(), [], []
        emitter.done.connect(lambda *a: done.append(a))
        emitter.progress.connect(lambda *a: told.append(a))
        workers.FillLoad(it, EDIT, emitter, "key", threading.Event()).run()
        key, (img, image) = done.pop()
        self.assertEqual((key, _marked(img), image.width(), told[0], told[-1]),
                         ("key", 0, W, ("key", 0, 1), ("key", 1, 1)))
        self.assertFalse(it.fill_pending())
        stop = threading.Event()
        stop.set()
        workers.FillLoad(it, EDIT, emitter, "key", stop).run()
        self.assertIsInstance(done.pop()[1], Cancelled)
        self.problem = NotReady("why")
        workers.FillLoad(it, RemoveEdit(EDIT.strokes * 2), emitter, 2, threading.Event()).run()
        key, e = done.pop()
        self.assertEqual((key, str(e), e.__traceback__), (2, "why", None))


class SetupTests(unittest.TestCase):
    def test_what_it_asks_for(self):
        with mock.patch.object(remove, "runtime_installed", lambda: False), \
                mock.patch.object(remove, "model_ok", lambda *a: False):
            dlg = ai_setup.RemoveSetupDialog()
            self.assertTrue(dlg.packages_needed())
            (flag, file), = dlg.requirements()
            self.assertEqual((flag, Path(file).name, Path(file).is_file()), ("-r", "requirements-remove.txt", True))
            self.assertEqual(dlg.downloads(), remove.downloads())
            steps = dlg.steps()
            self.assertEqual(len(steps), 2)
            self.assertIn("209 MB", steps[1])
        with mock.patch.object(remove, "runtime_installed", lambda: True), \
                mock.patch.object(remove, "model_ok", lambda *a: True):
            self.assertEqual((dlg.packages_needed(), dlg.steps(), dlg.downloads()), (False, [], []))
        dlg.deleteLater()

    def test_offered_only_when_it_is_not_there(self):
        for before, accepted, after, offered in (("ready", True, "ready", False), ("no_model", True, "ready", True),
                                                 ("no_model", False, "no_model", True),
                                                 ("no_package", True, "no_model", True)):
            with self.subTest(before=before, accepted=accepted), \
                    mock.patch.object(remove, "status", mock.Mock(side_effect=[before, after])), \
                    mock.patch.object(ai_setup, "_set_up", return_value=accepted) as set_up:
                self.assertEqual(ai_setup.ensure_remove_ready(None), after == "ready")
                self.assertEqual(set_up.called, offered)
                if offered:
                    self.assertIs(set_up.call_args[0][0], ai_setup.RemoveSetupDialog)


class _Window(_Fills):
    def setUp(self):
        super().setUp()
        self.boxes, self.answer, self.offers, self.accepts, self.asked = [], QMessageBox.Yes, 0, False, 0
        for name in ("question", "information", "warning"):
            self.patch(mock.patch.object(QMessageBox, name, self._box))
        self.patch(mock.patch.object(QMessageBox, "exec", lambda box: self.boxes.append(box.text()) or 0))
        self.patch(mock.patch.object(QFileDialog, "getExistingDirectory", self._folder))
        self.patch(mock.patch.object(ai_setup, "_set_up", self._set_up))
        self.patch(mock.patch.dict(os.environ, RULZ_SESSION="1"))

    def _box(self, _parent, _title, text, *_a, **_k):
        self.boxes.append(text)
        return self.answer

    def _folder(self, *_):
        self.asked += 1
        return str(self.out)

    def _set_up(self, dialog, _parent):
        self.assertIs(dialog, ai_setup.RemoveSetupDialog)
        self.offers += 1
        if self.accepts:
            self.status, self.problem = remove.READY, None
        return self.accepts

    def window(self, *paths, session=False):
        w = MainWindow()
        w.resize(1000, 800)
        self.addCleanup(w.close)
        w.show()
        if session:
            w.open_session()
        w.add_paths(paths)
        _wait(lambda: all(it.thumb is not None or it.error for it in w.items))
        return w

    def paint(self, w, *items, edit=EDIT):
        """As the editor will do it."""
        for it in items:
            it.remove = edit
            w._on_item_changed(it)

    def settled(self, w):
        def done():
            return (not w.fills._running and not w.fills._waiting and not w._render_queue and not w._in_flight
                    and not w._near_timer.isActive())
        _wait(done)

    def card(self, it):
        return _marked(imageio.to_8bit(_pixels(it.preview)))


def _pixels(pix):
    image = pix.toImage().convertToFormat(pix.toImage().Format.Format_RGB888)
    a = np.frombuffer(image.constBits(), np.uint8).reshape(image.height(), image.bytesPerLine())
    # a copy: the memory goes with the image
    return a[:, :3 * image.width()].reshape(image.height(), image.width(), 3)[..., ::-1].copy()


class GridTests(_Window):
    def test_the_card_shows_it_filled(self):
        w = self.window(self.write(), self.write("b.png", 1))
        a, b = w.items
        self.settled(w)
        self.assertGreater(self.card(a), 100)
        self.assertEqual(a.preview_key, ("color", 0, None))
        self.gate.clear()
        self.paint(w, a)
        _wait(self.began.is_set)
        _wait(lambda: a.preview_key == _thumb_key(a, w.globals))
        self.assertIn((cards.FILLING, False), w.grid.itemDelegate()._marks(a))
        self.gate.set()
        self.settled(w)
        self.assertEqual((self.card(a), w.grid.itemDelegate()._marks(a)), (0, [("Small", True)]))
        self.assertGreater(self.card(b), 100)
        self.assertGreater(_marked(a.thumb), 100)  # the original's, for look-alikes and Compare
        print_ = a.fingerprint
        self.paint(w, a, edit=None)
        self.settled(w)
        self.assertGreater(self.card(a), 100)
        self.assertEqual(a.fingerprint, print_)

    def test_pictures_without_strokes_are_not_read_again(self):
        with mock.patch.object(workers, "load_filled", side_effect=AssertionError), \
                mock.patch.object(filling, "load_filled", side_effect=AssertionError), \
                mock.patch.object(remove, "patch_key", side_effect=AssertionError):
            w = self.window(*(self.write(f"{i}.png", i) for i in range(4)))
            for it in w.items:
                it.remove = RemoveEdit()
            w._queue_render(w.items)
            self.settled(w)
            w._save_all()
            _wait(lambda: w._saver is None)
        self.assertEqual((len(self.saved()), self.offers), (4, 0))

    def test_a_card_that_cannot_be_filled_says_so(self):
        self.status = remove.NO_MODEL
        w = self.window(self.write())
        a, = w.items
        self.paint(w, a)
        self.settled(w)
        self.assertIn((cards.NOT_FILLED, True), w.grid.itemDelegate()._marks(a))
        self.assertIn(remove.NOT_SET_UP, cards.fill_tip(a))
        self.assertGreater(self.card(a), 100)
        w.fills.try_again()  # still not there: nothing is tried
        self.assertTrue(a.fill_problem())
        self.status = remove.READY
        w.fills.try_again()
        _wait(lambda: not a.fill_pending())
        self.settled(w)
        self.assertEqual(self.card(a), 0)

    def test_one_whose_file_is_gone_does_not_say_filling(self):
        self.status = remove.NO_MODEL
        w = self.window(self.write())
        a, = w.items
        self.paint(w, a)
        self.settled(w)
        a.unfilled, a.state = None, workers.MISSING
        self.assertIn((cards.NOT_FILLED, False), w.grid.itemDelegate()._marks(a))
        self.assertIn("when its file is there again", cards.fill_tip(a))

    def test_a_fill_of_the_file_as_it_was_is_dropped(self):
        path = self.write()
        a = ImageItem(path, remove=EDIT, thumb=imageio.shrink(_picture(), 80))
        filled = remove.filled

        def loaded_again_meanwhile(*args):
            a.thumb = a.thumb.copy()
            return filled(*args)

        with mock.patch.object(remove, "filled", loaded_again_meanwhile):
            workers.load_filled(a, EDIT)
        self.assertTrue(a.fill_pending())
        workers.load_filled(a, EDIT)
        self.assertFalse(a.fill_pending())

    def test_it_rests_during_a_save(self):
        w = self.window(self.write())
        a, = w.items
        w._saver = mock.Mock(isRunning=lambda: False)
        self.paint(w, a)
        _wait(lambda: not w._render_queue and not w._in_flight)
        self.assertEqual((self.runs, w.fills._running), (0, False))
        w._saver = None
        w.fills.go()
        self.settled(w)
        self.assertFalse(a.fill_pending())

    def test_painted_on_while_it_is_filled(self):
        w = self.window(self.write())
        a, = w.items
        self.gate.clear()
        self.paint(w, a, edit=RemoveEdit(EDIT.strokes[:1] + (Stroke(((0.1, 0.1),), 0.02),)))
        _wait(self.began.is_set)
        self.paint(w, a)
        self.gate.set()
        self.settled(w)
        self.assertEqual((a.filled[0], self.card(a)), (EDIT, 0))

    def test_what_the_user_stopped_is_not_filled_by_the_grid(self):
        w = self.window(self.write())
        a, = w.items
        a.not_filled(EDIT, Cancelled())
        self.paint(w, a)
        self.settled(w)
        self.assertEqual(self.runs, 0)
        self.assertIn((cards.NOT_FILLED, True), w.grid.itemDelegate()._marks(a))
        w._save_all()
        _wait(lambda: w._saver is None)
        self.check(self.out / "a.png")
        self.settled(w)
        self.assertEqual((a.fill_pending(), self.card(a), self.runs), (False, 0, 1))  # what the save kept

    def test_it_rests_while_the_editor_is_open(self):
        w = self.window(self.write(), self.write("b.png", 1))
        a, b = w.items
        w._open(0)
        self.paint(w, a, b)
        _wait(lambda: not w._render_queue and not w._in_flight)
        self.assertEqual((self.runs, w.fills._running), (0, False))
        with mock.patch.object(remove, "release") as release:
            w._show_library()
            _wait(lambda: not a.fill_pending() and not b.fill_pending())
            self.settled(w)
            self.assertTrue(release.called)  # the model goes when there is nothing left to do

    def test_opening_the_editor_stops_a_card_that_is_being_filled(self):
        w = self.window(self.write(), self.write("b.png", 1))
        self.gate.clear()
        self.paint(w, w.items[0], edit=RemoveEdit((*EDIT.strokes, Stroke(((0.1, 0.1),), 0.02))))
        _wait(self.began.is_set)
        w._open(1)
        self.gate.set()
        _wait(lambda: not w.fills._running)
        self.assertEqual((self.runs, w.items[0].fill_pending(), w.items[0].fill_problem()), (1, True, ""))
        w._show_library()
        _wait(lambda: not w.items[0].fill_pending())

    def test_closing_while_a_card_is_filled(self):
        w = self.window(self.write())
        self.gate.clear()
        self.paint(w, *w.items)
        _wait(self.began.is_set)
        threading.Timer(0.2, self.gate.set).start()
        w.close()
        self.assertFalse(w.fills._running and w.fills._pool.activeThreadCount())

    def test_strokes_are_work_of_the_user(self):
        w = self.window(self.write(), self.write("b.png", 1))
        a, _ = w.items
        self.paint(w, a)
        self.assertEqual([w.showing.is_small(a), a.edited], [True, True])
        w.grid.select_rows([0])
        w._copy_settings()
        self.assertIn("Its painted areas are not copied", w.statusBar().currentMessage())
        w.grid.select_rows([1])
        w._paste_settings()
        w._reset_all()
        self.assertEqual([it.remove for it in w.items], [EDIT, None])
        w.showing.choose(OWN)
        self.assertEqual(w.showing.items(), [a])
        self.answer = QMessageBox.No
        w._clear()
        self.assertIn("1 picture has painted areas", self.boxes[-1])

    def test_remembered(self):
        w = self.window(self.write(), session=True)
        self.paint(w, *w.items)
        self.settled(w)
        w.close()
        self.status = remove.NO_MODEL  # what was filled is kept: it needs no model
        runs, w = self.runs, self.window(session=True)
        a, = w.items
        self.assertEqual((a.remove, a.edited), (EDIT, True))
        _wait(lambda: a.thumb is not None and not a.fill_pending())
        self.settled(w)
        self.assertEqual((self.card(a), self.runs), (0, runs))


class SaveTests(_Window):
    def save(self, w, do=None):
        (do or w._save_all)()
        _wait(lambda: w._saver is None)

    def test_save_all_and_save_selected(self):
        self.write("b.png", 1)
        for clean in (0, 30):
            w = self.window(self.tmp / "a.png" if (self.tmp / "a.png").exists() else self.write(), self.tmp / "b.png")
            w._on_global("color", clean)
            self.paint(w, w.items[0])
            for do in (w._save_all, w._save_selected):
                w.grid.select_rows([0, 1])
                self.save(w, do)
                self.check(self.out / "a.png", exact=not clean)
                self.assertGreater(_marked(imageio.load(self.out / "b.png")), 1000)  # it has no strokes
                for p in self.out.iterdir():
                    p.unlink()
            w.close()

    def test_declined_setup_saves_nothing_and_asks_nothing(self):
        self.status = remove.NO_MODEL
        w = self.window(self.write(), self.write("b.png", 1))
        self.save(w)
        self.assertEqual((self.offers, len(self.saved())), (0, 2))  # no strokes: no offer
        for p in self.out.iterdir():
            p.unlink()
        self.paint(w, w.items[0])
        self.asked = 0
        self.save(w)
        self.assertEqual((self.offers, self.asked, self.saved()), (1, 0, []))
        w.grid.select_rows([1])
        self.save(w, w._save_selected)
        self.assertEqual((self.offers, self.saved()), (1, ["b.png"]))
        self.accepts = True
        self.save(w)
        self.assertEqual(self.offers, 2)
        self.check(self.out / "a.png")

    def test_a_model_that_fails_during_the_save(self):
        w = self.window(self.write(), self.write("b.png", 1))
        self.paint(w, w.items[0])
        self.settled(w)
        remove.patches = remove.Patches(self.tmp / "none")
        self.problem = NotReady("The model broke.")
        self.save(w)
        self.assertEqual(self.saved(), ["b.png"])
        self.assertIn("a.png: The model broke.", self.boxes[-1])
        self.assertIn("Saved 1 of 2", self.boxes[-1])

    def test_cancel_during_the_fill(self):
        src = self.write()
        saver = workers.SaveAll([(src, self.out / "a.png", ZERO, None)], "balanced")
        saver.removed = {self.out / "a.png": RemoveEdit((*EDIT.strokes, Stroke(((0.1, 0.1),), 0.02)))}
        got = []
        saver.finished_all.connect(lambda *a: got.append(a))
        self.gate.clear()
        saver.start()
        _wait(self.began.is_set)
        saver.cancel()
        self.gate.set()
        saver.wait()
        _wait(lambda: got)
        self.assertEqual((self.saved(), got, self.runs), ([], [(0, [])], 1))


class CropTests(_Window):
    def setUp(self):
        super().setUp()
        self.searched = []
        self.patch(mock.patch.object(ai_mask, "status", lambda: ai_mask.READY))
        self.patch(mock.patch.object(ai_mask, "warm_up_task", side_effect=AssertionError))
        self.patch(mock.patch.object(ai_mask, "find", self._find))
        self.patch(mock.patch.object(ai_mask, "find_each", self._find_each))

    def _find(self, img, *_):
        self.searched.append(_marked(img))
        mask = np.zeros((H, W), bool)
        x0, y0, x1, y1 = BOX
        mask[y0:y1, x0:x1] = True
        return mask, [0.9]

    def _find_each(self, img, *args):
        mask, _ = self._find(img)
        return mask, [Match(0.9, BOX, shapes_of(mask[None])[0])]

    def item(self, name="a.png", seed=0, edit=EDIT, thumb=True):
        path = self.write(name, seed)
        return ImageItem(path, key=str(path), size=(W, H), remove=edit,
                         thumb=imageio.shrink(_picture(seed), 80) if thumb else None)

    def dialog(self, *items, words="thing", matches=auto_crop.ALL):
        dlg = auto_crop.AutoCropDialog(list(items), ZERO, "balanced")
        dlg.show()
        self.addCleanup(lambda: dlg.done(0))
        dlg.prompt.setText(words)
        dlg.matches.setCurrentIndex(matches)
        dlg.padding.setValue(0)
        dlg.aspect.setCurrentIndex(dlg.aspect.findData("off"))
        return dlg

    def crop(self, dlg):
        dlg._crop()
        _wait(lambda: dlg._finder is None and dlg._cropper is None)

    def shows(self, dlg):
        return _marked(_pixels(dlg.preview._pix))

    def test_the_picture_shown_is_filled(self):
        a, b = self.item(), self.item("b.png", 1, None)
        self.gate.clear()
        dlg = self.dialog(a, b)
        _wait(self.began.is_set)
        self.assertGreater(self.shows(dlg), 0)
        self.assertIn("being filled", dlg.note.text())  # it shows the mark until then, and says so
        self.assertIn("still shows", dlg.strip.item(0).toolTip())
        dlg.strip.setCurrentRow(1)  # doesn't wait for the other
        _wait(lambda: id(b) in dlg._pix)
        self.assertNotIn("Remove brush", dlg.note.text())
        self.gate.set()
        _wait(lambda: dlg._filling is None)
        dlg.strip.setCurrentRow(0)
        _wait(lambda: id(a) in dlg._pix)
        self.assertEqual((self.shows(dlg), dlg._unfilled), (0, set()))
        self.assertNotIn("Remove brush", dlg.note.text())
        self.assertNotIn("still shows", dlg.strip.item(0).toolTip())
        _wait(lambda: not dlg._icon_rows)
        self.assertEqual(_marked(_pixels(dlg.strip.item(0).icon().pixmap(96, 96))), 0)

    def test_a_preview_that_cannot_be_filled_says_why(self):
        self.status = remove.NO_MODEL
        a = self.item()
        dlg = self.dialog(a)
        _wait(lambda: id(a) in dlg._pix)
        self.assertGreater(self.shows(dlg), 1000)
        self.assertIn(remove.NOT_SET_UP, dlg.note.text())
        self.assertTrue(dlg.note.property("warn"))
        dlg._preview()  # offered, declined: nothing with the mark in it is searched
        _wait(lambda: dlg._finder is None)
        self.assertEqual((self.offers, self.searched), (1, []))
        self.assertIn("Couldn't check this picture: " + remove.NOT_SET_UP, dlg.preview._message)
        self.accepts = True
        dlg._preview()
        _wait(lambda: dlg._finder is None and not self.shows(dlg))
        self.assertEqual((self.offers, self.searched), (2, [0]))
        self.assertNotIn("Remove brush", dlg.note.text())

    def test_every_way_to_crop(self):
        for matches in (auto_crop.ALL, auto_crop.BEST_ONLY, auto_crop.EACH):
            for hand in (False, True):
                for cleanup in (False, True):
                    for seen in (False, True):
                        with self.subTest(matches=matches, hand=hand, cleanup=cleanup, seen=seen):
                            a, b = self.item(), self.item("b.png", 1, None)
                            if hand:
                                a.box = HandBox(BOX, (H, W))
                            dlg = self.dialog(a, b, matches=matches)
                            dlg.cleanup.setChecked(cleanup)
                            self.searched.clear()
                            if seen:
                                dlg._preview()
                                _wait(lambda: dlg._finder is None)
                            self.crop(dlg)
                            each = "_1" if matches == auto_crop.EACH else ""
                            self.assertEqual(self.saved(), [f"a{each}.png", f"b{each}.png"])
                            self.check(self.out / f"a{each}.png", BOX)
                            self.assertGreater(_marked(imageio.load(self.out / f"b{each}.png")), 1000)
                            # b has the mark and no strokes, so only that one may be searched with it
                            self.assertEqual(sum(m > 0 for m in self.searched), 1)
                            self.assertEqual(len(self.searched), 1 if hand else 2)
                            for p in self.out.iterdir():
                                p.unlink()
                            dlg.done(0)

    def test_declined_setup_crops_nothing(self):
        self.status = remove.NO_MODEL
        for matches in (auto_crop.ALL, auto_crop.EACH):
            dlg = self.dialog(self.item(), self.item("b.png", 1, None), matches=matches)
            self.offers = self.asked = 0
            self.crop(dlg)
            self.assertEqual((self.offers, self.asked, self.saved()), (1, 0, []))
            self.assertIn("Remove brush", dlg.info.text())
            dlg.done(0)
        dlg = self.dialog(self.item("b.png", 1, None))
        self.offers = 0
        self.crop(dlg)
        self.assertEqual((self.offers, self.saved()), (0, ["b.png"]))

    def test_a_model_that_fails_during_the_crop(self):
        self.problem = NotReady("The model broke.")
        for matches in (auto_crop.ALL, auto_crop.EACH):
            for hand in (False, True):
                with self.subTest(matches=matches, hand=hand):
                    a = self.item()
                    a.box = HandBox(BOX, (H, W)) if hand else None
                    dlg = self.dialog(a, matches=matches)
                    self.crop(dlg)
                    self.assertEqual((self.saved(), self.searched), ([], []))
                    self.assertIn("a.png: The model broke.", self.boxes[-1])
                    dlg.done(0)

    def test_the_threads_can_be_cancelled_during_a_fill(self):
        two = RemoveEdit((*EDIT.strokes, Stroke(((0.1, 0.1),), 0.02)))
        a = self.item(edit=two)
        find = FindSettings("thing")
        for make in (lambda: auto_crop.FindAll([a], find),
                     lambda: auto_crop.CropAll([(a, self.out / "x.png", None, None)], find, PLAIN, "balanced"),
                     lambda: each_crop.CropEach([each_crop.EachJob(a, [(self.out / "x.png", BOX)], (H, W))], PLAIN,
                                                "balanced")):
            with mock.patch.object(remove, "patches", remove.Patches(self.tmp / "none")):
                remove.release()
                self.runs = 0
                self.gate.clear()
                self.began.clear()
                worker, got = make(), []
                if hasattr(worker, "found"):
                    worker.found.connect(lambda *x: got.append(x))
                worker.start()
                _wait(self.began.is_set)
                worker.cancel()
                self.gate.set()
                self.assertTrue(worker.wait(10000))
                app.processEvents()
                self.assertEqual((self.saved(), got, self.searched, self.runs), ([], [], [], 1))

    def test_closing_during_a_fill_does_not_wait(self):
        self.gate.clear()
        dlg = self.dialog(self.item(edit=RemoveEdit((*EDIT.strokes, Stroke(((0.1, 0.1),), 0.02)))))
        _wait(self.began.is_set)
        start = time.time()
        dlg.done(0)
        self.assertLess(time.time() - start, 2)
        self.gate.set()
        auto_crop.QThreadPool.globalInstance().waitForDone()
        app.processEvents()
        self.assertEqual(self.runs, 1)  # the second mark isn't filled any more

    def test_the_model_goes_with_the_screen(self):
        dlg = self.dialog(self.item())
        with mock.patch.object(remove, "release") as release:
            dlg.done(0)
        self.assertTrue(release.called)

    def test_the_clean_up_note(self):
        dlg = self.dialog(self.item(), self.item("b.png", 1, None))
        self.assertIn("Remove brush on 1 picture is filled either way", dlg.cleanup_note.text())
        dlg = self.dialog(self.item("b.png", 1, None))
        self.assertNotIn("Remove", dlg.cleanup_note.text())


if __name__ == "__main__":
    unittest.main()
