"""Regression tests for the wasted work, leaks and duplicate code removed in 0.12.2. Offscreen; settings go to a
temporary file, never the registry."""
import gc
import hashlib
import os
import subprocess
import sys
import tempfile
import threading
import time
import unittest
import weakref
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
os.environ["RULZ_SEND_DIR"] = ""

import cv2
import numpy as np
from PySide6.QtCore import QCoreApplication, QEvent, QMimeData, QSettings, QUrl
from PySide6.QtGui import QImage
from PySide6.QtWidgets import QApplication, QDialog, QFileDialog, QMessageBox, QWidget

from rulz import ai_jpeg, ai_mask, batch, config, imageio
from rulz.crop import CropSettings
from rulz.filters import BALANCED, process, process_crop
from rulz.shadows import ShadowEdit, Stroke

_tmp = tempfile.TemporaryDirectory()
_settings = QSettings(str(Path(_tmp.name) / "settings.ini"), QSettings.IniFormat)
config.settings = lambda: _settings  # never the real registry

from rulz.ui import ai_setup, auto_crop, main_window, theme  # noqa: E402
from rulz.ui.compare_view import CompareView  # noqa: E402
from rulz.ui.editor_page import EditorPage  # noqa: E402
from rulz.ui.workers import ImageItem, SaveAll, ThumbLoad  # noqa: E402

app = QApplication.instance() or QApplication([])
auto_crop.ensure_crop_ready = lambda _parent: True  # SAM is not set up here: the tests put their own search in its place
theme.apply(app)
G = {"color": 0, "jpeg": 0, "detail": 0}
PAINTED = ShadowEdit((Stroke(((0.3, 0.3), (0.6, 0.6)), 0.15),))


def tearDownModule():
    import shiboken6

    auto_crop.finish_searches()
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


class Pictures(unittest.TestCase):
    def test_a_qimage_owns_its_pixels_and_has_the_right_ones(self):
        rng = np.random.default_rng(1)
        for shape in ((5, 7), (5, 7, 1), (5, 7, 3), (5, 7, 4)):
            for dtype in (np.uint8, np.uint16):
                img = rng.integers(0, np.iinfo(dtype).max, shape, dtype, endpoint=True)
                eight = imageio.to_8bit(img).copy()
                q = imageio.to_qimage(img)
                img[...] = 0  # the QImage must not look at the array any more
                got = np.frombuffer(q.constBits(), np.uint8).reshape(5, 7, 4)
                if shape[2:] == (4,):
                    self.assertEqual(q.format(), QImage.Format_ARGB32_Premultiplied)
                    want = cv2.cvtColor(eight, cv2.COLOR_RGBA2mRGBA)
                else:
                    self.assertEqual(q.format(), QImage.Format_RGB32)
                    want = cv2.cvtColor(eight, cv2.COLOR_BGR2BGRA if shape[2:] == (3,) else cv2.COLOR_GRAY2BGRA)
                np.testing.assert_array_equal(got, want)

    def test_processing_never_changes_the_picture_it_is_given(self):
        rng = np.random.default_rng(2)
        for dtype in (np.uint8, np.uint16, np.float32):
            for shape in ((64, 80), (64, 80, 3), (64, 80, 4)):
                img = rng.random(shape).astype(np.float32)
                if dtype != np.float32:
                    img = (img * np.iinfo(dtype).max).astype(dtype)
                before = img.copy()
                out = process(img, {"color": 30, "jpeg": 30, "detail": 30}, BALANCED)
                np.testing.assert_array_equal(img, before)
                self.assertEqual((out.dtype, out.shape), (img.dtype, img.shape))

    def test_a_crop_is_cleaned_up_as_the_whole_picture_is(self):
        rng = np.random.default_rng(4)
        box = (90, 40, 210, 130)
        for shape in ((240, 320), (240, 320, 1), (240, 320, 3), (240, 320, 4)):
            for dtype in (np.uint8, np.uint16):
                img = rng.integers(0, np.iinfo(dtype).max, shape, dtype)
                for s in ({"color": 60}, {"color": 40, "jpeg": 50, "detail": 70}, {"detail": 80}):
                    for shadow in (None, PAINTED):
                        whole = process(img, s, BALANCED, shadow=shadow)[40:130, 90:210]
                        np.testing.assert_array_equal(process_crop(img, box, s, BALANCED, shadow), whole)

    def test_a_grayscale_pictures_missing_color_is_not_smoothed(self):
        from rulz import filters

        img = np.random.default_rng(5).integers(0, 255, (120, 160), np.uint8)
        with mock.patch.object(filters, "_smooth_chroma", side_effect=AssertionError):
            gray = process(img, {"jpeg": 60})
        color = cv2.cvtColor(process(cv2.merge([img] * 3), {"jpeg": 60}), cv2.COLOR_BGR2GRAY)
        self.assertLessEqual(int(np.abs(gray.astype(int) - color).max()), 1)

    def test_straight_alpha_is_restored_in_bands_as_at_once(self):
        rng = np.random.default_rng(6)
        for rows in (1, 64, 200):
            img = rng.integers(0, 256, (rows, 70, 4), np.uint8)
            c, a = img[:, :, :3].astype(np.uint32), img[:, :, 3:].astype(np.uint32)
            want = np.minimum(255, (c * 255 + a // 2) // np.maximum(a, 1))
            imageio._unpremultiply(img)
            np.testing.assert_array_equal(img[:, :, :3], want)
            np.testing.assert_array_equal(img[:, :, 3:], a)
        img = np.full((3, 3, 4), 255, np.uint8)
        img[:, :, 0] = 7
        before = img.copy()
        imageio._unpremultiply(img)
        np.testing.assert_array_equal(img, before)

    def test_save_all_decodes_a_picture_it_changes_once(self):
        img = np.random.default_rng(7).integers(0, 255, (300, 400, 3), np.uint8)
        erased = ShadowEdit(PAINTED.strokes + (Stroke(((0.0, 0.5), (1.0, 0.5)), 1.0, True),))
        for ext in (".jpg", ".png"):
            data = cv2.imencode(ext, img)[1].reshape(-1)
            for settings, shadow, copied in (
                    ({}, PAINTED, False), ({"color": 30}, None, False), ({"detail": 30}, None, False),
                    ({}, None, True), ({}, erased, True)):
                real, calls = imageio.decode, []
                with mock.patch.object(imageio, "decode", lambda *a: (calls.append(1), real(*a))[1]):
                    copy, got, _ = batch.plan_save(data, "x" + ext, settings, shadow)
                self.assertEqual((copy, len(calls)), (copied, 1), (ext, settings))
                if not copy:
                    np.testing.assert_array_equal(got, real(data, "x"))

    def test_undo_draws_no_stroke_again(self):
        view = CompareView()
        from PySide6.QtGui import QPixmap

        from rulz.ui import compare_view

        view.set_images(QPixmap(400, 300), None)
        strokes = tuple(Stroke(((0.1 * i, 0.2), (0.5, 0.1 * i)), 0.05, i % 3 == 2) for i in range(1, 8))
        masks = {}
        for n in range(1, 8):
            view.set_shadow(ShadowEdit(strokes[:n]))
            masks[n] = view._overlay_mask.copy()
        with mock.patch.object(compare_view, "_draw", side_effect=AssertionError):
            for n in range(6, 0, -1):
                view.set_shadow(ShadowEdit(strokes[:n]))
                np.testing.assert_array_equal(view._overlay_mask, masks[n])
        view.set_shadow(ShadowEdit(strokes[:2]))  # and painting goes on from there
        np.testing.assert_array_equal(view._overlay_mask, masks[2])
        view.set_shadow(None)
        self.assertEqual(view._overlay_before, [])
        view.deleteLater()


class Editor(unittest.TestCase):
    def setUp(self):
        self.ed = EditorPage()
        self.pic = Path(_tmp.name) / "a.png"
        cv2.imwrite(str(self.pic), np.random.default_rng(3).integers(0, 255, (300, 400, 3), np.uint8))

    def tearDown(self):
        self.ed.shutdown()
        self.ed.deleteLater()

    def _done(self):
        _wait(lambda: self.ed._shown_key is not None and self.ed._shown_key == self.ed._wanted())

    def test_settings_that_change_nothing_show_the_original_without_a_second_copy(self):
        it = ImageItem(self.pic)
        self.ed.open(it, 0, 1, G, BALANCED)
        self._done()
        self.assertIsNotNone(self.ed.view._orig)
        self.assertIsNone(self.ed.view._proc)  # the view draws the original in its place
        self.assertFalse(self.ed.view._busy)
        self.ed._on_slider("detail", 60)
        self._done()
        self.assertEqual(self.ed.view._proc.size(), self.ed.view._orig.size())
        self.ed._on_slider("detail", 0)  # and back: the cleaned one must not stay
        self._done()
        self.assertIsNone(self.ed.view._proc)


class Window(unittest.TestCase):
    def test_the_disk_is_asked_once_about_each_dropped_picture(self):
        folder = Path(tempfile.mkdtemp(dir=_tmp.name))
        names = [folder / f"{i}.png" for i in range(20)]
        for p in names:
            p.write_bytes(b"x")
        sub = folder / "folder.png"  # a folder named like a picture is still a folder
        sub.mkdir()
        (sub / "in.jpg").write_bytes(b"x")
        (folder / "notes.txt").write_bytes(b"x")
        mime = QMimeData()
        mime.setUrls([QUrl.fromLocalFile(str(p)) for p in (*names, sub, folder / "notes.txt", folder / "gone.png")])
        asked = []
        real = os.stat
        with mock.patch.object(os, "stat", lambda p, *a, **k: (asked.append(os.path.basename(str(p))), real(p, *a, **k))[1]):
            with mock.patch.object(Path, "is_dir", lambda s: (asked.append(s.name), os.path.isdir(s))[1]), \
                    mock.patch.object(Path, "is_file", lambda s: (asked.append(s.name), os.path.isfile(s))[1]):
                dropped = main_window.MainWindow._drop_paths(None, SimpleNamespace(mimeData=lambda: mime))
                self.assertFalse({p.name for p in names} & set(asked))  # dragging over the window: by name alone
                found = list(main_window.MainWindow._expand(dropped))
        self.assertEqual(found, [*names, sub / "in.jpg"])
        # (os.path.isfile may itself go through os.stat: counted at most twice, and never a second question)
        self.assertLessEqual(max(asked.count(p.name) for p in names), 2)

    def test_a_finished_thumbnail_job_holds_no_picture(self):
        path = Path(_tmp.name) / "t.png"
        cv2.imwrite(str(path), np.zeros((20, 20, 3), np.uint8))
        got = []
        emitter = SimpleNamespace(done=SimpleNamespace(emit=lambda *a: got.append(a)))
        job = ThumbLoad(ImageItem(path), emitter)
        job.run()
        self.assertEqual(got[0][1].shape, (20, 20, 3))
        it = got[0][0]
        it.thumb = got[0][1]
        card = main_window.RenderThumb(it, ("k",), {"color": 40}, emitter)
        card.run()
        self.assertEqual((got[1][0][0], got[1][0][1], got[1][1].width()), (it, ("k",), 20))
        ref = weakref.ref(it)
        del it, got[:]
        gc.collect()
        self.assertIsNone(ref())

    def test_starting_the_app_loads_no_download_code(self):
        code = ("import sys, rulz.ui.main_window; "
                "print([m for m in ('ssl', 'http.client', 'urllib.request') if m in sys.modules])")
        out = subprocess.run([sys.executable, "-c", code], cwd=Path(__file__).resolve().parent.parent,
                             capture_output=True, text=True, timeout=120)
        self.assertEqual(out.stdout.strip(), "[]", out.stderr)

    def test_a_finished_save_is_let_go(self):
        path = Path(_tmp.name) / "s.png"
        cv2.imwrite(str(path), np.zeros((20, 20, 3), np.uint8))
        out = tempfile.mkdtemp(dir=_tmp.name)
        win = main_window.MainWindow()
        win.add_paths([path])
        savers = weakref.WeakSet()

        class Saver(SaveAll):
            def __init__(self, *a):
                super().__init__(*a)
                savers.add(self)

        with mock.patch.object(main_window, "SaveAll", Saver), \
                mock.patch.object(QFileDialog, "getExistingDirectory", return_value=out), \
                mock.patch.object(QMessageBox, "exec", return_value=0):
            win._save_all()
            _wait(lambda: win._saver is None)
        self.assertTrue((Path(out) / "s.png").exists())
        _let_go()
        self.assertEqual(len(savers), 0)
        self.assertFalse(win._still_saving())
        win.close()


def _let_go():
    for _ in range(3):
        app.processEvents()
        QCoreApplication.sendPostedEvents(None, QEvent.DeferredDelete)
        gc.collect()


class AutoCrop(unittest.TestCase):
    def setUp(self):
        self.dir = Path(tempfile.mkdtemp(dir=_tmp.name))
        self.items = []
        for i in range(6):
            p = self.dir / f"{i}.png"
            cv2.imwrite(str(p), np.full((60, 80, 3), 40 * i, np.uint8))
            self.items.append(ImageItem(p, thumb=np.zeros((60, 80, 3), np.uint8)))
        self.searched = []

        def find(img, prompt, *a, **k):
            self.searched.append(prompt)
            mask = np.zeros((60, 80), bool)
            mask[20:40, 30:50] = True
            return mask, [0.9]

        for target, name, new in ((ai_mask, "find", find), (QMessageBox, "exec", lambda *_: 0),
                                  (QFileDialog, "getExistingDirectory", lambda *_: str(self.out))):
            p = mock.patch.object(target, name, new)
            p.start()
            self.addCleanup(p.stop)
        self.out = self.dir / "out"
        self.out.mkdir()

    def _dialog(self, words="cat", close=True):
        dlg = auto_crop.AutoCropDialog(self.items, G, BALANCED)
        dlg.prompt.setText(words)
        dlg.cleanup.setChecked(False)
        if close:
            self.addCleanup(lambda: dlg._open and dlg.done(0))
        return dlg

    def _crop(self, dlg, to):
        self.out = self.dir / to
        self.out.mkdir()
        dlg._crop()
        _wait(lambda: dlg._cropper is None)
        return {p.name: p.read_bytes() for p in self.out.iterdir()}

    def test_cropping_again_with_another_padding_searches_nothing_again(self):
        dlg = self._dialog()
        self._crop(dlg, "a")
        self.assertEqual(len(self.searched), 6)
        self.assertIsNotNone(dlg.preview._box)  # and the crop shows, as after Preview
        self.assertIn("Checked 6 of 6", dlg.info.text())
        dlg.padding.setValue(30)
        second = self._crop(dlg, "b")
        self.assertEqual(len(self.searched), 6)
        dlg.done(0)
        other = self._dialog()
        other.padding.setValue(30)
        self.assertEqual(self._crop(other, "c"), second)  # the same files as with a search of its own
        self.assertEqual(len(self.searched), 12)

    def test_a_cancelled_crop_does_not_replace_a_newer_previews_results(self):
        dlg = self._dialog("cat")
        started, go = [], []
        real = ai_mask.find

        def held(img, prompt, *a, **k):
            if prompt == "cat":
                started.append(1)
                while not go:
                    time.sleep(0.005)
            return real(img, prompt, *a, **k)

        with mock.patch.object(ai_mask, "find", held):
            dlg._crop()
            _wait(lambda: started)
            dlg._cropper.cancel()
            dlg.prompt.setText("dog")
            dlg._preview()
            _wait(lambda: dlg._finder is None)
            go.append(1)
            _wait(lambda: dlg._cropper is None)
        self.assertEqual(dlg._found_for.prompt, "dog")
        self.assertEqual(len(dlg._found), 6)
        self.assertIn("Checked 6 of 6", dlg.info.text())

    def test_a_screen_that_cropped_is_let_go_when_closed(self):
        dlg = self._dialog(close=False)  # a cleanup would hold it
        self._crop(dlg, "a")
        ref, mask = weakref.ref(dlg), weakref.ref(dlg._found[id(self.items[0])])
        dlg.done(0)
        dlg.deleteLater()
        del dlg
        _let_go()
        self.assertIsNone(mask())
        self.assertIsNone(ref())

    def test_closing_as_a_crop_ends_leaves_no_deleted_thread_behind(self):
        # its last signal is on its way to the screen, which closes before the thread has quite ended
        sent, go = threading.Event(), threading.Event()
        run = auto_crop.CropAll.run

        def slow_end(worker):
            run(worker)
            sent.set()
            go.wait(10)

        self.addCleanup(go.set)
        dlg = self._dialog()
        self.out = self.dir / "a"
        self.out.mkdir()
        with mock.patch.object(auto_crop.CropAll, "run", slow_end):
            dlg._crop()
            self.assertTrue(sent.wait(20))  # no events handled meanwhile: finished_all stays queued
            worker = dlg._cropper
            dlg.done(0)
            self.assertIn(worker, auto_crop._finishing)
            go.set()
            _let_go()
        for t in auto_crop._finishing:  # raises on a deleted one, as closing the next screen and the app would
            t.isRunning()
        auto_crop.finish_searches()

    def test_moving_along_the_strip_loads_the_one_it_ends_on(self):
        dlg = self._dialog()
        dlg._preview()
        _wait(lambda: dlg._finder is None and not dlg._loading)
        dlg._pix.clear()  # all let go
        loads, go = [], []
        real = imageio.load_sized

        def load(path, *a):
            loads.append(Path(path).name)
            while not go:
                time.sleep(0.005)
            return real(path, *a)

        with mock.patch.object(imageio, "load_sized", load):
            for row in (1, 2, 3, 4, 5):
                dlg.strip.setCurrentRow(row)
            _wait(lambda: loads)
            go.append(1)
            _wait(lambda: id(self.items[5]) in dlg._pix and not dlg._loading)
            app.processEvents()
        self.assertEqual(loads, ["1.png", "5.png"])
        self.assertEqual(dlg._shown[2], "full")

    def test_a_preview_that_cannot_be_loaded_is_not_tried_for_ever(self):
        dlg = self._dialog()
        dlg._preview()
        _wait(lambda: dlg._finder is None and not dlg._loading)
        dlg._pix.clear()
        tries = []
        with mock.patch.object(imageio, "load_sized", lambda p, *a: (tries.append(p), 1 / 0)):
            dlg.strip.setCurrentRow(3)
            _wait(lambda: tries and not dlg._loading)
            for _ in range(30):
                app.processEvents()
                time.sleep(0.005)
        self.assertEqual(len(tries), 1)


class SetupWindows(unittest.TestCase):
    def test_a_closed_setup_window_is_let_go(self):
        parent = QWidget()
        for ensure, module in ((ai_setup.ensure_ready, ai_jpeg), (ai_setup.ensure_crop_ready, ai_mask)):
            for answer in (QDialog.Rejected, QDialog.Accepted):
                with mock.patch.object(module, "status", side_effect=["no_torch", "ready"]), \
                        mock.patch.object(ai_setup._SetupDialog, "exec", return_value=answer):
                    self.assertEqual(ensure(parent), answer == QDialog.Accepted)
                QCoreApplication.sendPostedEvents(None, QEvent.DeferredDelete)
                self.assertEqual(parent.findChildren(QDialog), [])
        parent.deleteLater()

    def test_a_setup_window_ends_only_after_its_download_has(self):
        dest = Path(_tmp.name) / "model.bin"
        dest.with_name("model.bin.part").write_bytes(b"abc")  # all of it: nothing is fetched

        class Slow(ai_setup._Download):
            def run(self):
                super().run()
                time.sleep(0.5)  # still ending after its last signal

        class Dlg(ai_setup._SetupDialog):
            def steps(self):
                return []

            def packages_needed(self):
                return False

            def downloads(self):
                return [] if dest.exists() else [("http://127.0.0.1:9/x", dest, 3, lambda p: True)]

        with mock.patch.object(ai_setup, "_Download", Slow):
            dlg = Dlg()
            dlg._start()
            _wait(lambda: dlg.result() == QDialog.Accepted)
            self.assertTrue(dlg._dl.isFinished())
        dlg.deleteLater()


class SharedByTheTwoModels(unittest.TestCase):
    def _torch(self, cards):
        return SimpleNamespace(device=lambda name: name, cuda=SimpleNamespace(
            is_available=lambda: bool(cards), device_count=lambda: len(cards),
            get_device_capability=lambda i: cards[i][0],
            get_device_properties=lambda i: SimpleNamespace(total_memory=cards[i][1])))

    def test_the_newest_card_then_the_most_memory(self):
        self.assertEqual(ai_jpeg.pick_device(self._torch([])), "cpu")
        self.assertEqual(ai_jpeg.pick_device(self._torch([((8, 6), 24), ((12, 0), 8), ((12, 0), 16)])), "cuda:2")

    def test_letting_a_model_go_empties_the_cards_cache(self):
        for module in (ai_jpeg, ai_mask):
            emptied = []
            torch = SimpleNamespace(cuda=SimpleNamespace(is_available=lambda: True, is_initialized=lambda: True,
                                                         empty_cache=lambda: emptied.append(1)))
            with mock.patch.dict(sys.modules, {"torch": torch}), mock.patch.object(module, "_model", ("net",)):
                module.release()
                self.assertIsNone(module._model)
            self.assertEqual(emptied, [1])
            with mock.patch.dict(sys.modules, {"torch": SimpleNamespace()}):  # only half imported
                module.release()
            with mock.patch.dict(sys.modules), mock.patch.object(gc, "collect", side_effect=AssertionError):
                sys.modules.pop("torch", None)
                module.release()  # nothing was ever loaded: nothing to collect

    def test_a_download_is_checked_by_size_and_checksum(self):
        p = Path(_tmp.name) / "weights"
        p.write_bytes(b"weights")
        sha = hashlib.sha256(b"weights").hexdigest()
        self.assertTrue(ai_mask.verify_download(p, 7, sha))
        self.assertTrue(ai_mask.verify_download(p, 7, ""))  # small files: by size only
        self.assertFalse(ai_mask.verify_download(p, 7, "0" * 64))
        self.assertFalse(ai_mask.verify_download(p, 8, sha))
        self.assertFalse(ai_mask.verify_download(p.with_name("gone"), 7, sha))
        with mock.patch.object(ai_jpeg, "MODEL_SIZE", 7), mock.patch.object(ai_jpeg, "MODEL_SHA256", sha):
            self.assertTrue(ai_jpeg.verify_download(p))
        with mock.patch.object(ai_jpeg, "MODEL_SIZE", 7):
            self.assertFalse(ai_jpeg.verify_download(p))


if __name__ == "__main__":
    unittest.main()
