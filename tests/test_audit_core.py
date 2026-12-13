"""Regression tests for the core audit fixes: atomic saving, release races in the AI modules, grayscale pictures
with only color noise removal on, and fully erased shadow paint in Save all
(QT_QPA_PLATFORM=offscreen python -m unittest discover tests). Settings go to a temporary file."""
import os
import tempfile
import threading
import unittest
from pathlib import Path
from unittest import mock

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import cv2
import numpy as np
from PySide6.QtCore import QSettings

from rulz import ai_jpeg, ai_mask, config, filters, imageio, shadows

_tmp = tempfile.TemporaryDirectory()
_settings = QSettings(str(Path(_tmp.name) / "settings.ini"), QSettings.IniFormat)
config.settings = lambda: _settings  # never the real registry

from rulz.ui.workers import SaveAll  # noqa: E402

ZERO = {"color": 0, "jpeg": 0, "detail": 0}


def _picture(h=40, w=60, channels=3, seed=1):
    return np.random.default_rng(seed).integers(0, 256, (h, w, channels) if channels else (h, w), dtype=np.uint8)


class AtomicSaveTests(unittest.TestCase):
    def setUp(self):
        self.dir = tempfile.TemporaryDirectory()
        self.tmp = Path(self.dir.name)

    def tearDown(self):
        self.dir.cleanup()

    def test_a_failure_mid_write_keeps_the_old_file_and_leaves_no_side_file(self):
        target = self.tmp / "a.png"
        target.write_bytes(b"old good picture")
        for patched in ("os.replace", "os.fsync"):
            with mock.patch(patched, side_effect=OSError("disk full")):
                with self.assertRaises(OSError):
                    imageio.save(target, _picture())
            self.assertEqual(target.read_bytes(), b"old good picture", patched)
            self.assertEqual([p.name for p in self.tmp.iterdir()], ["a.png"], patched)

    def test_a_write_that_fails_half_way_keeps_the_old_file_and_leaves_no_side_file(self):
        target = self.tmp / "d.png"
        target.write_bytes(b"old good picture")
        real_open = open

        class HalfWrite:
            def __init__(self, f):
                self.f = f

            def __enter__(self):
                return self

            def __exit__(self, *exc):
                self.f.close()

            def write(self, data):
                self.f.write(bytes(data)[:10])  # part of it reaches the side file, then the disk is full
                raise OSError("disk full")

        def opener(path, mode="r", *a, **k):
            f = real_open(path, mode, *a, **k)
            return HalfWrite(f) if mode == "xb" else f

        with mock.patch("builtins.open", opener):
            with self.assertRaises(OSError):
                imageio.save(target, _picture())
        self.assertEqual(target.read_bytes(), b"old good picture")
        self.assertEqual([p.name for p in self.tmp.iterdir()], ["d.png"])

    def test_a_replace_that_is_refused_for_a_moment_is_tried_again(self):
        target = self.tmp / "b.png"
        real, calls = os.replace, []

        def flaky(a, b):
            calls.append(1)
            if len(calls) < 3:
                raise PermissionError("in use")
            return real(a, b)

        with mock.patch("os.replace", flaky), mock.patch.object(imageio, "REPLACE_WAIT", 0):
            imageio.save(target, _picture())
        self.assertEqual(len(calls), 3)
        self.assertEqual(imageio.load(target).shape, (40, 60, 3))
        self.assertEqual([p.name for p in self.tmp.iterdir()], ["b.png"])

    def test_a_replace_that_stays_refused_fails_and_cleans_up(self):
        target = self.tmp / "c.png"
        target.write_bytes(b"old")
        with mock.patch("os.replace", side_effect=PermissionError("in use")), \
                mock.patch.object(imageio, "REPLACE_WAIT", 0):
            with self.assertRaises(PermissionError):
                imageio.save(target, _picture())
        self.assertEqual(target.read_bytes(), b"old")
        self.assertEqual([p.name for p in self.tmp.iterdir()], ["c.png"])

    def test_unicode_space_and_apostrophe_folders_work(self):
        folder = self.tmp / "Bilder d'été ü"
        folder.mkdir()
        img = _picture()
        imageio.save(folder / "photo 1.png", img)
        imageio.save(folder / "photo 1.jpg", img, None)
        np.testing.assert_array_equal(imageio.load(folder / "photo 1.png"), img)
        self.assertEqual(sorted(p.name for p in folder.iterdir()), ["photo 1.jpg", "photo 1.png"])

    def test_save_all_copy_is_atomic_too(self):
        src = self.tmp / "s.jpg"
        cv2.imwrite(str(src), _picture())
        out = self.tmp / "out.jpg"
        out.write_bytes(b"old good picture")
        with mock.patch("os.replace", side_effect=OSError("disk full")):
            errors = []
            saver = SaveAll([(src, out, ZERO, None)], "balanced")
            saver.finished_all.connect(lambda n, e: errors.extend(e))
            saver.run()
        self.assertEqual(len(errors), 1)
        self.assertEqual(out.read_bytes(), b"old good picture")
        self.assertEqual(sorted(p.name for p in self.tmp.iterdir()), ["out.jpg", "s.jpg"])


class WarmUpRaceTests(unittest.TestCase):
    """A release() landing after warm_up's check but before it takes the lock must stop the load."""

    def test_the_release_count_is_checked_with_the_lock_held(self):
        for mod, call in ((ai_jpeg, lambda m, **k: m.remove_artifacts(np.zeros((16, 16, 3), np.float32), 50, **k)),
                          (ai_mask, lambda m, **k: m.find(np.zeros((16, 16, 3), np.uint8), "x", **k))):
            released = mod._releases
            mod.release()  # lands between warm_up's check and its lock
            loads = []
            with mock.patch.object(mod, "_load", side_effect=lambda: loads.append(1)):
                call(mod, _released=released)
            self.assertEqual(loads, [], mod.__name__)

    def test_warm_up_passes_its_count_on(self):
        for mod, name in ((ai_jpeg, "remove_artifacts"), (ai_mask, "find")):
            seen = []
            with mock.patch.object(mod, name, lambda *a, **k: seen.append((a, k))):
                mod.warm_up(mod._releases)
            self.assertEqual(len(seen), 1)
            ints = [x for x in list(seen[0][0]) + list(seen[0][1].values()) if isinstance(x, int)]
            self.assertIn(mod._releases, ints, mod.__name__)

    def test_a_release_during_the_wait_for_the_lock_is_not_missed(self):
        """Forced interleaving: warm_up is queued, passes its first check, and release() runs before it gets
        the lock. Only the check under the lock can stop it."""
        mod = ai_jpeg
        released = mod._releases
        loads = []
        mod._lock.acquire()
        try:
            with mock.patch.object(mod, "_load", side_effect=lambda: loads.append(1)):
                t = threading.Thread(target=lambda: mod.warm_up(released))
                t.start()
                t.join(0.3)  # warm_up passed its own check and now waits for the lock
                self.assertTrue(t.is_alive())
                mod.release()  # lock busy: only counts, and marks a pending drop
                mod._lock.release()
                t.join(120)  # on the old code this includes PyTorch's slow first import
                self.assertFalse(t.is_alive())
        finally:
            if mod._lock.locked():
                mod._lock.release()
            mod._release_pending = False
        self.assertEqual(loads, [])


class DeviceTests(unittest.TestCase):
    def test_device_follows_the_loaded_model(self):
        saved = ai_jpeg._model
        try:
            ai_jpeg._model = None
            self.assertIsNone(ai_jpeg.device())
            ai_jpeg._model = (object(), mock.Mock(type="cuda"))
            self.assertEqual(ai_jpeg.device(), "cuda")
            ai_jpeg._model = (object(), mock.Mock(type="cpu"))
            self.assertEqual(ai_jpeg.device(), "cpu")
        finally:
            ai_jpeg._model = saved


class GrayColorNoiseTests(unittest.TestCase):
    def test_color_alone_leaves_a_gray_picture_untouched(self):
        ramp = np.arange(65536, dtype=np.uint16).reshape(256, 256)
        for fn in (lambda i: filters.process(i, {"color": 50}),
                   lambda i: filters.process_cached(i, {"color": 50})[0],
                   lambda i: filters.process_crop(i, (10, 10, 100, 100), {"color": 50})):
            out = fn(ramp)
            expect = ramp[10:100, 10:100] if out.shape != ramp.shape else ramp
            np.testing.assert_array_equal(out, expect)

    def test_gray_with_another_slider_still_works(self):
        gray = _picture(64, 64, 0)
        self.assertEqual(filters.process(gray, {"color": 50, "detail": 50}).shape, gray.shape)

    def test_a_color_picture_is_still_processed(self):
        img = _picture(64, 64, 3, seed=3)
        out = filters.process(img, {"color": 50})
        self.assertFalse(np.array_equal(out, img))
        self.assertFalse(np.array_equal(filters.process_cached(img, {"color": 50})[0], img))

    def test_save_all_copies_a_gray_jpeg_with_only_color_up(self):
        with tempfile.TemporaryDirectory() as d:
            d = Path(d)
            src = d / "g.jpg"
            cv2.imwrite(str(src), _picture(80, 120, 0))
            col = d / "c.jpg"
            cv2.imwrite(str(col), _picture(80, 120, 3))
            png = d / "g.png"
            cv2.imwrite(str(png), _picture(80, 120, 0))
            jobs = [(src, d / "g_out.jpg", {**ZERO, "color": 50}, None),
                    (png, d / "g_out.png", {**ZERO, "color": 50}, None),
                    (col, d / "c_out.jpg", {**ZERO, "color": 50}, None)]
            SaveAll(jobs, "balanced").run()
            self.assertEqual((d / "g_out.jpg").read_bytes(), src.read_bytes())
            self.assertEqual((d / "g_out.png").read_bytes(), png.read_bytes())
            self.assertNotEqual((d / "c_out.jpg").read_bytes(), col.read_bytes())  # color: cleaned, re-encoded


class ErasedPaintTests(unittest.TestCase):
    def _edit(self, erased):
        paint = shadows.Stroke(((0.5, 0.5),), 0.1)
        strokes = (paint, shadows.Stroke(((0.5, 0.5),), 0.4, True)) if erased else (paint,)
        return shadows.ShadowEdit(strokes, 50)

    def test_fully_erased_paint_is_copied_but_live_paint_is_not(self):
        with tempfile.TemporaryDirectory() as d:
            d = Path(d)
            src = d / "p.jpg"
            cv2.imwrite(str(src), _picture(120, 160, 3, seed=5))
            self.assertTrue(self._edit(True).active)  # the case: still "active" after erasing
            jobs = [(src, d / "erased.jpg", ZERO, self._edit(True)), (src, d / "live.jpg", ZERO, self._edit(False))]
            SaveAll(jobs, "balanced").run()
            self.assertEqual((d / "erased.jpg").read_bytes(), src.read_bytes())
            self.assertNotEqual((d / "live.jpg").read_bytes(), src.read_bytes())

    def test_the_check_does_not_allocate_a_full_size_mask(self):
        from rulz.ui import workers

        seen = []
        real = workers.render_mask
        spy = lambda e, h, w, feather=True: seen.append((h, w)) or real(e, h, w, feather)  # noqa: E731
        with mock.patch.object(workers, "render_mask", spy):
            img = _picture(100, 150, 3)
            ok, buf = cv2.imencode(".jpg", img)
            workers._plan_save(buf, "x.jpg", ZERO, self._edit(True))
        self.assertEqual(seen, [(100, 150)])  # small pictures: their own size; bigger ones are capped
        self.assertLessEqual(workers.MASK_MAX_SIDE, 2048)


if __name__ == "__main__":
    unittest.main()
