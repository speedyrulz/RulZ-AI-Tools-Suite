"""Audit tests for Auto crop (P2 icons built in chunks, B6 queued preview, P6 box-only repaint, B12 damaged
settings) and the theme's check-mark file (B13). Offscreen; settings go to a temporary file, never the registry."""
import json
import os
import tempfile
import threading
import time
import unittest
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import numpy as np
from PySide6.QtCore import QSettings
from PySide6.QtWidgets import QApplication

from rulz import ai_mask, config

_tmp = tempfile.TemporaryDirectory()
_settings = QSettings(str(Path(_tmp.name) / "settings.ini"), QSettings.IniFormat)
config.settings = lambda: _settings  # never the real registry

from rulz.ui import auto_crop, theme  # noqa: E402
from rulz.ui.auto_crop import SETTINGS_KEY, AutoCropDialog, Found  # noqa: E402
from rulz.ui.workers import ImageItem  # noqa: E402
from rulz.crop import CropSettings  # noqa: E402

app = QApplication.instance() or QApplication([])
auto_crop.ensure_crop_ready = lambda _parent: True  # SAM is not set up here: the tests put their own search in its place
theme.apply(app)
G = {"color": 0, "jpeg": 0, "detail": 0}


def tearDownModule():
    import shiboken6
    from PySide6.QtCore import QCoreApplication, QEvent

    for w in QApplication.topLevelWidgets():
        if shiboken6.isValid(w):
            w.close()
            w.deleteLater()
    QCoreApplication.sendPostedEvents(None, QEvent.DeferredDelete)
    _tmp.cleanup()


def _wait(cond, timeout=20.0):
    end = time.time() + timeout
    while not cond():
        if time.time() > end:
            raise TimeoutError
        app.processEvents()
        time.sleep(0.01)


def _thumb(seed: int = 0, w: int = 256, h: int = 192) -> np.ndarray:
    return np.random.default_rng(seed).integers(0, 256, (h, w, 3), dtype=np.uint8)


def _items(n: int, thumbs: bool = True) -> list[ImageItem]:
    t = _thumb()
    return [ImageItem(Path(f"p{i}.jpg"), thumb=t if thumbs else None) for i in range(n)]


class IconTests(unittest.TestCase):
    def test_opens_fast_with_thousands_of_pictures(self):
        items = _items(3000)
        t0 = time.perf_counter()
        dlg = AutoCropDialog(items, G, "balanced")
        opened = time.perf_counter() - t0
        try:
            # no icon is built before the screen shows (the old code made all 3,000 first); the time limit is
            # loose so a slow CI runner doesn't fail it
            self.assertTrue(all(dlg.strip.item(i).icon().isNull() for i in (0, 1500, 2999)))
            self.assertLess(opened, 5.0, f"opening took {opened:.2f} s")
            # the icons come in afterwards, from the timer
            _wait(lambda: not dlg.strip.item(0).icon().isNull())
            _wait(lambda: all(not dlg.strip.item(i).icon().isNull() for i in (1, 1500, 2999)), timeout=60)
        finally:
            dlg.reject()

    def test_the_first_icons_come_first(self):
        dlg = AutoCropDialog(_items(500), G, "balanced")
        try:
            _wait(lambda: not dlg.strip.item(0).icon().isNull())
            self.assertTrue(dlg.strip.item(499).icon().isNull())  # not all in one go
        finally:
            dlg.reject()

    def test_a_thumbnail_that_arrives_later_gets_its_icon(self):
        items = _items(3, thumbs=False)
        dlg = AutoCropDialog(items, G, "balanced")
        try:
            app.processEvents()
            time.sleep(0.2)
            app.processEvents()
            self.assertTrue(dlg.strip.item(1).icon().isNull())
            items[1].thumb = _thumb(1)  # the loader finishes after the dialog opened
            _wait(lambda: not dlg.strip.item(1).icon().isNull(), timeout=5)
            self.assertTrue(dlg.strip.item(2).icon().isNull())  # still nothing for a picture without a thumb
        finally:
            dlg.reject()

    def test_closing_stops_the_icon_timer(self):
        dlg = AutoCropDialog(_items(3, thumbs=False), G, "balanced")
        dlg.reject()
        self.assertFalse(dlg._icon_timer.isActive())


class PendingPreviewTests(unittest.TestCase):
    def setUp(self):
        self.saved = ai_mask.find, ai_mask.release
        ai_mask.release = lambda: None

    def tearDown(self):
        ai_mask.find, ai_mask.release = self.saved

    def test_a_preview_asked_for_during_a_cancelled_search_starts_after_it(self):
        gate, calls = threading.Event(), []

        def slow(img, prompt, *_args):
            calls.append(prompt)
            gate.wait(10)
            m = np.zeros((300, 400), bool)
            m[100:200, 150:250] = True
            return m, [0.9]

        ai_mask.find = slow
        # real files are needed by FindAll, which loads each picture
        import cv2

        d = Path(_tmp.name) / "pics"
        d.mkdir(exist_ok=True)
        items = []
        for i in range(3):
            p = d / f"q{i}.jpg"
            cv2.imwrite(str(p), np.full((60, 80, 3), 120, np.uint8))
            items.append(ImageItem(p, thumb=_thumb(i)))
        dlg = AutoCropDialog(items, G, "balanced")
        try:
            dlg.show()
            dlg.prompt.setText("thing")
            dlg._preview()
            _wait(lambda: calls)
            dlg.prompt.setText("other")  # cancels the search for "thing"
            dlg._preview()  # Enter while it ends: used to do nothing, for good
            gate.set()
            _wait(lambda: "other" in calls, timeout=10)
            _wait(lambda: dlg._finder is None, timeout=10)
            self.assertEqual(dlg._found_for.prompt, "other")
            self.assertEqual(len(dlg._found), 3)
        finally:
            gate.set()
            dlg.reject()
            auto_crop.finish_searches()

    def test_no_queued_preview_when_the_words_were_cleared(self):
        gate, calls = threading.Event(), []

        def slow(img, prompt, *_args):
            calls.append(prompt)
            gate.wait(10)
            return np.zeros((300, 400), bool), []

        ai_mask.find = slow
        import cv2

        d = Path(_tmp.name) / "pics2"
        d.mkdir(exist_ok=True)
        p = d / "a.jpg"
        cv2.imwrite(str(p), np.full((60, 80, 3), 120, np.uint8))
        dlg = AutoCropDialog([ImageItem(p, thumb=_thumb()), ImageItem(p, thumb=_thumb())], G, "balanced")
        try:
            dlg.show()
            dlg.prompt.setText("thing")
            dlg._preview()
            _wait(lambda: calls)
            dlg.prompt.setText("other")
            dlg._preview()
            dlg.prompt.setText("")  # nothing to search for any more
            gate.set()
            _wait(lambda: dlg._finder is None, timeout=10)
            app.processEvents()
            self.assertEqual(calls, ["thing"])
            self.assertIsNone(dlg._finder)
        finally:
            gate.set()
            dlg.reject()
            auto_crop.finish_searches()


class SettingsTests(unittest.TestCase):
    def setUp(self):
        self.before = auto_crop._open_screens

    def tearDown(self):
        config.settings().remove(SETTINGS_KEY)

    def _open_with(self, stored):
        config.settings().setValue(SETTINGS_KEY, stored if isinstance(stored, str) else json.dumps(stored))
        dlg = AutoCropDialog(_items(2), G, "balanced")
        dlg.reject()
        return dlg

    def test_damaged_stored_values_fall_back_to_the_defaults(self):
        dlg = self._open_with({"prompt": "cat", "confidence": "abc", "mask_threshold": None, "best_only": True,
                               "crop": {"padding_percent": "x"}})
        self.assertEqual(dlg.prompt.text(), "cat")
        self.assertEqual(dlg.confidence.value(), 0.5)
        self.assertEqual(dlg.mask_threshold.value(), 0.5)
        self.assertEqual(dlg.matches.currentIndex(), 1)  # the good values around them are kept
        self.assertEqual(auto_crop._open_screens, self.before)

    def test_other_shapes_of_damage(self):
        for stored in (["not", "a", "dict"], {"crop": 5}, {"confidence": [1]}, {"confidence": "nan"},
                       {"mask_threshold": {"a": 1}}, "{broken json", "3"):
            with self.subTest(stored=stored):
                dlg = self._open_with(stored)
                self.assertEqual(dlg.confidence.value(), 0.5)
                self.assertEqual(auto_crop._open_screens, self.before)

    def test_infinite_and_nan_crop_values_fall_back_to_the_defaults(self):
        # JSON's 1e309 reads back as infinity; int() of it overflowed and the screen didn't open
        dlg = self._open_with('{"crop": {"divisible_by": 1e309, "padding_percent": NaN, "padding_top": -1e309}}')
        self.assertEqual(dlg.divisible.value(), CropSettings().divisible_by)
        self.assertEqual(dlg.padding.value(), CropSettings().padding_percent)
        self.assertEqual(dlg.edges["top"].value(), CropSettings().padding_top)
        self.assertEqual(auto_crop._open_screens, self.before)

    def test_a_failing_open_does_not_leave_the_screen_counted(self):
        orig = AutoCropDialog._load_settings

        def boom(self):
            raise RuntimeError("boom")

        AutoCropDialog._load_settings = boom
        try:
            with self.assertRaises(RuntimeError):
                AutoCropDialog(_items(1), G, "balanced")
        finally:
            AutoCropDialog._load_settings = orig
        self.assertEqual(auto_crop._open_screens, self.before)


class BoxOnlyRepaintTests(unittest.TestCase):
    def test_a_crop_change_keeps_the_picture_and_tint(self):
        saved = ai_mask.find, ai_mask.release
        ai_mask.release = lambda: None
        try:
            dlg = AutoCropDialog(_items(1), G, "balanced")
            try:
                m = np.zeros((300, 400), bool)
                m[100:200, 150:250] = True
                dlg._found_for = dlg.find_settings()
                dlg.prompt.setText("thing")
                dlg._found_for = dlg.find_settings()
                dlg._found = {id(dlg.items[0]): Found.of(m, [0.9], (600, 800))}
                dlg._show_current()
                pix, overlay, box = dlg.preview._pix, dlg.preview._overlay, dlg.preview._box
                self.assertIsNotNone(overlay)
                dlg.padding.setValue(dlg.padding.value() + 7)
                self.assertIs(dlg.preview._pix, pix)  # not rebuilt for a box that moved
                self.assertIs(dlg.preview._overlay, overlay)
                self.assertNotEqual(dlg.preview._box, box)
                self.assertIn("crop", dlg.preview._message)
            finally:
                dlg.reject()
        finally:
            ai_mask.find, ai_mask.release = saved


class CheckImageTests(unittest.TestCase):
    def test_an_empty_or_broken_file_is_written_again(self):
        from PySide6.QtGui import QImage

        with tempfile.TemporaryDirectory() as d:
            real = tempfile.gettempdir
            tempfile.gettempdir = lambda: d
            try:
                path = Path(theme._check_image())
                self.assertFalse(QImage(str(path)).isNull())
                for junk in (b"", b"not a png at all"):
                    path.write_bytes(junk)
                    again = Path(theme._check_image())
                    self.assertEqual(again, path)
                    self.assertFalse(QImage(str(again)).isNull(), f"left {junk!r} as it was")
                path.unlink()
                theme._check_image()
                self.assertFalse(QImage(str(path)).isNull())
            finally:
                tempfile.gettempdir = real


if __name__ == "__main__":
    unittest.main()
