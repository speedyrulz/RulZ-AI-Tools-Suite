"""Open items of the main window: M1 (preview pictures only near the view) and M2 (closing frees the models).
Offscreen, settings in a temporary file."""
import os
import tempfile
import time
import unittest
from pathlib import Path
from unittest import mock

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
os.environ["RULZ_SEND_DIR"] = ""  # Send to looks nowhere: never the real %APPDATA%\RulZ AI Tools Suite folder
os.environ["RULZ_EVENTS_DIR"] = ""

import cv2
import numpy as np
from PySide6.QtCore import QSettings
from PySide6.QtWidgets import QApplication

from rulz import ai_jpeg, ai_mask, config

_tmp = tempfile.TemporaryDirectory()
_settings = QSettings(str(Path(_tmp.name) / "settings.ini"), QSettings.IniFormat)
config.settings = lambda: _settings  # never the real registry
# Other test files do the same with their own file when they are imported; each test class sets this again.

from rulz.ui import theme  # noqa: E402
from rulz.ui.main_window import MainWindow, _thumb_key  # noqa: E402

app = QApplication.instance() or QApplication([])
theme.apply(app)

N = 400


def pump(seconds=0.0, until=None, limit=30.0):
    end = time.time() + (limit if until else seconds)
    while time.time() < end:
        app.processEvents()
        if until and until():
            return True
    return not until


class FarPreviewsTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        config.settings = lambda: _settings
        cls.dir = tempfile.TemporaryDirectory()
        img = (np.random.default_rng(1).random((60, 90, 3)) * 255).astype(np.uint8)
        for i in range(N):
            cv2.imwrite(str(Path(cls.dir.name) / f"p{i:04d}.png"), img)
        cls.win = MainWindow()
        cls.win.resize(1320, 900)
        cls.win.show()
        cls.win.add_paths([cls.dir.name])
        pump(until=lambda: all(it.thumb is not None for it in cls.win.items))
        pump(1.0)

    @classmethod
    def tearDownClass(cls):
        cls.win.close()
        cls.win.deleteLater()
        cls.dir.cleanup()

    def visible(self):
        w = self.win
        lo, hi = w._visible_rows(w.grid.viewport().rect())
        return lo, hi

    def settle(self):
        pump(0.3)
        pump(until=lambda: not self.win._in_flight and not self.win._render_queue, limit=10)
        pump(0.2)

    def test_m1_far_cards_hold_no_preview_and_visible_ones_do(self):
        w = self.win
        w.grid.verticalScrollBar().setValue(0)
        self.settle()
        held = [i for i, it in enumerate(w.items) if it.preview is not None]
        self.assertLess(len(held), N // 2, "far cards must not keep a preview picture")
        lo, hi = self.visible()
        for it in w.items[lo:hi + 1]:
            self.assertIsNotNone(it.preview)
            self.assertEqual(it.preview_key, _thumb_key(it, w.globals))
        # a card let go is also marked as not made: or it would never be made again
        for it in w.items:
            if it.preview is None:
                self.assertIsNone(it.preview_key)

    def test_m1_scrolling_shows_the_right_pictures_and_lets_go_of_the_old(self):
        w = self.win
        bar = w.grid.verticalScrollBar()
        bar.setValue(0)
        self.settle()
        first = w.items[0]
        self.assertIsNotNone(first.preview)
        bar.setValue(bar.maximum())
        self.settle()
        lo, hi = self.visible()
        self.assertGreater(lo, 50)
        for it in w.items[lo:hi + 1]:
            self.assertIsNotNone(it.preview, "cards on screen after a jump must be made")
            self.assertEqual(it.preview_key, _thumb_key(it, w.globals))
        self.assertIsNone(first.preview)
        self.assertIsNone(first.preview_key)
        # back to the top: the first card is made again
        bar.setValue(0)
        self.settle()
        self.assertIsNotNone(first.preview)
        self.assertEqual(first.preview_key, _thumb_key(first, w.globals))

    def test_m1_slider_change_renders_near_cards_only_and_far_ones_on_arrival(self):
        w = self.win
        bar = w.grid.verticalScrollBar()
        bar.setValue(0)
        self.settle()
        try:
            w._on_global("color", 40)
            self.settle()
            held = [it for it in w.items if it.preview is not None]
            self.assertLess(len(held), N // 2)
            lo, hi = self.visible()
            for it in w.items[lo:hi + 1]:
                self.assertEqual(it.preview_key, _thumb_key(it, w.globals))
            bar.setValue(bar.maximum())
            self.settle()
            lo, hi = self.visible()
            for it in w.items[lo:hi + 1]:
                self.assertEqual(it.preview_key, _thumb_key(it, w.globals))
                self.assertIsNotNone(it.preview)
        finally:
            w._on_global("color", 0)
            self.settle()


class CloseFreesModelsTest(unittest.TestCase):
    def setUp(self):
        config.settings = lambda: _settings

    def test_m2_close_releases_both_models(self):
        started = []
        with mock.patch.object(ai_jpeg, "status", return_value=ai_jpeg.READY), \
                mock.patch.object(ai_jpeg, "warm_up_task", return_value=lambda: started.append(1)), \
                mock.patch.object(ai_jpeg, "release") as rj, mock.patch.object(ai_mask, "release") as rm:
            _settings.setValue("jpeg_mode", "best")
            win = MainWindow()
            self.assertEqual(win.mode, "best")
            pump(0.1)
            win.close()
            win.deleteLater()
            rj.assert_called()
            rm.assert_called()
        _settings.remove("jpeg_mode")

    def test_m2_close_goes_on_when_a_release_fails(self):
        """While PyTorch is half imported by a running warm-up, a model's release() can raise (no torch.cuda
        yet); the window still has to close."""
        with mock.patch.object(ai_jpeg, "release", side_effect=AttributeError("torch.cuda")), \
                mock.patch.object(ai_mask, "release") as rm:
            win = MainWindow()
            pump(0.05)
            win.close()
            win.deleteLater()
            rm.assert_called()
            self.assertTrue(win._closing)


if __name__ == "__main__":
    unittest.main()
