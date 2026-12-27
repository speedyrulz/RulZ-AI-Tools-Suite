"""Audit tests for the main window and Auto crop: adding many pictures, found pictures while a filter is on, closing while
a drive hangs, and a file that changed between Preview and Crop. Offscreen; settings go to a temporary file."""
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

import cv2
import numpy as np
from PySide6.QtCore import QCoreApplication, QEvent, QSettings
from PySide6.QtWidgets import QApplication, QFileDialog, QMessageBox

from rulz import ai_mask, config, imageio, session

_tmp = tempfile.TemporaryDirectory()
_settings = QSettings(str(Path(_tmp.name) / "settings.ini"), QSettings.IniFormat)
config.settings = lambda: _settings  # never the real registry

from rulz.ui import auto_crop, editor_page, main_window, theme  # noqa: E402
from rulz.ui.main_window import MainWindow  # noqa: E402
from rulz.ui.showing import UNOPENED  # noqa: E402
from rulz.ui.workers import MISSING, ImageItem  # noqa: E402

app = QApplication.instance() or QApplication([])
theme.apply(app)
G = {"color": 0, "jpeg": 0, "detail": 0}


def tearDownModule():
    """Free every window while the QApplication is still there (see test_ui.tearDownModule)."""
    import shiboken6

    for w in QApplication.topLevelWidgets():
        if shiboken6.isValid(w):
            shiboken6.delete(w)
    QCoreApplication.sendPostedEvents(None, QEvent.DeferredDelete)


def _wait(cond, timeout=30.0):
    end = time.time() + timeout
    while not cond():
        if time.time() > end:
            raise TimeoutError
        app.processEvents()
        time.sleep(0.005)


class _Dir(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.tmp = Path(folder.name)

    def patch(self, patcher):
        self.addCleanup(patcher.stop)
        return patcher.start()

    def pictures(self, *names):
        for i, name in enumerate(names):
            (self.tmp / name).write_bytes(cv2.imencode(".png", np.full((24, 32, 3), 40 + 9 * i, np.uint8))[1].tobytes())
        return [self.tmp / name for name in names]


class Adding(_Dir):
    def test_no_thumbnail_loads_before_all_are_in_the_list(self):
        w = MainWindow()
        self.addCleanup(w.close)
        started = []
        with mock.patch.object(w, "load_thumbs", lambda items: started.append((len(items), len(w.items)))):
            self.assertEqual(w.add_paths(self.pictures("a.png", "b.png", "c.png") * 2), 3)
        self.assertEqual(started, [(3, 3)])


class FoundAgain(_Dir):
    def test_with_a_filter_on_the_others_get_their_thumbnails(self):
        w = MainWindow()
        self.addCleanup(w.close)
        w.add_paths(self.pictures("a.png", "b.png", "c.png"))
        _wait(lambda: all(it.thumb is not None for it in w.items))
        a, b, c = w.items
        for it in (a, b):  # not found at the last look
            it.thumb = None
            w.remember.set_state(it, MISSING)
        w.showing.choose(UNOPENED)
        self.assertEqual([it.hidden for it in w.items], [False, False, True])
        # a is the same file as c, reached another way; b is back
        looked = [(a.key, session.file_stamp(a.path), c.key), (b.key, session.file_stamp(b.path), None)]
        with mock.patch.object(w.remember._checks, "take", return_value=looked):
            w.remember._take_results()
        self.assertEqual((w.items, w.grid.count()), ([b, c], 2))
        _wait(lambda: b.thumb is not None)


class ClosingWhileADriveHangs(_Dir):
    """The reads hang until the window is closed, as on a network drive that has just gone; or for 20 seconds."""

    def setUp(self):
        super().setUp()
        self.gate, self.late = threading.Event(), []
        timer = threading.Timer(20, lambda: (self.late.append(1), self.gate.set()))
        timer.start()
        self.addCleanup(timer.cancel)
        self.reading = []
        real = imageio.read

        def read(path):
            if Path(path).name.startswith("far"):
                self.reading.append(path)
                self.gate.wait()
            return real(path)

        self.patch(mock.patch.object(imageio, "read", read))
        for module in (main_window, editor_page):
            self.patch(mock.patch.object(module, "CLOSE_WAIT_MS", 50))

    def close(self, w, *pools):
        self.assertTrue(w.close())
        self.assertEqual(self.late, [], "closing waited for the drive")
        self.assertFalse(w.isVisible())
        self.gate.set()  # what comes in now, with the window closed, harms nothing
        for pool in pools:
            self.assertTrue(pool.waitForDone(20000))
        for _ in range(5):
            app.processEvents()

    def test_the_thumbnails(self):
        w = MainWindow()
        w.show()
        w.add_paths(self.pictures("far1.png", "far2.png"))
        _wait(lambda: self.reading)
        self.close(w, w._pool)

    def test_the_picture_in_the_editor(self):
        w = MainWindow()
        w.show()
        item = ImageItem(self.pictures("far.png")[0])
        w.editor.open(item, 0, 1, w.globals, w.mode)
        _wait(lambda: self.reading)
        self.close(w, w.editor._loader)


class ChangedBeforeTheCrop(_Dir):
    def test_the_picture_is_searched_again_and_shown_as_it_is(self):
        def find(img, *_):
            return (img[:, :, 2] > 200) & (img[:, :, 0] < 60), [0.9]

        said, out = [], self.tmp / "out"
        out.mkdir()
        self.patch(mock.patch.object(ai_mask, "find", find))
        self.patch(mock.patch.object(ai_mask, "release", lambda: None))
        self.patch(mock.patch.object(auto_crop, "ensure_crop_ready", lambda _parent: True))
        self.patch(mock.patch.object(QFileDialog, "getExistingDirectory", return_value=str(out)))
        self.patch(mock.patch.object(QMessageBox, "exec", lambda box: said.append(box.text()) or 0))
        img = np.full((200, 300, 3), 255, np.uint8)
        img[25:75, 200:275] = (0, 0, 255)
        src = self.tmp / "a.png"
        src.write_bytes(cv2.imencode(".png", img)[1].tobytes())
        item = ImageItem(src, thumb=img, size=(300, 200))
        dlg = auto_crop.AutoCropDialog([item], G, "balanced")
        self.addCleanup(lambda: dlg._open and dlg.done(0))
        dlg.show()
        dlg.prompt.setText("red")
        dlg._preview()
        _wait(lambda: dlg._finder is None and id(item) in dlg._pix)
        self.assertEqual(dlg._found[id(item)].size, (200, 300))
        turned = cv2.rotate(img, cv2.ROTATE_90_CLOCKWISE)  # in another program
        src.write_bytes(cv2.imencode(".png", turned)[1].tobytes())
        dlg._crop()
        _wait(lambda: dlg._cropper is None and said)
        self.assertIn("Saved 1 of 1", said[0])
        crop = cv2.imread(str(out / "a.png"))
        self.assertGreater(float(find(crop)[0].mean()), 0.4)  # the thing is in the crop
        self.assertEqual((dlg._found[id(item)].size, item.size), ((300, 200), (200, 300)))
        _wait(lambda: id(item) in dlg._pix)  # its preview was read again
        shown = dlg._pix[id(item)]
        self.assertGreater(shown.height(), shown.width())


if __name__ == "__main__":
    unittest.main()
