"""The thumbnails of the cards on screen are read before those of the thousands added earlier. The order of the reads is
looked at, not the time. Offscreen; settings go to a temporary file."""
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

import cv2
import numpy as np
from PySide6.QtCore import QCoreApplication, QEvent, QSettings
from PySide6.QtWidgets import QApplication

from rulz import config, imageio

_tmp = tempfile.TemporaryDirectory()
_settings = QSettings(str(Path(_tmp.name) / "settings.ini"), QSettings.IniFormat)
config.settings = lambda: _settings  # never the real registry

from rulz.ui import theme, workers  # noqa: E402
from rulz.ui.main_window import MainWindow  # noqa: E402

app = QApplication.instance() or QApplication([])
theme.apply(app)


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


class OnScreenFirst(unittest.TestCase):
    """One thread reads, and the first read waits for ``gate``: what is read after it was decided by the window."""

    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.tmp = Path(folder.name)
        self.gate, self.read = threading.Event(), []
        self.addCleanup(self.gate.set)
        real = imageio.load_sized

        def load_sized(path, side):
            self.read.append(Path(path).name)
            self.gate.wait(30)
            return real(path, side)

        patcher = mock.patch.object(imageio, "load_sized", load_sized)
        self.addCleanup(patcher.stop)
        patcher.start()
        self.win = MainWindow()
        self.addCleanup(self.win.close)
        self.win._pool.setMaxThreadCount(1)
        self.win.resize(1200, 800)
        self.win.show()

    def pictures(self, n, start=0):
        out = []
        for i in range(start, start + n):
            out.append(self.tmp / f"é{i:03d}.png")
            img = np.full((12, 16, 3), i % 250, np.uint8)
            out[-1].write_bytes(cv2.imencode(".png", img)[1].tobytes())
        return out

    def add(self, n, start=0):
        self.win.add_paths(self.pictures(n, start))
        _wait(lambda: self.read)

    def scroll_to_end(self):
        bar = self.win.grid.verticalScrollBar()
        _wait(lambda: bar.maximum() > 0)
        bar.setValue(bar.maximum())
        self.settle()
        shown = [it.path.name for it in self.win._on_screen(self.win.items)]
        self.assertGreater(len(shown), 5)
        return shown

    def settle(self):
        """The window has said which cards are on screen."""
        self.win._near_timer.start()
        _wait(lambda: not self.win._near_timer.isActive())

    def finish(self):
        self.gate.set()
        _wait(lambda: all(it.thumb is not None for it in self.win.items))

    def test_after_a_scroll_to_the_end(self):
        self.add(150)
        shown = self.scroll_to_end()
        self.assertIn("é149.png", shown)
        self.finish()
        self.assertEqual(self.read[1:1 + len(shown)], shown)  # the last ones of 150 before
        self.assertEqual(sorted(self.read), [f"é{i:03d}.png" for i in range(150)])  # each once

    def test_without_a_scroll_in_the_order_of_the_list(self):
        self.add(40)
        self.settle()
        self.finish()
        self.assertEqual(self.read, [f"é{i:03d}.png" for i in range(40)])

    def test_pictures_added_while_the_end_is_on_screen(self):
        self.add(100)
        self.scroll_to_end()
        self.win.add_paths(self.pictures(3, start=100))
        self.settle()
        shown = [it.path.name for it in self.win._on_screen(self.win.items)]
        self.finish()
        self.assertEqual(self.read[1:1 + len(shown)], shown)
        self.assertEqual(len(self.read), 103)

    def test_a_cleared_list_reads_no_more(self):
        self.add(30)
        self.win._clear_list()
        self.win.add_paths(self.pictures(1, start=500))
        self.finish()
        self.assertEqual(self.read, ["é000.png", "é500.png"])
        self.assertIsNone(self.win._unread.take())

    def test_a_file_that_is_gone_or_broken_gets_its_error(self):
        paths = self.pictures(3)
        paths[1].write_bytes(b"no picture")
        paths[2].unlink()
        self.win.add_paths([*paths, self.tmp / "gone.png"], listed=True)
        self.gate.set()
        _wait(lambda: all(it.thumb is not None or it.error for it in self.win.items))
        self.assertEqual([bool(it.error) for it in self.win.items], [False, True, True, True])


class TheLine(unittest.TestCase):
    def test_who_is_next(self):
        a, b, c, d = items = [SimpleNamespace(name=n) for n in "abcd"]
        line = workers.Unread()
        self.assertIsNone(line.take())
        line.first([a])  # not waiting
        self.assertIsNone(line.take())
        for it in items:
            line.add(it)
        line.add(b)  # already in line
        line.first([d, c])
        self.assertEqual([line.take() for _ in range(5)], [d, c, a, b, None])
        line.add(a)
        line.clear()
        self.assertIsNone(line.take())

    def test_a_job_without_a_picture_left_does_nothing(self):
        got = []
        job = workers.NextThumb(workers.Unread(), SimpleNamespace(done=SimpleNamespace(emit=lambda *a: got.append(a))))
        job.run()
        self.assertEqual((got, job.item, job.emitter, job.unread), ([], None, None, None))


if __name__ == "__main__":
    unittest.main()
