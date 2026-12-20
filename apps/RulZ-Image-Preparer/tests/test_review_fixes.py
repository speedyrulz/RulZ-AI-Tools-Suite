"""Fixes from the review of the 0.9.0 open-item work."""
import os
import struct
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
os.environ["RULZ_SEND_DIR"] = ""  # Send to looks nowhere: never the real %APPDATA%\RulZ AI Tools Suite folder
os.environ["RULZ_EVENTS_DIR"] = ""
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "-1")
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from PySide6.QtWidgets import QApplication  # noqa: E402

from rulz import imageio  # noqa: E402
from rulz.ui import ai_setup  # noqa: E402

app = QApplication.instance() or QApplication([])


class CutShortIfdTests(unittest.TestCase):
    def test_an_ifd_without_its_next_link_is_refused(self):
        entry = struct.pack("<HHI4s", 0x010F, 2, 4, b"Cam\0")  # Make, short enough to sit in the entry
        whole = b"II*\0" + struct.pack("<I", 8) + struct.pack("<H", 1) + entry + struct.pack("<I", 0)
        kept, _ = imageio._exif_ifd(whole, "<", 8, imageio._KEEP_IFD0)
        self.assertIn(0x010F, kept)
        with self.assertRaises(ValueError):
            imageio._exif_ifd(whole[:-4], "<", 8, imageio._KEEP_IFD0)  # cut right after the entry


class _Answer:
    status = 200
    headers = {}

    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False

    def read1(self, n):
        return b""


class CancelledDownloadTests(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp())
        self.part = self.tmp / "m.bin.part"
        self.part.write_bytes(b"x" * 10)  # the new download's bytes so far
        self.addCleanup(ai_setup._orphans.clear)

    def test_cancelled_while_waiting_for_the_answer_leaves_the_file_alone(self):
        dl = ai_setup._Download([])

        def answer(*a, **k):
            dl.cancel()  # Cancel pressed while the server was answering
            return _Answer()  # a 200 would have truncated the part

        with mock.patch.object(ai_setup.urllib.request, "urlopen", answer):
            with self.assertRaises(RuntimeError):
                dl._fetch("http://127.0.0.1:9/m.bin", self.part, 100, 0, 100)
        self.assertEqual(self.part.read_bytes(), b"x" * 10)

    def test_a_new_download_waits_for_a_cancelled_one(self):
        calls = []

        class Old:
            def wait(self, ms):
                calls.append(ms)
                return len(calls) >= 3  # still ending for a moment

        ai_setup._orphans.append(Old())
        new = ai_setup._Download([])
        new.run()  # no files: only the wait
        self.assertEqual(len(calls), 3)

    def test_cancel_while_waiting_for_the_old_one(self):
        class Stuck:
            def wait(self, ms):
                return False

        ai_setup._orphans.append(Stuck())
        new = ai_setup._Download([])
        failed = []
        new.failed.connect(failed.append)
        new.cancel()
        new.run()
        self.assertEqual(failed, ["Cancelled"])


class BlankCardTests(unittest.TestCase):
    """Cards that were far away (no preview kept) must get one when they come into view without a scroll."""

    def setUp(self):
        import cv2
        import numpy as np
        from PySide6.QtCore import QSettings

        from rulz import config
        from rulz.ui import theme
        from rulz.ui.main_window import MainWindow

        self.tmp = tempfile.TemporaryDirectory()
        settings = QSettings(str(Path(self.tmp.name) / "s.ini"), QSettings.IniFormat)
        patcher = mock.patch.object(config, "settings", lambda: settings)  # never the real registry
        patcher.start()
        self.addCleanup(patcher.stop)
        theme.apply(app)
        img = (np.random.default_rng(1).random((60, 90, 3)) * 255).astype(np.uint8)
        pics = Path(self.tmp.name) / "pics"
        pics.mkdir()
        for i in range(400):
            cv2.imwrite(str(pics / f"p{i:04d}.png"), img)
        self.win = MainWindow()
        self.addCleanup(self.win.deleteLater)
        self.addCleanup(self.win.close)
        self.win.resize(1320, 900)
        self.win.show()
        self.win.add_paths([str(pics)])
        self._pump(until=lambda: all(it.thumb is not None for it in self.win.items))
        self._settle()

    def _pump(self, seconds=0.0, until=None, limit=30.0):
        import time
        end = time.time() + (limit if until else seconds)
        while time.time() < end:
            app.processEvents()
            if until and until():
                return

    def _settle(self):
        self._pump(0.3)
        self._pump(until=lambda: not self.win._in_flight and not self.win._render_queue, limit=10)
        self._pump(0.3)

    def _blank_on_screen(self):
        w = self.win
        lo, hi = w._visible_rows(w.grid.viewport().rect())
        return [i for i in range(lo, hi + 1) if w.items[i].preview is None]

    def test_removing_cards_at_the_top(self):
        w = self.win
        w.grid.verticalScrollBar().setValue(0)
        self._settle()
        for row in range(200):
            w.grid.item(row).setSelected(True)
        w._remove_selected()
        self._settle()
        self.assertEqual(self._blank_on_screen(), [])

    def test_window_enlarged_while_in_the_editor(self):
        w = self.win
        w.resize(300, 350)
        self._settle()
        w._open(0)
        self._pump(0.3)
        w.resize(1800, 1400)
        self._pump(0.3)
        w._show_library()
        self._settle()
        self.assertEqual(self._blank_on_screen(), [])


class ExitWaitTests(unittest.TestCase):
    def test_exit_waits_for_every_cancelled_download_to_end(self):
        log = []

        class Orphan:
            def __init__(self, name):
                self.name = name

            def cancel(self):
                log.append(("cancel", self.name))

            def wait(self, *ms):
                log.append(("wait", self.name, ms))  # no time limit: a checksum may outlast one
                return True

        ai_setup._orphans[:] = [Orphan("a"), Orphan("b")]
        self.addCleanup(ai_setup._orphans.clear)
        ai_setup.finish_downloads()
        self.assertEqual(log, [("cancel", "a"), ("cancel", "b"), ("wait", "a", ()), ("wait", "b", ())])


if __name__ == "__main__":
    unittest.main()
