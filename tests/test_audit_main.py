"""Regression tests for the main window audit: the CPU warning of Best quality (B5), finding the cards on screen
(P1), the editor's counter after a drop (B9) and the thumbnail previews rendered on worker threads (P3).
Offscreen (QT_QPA_PLATFORM=offscreen python -m unittest discover tests). Settings go to a temporary file."""
import os
import tempfile
import threading
import time
import unittest
from unittest import mock
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
os.environ["RULZ_SEND_DIR"] = ""  # Send to looks nowhere: never the real %APPDATA%\RulZ AI Tools Suite folder
os.environ["RULZ_EVENTS_DIR"] = ""

import cv2
import numpy as np
from PySide6.QtCore import QObject, QSettings
from PySide6.QtWidgets import QApplication, QListWidgetItem, QProgressDialog

from rulz import ai_jpeg, config

_tmp = tempfile.TemporaryDirectory()
_settings = QSettings(str(Path(_tmp.name) / "settings.ini"), QSettings.IniFormat)
config.settings = lambda: _settings  # never the real registry

from rulz.filters import BEST  # noqa: E402
from rulz.ui import main_window, theme  # noqa: E402
from rulz.ui.main_window import ITEM_ROLE, MainWindow  # noqa: E402
from rulz.ui.workers import ImageItem  # noqa: E402

app = QApplication.instance() or QApplication([])
theme.apply(app)


def tearDownModule():
    """Free every window while the QApplication is still there (see test_ui.tearDownModule)."""
    import shiboken6
    from PySide6.QtCore import QCoreApplication, QEvent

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


def _fill(win: MainWindow, n: int, side: int = 40) -> None:
    """n pictures in the grid without loading anything: each has a small thumbnail already."""
    rng = np.random.default_rng(1)
    base = rng.integers(0, 256, (side, int(side * 1.3), 3), dtype=np.uint8)
    for i in range(n):
        it = ImageItem(Path(f"x{i}.jpg"))
        it.thumb = np.roll(base, i % 20, axis=0).copy()
        win.items.append(it)
        li = QListWidgetItem()
        li.setData(ITEM_ROLE, it)
        win.grid.addItem(li)
        win._cards[id(it)] = li
    win._update_counts()


class _Window(unittest.TestCase):
    def setUp(self):
        config.settings().remove("global")  # other test files share the settings file: keep their sliders at 0
        self.win = MainWindow()
        self.win.resize(1000, 700)
        self.win.show()
        app.processEvents()

    def tearDown(self):
        self.win.close()
        self.win.deleteLater()
        app.processEvents()
        config.settings().remove("global")


class CpuWarningTests(_Window):
    """B5: Best quality on the CPU takes minutes a picture; the editor and Save all say so."""

    def _editor_busy(self, device):
        w = self.win
        _fill(w, 1)
        ed = w.editor
        ed.item, ed._full, ed.mode = w.items[0], np.zeros((8, 8, 3), np.float32), BEST
        ed.item.custom["jpeg"] = 50
        started = []
        ed._pool.start = lambda job: started.append(job)  # no real AI run
        with mock.patch.object(ai_jpeg, "device", lambda: device, create=True):
            ed._request()
        self.assertEqual(len(started), 1)
        return ed.message.text()

    def test_editor_says_cpu_is_very_slow(self):
        text = self._editor_busy("cpu")
        self.assertIn("CPU", text)
        self.assertIn("minutes", text)
        self.assertNotIn("a few seconds", text)

    def test_editor_on_gpu_or_unloaded_model_keeps_its_text(self):
        for device in ("cuda", None):
            w = self.win
            w.editor._running = False
            self.assertIn("a few seconds", self._editor_busy(device))

    def _save_label(self, device):
        w = self.win
        _fill(w, 2)
        w.mode = BEST
        w.globals["jpeg"] = 50
        labels = []

        class FakeSaver(QObject):
            from PySide6.QtCore import Signal
            progress = Signal(int, str)
            finished_all = Signal(int, list)

            def __init__(self, jobs, mode):
                super().__init__()

            def cancel(self):
                pass

            def start(self):
                pass

            def isRunning(self):
                return False

        out = tempfile.mkdtemp(dir=_tmp.name)
        saved = (main_window.SaveAll, main_window.ensure_ready, main_window.QFileDialog.getExistingDirectory)
        main_window.SaveAll = FakeSaver
        main_window.ensure_ready = lambda parent: True
        main_window.QFileDialog.getExistingDirectory = staticmethod(lambda *a, **k: out)
        try:
            with mock.patch.object(ai_jpeg, "device", lambda: device, create=True):
                w._save_all()
                dlg = w.findChild(QProgressDialog)
                w._saver.progress.emit(0, "a.jpg")
                labels.append(dlg.labelText())
                w._closing = True  # no "Saved…" box
                w._saver.finished_all.emit(0, [])
        finally:
            main_window.SaveAll, main_window.ensure_ready = saved[:2]
            main_window.QFileDialog.getExistingDirectory = saved[2]
        return labels[0]

    def test_save_all_says_cpu_is_very_slow(self):
        text = self._save_label("cpu")
        self.assertIn("Saving a.jpg", text)
        self.assertIn("CPU", text)
        self.assertIn("minutes", text)

    def test_save_all_on_gpu_has_no_warning(self):
        self.assertEqual(self._save_label("cuda"), "Saving a.jpg…")


class OnScreenTests(_Window):
    """P1: the cards on screen are found without asking every queued card for its rectangle."""

    def _old(self, items):
        w = self.win
        view = w.grid.viewport().rect()
        return [it for it in items if view.intersects(w.grid.visualItemRect(w._cards[id(it)]))]

    def test_same_cards_as_asking_each_one_at_every_scroll_position(self):
        w = self.win
        _fill(w, 203)  # a partial last row at most widths
        w._render_timer.stop()
        bar = w.grid.verticalScrollBar()
        rng = np.random.default_rng(3)
        subset = [w.items[i] for i in sorted(rng.choice(203, 90, replace=False))]
        checked = set()
        for width in (1000, 1337, 700, 450):
            w.resize(width, 700)
            app.processEvents()
            top, end = bar.minimum(), bar.maximum()
            self.assertGreater(end, 0)
            for pos in (top, 1, 249, 250, 251, (top + end) // 2, end - 130, end - 1, end):
                bar.setValue(pos)
                app.processEvents()
                for items in (w.items, subset, w.items[::-1]):
                    want = self._old(items)
                    self.assertEqual([id(i) for i in w._on_screen(items)], [id(i) for i in want],
                                     f"width {width}, scroll {pos}")
                    checked.add(len(want))
        self.assertTrue(len(checked) > 2 and 0 not in checked)  # the positions did differ

    def test_short_list_and_nothing_on_screen(self):
        w = self.win
        _fill(w, 3)  # content shorter than the viewport: the bottom probe falls below the last card
        self.assertEqual([id(i) for i in w._on_screen(w.items)], [id(i) for i in self._old(w.items)])
        self.assertEqual(len(w._on_screen(w.items)), 3)
        self.assertEqual(w._on_screen([]), [])

    def test_asks_only_a_few_cards_with_thousands_queued(self):
        w = self.win
        _fill(w, 3000)
        w._render_timer.stop()
        asked = []
        real = w.grid.visualItemRect
        w.grid.visualItemRect = lambda li: (asked.append(1), real(li))[1]
        try:
            w._queue_render(w.items)
        finally:
            del w.grid.visualItemRect
        self.assertLess(len(asked), 200)  # was one per queued card: 3000
        self.assertEqual(len(w._render_queue), 3000)
        self.assertEqual(list(w._render_queue)[:len(self._old(w.items))],
                         [it for it in w.items if it in self._old(w.items)])


class DropWhileEditingTests(_Window):
    """B9: pictures dropped while the editor is open change its "i / total" counter and its Next button."""

    def test_counter_and_next_button_follow_the_list(self):
        d = tempfile.TemporaryDirectory()
        self.addCleanup(d.cleanup)
        rng = np.random.default_rng(0)
        paths = []
        for i in range(5):
            p = Path(d.name) / f"p{i}.png"
            cv2.imwrite(str(p), rng.integers(0, 256, (30, 40, 3), dtype=np.uint8))
            paths.append(p)
        w = self.win
        w.add_paths(paths[:3])
        _wait(lambda: all(it.thumb is not None for it in w.items))
        w._open(2)  # the last one: Next is off
        self.assertFalse(w.editor.next_btn.isEnabled())
        self.assertEqual(w.editor.counter.text(), "3 / 3")
        self.assertEqual(w.add_paths(paths[3:]), 2)  # what dropEvent calls
        self.assertEqual(w.editor.counter.text(), "3 / 5")
        self.assertTrue(w.editor.next_btn.isEnabled())
        w._navigate(1)
        self.assertEqual(w.editor.counter.text(), "4 / 5")


class ThreadedPreviewTests(_Window):
    """P3: card previews are made on worker threads, a few at a time, and only the current ones are shown."""

    def _wrap_process(self, gate=None):
        """main_window.process, noting which thread runs it and how many run at once."""
        real = main_window.process
        log = {"threads": set(), "running": 0, "peak": 0, "calls": [], "lock": threading.Lock()}

        def wrapped(img, settings, *a, **k):
            with log["lock"]:
                log["threads"].add(threading.get_ident())
                log["running"] += 1
                log["peak"] = max(log["peak"], log["running"])
                log["calls"].append(settings["color"])
            try:
                if gate is not None:
                    gate.wait(20)
                return real(img, settings, *a, **k)
            finally:
                with log["lock"]:
                    log["running"] -= 1

        patcher = mock.patch.object(main_window, "process", wrapped)
        patcher.start()
        self.addCleanup(patcher.stop)
        return log

    def _current(self, w):
        # Only the cards near the view keep a preview (far ones are let go to save memory)
        near = w._near_items()
        return all(it.preview_key == main_window._thumb_key(it, w.globals)
                   for it in w.items if near is None or id(it) in near)

    def test_previews_are_made_off_the_gui_thread_with_a_few_jobs_out(self):
        w = self.win
        w.resize(1000, 1000)  # all 60 are near the view, whatever the font
        app.processEvents()
        _fill(w, 60)
        log = self._wrap_process()
        w._on_global("color", 40)
        _wait(lambda: self._current(w) and not w._render_queue)
        self.assertNotIn(threading.get_ident(), log["threads"])  # was the GUI thread
        self.assertLessEqual(log["peak"], w._render_pool.maxThreadCount())
        self.assertEqual(len(log["calls"]), 60)
        self.assertTrue(all(it.preview is not None and not it.preview.isNull() for it in w.items))
        self.assertFalse(w._in_flight)
        self.assertIsNot(w._render_pool, w._pool)  # loading thumbnails isn't kept waiting behind previews

    def test_only_a_few_jobs_are_started_at_once(self):
        w = self.win
        _fill(w, 200)
        gate = threading.Event()
        log = self._wrap_process(gate)
        w._on_global("color", 10)
        end = time.time() + 0.5
        while time.time() < end:
            app.processEvents()
            time.sleep(0.005)
        self.assertEqual(len(w._in_flight), w._render_pool.maxThreadCount())
        self.assertLessEqual(len(log["calls"]), w._render_pool.maxThreadCount())
        self.assertEqual(len(w._render_queue), 200)  # waiting, and the running ones until they arrive
        gate.set()
        _wait(lambda: self._current(w) and not w._render_queue)

    def test_a_result_for_an_old_value_is_not_shown(self):
        w = self.win
        _fill(w, 12)
        gate = threading.Event()
        log = self._wrap_process(gate)
        w._on_global("color", 10)
        _wait(lambda: len(w._in_flight) == w._render_pool.maxThreadCount())
        running = [i for i in w.items if id(i) in w._in_flight]
        w._on_global("color", 20)  # the running jobs now make an out-of-date picture
        gate.set()
        _wait(lambda: self._current(w) and not w._render_queue)
        self.assertTrue(all(it.preview_key == ("color", 20, None) for it in w.items))
        self.assertTrue(all(it.preview_key == ("color", 20, None) for it in running))
        self.assertEqual(sorted(set(log["calls"])), [10, 20])

    def test_a_card_that_fails_is_not_tried_again_and_again(self):
        w = self.win
        _fill(w, 6)
        calls = []

        def failing(img, settings, *a, **k):
            calls.append(1)
            raise RuntimeError("broken thumbnail")

        with mock.patch.object(main_window, "process", failing):
            w._on_global("color", 30)
            _wait(lambda: not w._render_queue and not w._in_flight, timeout=10)
            end = time.time() + 0.5
            while time.time() < end:
                app.processEvents()
                time.sleep(0.005)
        self.assertEqual(len(calls), 6)  # once each, not forever

    def test_clearing_with_jobs_out_then_adding_new_cards(self):
        w = self.win
        _fill(w, 20)
        gate = threading.Event()
        self._wrap_process(gate)
        w._on_global("color", 10)
        _wait(lambda: len(w._in_flight) == w._render_pool.maxThreadCount())
        old = list(w.items)
        with mock.patch.object(main_window.QMessageBox, "question", return_value=main_window.QMessageBox.Yes):
            w._clear()
        _fill(w, 8)  # new cards while the old jobs are still blocked
        w._on_global("color", 20)
        gate.set()
        _wait(lambda: self._current(w) and not w._render_queue and not w._in_flight)
        self.assertTrue(all(it.preview_key == ("color", 20, None) for it in w.items))
        self.assertTrue(all(it.removed for it in old))

    def test_removed_and_cleared_cards_and_closing_are_safe_with_jobs_out(self):
        w = self.win
        _fill(w, 30)
        gate = threading.Event()
        self._wrap_process(gate)
        w._on_global("color", 10)
        _wait(lambda: len(w._in_flight) == w._render_pool.maxThreadCount())
        running = [i for i in w.items if id(i) in w._in_flight]
        for r in sorted((w.items.index(i) for i in running), reverse=True):
            w.grid.item(r).setSelected(True)
        w._remove_selected()
        gate.set()
        _wait(lambda: not w._in_flight)
        self.assertTrue(all(i.preview is None for i in running))  # taken out: no picture made for them
        _wait(lambda: self._current(w) and not w._render_queue)
        gate.clear()
        w._on_global("color", 30)
        _wait(lambda: len(w._in_flight) == w._render_pool.maxThreadCount())
        threading.Timer(0.3, gate.set).start()
        w.close()  # waits for the running jobs; the results that arrive later are dropped
        for _ in range(20):
            app.processEvents()
            time.sleep(0.01)


if __name__ == "__main__":
    unittest.main()
