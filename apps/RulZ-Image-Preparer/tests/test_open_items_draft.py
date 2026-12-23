"""The editor's quick draft: a screen-sized preview shows while the full-size result is made, and the
full-size one replaces it. Offscreen, settings in a temporary file (never the registry), no AI model; the
full-size job is held back with a gate where the order matters, and the draft threshold is lowered so small
pictures count as big ones.
(QT_QPA_PLATFORM=offscreen python -m unittest tests.test_open_items_draft)"""
import os
import tempfile
import threading
import time
import unittest
from pathlib import Path
from unittest import mock

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import cv2
import numpy as np
from PySide6.QtCore import QSettings
from PySide6.QtGui import QColor, QImage, QPixmap
from PySide6.QtWidgets import QApplication

from rulz import config

_tmp = tempfile.TemporaryDirectory()
_settings = QSettings(str(Path(_tmp.name) / "settings.ini"), QSettings.IniFormat)
config.settings = lambda: _settings  # never the real registry

from rulz.filters import ADJUSTMENTS, BALANCED  # noqa: E402
from rulz.shadows import ShadowEdit, Stroke  # noqa: E402
from rulz.ui import editor_page, theme, workers  # noqa: E402
from rulz.ui.compare_view import SIDE, SLIDER, CompareView  # noqa: E402
from rulz.ui.editor_page import EditorPage, _draft_text  # noqa: E402
from rulz.ui.workers import ImageItem  # noqa: E402

app = QApplication.instance() or QApplication([])
theme.apply(app)

GLOBALS = {k: 0 for k in ADJUSTMENTS}
FULL = (400, 240)  # width, height of the test pictures
SMALL_SIDE = 100  # the draft's long side in these tests


def _wait(cond, timeout=60.0):  # generous: a busy PC runs these several times slower
    end = time.time() + timeout
    while not cond():
        if time.time() > end:
            raise TimeoutError
        app.processEvents()
        time.sleep(0.005)


def _picture(name, size=FULL) -> Path:
    rng = np.random.default_rng(3)
    w, h = size
    img = np.clip(np.linspace(40, 200, w)[None, :, None] + rng.normal(0, 12, (h, w, 3)), 0, 255).astype(np.uint8)
    path = Path(_tmp.name) / name
    cv2.imwrite(str(path), img)
    return path


def tearDownModule():
    import shiboken6

    for w in QApplication.topLevelWidgets():
        if shiboken6.isValid(w):
            w.close()
            w.deleteLater()
    app.processEvents()


class _Editor(unittest.TestCase):
    def setUp(self):
        self._draft_side = mock.patch.object(editor_page, "DRAFT_SIDE", SMALL_SIDE)
        self._draft_side.start()
        self.gate = threading.Event()
        real = workers.process_cached

        def slow(*args, **kw):
            self.gate.wait(20)
            return real(*args, **kw)

        self._slow = mock.patch.object(workers, "process_cached", slow)
        self._slow.start()
        self.ed = EditorPage()
        self.ed.resize(900, 600)
        self.ed.show()
        self.pic = _picture("a.png")

    def tearDown(self):
        self.gate.set()
        self.ed.shutdown()
        self.ed.deleteLater()
        app.processEvents()
        self._slow.stop()
        self._draft_side.stop()

    def open(self, **custom):
        item = ImageItem(self.pic)
        item.custom.update(custom)
        self.ed.open(item, 0, 1, GLOBALS, BALANCED)
        return item

    def proc_size(self):
        pm = self.ed.view._proc
        return None if pm is None else (pm.width(), pm.height())

    def wait_draft(self):
        _wait(lambda: self.ed._draft_shown is not None and self.ed._draft_shown == self.ed._wanted())

    def wait_full(self):
        self.gate.set()
        _wait(lambda: not self.ed._running and self.ed._shown_key == self.ed._wanted())


class DraftTests(_Editor):
    def test_draft_shows_first_and_the_full_result_replaces_it(self):
        self.open(color=50)
        self.wait_draft()  # the full-size job is still held back
        self.assertTrue(self.ed._running)
        self.assertIsNone(self.ed._shown_key)
        self.assertEqual(self.proc_size(), (SMALL_SIDE, 60))  # screen-sized copy of 400 x 240
        self.assertEqual(self.ed.message.text(), "Draft")
        self.wait_full()
        self.assertEqual(self.proc_size(), FULL)
        self.assertIsNone(self.ed._draft_shown)
        self.assertEqual(self.ed.message.text(), "")  # the note goes with the draft

    def test_the_note_names_only_the_steps_that_are_set(self):
        both = {"jpeg": 50, "detail": 30}
        self.assertEqual(_draft_text(both), "Draft: JPEG clean-up and Detail show when the full-size result is ready")
        self.assertEqual(_draft_text({"jpeg": 50}), "Draft: JPEG clean-up shows when the full-size result is ready")
        self.assertEqual(_draft_text({"detail": 9, "jpeg": 0}), "Draft: Detail shows when the full-size result is ready")
        self.assertEqual(_draft_text({"color": 50}), "Draft")
        self.open(color=50, jpeg=40)
        self.wait_draft()
        self.assertEqual(self.ed.message.text(), "Draft: JPEG clean-up shows when the full-size result is ready")
        self.wait_full()
        self.assertEqual(self.ed.message.text(), "")

    def test_the_draft_never_runs_the_ai_model_and_keeps_the_ai_note(self):
        from rulz import ai_jpeg
        from rulz.filters import BEST

        seen = []
        real = editor_page.process

        def spy(img, settings, mode, full_size=True, shadow=None, cancel=None):
            seen.append((mode, full_size, img.shape[:2]))
            return real(img, settings, mode, full_size, shadow, cancel)

        with mock.patch.object(editor_page, "process", spy), \
                mock.patch.object(ai_jpeg, "device", lambda: "cuda", create=True):
            self.ed.mode = BEST
            item = ImageItem(self.pic)
            item.custom.update(color=50, jpeg=40)
            self.ed.open(item, 0, 1, GLOBALS, BEST)
            self.wait_draft()
            self.assertEqual(seen[0][1:], (False, (60, SMALL_SIDE)))  # full_size=False: no JPEG step, no model
            text = self.ed.message.text()
            self.assertTrue(text.startswith("Draft: JPEG clean-up shows"), text)
            self.assertIn("AI is working", text)  # both notes, one line

    def test_a_shadow_stroke_gets_a_draft_too(self):
        item = ImageItem(self.pic)
        item.shadow = ShadowEdit(strokes=(Stroke(((0.3, 0.5), (0.6, 0.5)), 0.1),))
        self.ed.open(item, 0, 1, GLOBALS, BALANCED)
        self.wait_draft()
        self.assertEqual(self.proc_size(), (SMALL_SIDE, 60))
        self.wait_full()

    def test_zero_settings_show_no_draft(self):
        starts = []
        real = self.ed._draft_pool.start
        self.ed._draft_pool.start = lambda job: (starts.append(job), real(job))
        self.open()
        self.wait_full()
        self.assertEqual(starts, [])
        self.assertIsNone(self.ed._draft_shown)
        self.assertEqual(self.ed.message.text(), "")
        self.gate = threading.Event()  # hold its full job back, or on a busy PC it can land before the draft
        self.ed._on_slider("color", 50)  # a change does get one
        _wait(lambda: self.ed._draft_shown is not None)
        self.assertEqual(len(starts), 1)

    def test_a_small_picture_needs_no_draft(self):
        with mock.patch.object(editor_page, "DRAFT_SIDE", 1000):
            self.open(color=50)
            self.wait_full()
        self.assertIsNone(self.ed._draft_asked)
        self.assertEqual(self.proc_size(), FULL)

    def test_a_late_draft_never_covers_a_newer_full_result(self):
        self.open(color=50)
        self.wait_full()
        shown = self.ed.view._proc
        key = self.ed._shown_key
        late = QImage(10, 6, QImage.Format_RGB32)
        late.fill(QColor("red"))
        self.ed._on_draft((self.ed._gen, key), (late, None))  # its own full result is on screen already
        self.assertIs(self.ed.view._proc, shown)
        old = ((("color", 20),), BALANCED, None)
        self.ed._on_draft((self.ed._gen, old), (late, None))  # settings that were moved off since
        self.assertIs(self.ed.view._proc, shown)
        self.ed._on_draft((self.ed._gen - 1, key), (late, None))  # another picture's
        self.assertIs(self.ed.view._proc, shown)

    def test_an_older_draft_never_covers_a_newer_one_and_an_older_full_result_never_covers_a_draft(self):
        self.open(color=50)
        self.wait_draft()
        first = self.ed._wanted()
        self.ed._on_slider("color", 70)
        _wait(lambda: self.ed._draft_shown == self.ed._wanted())
        newer = self.ed.view._proc
        self.assertNotEqual(first, self.ed._wanted())
        late = QImage(10, 6, QImage.Format_RGB32)
        late.fill(QColor("red"))
        self.ed._on_draft((self.ed._gen, first), (late, None))  # the older draft arrives late
        self.assertIs(self.ed.view._proc, newer)
        full = QImage(*FULL, QImage.Format_RGB32)
        full.fill(QColor("blue"))
        self.ed._on_done((self.ed._gen, first), (full, None))  # the held-back job for the older settings ends
        self.assertIs(self.ed.view._proc, newer)  # the draft of the newer settings stays
        self.assertIsNone(self.ed._shown_key)
        self.assertTrue(self.ed.message.text().startswith("Draft"))
        self.wait_full()
        self.assertEqual(self.proc_size(), FULL)  # and its own full result replaces it
        self.assertEqual(self.ed.message.text(), "")

    def test_going_back_to_the_settings_of_the_shown_result_is_not_taken_for_shown(self):
        self.open(color=50)
        self.wait_full()
        self.gate.clear()
        self.ed._on_slider("color", 70)
        self.wait_draft()  # a draft of 70 is on screen; the full result of 50 is not
        self.ed._on_slider("color", 50)
        self.wait_full()  # so 50 is made again and shown at full size, not left as the 70 draft
        self.assertEqual(self.proc_size(), FULL)
        self.assertIsNone(self.ed._draft_shown)

    def test_switching_pictures_mid_job_shows_nothing_of_the_old_one(self):
        started, release = threading.Event(), threading.Event()
        real = editor_page.process

        def slow(*args, **kw):
            started.set()
            release.wait(20)
            return real(*args, **kw)

        with mock.patch.object(editor_page, "process", slow):
            self.open(color=50)
            _wait(started.is_set)  # the old picture's draft is being made
            other = _picture("b.png", (320, 200))
            item = ImageItem(other)
            self.ed.open(item, 1, 2, GLOBALS, BALANCED)  # all zero: no draft of its own
            release.set()
            self.gate.set()
            _wait(lambda: not self.ed._running and self.ed._shown_key == self.ed._wanted() and self.ed._full is not None)
            for _ in range(20):  # let anything late arrive
                app.processEvents()
                time.sleep(0.01)
        self.assertIsNone(self.ed._draft_shown)
        self.assertIsNone(self.proc_size())  # nothing to change: the view draws the new picture itself
        self.assertEqual((self.ed.view._orig.width(), self.ed.view._orig.height()), (320, 200))
        self.assertEqual(self.ed.message.text(), "")

    def _settle_then_hold(self, **custom):
        """A full result for `custom` on screen, then every later full job held back."""
        self.open(**custom)
        self.wait_full()
        self.gate.clear()
        self.starts = []
        real = self.ed._draft_pool.start
        self.ed._draft_pool.start = lambda job: (self.starts.append(job), real(job))
        return self.ed.view._proc

    def test_a_jpeg_change_keeps_the_shown_result_instead_of_a_raw_draft(self):
        shown = self._settle_then_hold(jpeg=50)
        self.ed._on_slider("jpeg", 60)
        _wait(lambda: self.ed._running)
        for _ in range(20):
            app.processEvents()
            time.sleep(0.01)
        self.assertEqual(self.starts, [])
        self.assertIs(self.ed.view._proc, shown)
        self.assertIsNone(self.ed._draft_shown)
        self.wait_full()

    def test_a_color_change_with_no_jpeg_or_detail_gets_a_draft(self):
        self._settle_then_hold(color=30)
        self.ed._on_slider("color", 60)
        self.wait_draft()
        self.assertEqual(len(self.starts), 1)
        self.assertEqual(self.proc_size(), (SMALL_SIDE, 60))
        self.wait_full()

    def test_a_color_change_while_jpeg_is_set_gets_no_draft(self):
        shown = self._settle_then_hold(jpeg=50, color=30)
        self.ed._on_slider("color", 60)
        _wait(lambda: self.ed._running)
        for _ in range(20):
            app.processEvents()
            time.sleep(0.01)
        self.assertEqual(self.starts, [])
        self.assertIs(self.ed.view._proc, shown)
        self.wait_full()

    def test_the_first_open_with_only_jpeg_or_detail_gets_no_draft(self):
        self.open(jpeg=50, detail=40)
        for _ in range(20):
            app.processEvents()
            time.sleep(0.01)
        self.assertIsNone(self.ed._draft_asked)
        self.assertIsNone(self.ed._draft_shown)
        self.wait_full()

    def _hold_drafts(self):
        """Every draft made from now on waits for the returned event."""
        dg, real = threading.Event(), editor_page.process

        def slow(*args, **kw):
            dg.wait(20)
            return real(*args, **kw)

        patch = mock.patch.object(editor_page, "process", slow)
        patch.start()
        self.addCleanup(patch.stop)
        self.addCleanup(dg.set)
        return dg

    def _settle(self, n=20):
        for _ in range(n):
            app.processEvents()
            time.sleep(0.01)

    def test_a_late_draft_does_not_drop_the_jpeg_clean_up_a_full_result_brought(self):
        dg = self._hold_drafts()
        self.open(jpeg=50)  # nothing to draft yet
        _wait(lambda: self.ed._running)  # the full job of jpeg 50 alone is running (held back)
        self.ed._on_slider("color", 50)  # a draft of this is asked for, and held back
        _wait(lambda: self.ed._draft_asked is not None)
        first, self.gate = self.gate, threading.Event()  # later full jobs wait on the new gate
        first.set()
        _wait(lambda: self.ed._basis is not None)  # the full result of jpeg 50 alone landed
        shown = self.ed.view._proc
        self.assertEqual(self.proc_size(), FULL)
        dg.set()  # the draft of color 50 comes in now, without the JPEG clean-up on screen
        self._settle(30)
        self.assertIs(self.ed.view._proc, shown)
        self.assertIsNone(self.ed._draft_shown)
        self.gate.set()

    def test_an_older_full_result_never_covers_a_newer_draft(self):
        self.open(color=50)
        self.wait_draft()  # A: draft on screen, its full job held back
        self.ed._on_slider("color", 60)  # B
        _wait(lambda: self.ed._draft_shown == self.ed._wanted())
        b_draft, b_key = self.ed.view._proc, self.ed._draft_shown
        dg = self._hold_drafts()
        self.ed._on_slider("color", 70)  # C: its draft is held back
        _wait(lambda: self.ed._draft_asked == self.ed._wanted())
        first, self.gate = self.gate, threading.Event()
        done = []
        self.ed._emitter.done.connect(lambda *a: done.append(a))  # runs after the editor's own handling
        first.set()  # A's full result ends before C's draft
        _wait(lambda: done)  # (its cache goes straight on to C's job, so it can't be told by that)
        self._settle(30)
        self.assertIs(self.ed.view._proc, b_draft)  # the picture doesn't go back to A
        self.assertEqual(self.ed._draft_shown, b_key)
        dg.set()
        self.wait_full()
        self.assertEqual(self.proc_size(), FULL)


class FailedJobTests(_Editor):
    """A full-size job that fails must not leave a draft of other settings on screen, and an old job's failure
    must not touch what is shown for newer settings."""

    def tearDown(self):
        self.other.set()
        super().tearDown()

    def setUp(self):
        super().setUp()
        slow = workers.process_cached
        self.other = threading.Event()  # holds the full-size jobs of other settings

        def failing(img, settings, *a, **kw):
            if settings.get("color") == 50:  # settings A
                self.gate.wait(20)
                raise MemoryError("out of memory")
            self.other.wait(20)
            return slow(img, settings, *a, **kw)

        patch = mock.patch.object(workers, "process_cached", failing)
        patch.start()
        self.addCleanup(patch.stop)

    def _settle(self, n=30):
        for _ in range(n):
            app.processEvents()
            time.sleep(0.01)

    def test_going_back_then_the_job_fails_shows_no_draft_of_other_settings(self):
        self.open(color=50)  # A: its full job is held, then fails
        self.wait_draft()
        self.ed._on_slider("color", 60)  # B
        _wait(lambda: self.ed._draft_shown == self.ed._wanted())
        b_draft = self.ed.view._proc
        dg = threading.Event()
        real = editor_page.process

        def held(*a, **kw):
            dg.wait(20)
            return real(*a, **kw)

        with mock.patch.object(editor_page, "process", held):
            self.ed._on_slider("color", 50)  # back to A, whose own draft doesn't arrive in time
            self._settle(5)
            self.gate.set()  # A fails
            _wait(lambda: not self.ed._running)
            self._settle()
            self.assertIsNot(self.ed.view._proc, b_draft)  # B's picture isn't passed off as A's
            self.assertIsNone(self.ed._draft_shown)
            self.assertTrue(self.ed.message.text().startswith("Couldn't process"))
            self.assertFalse(self.ed.view._busy)
            dg.set()
            self._settle()
            self.assertIsNone(self.ed.view._proc)  # nor does a late draft of A come back over the error
            self.assertIsNone(self.ed._draft_shown)

    def test_an_old_job_failing_leaves_the_newer_settings_alone(self):
        self.open(color=50)  # A: held, then fails
        self.wait_draft()
        self.ed._on_slider("color", 60)  # B
        _wait(lambda: self.ed._draft_shown == self.ed._wanted())
        b_draft = self.ed.view._proc
        self.gate.set()  # A fails, after the user moved on; B's full job is held
        _wait(lambda: self.ed._running and self.ed._shown_key != self.ed._order_last)
        self._settle()
        self.assertIs(self.ed.view._proc, b_draft)  # B's draft stays
        self.assertFalse(self.ed.message.text().startswith("Couldn't process"))  # A's error isn't B's
        self.assertTrue(self.ed.view._busy)
        self.other.set()
        _wait(lambda: self.ed._shown_key == self.ed._wanted() and not self.ed._running)  # B's full result
        self.assertEqual(self.proc_size(), FULL)


def _marked(size):
    """A smooth picture with a bright square, so a draft that is out of place shows."""
    w, h = size
    img = np.zeros((h, w, 3), np.uint8)
    img[..., 0] = np.linspace(30, 220, w)[None, :]
    img[..., 1] = np.linspace(30, 220, h)[:, None]
    img[..., 2] = 80
    img[h // 3: h // 3 + h // 8, w // 2: w // 2 + w // 8] = 255
    return img


def _pm(img) -> QPixmap:
    h, w = img.shape[:2]
    rgba = np.ascontiguousarray(cv2.cvtColor(img, cv2.COLOR_BGR2BGRA))
    return QPixmap.fromImage(QImage(rgba.data, w, h, rgba.strides[0], QImage.Format_RGB32).copy())


class AlignmentTests(unittest.TestCase):
    def _render(self, view) -> np.ndarray:
        q = view.grab().toImage().convertToFormat(QImage.Format_RGB32)
        a = np.frombuffer(q.constBits(), np.uint8).reshape(q.height(), q.bytesPerLine() // 4, 4)
        return a[:, :q.width(), :3].astype(np.float32)

    def test_a_smaller_processed_pixmap_lines_up_with_the_full_one(self):
        full = _marked((800, 480))
        small = cv2.resize(full, (200, 120), interpolation=cv2.INTER_AREA)
        view = CompareView()
        view.resize(700, 420)
        view.show()
        for mode in (SIDE, SLIDER):
            for zoom, center in ((None, None), (2.0, (500.0, 150.0)), (1.0, (300.0, 300.0))):
                view.set_mode(mode)
                view.set_images(_pm(full), _pm(full))
                if zoom is not None:
                    view.set_zoom(zoom)
                    view._center = type(view._center)(*center)
                view.set_processed(_pm(full))
                app.processEvents()
                want = self._render(view)
                view.set_processed(_pm(small))
                app.processEvents()
                got = self._render(view)
                half = want.shape[1] // 2  # the processed picture: right pane / right of the divider
                diff = float(np.abs(want[:, half + 10:] - got[:, half + 10:]).mean())
                self.assertLess(diff, 8.0, f"{mode} zoom {zoom}: mean difference {diff:.1f}")


if __name__ == "__main__":
    unittest.main()
