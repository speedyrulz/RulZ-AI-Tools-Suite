"""The Remove brush in the editor: what is painted is filled on a thread of its own, the preview goes on from the filled
picture, and nothing of an older fill, of another picture or of the mark under the strokes ever passes for the result.
With a stand-in for the model that can be held back; settings and folders are temporary (see test_remove_in_app)."""
import threading
import time
import unittest
from unittest import mock

import cv2
import numpy as np

from tests.test_remove_in_app import (  # noqa: F401 - tearDownModule frees the windows
    ALL_OF_IT, EDIT, H, SHADOW, W, _marked, _picture, _pixels, _wait, _Window, app, tearDownModule,
)
from PySide6.QtCore import QEvent, QPoint, Qt
from PySide6.QtTest import QTest

from rulz import config, imageio, remove
from rulz.ai_jpeg import Cancelled
from rulz.filters import process
from rulz.remove import NotReady, RemoveEdit
from rulz.shadows import Stroke
from rulz.ui import cards, editor_page, theme, workers
from rulz.ui.compare_view import ERASE, PAINT, REMOVE, SHADOW as SHADOW_BRUSH, SIDE, SLIDER, CompareView
from rulz.ui.workers import ImageItem

DAB = Stroke(((0.1, 0.1),), 0.02)
MORE = {"color": 40, "jpeg": 30, "detail": 20}


class _Editor(_Window):
    def setUp(self):
        super().setUp()
        self.patch(mock.patch.object(editor_page, "FILL_DELAY", 0))

    def edit(self, *edits, brush=REMOVE, **custom):
        """A window with one picture per edit (None: nothing painted), and the first one open."""
        w = self.window(*(self.write(f"{'abc'[i]}.png", i) for i in range(len(edits) or 1)))
        for it, edit in zip(w.items, edits):
            it.remove = edit
            it.custom.update(custom)
        if any(edits):
            w._near_changed()
            self.settled(w)
        w._open(0)
        ed = w.editor
        if brush == REMOVE and self.status == remove.READY:
            ed._choose_brush(REMOVE)
        return w, ed

    def ready(self, ed):
        _wait(lambda: ed._fill_stop is None and self.shown(ed))

    def shown(self, ed):
        return ed._full is not None and not ed._running and ed._shown_key == ed._wanted()

    def result(self, ed):
        """What the processed side shows, and on the way that the other side still is the original."""
        self.assertEqual(_marked(_pixels(ed.view._orig)), _marked(ed._original))
        return _pixels(ed.view._proc or ed.view._orig)

    def drag(self, ed, *points, pane=0, release=True):
        v = ed.view
        t = v._target(v._panes()[pane])
        points = [QPoint(round(t.left() + x * t.width()), round(t.top() + y * t.height())) for x, y in points]
        QTest.mousePress(v, Qt.LeftButton, Qt.NoModifier, points[0])
        for q in points[1:]:
            QTest.mouseMove(v, q)
        if release:
            QTest.mouseRelease(v, Qt.LeftButton, Qt.NoModifier, points[-1])


class StrokeTests(_Editor):
    def test_a_stroke_is_filled(self):
        for mode in (SIDE, SLIDER):
            with self.subTest(mode):
                remove.patches = remove.Patches(self.tmp / mode)  # or the same stroke would be there already
                w, ed = self.edit()
                it, = w.items
                self.ready(ed)
                ed._set_mode(mode)
                ed._set_tool(PAINT)
                ed.brush.setValue(50)
                self.gate.clear()
                self.began.clear()
                self.drag(ed, (0.28, 0.85), (0.5, 0.85), (0.72, 0.85), pane=len(ed.view._panes()) - 1)
                self.assertEqual((len(it.remove.strokes), it.shadow, it.edited), (1, None, True))
                self.assertEqual((ed.view._note, ed.fill_note.text(), ed.fill_btn.text()),
                                 ("Filling…", "Filling…", "Cancel"))
                _wait(self.began.is_set)
                self.assertGreater(_marked(self.result(ed)), 1000)
                self.gate.set()
                self.ready(ed)
                self.assertEqual((_marked(self.result(ed)), ed.view._note, ed.fill_note.text()), (0, "", ""))
                self.assertFalse(ed.fill_btn.isVisibleTo(ed))
                outside = ~remove.painted_area(it.remove, H, W)
                np.testing.assert_array_equal(self.result(ed)[outside], ed._original[outside])
                w._show_library()
                self.settled(w)
                self.assertEqual((self.card(it), it.fill_pending()), (0, False))
                w.close()

    def test_the_next_stroke_stops_the_fill_before(self):
        w, ed = self.edit()
        self.ready(ed)
        self.gate.clear()
        two = RemoveEdit((EDIT.strokes[0], DAB))  # far apart: a run of the model each
        for s in two.strokes[::-1]:
            ed._on_stroke(s)
        ed._undo_stroke()
        ed._on_stroke(two.strokes[0])
        for s in (Stroke(((0.9, 0.1),), 0.02), Stroke(((0.9, 0.4),), 0.02)):
            ed._on_stroke(s)
            _wait(self.began.is_set)
        self.gate.set()
        self.ready(ed)
        self.assertEqual((ed._base_edit, len(ed._base_edit.strokes)), (w.items[0].remove, 4))
        self.assertEqual(_marked(self.result(ed)), 0)
        self.assertLessEqual(self.runs, 5)  # one that was going on, and the four marks
        self.assertEqual(w.items[0].filled[0], w.items[0].remove)

    def test_quick_strokes_wait_for_each_other(self):
        with mock.patch.object(editor_page, "FILL_DELAY", 150):
            _, ed = self.edit()
            self.ready(ed)
            with mock.patch.object(editor_page, "FillLoad", side_effect=editor_page.FillLoad) as fill:
                for _ in range(3):
                    ed._on_stroke(DAB)
                    app.processEvents()
                ed._on_stroke(EDIT.strokes[0])
                self.assertEqual((fill.call_count, ed.view._note), (0, "Filling…"))
                self.ready(ed)
                self.assertEqual(fill.call_count, 1)

    def test_painting_on_while_it_is_filled(self):
        """The result comes in the middle of the next stroke: that stays, and nothing starts before it ends."""
        w, ed = self.edit()
        self.ready(ed)
        ed._set_tool(PAINT)
        self.gate.clear()
        ed._on_stroke(EDIT.strokes[0])
        _wait(self.began.is_set)
        self.drag(ed, (0.1, 0.1), (0.2, 0.1), release=False)
        self.gate.set()
        self.ready(ed)
        self.assertTrue(ed.view.painting)
        self.assertEqual(_marked(self.result(ed)), 0)
        ed._want_fill()
        ed._base_edit = None
        ed._want_fill()  # it is wanted while the mouse is down
        for _ in range(20):
            app.processEvents()
        self.assertEqual((ed._fill_pool.activeThreadCount(), ed._fill_timer.isActive()), (0, True))
        self.drag(ed, (0.2, 0.1))
        self.ready(ed)
        self.assertEqual((len(w.items[0].remove.strokes), _marked(self.result(ed))), (2, 0))

    def test_each_brush_has_its_own_strokes_undo_clear_and_size(self):
        w, ed = self.edit()
        it, = w.items
        self.ready(ed)
        ed.brush.setValue(20)
        ed._choose_brush(SHADOW_BRUSH)
        ed.brush.setValue(70)
        self.assertEqual(ed.view.brush, editor_page._brush_fraction(70))
        ed._on_stroke(SHADOW.strokes[0])
        ed._choose_brush(REMOVE)
        self.assertEqual((ed.brush.value(), ed.view.brush), (20, editor_page._brush_fraction(20)))
        self.assertEqual([config.settings().value(k) for k in ("shadow_brush", "remove_brush")], [70, 20])
        self.assertFalse(ed.undo_btn.isEnabled())
        ed._undo_stroke()
        self.assertEqual(it.shadow.strokes, SHADOW.strokes)
        ed._on_stroke(Stroke(((0.5, 0.5),), 0.1, True))  # nothing to rub out
        self.assertIsNone(it.remove)
        for s in (EDIT.strokes[0], DAB):
            ed._on_stroke(s)
        QTest.keyClick(ed.view, Qt.Key_Z, Qt.ControlModifier)
        self.assertEqual((it.remove, it.shadow.strokes), (EDIT, SHADOW.strokes))
        QTest.keyClick(ed.view, Qt.Key_R)
        self.assertEqual((ed.kind, ed.view.kind), (SHADOW_BRUSH,) * 2)
        self.assertEqual([b.isChecked() for b in ed.kind_btns.values()], [True, False])
        ed.clear_btn.click()
        self.assertEqual((it.remove, it.shadow.strokes), (EDIT, ()))
        QTest.keyClick(ed.view, Qt.Key_R)
        ed.clear_btn.click()
        self.assertIsNone(it.remove)
        self.ready(ed)
        self.assertGreater(_marked(self.result(ed)), 1000)

    def test_all_rubbed_out_is_the_original_again(self):
        w, ed = self.edit(EDIT)
        self.ready(ed)
        ed._on_stroke(Stroke(EDIT.strokes[0].points, 0.1, True))
        self.ready(ed)
        np.testing.assert_array_equal(self.result(ed), ed._original)
        self.assertEqual(ed.view._note, "")

    def test_the_picture_stays_put_whatever_is_said(self):
        _, ed = self.edit()
        self.ready(ed)
        heights = set()
        for kind in (SHADOW_BRUSH, REMOVE):
            ed._choose_brush(kind)
            for why in ("", "a long reason " * 12):
                ed._fill_problem = why
                ed._sync_fill()
                app.processEvents()
                heights.add(ed.view.height())
        self.assertEqual(len(heights), 1)


class PreviewTests(_Editor):
    """The other steps start from the filled picture, whatever comes in which order."""

    def expect(self, ed, shadow=None):
        got = self.result(ed)
        want = process(ed._full, ed.item.settings(ed.globals), ed.mode, shadow=shadow)
        np.testing.assert_array_equal(got, imageio.to_8bit(want))
        return _marked(got)

    def test_with_the_other_steps(self):
        w, ed = self.edit(**MORE)
        it, = w.items
        it.custom.update(MORE)
        ed.set_globals(ed.globals, ed.mode)
        self.ready(ed)
        self.assertGreater(self.expect(ed), 1000)
        ed._on_stroke(EDIT.strokes[0])
        self.ready(ed)
        self.assertEqual(self.expect(ed), 0)
        ed._on_slider("color", 60)  # what is kept of the JPEG step is the filled picture's
        self.ready(ed)
        self.assertEqual(self.expect(ed), 0)
        ed._choose_brush(SHADOW_BRUSH)
        ed._on_stroke(SHADOW.strokes[0])
        self.ready(ed)
        self.assertEqual(self.expect(ed, it.shadow), 0)
        ed._choose_brush(REMOVE)
        ed._on_stroke(DAB)
        self.ready(ed)
        self.assertEqual(self.expect(ed, it.shadow), 0)
        ed._clear_strokes()
        self.ready(ed)
        self.assertGreater(self.expect(ed, it.shadow), 1000)
        np.testing.assert_array_equal(ed._full, ed._original)

    def test_sliders_back_to_zero_show_the_filled_picture(self):
        _, ed = self.edit(EDIT, color=50)
        self.ready(ed)
        ed._zero_all()
        self.ready(ed)
        self.assertEqual(self.expect(ed), 0)

    def held(self):
        """Holds the full-size preview back. (gate, began)"""
        gate, began, real = threading.Event(), threading.Event(), workers.process_cached
        self.addCleanup(gate.set)

        def slow(*args):
            began.set()
            gate.wait(20)
            return real(*args)

        self.patch(mock.patch.object(workers, "process_cached", slow))
        return gate, began

    def test_a_preview_made_from_the_picture_before_is_dropped(self):
        for custom in ({}, MORE):
            with self.subTest(custom):
                w, ed = self.edit()
                w.items[0].custom.update(custom)
                self.ready(ed)
                gate, began = self.held()
                ed._on_slider("color", 30)
                _wait(began.is_set)
                ed._on_stroke(EDIT.strokes[0])
                _wait(lambda: ed._fill_stop is None)
                self.assertEqual(_marked(self.result(ed)), 0)  # it shows at once, before the other steps are done
                self.assertTrue(ed._running)
                seen = []
                show = ed.view.set_processed
                with mock.patch.object(ed.view, "set_processed", lambda pm: (seen.append(pm), show(pm))):
                    gate.set()
                    self.ready(ed)
                self.assertTrue(seen)
                self.assertEqual([_marked(_pixels(pm or ed.view._orig)) for pm in seen], [0] * len(seen))
                self.assertEqual(self.expect(ed), 0)
                w.close()

    def test_the_quick_draft_starts_from_the_filled_picture(self):
        with mock.patch.object(editor_page, "DRAFT_SIDE", 160):
            _, ed = self.edit(color=50)
            ed._on_slider("color", 50)
            self.ready(ed)
            gate, _ = self.held()
            ed._on_slider("color", 60)
            _wait(lambda: ed._draft_shown == ed._wanted())  # which made the small copy of the original
            ed._on_stroke(EDIT.strokes[0])
            _wait(lambda: ed._fill_stop is None and ed.view._proc.width() == 160)
            self.assertEqual((_marked(self.result(ed)), ed.message.text()), (0, "Draft"))
            gate.set()
            self.ready(ed)
            self.assertEqual((self.expect(ed), ed.message.text()), (0, ""))

    def test_a_preview_that_fails_does_not_bring_the_mark_back(self):
        _, ed = self.edit(EDIT)
        self.ready(ed)
        gate = threading.Event()
        self.addCleanup(gate.set)

        def fails(*_):
            gate.wait(20)
            raise RuntimeError("no")

        with mock.patch.object(workers, "process_cached", fails), mock.patch.object(editor_page, "DRAFT_SIDE", 160):
            ed._on_slider("color", 50)
            _wait(lambda: ed._draft_shown is not None)
            gate.set()
            _wait(lambda: "Couldn't process" in ed.message.text())
            np.testing.assert_array_equal(self.result(ed), ed._full)  # not the draft either

    def test_with_a_shadow_and_no_sliders(self):
        w, ed = self.edit()
        w.items[0].shadow = SHADOW
        ed.set_globals(ed.globals, ed.mode)
        self.ready(ed)
        ed._on_stroke(EDIT.strokes[0])
        self.ready(ed)
        self.assertEqual(self.expect(ed, SHADOW), 0)
        self.assertTrue((self.result(ed) != ed._full).any())

    def test_opening_makes_the_preview_only_once(self):
        w, ed = self.edit(EDIT, None, **MORE)
        self.ready(ed)
        w._open(1)
        self.ready(ed)
        load = workers.load_filled
        with mock.patch.object(workers, "process_cached", side_effect=workers.process_cached) as made, \
                mock.patch.object(workers, "load_filled", lambda *a: (time.sleep(0.3), load(*a))[1]):
            w._open(0)
            self.ready(ed)
        self.assertEqual((made.call_count, self.expect(ed)), (1, 0))


class OpenTests(_Editor):
    def test_what_was_filled_before_needs_no_model_and_the_mark_never_shows(self):
        w, ed = self.edit(EDIT, None)
        self.ready(ed)
        w._open(1)
        self.ready(ed)
        self.assertGreater(_marked(self.result(ed)), 1000)
        self.status, runs, seen = remove.NO_MODEL, self.runs, []
        remove.release()
        paint = CompareView._processed_label

        def spy(view, *args):
            seen.append((view._note, _marked(_pixels(view._proc or view._orig))))
            paint(view, *args)

        with mock.patch.object(CompareView, "_processed_label", spy):
            w._open(0)
            ed.view.repaint()
            _wait(lambda: ed.view.repaint() or ed._original is not None)
            self.ready(ed)
            ed.view.repaint()
        self.assertGreater(len(seen), 2)
        self.assertEqual(set(seen), {("", 0)})
        self.assertEqual((self.runs, self.offers), (runs, 0))

    def test_the_filled_picture_can_come_first(self):
        gate, real = threading.Event(), workers.FullLoad.run
        self.addCleanup(gate.set)
        w, ed = self.edit(EDIT, None)
        self.ready(ed)
        w._open(1)
        self.ready(ed)
        with mock.patch.object(workers.FullLoad, "run", lambda job: (gate.wait(20), real(job))):
            w._open(0)
            _wait(lambda: ed._fill_result is not None)
            self.assertIsNone(ed._full)
            gate.set()
            self.ready(ed)
        self.assertEqual((_marked(self.result(ed)), ed._base_edit), (0, EDIT))

    def test_another_picture_is_opened_during_the_fill(self):
        w, ed = self.edit(None, None)
        a, b = w.items
        self.ready(ed)
        self.gate.clear()
        ed._on_stroke(EDIT.strokes[0])
        ed._on_stroke(DAB)
        _wait(self.began.is_set)
        w._navigate(1)
        self.assertEqual((ed.view._note, ed.fill_note.text(), ed.item), ("", "", b))
        self.ready(ed)  # it doesn't wait for the model
        self.assertFalse(self.gate.is_set())
        self.gate.set()
        _wait(lambda: not ed._fill_pool.activeThreadCount())
        app.processEvents()
        np.testing.assert_array_equal(self.result(ed), ed._original)
        self.assertEqual((b.remove, b.filled, ed._base), (None, None, 0))
        self.assertEqual((self.runs, a.fill_problem()), (1, ""))  # the second mark wasn't begun
        w._show_library()
        self.settled(w)
        self.assertEqual((self.card(a), a.fill_pending()), (0, False))
        self.assertGreater(self.card(b), 100)

    def test_back_in_the_grid_while_the_last_run_ends(self):
        w, ed = self.edit()
        it, = w.items
        self.ready(ed)
        self.gate.clear()
        ed._on_stroke(EDIT.strokes[0])
        _wait(self.began.is_set)
        w._show_library()
        self.assertIsNone(ed.item)
        self.gate.set()
        _wait(lambda: not it.fill_pending())
        self.settled(w)
        _wait(lambda: not self.card(it))
        self.assertEqual(self.runs, 1)

    def test_what_ends_after_the_picture_was_left_still_comes_to_its_card(self):
        w, ed = self.edit()
        it, = w.items
        self.ready(ed)
        self.gate.clear()
        ed._on_stroke(EDIT.strokes[0])
        _wait(self.began.is_set)
        with mock.patch.object(w.fills, "go"):  # the grid is busy with other pictures
            w._show_library()
            _wait(lambda: not w._near_timer.isActive() and not w._render_queue and not w._in_flight)
            self.assertGreater(self.card(it), 100)
            self.gate.set()
            _wait(lambda: not self.card(it))

    def test_what_was_filled_before_does_not_wait_for_another_picture(self):
        w, ed = self.edit(EDIT, None)
        self.ready(ed)
        w._open(1)
        self.ready(ed)
        self.gate.clear()
        self.began.clear()
        ed._on_stroke(EDIT.strokes[0])
        _wait(self.began.is_set)
        w._open(0)
        self.ready(ed)
        self.assertFalse(self.gate.is_set())
        self.assertEqual(_marked(self.result(ed)), 0)
        self.gate.set()

    def test_an_older_fill_that_ends_last_does_not_take_the_thumbnail(self):
        it = ImageItem(self.write())
        it.remove = EDIT
        workers.load_filled(it, EDIT)
        workers.load_filled(it, RemoveEdit((DAB,)))
        self.assertEqual(it.filled[0], EDIT)

    def test_the_file_got_another_size_meanwhile(self):
        w, ed = self.edit()
        self.ready(ed)
        cv2.imwrite(str(w.items[0].path), _picture(0, 2 * H, 2 * W))
        ed._on_stroke(EDIT.strokes[0])
        self.ready(ed)
        self.assertIn(editor_page.FILE_CHANGED, ed.fill_note.text())
        self.assertEqual((ed._base, ed.view._note), (0, "Not filled"))

    def test_closing_during_a_fill(self):
        w, ed = self.edit()
        self.ready(ed)
        self.gate.clear()
        ed._on_stroke(DAB)
        ed._on_stroke(EDIT.strokes[0])
        _wait(self.began.is_set)
        threading.Timer(0.2, self.gate.set).start()
        stop, left = w.fills.stop, []
        with mock.patch.object(w.fills, "stop", lambda: (left.append(ed.item), stop())):
            w.close()
        self.assertEqual(left, [None])  # it stopped before the others were waited for
        self.assertEqual((ed._fill_pool.activeThreadCount(), ed._fill_timer.isActive(), self.runs), (0, False, 1))
        self.assertIsNone(remove._model)
        app.processEvents()


class NotFilledTests(_Editor):
    def test_cancel_and_fill(self):
        w, ed = self.edit()
        it, = w.items
        self.ready(ed)
        self.gate.clear()
        ed._on_stroke(EDIT.strokes[0])
        ed._on_stroke(DAB)
        _wait(lambda: ed._fill_progress is not None)
        self.assertEqual((ed.fill_note.text(), ed.view._note), ("Filling… 1 of 2",) * 2)
        ed.fill_btn.click()
        self.gate.set()
        self.ready(ed)
        _wait(lambda: not ed._fill_pool.activeThreadCount())
        app.processEvents()
        self.assertEqual((ed.fill_note.text(), ed.view._note, ed.fill_btn.text()), ("Not filled yet",) * 2 + ("Fill",))
        self.assertTrue(ed.fill_btn.isVisibleTo(ed))
        self.assertEqual((len(it.remove.strokes), self.runs), (2, 1))
        self.assertGreater(_marked(self.result(ed)), 1000)
        w._show_library()
        self.settled(w)
        self.assertIn((cards.NOT_FILLED, True), w.grid.itemDelegate()._marks(it))
        w._open(0)
        self.ready(ed)
        self.assertEqual((ed.view._note, self.runs), ("Not filled yet", 1))
        ed.fill_btn.click()
        self.ready(ed)
        self.assertEqual((_marked(self.result(ed)), ed.view._note), (0, ""))

    def test_a_cancel_holds_when_only_the_thumbnail_is_filled(self):
        w, ed = self.edit(EDIT)
        self.ready(ed)
        w._show_library()
        remove.patches = remove.Patches(self.tmp / "empty")
        remove._pieces.clear()
        self.gate.clear()
        w._open(0)
        _wait(lambda: ed._fill_progress is not None)
        self.assertEqual(ed.view._note, "Filling…")
        ed.fill_btn.click()
        self.assertEqual((ed._fill_stop, ed.view._note), (None, "Not filled yet"))
        self.gate.set()

    def test_the_reason_is_said(self):
        for edit, problem, button in ((ALL_OF_IT, remove.TOO_MUCH_PAINTED, None),
                                      (EDIT, remove.TOO_LITTLE_MEMORY, "Fill")):
            with self.subTest(problem):
                remove.patches = remove.Patches(self.tmp / problem[:4])
                self.problem = NotReady(problem) if button else None
                w, ed = self.edit()
                self.ready(ed)
                ed._on_stroke(edit.strokes[0])
                self.ready(ed)
                self.assertEqual((ed.fill_note.text(), ed.view._note, ed.view._note_warns),
                                 (f"Not filled. {problem}", "Not filled", True))
                self.assertTrue(ed.fill_note.property("warn"))
                self.assertEqual(ed.fill_btn.isVisibleTo(ed), bool(button))
                self.assertGreater(_marked(self.result(ed)), 1000)
                self.problem = None
                if button:
                    self.assertEqual(ed.fill_btn.text(), button)
                    ed.fill_btn.click()
                else:
                    ed._undo_stroke()
                    self.assertEqual((ed.view._note, ed.fill_note.text()), ("", ""))
                    ed._on_stroke(EDIT.strokes[0])
                self.ready(ed)
                self.assertEqual((_marked(self.result(ed)), ed.fill_note.property("warn")), (0, False))
                w.close()

    def test_undo_then_no_fill_shows_what_is_there(self):
        """The mark whose stroke was taken back must not look gone, as a save leaves it in."""
        for problem in (None, NotReady(remove.TOO_LITTLE_MEMORY)):
            with self.subTest(problem):
                remove.patches = remove.Patches(self.tmp / f"undo{problem is None}")
                w, ed = self.edit(RemoveEdit((DAB, EDIT.strokes[0])))
                self.ready(ed)
                self.assertEqual(_marked(self.result(ed)), 0)
                remove.patches = remove.Patches(self.tmp / f"none{problem is None}")
                remove._pieces.clear()
                self.problem = problem
                self.gate.clear()
                ed._undo_stroke()
                if problem is None:
                    _wait(lambda: ed._fill_pool.activeThreadCount())
                    ed.fill_btn.click()
                    np.testing.assert_array_equal(self.result(ed), ed._original)
                self.gate.set()
                _wait(lambda: not ed._fill_pool.activeThreadCount())
                self.ready(ed)
                self.assertGreater(_marked(self.result(ed)), 1000)
                self.problem = None
                w.close()

    def test_cancel_during_the_last_run_still_gives_the_result(self):
        w, ed = self.edit()
        it, = w.items
        self.ready(ed)
        self.gate.clear()
        self.began.clear()
        ed._on_stroke(EDIT.strokes[0])
        _wait(self.began.is_set)
        ed.fill_btn.click()
        self.assertEqual(ed.view._note, "Not filled yet")
        self.gate.set()
        _wait(lambda: it.unfilled is None)
        self.ready(ed)
        self.assertEqual((it.unfilled, ed.view._note, ed.fill_btn.isVisibleTo(ed), _marked(self.result(ed))),
                         (None, "", False, 0))

    def test_the_brush_is_not_kept_without_its_setup(self):
        self.status = remove.NO_MODEL
        w, ed = self.edit(EDIT, None)
        ed._choose_brush(REMOVE)
        self.assertEqual(ed.kind, REMOVE)
        w._open(1)
        self.assertEqual((ed.kind, ed.brush_page.currentIndex()), (SHADOW_BRUSH, 0))

    def test_a_stroke_while_the_filled_thumbnail_stands_in(self):
        w, ed = self.edit(EDIT)
        self.ready(ed)
        w._show_library()
        with mock.patch.object(editor_page, "FullLoad"), mock.patch.object(ed._loader, "start"):
            w._open(0)
            self.assertEqual(ed.view._note, "")
            with mock.patch.object(editor_page, "FILL_DELAY", 10000):
                ed._on_stroke(DAB)
                self.assertEqual(ed.view._note, "Filling…")

    def test_the_setup_is_offered_when_the_brush_is_chosen(self):
        self.status = remove.NO_MODEL
        w, ed = self.edit()
        self.ready(ed)
        QTest.mouseClick(ed.kind_btns[REMOVE], Qt.LeftButton)
        self.assertEqual((self.offers, ed.kind), (1, SHADOW_BRUSH))
        self.assertEqual([b.isChecked() for b in ed.kind_btns.values()], [True, False])
        self.accepts = True
        QTest.mouseClick(ed.kind_btns[REMOVE], Qt.LeftButton)
        self.assertEqual((self.offers, ed.kind, ed.brush_page.currentIndex()), (2, REMOVE, 1))
        ed._choose_brush(SHADOW_BRUSH)
        ed._choose_brush(REMOVE)
        self.assertEqual(self.offers, 2)

    def test_strokes_that_are_there_without_the_model(self):
        """They stay, it is said, and they can be undone without the setup, as nothing is saved with them."""
        self.status = remove.NO_MODEL
        w, ed = self.edit(EDIT, None)
        it, b = w.items
        self.ready(ed)
        self.assertEqual((it.remove, ed.view._note, self.offers), (EDIT, "Not filled (see Remove)", 0))
        ed._set_tool(PAINT)
        ed._choose_brush(REMOVE)
        self.assertEqual(ed.view._note, "Not filled")
        self.assertEqual((self.offers, ed.kind, ed.view.tool, ed.fill_btn.text()), (1, REMOVE, None, "Set up…"))
        self.assertIn(remove.NOT_SET_UP, ed.fill_note.text())
        ed.paint_btn.click()
        self.assertEqual((self.offers, ed.view.tool, ed.paint_btn.isChecked()), (2, None, False))
        self.accepts = True
        ed._choose_brush(SHADOW_BRUSH)
        ed._choose_brush(REMOVE)
        self.assertEqual(self.offers, 3)
        self.ready(ed)
        self.assertEqual((_marked(self.result(ed)), self.runs), (0, 1))
        self.status = remove.NO_MODEL
        ed._undo_stroke()
        self.ready(ed)
        self.assertEqual((it.remove, ed.view._note), (None, ""))


class ViewTests(unittest.TestCase):
    """What the view shows of the areas, by its pixels."""

    @classmethod
    def setUpClass(cls):
        theme.apply(app)

    def setUp(self):
        self.v = v = CompareView()
        self.addCleanup(v.deleteLater)
        v.resize(2 * W + 6, H)
        pm = editor_page._pixmap(np.full((H, W, 3), 120, np.uint8))
        v.set_images(pm, pm)
        v.set_removed(EDIT)
        v.set_kind(REMOVE)

    def seen(self):
        """How many pixels are tinted or outlined on the original's side, and on the other."""
        got = _pixels(self.v.grab()).astype(int)
        red = got[..., 2] - got[..., 1] > 40
        return [int(red[:, :W].sum()), int(red[:, W + 6:].sum())]

    def test_the_tint_and_the_outline(self):
        v, area = self.v, int(remove.painted_area(EDIT, H, W).sum())
        self.assertEqual(self.seen(), [0, 0])
        v.set_note("Filling…")
        left, right = self.seen()
        self.assertEqual(left, 0)
        self.assertAlmostEqual(right, area, delta=0.05 * area)  # with any brush: the mark is still there
        v.set_kind(SHADOW_BRUSH)
        self.assertEqual(self.seen(), [0, right])
        v.set_kind(REMOVE)
        v.set_tool(PAINT)
        self.assertEqual(self.seen(), [right, right])
        v.set_note("")
        self.assertEqual(self.seen(), [right, 0])  # filled, and the mouse isn't there: only the picture
        QTest.mouseMove(v, QPoint(20, 20))
        left, line = self.seen()
        self.assertTrue(0 < line < 0.3 * area, line)
        app.sendEvent(v, QEvent(QEvent.Leave))
        self.assertEqual(self.seen(), [right, 0])
        v.set_tool(None)
        v.set_show_areas(True)
        self.assertEqual(self.seen(), [right, line])
        v.set_removed(None)
        self.assertEqual(self.seen(), [0, 0])

    def test_the_stroke_being_painted_shows_on_both_sides(self):
        v = self.v
        v.set_removed(None)
        v.set_brush(0.05)
        for tool in (PAINT, ERASE):
            v.set_tool(tool)
            QTest.mousePress(v, Qt.LeftButton, Qt.NoModifier, QPoint(W + 60, 100))
            QTest.mouseMove(v, QPoint(W + 200, 100))
            got = _pixels(v.grab()).astype(int)[80:120]
            for side in (got[:, :W], got[:, W + 6:]):
                changed = np.abs(side - 120).max(axis=2) > 30
                self.assertGreater(changed.sum(), 2500)
            v.cancel_stroke()

    def test_a_stroke_over_what_is_filled_tints_only_itself_there(self):
        v = self.v
        v.set_tool(PAINT)
        v.set_brush(0.02)
        QTest.mousePress(v, Qt.LeftButton, Qt.NoModifier, QPoint(60, 60))
        left, right = self.seen()
        self.assertGreater(left, 3000)
        self.assertTrue(100 < right < 1500, right)

    def test_what_is_repainted(self):
        """Little for a move of the mouse, but all that changed: both sides, and the outline when it comes."""
        v, asked = self.v, []
        v.set_tool(PAINT)
        with mock.patch.object(CompareView, "update", lambda _, *area: asked.append(area)):
            QTest.mouseMove(v, QPoint(30, 100))
            self.assertIn((), asked)
            asked.clear()
            QTest.mouseMove(v, QPoint(40, 100))
            self.assertTrue(asked and () not in asked)
            QTest.mousePress(v, Qt.LeftButton, Qt.NoModifier, QPoint(40, 100))
            asked.clear()
            QTest.mouseMove(v, QPoint(60, 100))
            for x in (50, W + 6 + 50):
                self.assertTrue(any(area[0].contains(x, 100) for area in asked), (x, asked))

    def test_the_label(self):
        v = self.v
        for busy, note, warn, text in ((True, "", False, "Processing…"), (False, "", False, "Processed"),
                                       (True, "Filling…", False, "Filling…"), (True, "Not filled", True, "Not filled")):
            v.set_busy(busy)
            v.set_note(note, warn)
            for mode in (SIDE, SLIDER):
                v.set_mode(mode)
                with mock.patch.object(v, "_label") as label:
                    v.grab()
                self.assertEqual([(c.args[2], c.args[4:] == (True,)) for c in label.call_args_list],
                                 [("Original", False), (text, warn)])

    def test_another_brush_does_not_get_the_stroke(self):
        got = []
        self.v.stroked.connect(got.append)
        self.v.set_tool(PAINT)
        QTest.mousePress(self.v, Qt.LeftButton, Qt.NoModifier, QPoint(60, 100))
        self.v.set_kind(SHADOW_BRUSH)
        QTest.mouseRelease(self.v, Qt.LeftButton, Qt.NoModifier, QPoint(60, 100))
        self.assertEqual(got, [])


class SpeedTests(_Editor):
    def test_the_window_never_waits_for_the_model(self):
        """Everything one can do while a fill runs, on a 12 MP picture, with the model held back all the time."""
        w = self.window(self.write("a.jpg", h=3000, w=4000), self.write("b.png", 1))
        w._open(0)
        ed = w.editor
        self.ready(ed)
        ed._choose_brush(REMOVE)
        self.gate.clear()
        ed._on_stroke(EDIT.strokes[0])
        _wait(self.began.is_set)
        longest = 0.0
        for do in (lambda: ed._on_stroke(DAB), ed._undo_stroke, ed.fill_btn.click, ed.fill_btn.click,
                   lambda: ed._choose_brush(SHADOW_BRUSH), lambda: ed._choose_brush(REMOVE),
                   lambda: ed._on_slider("color", 5), ed._clear_strokes, lambda: ed._on_stroke(EDIT.strokes[0]),
                   lambda: w._navigate(1), lambda: w._navigate(-1), w._show_library):
            start = time.perf_counter()
            do()
            longest = max(longest, time.perf_counter() - start)
            for _ in range(10):
                start = time.perf_counter()
                app.processEvents()
                longest = max(longest, time.perf_counter() - start)
                time.sleep(0.005)
        self.assertFalse(self.gate.is_set())
        self.gate.set()
        self.assertLess(longest, 0.5)  # 0.02 s measured; the model would hold it for as long as the test runs


if __name__ == "__main__":
    unittest.main()
