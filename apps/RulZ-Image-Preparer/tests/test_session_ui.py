"""The main window remembering its list (rulz/ui/remember.py, filecheck.py): restoring, pictures whose files are gone or
changed, writing, closing, a second window, and pictures that another app sends while the old list shows. Offscreen;
settings, the data folder and the send folder are temporary ones."""
import gc
import json
import os
import subprocess
import sys
import tempfile
import threading
import time
import unittest
import weakref
from pathlib import Path
from unittest import mock

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
os.environ["RULZ_SEND_DIR"] = ""  # Send to looks nowhere: never the real %APPDATA%\RulZ AI Tools Suite folder
os.environ["RULZ_EVENTS_DIR"] = ""
_tmp = tempfile.TemporaryDirectory()
os.environ["LOCALAPPDATA"] = str(Path(_tmp.name) / "local")  # never the real data folder
os.environ.pop("RULZ_BACKGROUND", None)  # an agent's shell sets it, and it turns the remembered list off
os.environ.pop("RULZ_SESSION", None)

import cv2  # noqa: E402
import numpy as np  # noqa: E402
from PySide6.QtCore import QEvent, QSettings, Qt  # noqa: E402
from PySide6.QtWidgets import QApplication, QMessageBox  # noqa: E402

from rulz import config, rulz_sendto, session  # noqa: E402

_settings = QSettings(str(Path(_tmp.name) / "settings.ini"), QSettings.IniFormat)
config.settings = lambda: _settings  # never the real registry

from rulz.shadows import ShadowEdit, Stroke  # noqa: E402
from rulz.ui import auto_crop, filecheck, main_window, receive, remember, theme  # noqa: E402
from rulz.ui.main_window import MainWindow  # noqa: E402
from rulz.ui.workers import CHANGED, CHECKING, MISSING, ImageItem, output_paths  # noqa: E402

app = QApplication.instance() or QApplication([])
auto_crop.ensure_crop_ready = lambda _parent: True  # SAM is not set up here: the tests put their own search in its place
theme.apply(app)

PAINTED = ShadowEdit((Stroke(((0.1, 0.2), (0.3, 0.4)), 0.05),), 60, 30)


def tearDownModule():
    """Free every window while the QApplication is still there (see test_ui.tearDownModule)."""
    import shiboken6
    from PySide6.QtCore import QCoreApplication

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


def _settle(seconds=0.2):
    end = time.time() + seconds
    while time.time() < end:
        app.processEvents()
        time.sleep(0.005)


class _Base(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.tmp = Path(tmp.name).resolve()  # as the app knows it: Windows can hand out a short name (RUNNER~1)
        self.patch(mock.patch.dict(os.environ, {"LOCALAPPDATA": str(self.tmp / "local")}))
        self.file = config.data_path() / session.FILE_NAME
        config.settings().clear()
        self.boxes = []  # (title, text) of what was asked or said
        self.answer = QMessageBox.Yes
        self.press = None  # text of the button pressed in a box of its own
        for name in ("question", "information", "warning"):
            self.patch(mock.patch.object(QMessageBox, name, self._static_box))
        self.patch(mock.patch.object(QMessageBox, "exec", self._exec_box()))
        self.patch(mock.patch.object(QMessageBox, "clickedButton", lambda box: next(
            (b for b in box.buttons() if b.text() == self.press), box.escapeButton())))
        self.windows = []
        self.addCleanup(lambda: [w.close() for w in self.windows])

    def patch(self, patcher):
        self.addCleanup(patcher.stop)
        return patcher.start()

    def _static_box(self, _parent, title, text, *_a, **_k):
        self.boxes.append((title, text))
        return self.answer

    def _exec_box(self):
        def exec_(box):
            self.boxes.append((box.windowTitle(), box.text()))
            self.box_buttons = [b.text() for b in box.buttons()]
            self.box_default, self.box_escape = box.defaultButton().text() if box.defaultButton() else None, \
                box.escapeButton().text() if box.escapeButton() else None
            return 0
        return exec_

    def window(self, opened=True, checked=True):
        w = MainWindow()
        self.windows.append(w)
        if opened:
            w.open_session()
            if checked:
                _wait(lambda: not any(it.state == CHECKING for it in w.items))
        return w

    def pictures(self, *names, folder="pics"):
        where = self.tmp / folder
        where.mkdir(parents=True, exist_ok=True)
        out = []
        for i, name in enumerate(names):
            ok, data = cv2.imencode(Path(name).suffix, np.full((12, 16, 3), 40 + 9 * i, np.uint8))
            (where / name).write_bytes(data.tobytes())
            out.append(where / name)
        return out

    def loaded(self, w):
        _wait(lambda: all(it.absent or it.thumb is not None or it.error for it in w.items))

    def saved(self):
        # Read as the app does: Windows refuses it for the moment in which a new list takes the file's place.
        return json.loads(session._read(self.file))["pictures"]

    def saved_names(self):
        return [Path(p["path"]).name for p in self.saved()]

    def status(self, w):
        return w.statusBar().currentMessage()

    def write_session(self, *entries):
        self.file.parent.mkdir(parents=True, exist_ok=True)
        writer = session.Writer(self.file)
        writer.put([session.Entry(str(p), session.plain_key(p), **more) for p, more in entries])
        self.assertTrue(writer.wait(20))

    def write_past(self, *names, **more):
        """A remembered list of these pictures, made now; `more` as in session.Entry."""
        paths = self.pictures(*names)
        self.write_session(*((p, {"stamp": session.file_stamp(p), **more}) for p in paths))
        return paths

    def states(self, w):
        return [(it.path.name, it.state) for it in w.items]


class RestoreTests(_Base):
    def test_the_list_comes_back_with_its_values_and_painted_areas(self):
        c, a, b = self.pictures("c.jpg", "a.png", "b.tif")
        w = self.window()
        self.assertEqual((len(w.items), self.status(w), self.file.exists()), (0, "", False))
        w.add_paths([c, a, b])
        w.items[0].custom["color"] = 33
        w.items[2].shadow = PAINTED
        w._on_item_changed(w.items[0])
        self.loaded(w)
        w.close()

        w = self.window(checked=False)
        self.assertEqual([it.path for it in w.items], [c, a, b])
        self.assertEqual([it.state for it in w.items], [CHECKING] * 3)  # nothing was asked of the disk yet
        self.assertEqual([it.custom for it in w.items], [{"color": 33}, {}, {}])
        self.assertEqual([it.shadow for it in w.items], [None, None, PAINTED])
        self.assertEqual([w.grid.item(i).data(main_window.ITEM_ROLE) for i in range(3)], w.items)
        self.loaded(w)
        _wait(lambda: all(it.thumb is not None for it in w.items))
        self.assertEqual([it.state for it in w.items], ["", "", ""])
        self.assertEqual(w.count_label.text(), "3 images  ·  1 custom")
        self.assertEqual(w.add_paths([a]), 0)  # known as before

    def test_no_folder_is_asked_on_the_gui_thread(self):
        self.write_past("a.jpg", "b.jpg")
        main, seen = threading.main_thread(), []
        real_stat, real_real = os.stat, os.path.realpath

        def spy(real):
            def call(path, *a, **k):
                if threading.current_thread() is main and "pics" in str(path):
                    seen.append(str(path))
                return real(path, *a, **k)
            return call

        with mock.patch.object(os, "stat", spy(real_stat)), mock.patch.object(os, "scandir", spy(os.scandir)), \
                mock.patch.object(os.path, "realpath", spy(real_real)):
            w = self.window()
            self.loaded(w)
        self.assertEqual(seen, [])

    def test_a_window_nobody_told_to_reads_and_writes_nothing(self):
        paths = self.write_past("a.jpg")
        before = self.file.read_bytes()
        w = self.window(opened=False)
        self.assertEqual(w.items, [])
        w.add_paths(paths)
        self.loaded(w)
        w.close()
        self.assertEqual(self.file.read_bytes(), before)
        self.assertEqual([p.name for p in self.file.parent.iterdir()], [session.FILE_NAME])

    def test_missing_and_changed_and_back_again(self):
        a, b, c = self.write_past("a.jpg", "b.jpg", "c.jpg", custom=(("color", 9),), shadow=PAINTED)
        old = session.file_stamp(c)
        kept = b.read_bytes()
        b_stamp = os.stat(b)
        b.unlink()
        os.utime(c, (1, 1))
        w = self.window()
        self.assertEqual(self.states(w), [("a.jpg", ""), ("b.jpg", MISSING), ("c.jpg", CHANGED)])
        self.assertEqual((w.items[1].custom, w.items[1].shadow), ({"color": 9}, PAINTED))
        self.assertIn("1 not found", w.count_label.text())
        self.assertIn("looked for again", w.grid.item(1).toolTip())
        self.assertIn("Check its painted areas", w.grid.item(2).toolTip())
        self.loaded(w)
        self.assertIsNotNone(w.items[2].thumb)
        self.assertIsNone(w.items[1].thumb)

        w.remember.look_again()  # still gone: nothing changes
        _settle()
        self.assertEqual(w.items[1].state, MISSING)
        b.write_bytes(kept)
        os.utime(b, ns=(b_stamp.st_atime_ns, b_stamp.st_mtime_ns))
        w.remember.look_again()  # within two seconds of the last: a little later
        self.assertTrue(w.remember._look_timer.isActive())
        _wait(lambda: w.items[1].state == "")
        _wait(lambda: w.items[1].thumb is not None)
        self.assertNotIn("not found", w.count_label.text())
        self.assertEqual(w.grid.item(1).toolTip(), str(b))
        self.assertEqual(w.items[2].stamp, old)  # not opened: marked again next time
        w.close()
        self.assertEqual(self.states(self.window()), [("a.jpg", ""), ("b.jpg", ""), ("c.jpg", CHANGED)])

    def test_coming_back_to_the_window_looks_again(self):
        w = self.window(opened=False)
        with mock.patch.object(w.remember, "look_again") as look, \
                mock.patch.object(w, "isActiveWindow", return_value=True):
            app.sendEvent(w, QEvent(QEvent.ActivationChange))
        look.assert_called_once()

    def test_one_that_is_back_but_changed_is_marked(self):
        a, = self.write_past("a.jpg", shadow=PAINTED)
        a.unlink()
        w = self.window()
        a.write_bytes(self.pictures("other.jpg")[0].read_bytes() + b"more")
        w._open(0)  # clicking it looks again, and opens nothing
        self.assertIs(w.stack.currentWidget(), w.stack.widget(0))
        self.assertIn("a.jpg isn't there now", self.status(w))
        _wait(lambda: w.items[0].state == CHANGED)

    def test_looking_at_a_changed_picture_removes_the_mark(self):
        a, = self.write_past("a.jpg", shadow=PAINTED)
        os.utime(a, (1, 1))
        w = self.window()
        w._open(0)
        _wait(lambda: w.items[0].state == "")
        self.assertEqual(w.items[0].stamp, session.file_stamp(a))
        self.assertEqual(w.grid.item(0).toolTip(), str(a))
        w.close()
        self.assertEqual(self.states(self.window()), [("a.jpg", "")])

    def test_a_changed_picture_that_cannot_be_read_keeps_its_mark(self):
        a, = self.write_past("a.jpg", shadow=PAINTED)
        a.write_bytes(b"no picture")
        w = self.window()
        w._open(0)
        _wait(lambda: "Couldn't open" in w.editor.message.text())
        self.assertEqual(w.items[0].state, CHANGED)

    def test_the_arrow_keys_skip_what_is_not_there(self):
        a, b, c, d = self.write_past("a.jpg", "b.jpg", "c.jpg", "d.jpg")
        b.unlink()
        d.unlink()
        w = self.window()
        w._open(0)
        self.assertEqual((w.editor.prev_btn.isEnabled(), w.editor.next_btn.isEnabled()), (False, True))
        w._navigate(1)
        self.assertEqual(w.editor.item.path, c)
        self.assertEqual((w.editor.prev_btn.isEnabled(), w.editor.next_btn.isEnabled()), (True, False))
        w._navigate(1)
        self.assertEqual(w.editor.item.path, c)
        w._navigate(-1)
        self.assertEqual(w.editor.item.path, a)

    def test_adding_a_missing_picture_again_looks_for_it(self):
        a, = self.write_past("a.jpg", custom=(("color", 9),))
        data = a.read_bytes()
        a.unlink()
        w = self.window()
        a.write_bytes(data)
        self.assertEqual(w.add_paths([a]), 0)
        _wait(lambda: not w.items[0].absent)
        self.assertEqual((len(w.items), w.items[0].custom), (1, {"color": 9}))

    def test_added_pictures_learn_their_stamp_off_the_gui_thread(self):
        a, = self.pictures("a.jpg")
        w = self.window()
        w.add_paths([a])
        self.loaded(w)
        self.assertEqual(w.items[0].stamp, session.file_stamp(a))
        os.utime(a, (1, 1))
        w.load_thumbs(w.items)  # read again: the stamp it has stays
        _settle()
        self.assertNotEqual(w.items[0].stamp, session.file_stamp(a))

    def test_one_file_under_two_names_ends_up_once(self):
        """A picture that was still waiting at close is remembered with a key made without the disk."""
        a, = self.pictures("a.jpg")
        link = self.tmp / "link"
        try:
            link.symlink_to(self.tmp / "pics", target_is_directory=True)
        except OSError:
            self.skipTest("no links here")
        self.write_session((a, {"custom": (("color", 5),)}), (link / "a.jpg", {}))
        w = self.window(checked=False)
        self.assertEqual(len(w.items), 2)
        _wait(lambda: len(w.items) == 1)
        self.assertEqual((w.items[0].path, w.items[0].custom, w.grid.count()), (a, {"color": 5}, 1))
        w.close()
        self.write_session((link / "a.jpg", {}))
        w = self.window()
        self.assertEqual(w.add_paths([a]), 0)  # it has its real key now


class HungDriveTests(_Base):
    def setUp(self):
        super().setUp()
        self.gate = threading.Event()
        self.addCleanup(self.gate.set)
        real = session.file_stamp

        def stamp(path):
            if "dead" in str(path):
                self.gate.wait(30)
            return real(path)

        self.patch(mock.patch.object(filecheck, "file_stamp", stamp))
        self.patch(mock.patch.object(filecheck, "root_of", lambda p: "dead" if "dead" in str(p) else "live"))
        self.dead = self.pictures("d1.jpg", "d2.jpg", folder="dead")
        self.live = self.pictures("l1.jpg", "l2.jpg")
        self.write_session(*((p, {"stamp": session.file_stamp(p)}) for p in
                             (self.dead[0], self.live[0], self.dead[1], self.live[1])))

    def test_it_holds_up_neither_the_others_nor_closing_and_a_late_answer_counts(self):
        w = self.window(checked=False)
        _wait(lambda: not w.items[1].absent and not w.items[3].absent)
        self.loaded(w)
        self.assertEqual([w.items[0].state, w.items[2].state], [CHECKING, CHECKING])
        w._open(0)
        self.assertIn("Still looking for d1.jpg", self.status(w))
        self.assertIs(w.stack.currentIndex(), 0)
        w.remember.look_again()
        self.assertEqual(sum(t.name == "rulz-file-check" for t in threading.enumerate()), 1)  # one a drive
        self.gate.set()
        _wait(lambda: not w.items[0].absent and not w.items[2].absent)
        self.loaded(w)

    def test_closing_does_not_wait_and_nothing_comes_after(self):
        w = self.window(checked=False)
        _wait(lambda: not w.items[1].absent)
        began = time.monotonic()
        w.close()
        self.assertLess(time.monotonic() - began, 3.0)
        told = []
        w.remember._checks.ready.connect(lambda: told.append(1))
        self.gate.set()
        _settle(0.3)
        self.assertEqual((told, w.remember._checks.take(), w.items[0].state), ([], [], CHECKING))
        self.assertEqual(len(self.saved()), 4)

    def test_a_cleared_picture_is_not_kept_alive(self):
        w = self.window(checked=False)
        _wait(lambda: not w.items[1].absent)
        self.loaded(w)
        refs = [weakref.ref(it) for it in w.items]
        w._clear()
        _wait(lambda: self.file.exists() and self.saved() == [])
        _settle()
        gc.collect()
        self.assertEqual([r() for r in refs if r() is not None and r().state == CHECKING], [])

    def test_a_drive_that_is_gone_is_not_asked_for_every_picture(self):
        asked = []

        def gone(path):
            asked.append(path)
            time.sleep(0.05)
            return None

        with mock.patch.object(filecheck, "file_stamp", gone), mock.patch.object(filecheck, "SLOW", 0.01), \
                mock.patch.object(filecheck, "_answers", lambda root: False):
            checks = filecheck.FileChecks()
            checks.look([(str(i), f"/dead/{i}.jpg") for i in range(500)])
            found = []
            _wait(lambda: found.extend(checks.take()) or len(found) == 500)
        self.assertEqual(len(asked), 1)
        self.assertEqual({stamp for _, stamp, _ in found}, {None})


class WritingTests(_Base):
    def count_writes(self):
        real, sizes = session.imageio.write_atomic, []

        def write(path, data):
            real(path, data)
            sizes.append(len(json.loads(data)["pictures"]))

        self.patch(mock.patch.object(session.imageio, "write_atomic", write))
        return sizes

    def test_changes_are_written_together_shortly_after(self):
        writes = self.count_writes()
        paths = self.pictures("a.jpg", "b.jpg", "c.jpg")
        w = self.window()
        with mock.patch.object(remember, "WRITE_AFTER_MS", 150):
            w.add_paths(paths)
            self.loaded(w)
            _wait(lambda: writes)
            _settle(0.4)
            del writes[:]
            for v in range(20):  # a slider being dragged
                w.items[0].custom["color"] = v
                w._on_item_changed(w.items[0])
                _settle(0.01)
            self.assertEqual(writes, [])
            _wait(lambda: writes)
            _settle(0.3)
        self.assertEqual(writes, [3])
        self.assertEqual(self.saved()[0]["custom"], {"color": 19})
        self.assertEqual(self.saved()[1]["stamp"], list(session.file_stamp(paths[1])))

    def test_changes_that_go_on_are_written_in_between(self):
        writes = self.count_writes()
        w = self.window()
        w.add_paths(self.pictures("a.jpg"))
        self.loaded(w)
        with mock.patch.object(remember, "WRITE_AFTER_MS", 200), mock.patch.object(remember, "WRITE_WITHIN_MS", 400):
            _settle(0.5)
            w.remember.changed()
            _wait(lambda: writes)
            _settle(0.3)
            del writes[:]
            end = time.monotonic() + 1.5
            while time.monotonic() < end:
                w._on_item_changed(w.items[0])
                _settle(0.03)
        self.assertGreaterEqual(len(writes), 2)

    def test_each_kind_of_change_is_noted(self):
        paths = self.pictures("a.jpg", "b.jpg", "c.jpg")
        w = self.window()
        w.add_paths(paths)
        self.loaded(w)

        def change(do):
            w.remember._write_timer.stop()
            w.remember._dirty = False
            do()
            return w.remember._dirty

        w._open(0)
        self.assertTrue(change(lambda: w.editor._on_slider("color", 5)))
        self.assertTrue(change(lambda: w.editor._on_stroke(PAINTED.strokes[0])))
        self.assertTrue(change(w._reset_all))
        w._show_library()
        self.assertTrue(change(lambda: w._reset_rows([w.grid.item(0)])))
        w.grid.item(2).setSelected(True)
        self.assertTrue(change(w._remove_selected))
        self.assertTrue(change(w._clear))
        self.assertTrue(change(lambda: w.add_paths(paths)))

    def test_an_empty_list_is_remembered_too(self):
        self.write_past("a.jpg")
        w = self.window()
        w._clear()
        w.close()
        self.assertEqual(self.saved(), [])
        self.assertEqual(self.window().items, [])

    def test_a_failed_write_is_said_once_and_tried_again_at_the_next_change(self):
        a, b = self.pictures("a.jpg", "b.jpg")
        w = self.window()
        with mock.patch.object(remember, "WRITE_AFTER_MS", 10):
            with mock.patch.object(session.imageio, "write_atomic", side_effect=OSError(28, "disk full")):
                w.add_paths([a])
                _wait(lambda: self.status(w) == remember.NOT_WRITTEN)
                self.loaded(w)
                _settle()
                w.statusBar().clearMessage()
                w.remember.changed()
                _settle()
                self.assertEqual(self.status(w), "")
            w.add_paths([b])
            _wait(self.file.exists)
        w.close()
        self.assertEqual(self.saved_names(), ["a.jpg", "b.jpg"])

    def test_a_failed_write_does_not_hold_up_closing_and_is_tried_then(self):
        w = self.window()
        with mock.patch.object(remember, "WRITE_AFTER_MS", 10):
            with mock.patch.object(session.imageio, "write_atomic", side_effect=OSError(28, "disk full")):
                w.add_paths(self.pictures("a.jpg"))
                self.loaded(w)
                _wait(lambda: self.status(w) == remember.NOT_WRITTEN)
                _settle()
        w.close()  # nothing changed since, but the file doesn't have it
        self.assertEqual(self.saved_names(), ["a.jpg"])
        w = self.window()
        w._clear()
        with mock.patch.object(session.imageio, "write_atomic", side_effect=OSError(28, "disk full")):
            self.assertTrue(w.close())

    def test_a_disk_that_hangs_does_not_hang_closing_and_keeps_the_lock(self):
        gate = threading.Event()
        self.addCleanup(gate.set)
        w = self.window()
        writer = w.remember._writer
        real = session.imageio.write_atomic
        with mock.patch.object(session.imageio, "write_atomic", lambda *a: (gate.wait(30), real(*a))), \
                mock.patch.object(remember, "CLOSE_WAIT", 0.2):
            w.add_paths(self.pictures("a.jpg"))
            began = time.monotonic()
            w.close()
            self.assertLess(time.monotonic() - began, 3.0)
            lock = session.Lock(config.data_path() / session.LOCK_NAME)
            self.assertTrue(lock.taken_elsewhere())  # what may still land must not land on another window's list
            gate.set()
            self.assertTrue(w.remember._lock is not None)
            self.assertTrue(writer.wait(20))  # Windows can't delete the folder while it writes there
        w.remember._lock.release()

    def test_closing_with_a_change_a_moment_ago(self):
        w = self.window()
        w.add_paths(self.pictures("a.jpg"))
        w.close()
        self.assertEqual(self.saved_names(), ["a.jpg"])
        self.assertFalse(session.Lock(config.data_path() / session.LOCK_NAME).taken_elsewhere())

    def test_closing_with_nothing_changed_writes_nothing(self):
        self.write_past("a.jpg")
        writes = self.count_writes()
        w = self.window()
        self.loaded(w)
        w.close()
        self.assertEqual(writes, [])

    def test_pictures_waiting_to_be_added_are_there_at_the_next_start(self):
        have, *more = self.pictures("have.jpg", "m1.jpg", "m2.jpg", "m3.jpg", "m4.jpg", "m5.jpg", "m6.jpg")
        w = self.window()
        w.add_paths([have])
        w._dialogs = 1  # a dialog holds the rest back
        w._adding.append([receive.Incoming("X", more[:2]), [more[1]], 1])
        w._arrived += [receive.Incoming("X", [more[2], have, more[2]]), receive.Incoming("X", problem="no")]
        w._intake._said.append(receive.Incoming("X", [more[3]]))  # listed, but the window has not heard it yet
        request = rulz_sendto.Request("x", "image-preparer", "pictures", (str(more[4]), "/a/b.gif"), 1)
        w._intake._now = rulz_sendto.Arrival("x", request)
        folder = rulz_sendto.Request("x", "image-preparer", "folder", (str(self.tmp),), 1)
        request = rulz_sendto.Request("x", "image-preparer", "pictures", (str(more[5]),), 1)
        w._intake._queue.extend([rulz_sendto.Arrival("x", folder), rulz_sendto.Arrival("x", request)])
        w.close()
        self.assertEqual(self.saved_names(), ["have.jpg", "m2.jpg", "m3.jpg", "m4.jpg", "m5.jpg", "m6.jpg"])
        w = self.window()
        self.loaded(w)
        self.assertEqual({it.state for it in w.items}, {""})
        self.assertEqual(len(w.items), 6)

    def test_what_is_taken_from_the_inbox_while_closing_is_not_lost(self):
        def sent(path, kind="pictures"):
            return rulz_sendto.Arrival("x", rulz_sendto.Request("x", "image-preparer", kind, (str(path),), 1))

        first, late = self.pictures("first.jpg", "late.jpg")
        started, gate = threading.Event(), threading.Event()
        self.addCleanup(gate.set)
        intake = receive.Intake(lambda folder, stop: (started.set(), gate.wait(20), [])[2])
        intake._submit([sent(self.tmp / "pics", "folder"), sent(first)])  # the folder's listing hangs
        self.assertTrue(started.wait(10))
        self.assertFalse(intake.stop(wait=0.05))
        intake._submit([sent(late)])  # a look that was reading the inbox when it was told to stop
        self.assertEqual(intake.unheard(), [first, late])

    def test_closing_during_a_save_writes_before_it_waits(self):
        w = self.window()
        w.add_paths(self.pictures("a.jpg"))
        seen = []
        w._saver = mock.Mock()
        w._saver.isRunning.return_value = True
        w._saver.wait.side_effect = lambda: (w.remember._writer.wait(10), seen.extend(self.saved_names()))
        w.close()
        w._saver = None
        self.assertEqual(seen, ["a.jpg"])


class SeenTests(_Base):
    def test_a_file_changed_while_open_and_then_looked_at_is_not_changed_at_the_next_start(self):
        a, = self.write_past("a.jpg")
        w = self.window()
        a.write_bytes(a.read_bytes() + b"more")
        w._open(0)
        _wait(lambda: w.items[0].stamp == session.file_stamp(a))
        w.close()
        w = self.window()
        self.assertEqual(w.items[0].state, "")


class BadFileTests(_Base):
    def open_with(self, data):
        self.file.parent.mkdir(parents=True, exist_ok=True)
        self.file.write_bytes(data)
        w = self.window()
        w.add_paths(self.pictures("new.jpg"))
        self.loaded(w)
        return w

    def test_damaged(self):
        w = self.open_with(b"{broken")
        self.assertIn("was damaged", self.status(w))
        w.close()
        (kept,) = self.file.parent.glob("session.damaged-*")
        self.assertEqual(kept.read_bytes(), b"{broken")
        self.assertEqual(self.saved_names(), ["new.jpg"])

    def test_damaged_and_not_renamed(self):
        with mock.patch.object(session.os, "rename", side_effect=PermissionError):
            w = self.open_with(b"{broken")
        self.assertIn("not remembered", self.status(w))
        w.close()
        self.assertEqual(self.file.read_bytes(), b"{broken")

    def test_newer_and_unreadable(self):
        for data, cap, words in ((b'{"format": 4, "more": 1}', 1000, "newer version"),
                                 (b" " * 100, 50, "can't be read")):
            with mock.patch.object(session, "MAX_BYTES", cap):
                w = self.open_with(data)
            self.assertIn(words, self.status(w))
            w.close()
            self.assertEqual(self.file.read_bytes(), data)

    def test_partly_damaged_is_said_and_written_anew(self):
        a, = self.pictures("a.jpg")
        doc = {"format": 1, "pictures": [7, {"path": str(a), "custom": {"color": -1}}]}
        w = self.open_with(json.dumps(doc).encode())
        self.assertEqual([it.path.name for it in w.items], ["a.jpg", "new.jpg"])
        self.assertIn("1 picture could not be brought back and 1 picture came back without some of its settings",
                      self.status(w))
        w.close()
        self.assertEqual(len(list(self.file.parent.glob("session.damaged-*"))), 1)
        self.window().close()
        self.assertEqual(len(list(self.file.parent.glob("session.damaged-*"))), 1)  # not another copy at each start

    def test_a_folder_that_cannot_be_made(self):
        (self.tmp / "local").write_bytes(b"a file where the folder should be")
        w = self.window()
        self.assertIn("not remembered this time", self.status(w))
        w.add_paths(self.pictures("a.jpg"))
        self.loaded(w)
        w.close()

    def test_whatever_goes_wrong_the_app_starts(self):
        self.write_past("a.jpg")
        before = self.file.read_bytes()
        with mock.patch.object(MainWindow, "add_item", side_effect=RuntimeError):
            w = self.window()
        w.close()
        self.assertEqual(self.file.read_bytes(), before)


class SecondWindowTests(_Base):
    def test_it_starts_empty_writes_nothing_and_leaves_the_inbox_alone(self):
        self.write_past("a.jpg")
        first = self.window()
        self.loaded(first)
        first.remember._write()
        first.remember._writer.wait(10)
        before = self.file.read_bytes()
        second = self.window()
        self.assertEqual((second.items, self.status(second)), ([], remember.SECOND_WINDOW))
        with mock.patch.object(second._intake, "look") as look:
            second._recv_tick()
            look.assert_not_called()
            second.add_paths(self.pictures("b.jpg"))
            self.loaded(second)
            second.remember.changed()
            self.assertFalse(second.remember._write_timer.isActive())
            first.close()
            self.assertEqual(self.file.read_bytes(), before)
            second._recv_tick()  # the first has gone
            look.assert_called_once()
            third = self.window()  # and it left the lock free: this one has the list
            self.assertEqual([it.path.name for it in third.items], ["a.jpg"])
            second._recv_tick()
            look.assert_called_once()
        with mock.patch.object(third._intake, "look") as look:
            third._recv_tick()
            look.assert_called_once()
        second.close()
        self.assertEqual(self.file.read_bytes(), before)
        self.assertTrue(second.remember._lock.taken_elsewhere())  # closing the second did not free the third's


class BackgroundTests(_Base):
    def test_no_reading_writing_or_locking(self):
        self.write_past("a.jpg")
        before = self.file.read_bytes()
        with mock.patch.dict(os.environ, {"RULZ_BACKGROUND": "1"}):
            w = self.window()
            self.assertEqual((w.items, self.status(w)), ([], ""))
            w.add_paths(self.pictures("b.jpg"))
            self.loaded(w)
            with mock.patch.object(w._intake, "look") as look:
                w._recv_tick()
                look.assert_called_once()
            w.close()
            self.assertEqual([p.name for p in self.file.parent.iterdir()], [session.FILE_NAME])
            self.assertEqual(self.file.read_bytes(), before)
            with mock.patch.dict(os.environ, {"RULZ_SESSION": "1"}):
                self.assertEqual(len(self.window().items), 1)


class SentPicturesTests(_Base):
    def setUp(self):
        super().setUp()
        self.old = self.write_past("old1.jpg", "old2.jpg")
        self.new = self.pictures("new1.jpg", "new2.jpg", "new3.jpg", folder="sent")

    def arrive(self, w, *incoming):
        for inc in incoming:
            w._intake.listed.emit(inc)
        _wait(lambda: not w._arrived and not w._adding)

    def names(self, w):
        return [it.path.name for it in w.items]

    def test_add_is_the_default_and_what_escape_does(self):
        w = self.window()
        self.arrive(w, receive.Incoming("RulZ Image Crawler", self.new[:2]))
        self.assertEqual(self.names(w), ["old1.jpg", "old2.jpg", "new1.jpg", "new2.jpg"])
        (_, text), = self.boxes
        self.assertEqual(text, "RulZ Image Crawler sent 2 pictures. Your list still has 2 pictures from last time.")
        self.assertEqual(sorted(self.box_buttons), ["Add to the list", "Start fresh with these"])
        self.assertEqual((self.box_default, self.box_escape), ("Add to the list", "Add to the list"))
        self.arrive(w, receive.Incoming("RulZ Image Crawler", self.new[2:]))
        self.assertEqual(len(self.boxes), 1)  # answered: not asked again

    def test_start_fresh(self):
        self.write_past("old1.jpg", "old2.jpg", shadow=PAINTED)
        w = self.window()
        w._open(0)
        self.press = "Start fresh with these"
        self.arrive(w, receive.Incoming("RulZ Image Crawler", self.new))
        self.assertIn("2 of them have painted areas, crop boxes or their own values. Starting fresh loses these.", self.boxes[0][1])
        self.assertEqual(self.names(w), ["new1.jpg", "new2.jpg", "new3.jpg"])
        self.assertEqual(w.stack.currentIndex(), 0)
        w.close()
        self.assertEqual(self.saved_names(), ["new1.jpg", "new2.jpg", "new3.jpg"])

    def test_start_fresh_also_drops_the_rest_of_an_earlier_hand_over(self):
        self.write_past("old1.jpg")
        w = self.window()
        w._adding.append([receive.Incoming("RulZ Image Crawler", self.new[:2], background=True), self.new[:2], 0])
        self.press = "Start fresh with these"
        w._on_listed(receive.Incoming("RulZ Image Organizer", self.new[2:]))
        _wait(lambda: not w._adding)
        self.assertEqual(self.names(w), ["new3.jpg"])

    def test_several_waiting_are_one_question(self):
        w = self.window()
        w._dialogs = 1
        for inc in (receive.Incoming("RulZ Image Crawler", self.new[:1]),
                    receive.Incoming("RulZ Image Organizer", self.new[1:]),
                    receive.Incoming("RulZ Image Tournament", problem="It broke.")):
            w._intake.listed.emit(inc)
        _settle()
        self.assertEqual(self.boxes, [])  # never while busy
        w._dialogs = 0
        self.press = "Start fresh with these"
        w._apply_arrivals()
        _wait(lambda: not w._adding)
        self.assertEqual(len(self.boxes), 1)
        self.assertIn("RulZ Image Crawler and RulZ Image Organizer sent 3 pictures", self.boxes[0][1])
        self.assertEqual(len(w.items), 3)
        self.assertIn("It broke.", self.status(w))

    def test_no_question_when_there_is_nothing_to_ask(self):
        for incoming in (receive.Incoming("X", self.new, background=True), receive.Incoming("X", problem="It broke."),
                         receive.Incoming("X", [], folder=True)):
            w = self.window()
            self.arrive(w, incoming)
            self.assertEqual(self.boxes, [])
            self.assertTrue(w.remember.untouched)
            w.close()

    def test_no_question_once_the_user_has_done_something(self):
        def remove(w):
            w.grid.item(0).setSelected(True)
            w._remove_selected()

        for act in (lambda w: w.add_paths([self.new[0]]), lambda w: w.add_paths([self.old[0]]), remove,
                    lambda w: w._on_global("color", 5), lambda w: w.global_rows["color"].slider.setValue(9),
                    lambda w: (w._open(0), w.editor._on_slider("color", 5)), MainWindow._clear):
            self.write_past("old1.jpg", "old2.jpg")
            w = self.window()
            self.assertTrue(w.remember.untouched)
            w.add_paths([])  # a start without files on the command line
            self.assertTrue(w.remember.untouched)
            act(w)
            self.assertFalse(w.remember.untouched)
            self.boxes.clear()
            self.arrive(w, receive.Incoming("X", self.new))
            self.assertEqual(self.boxes, [])
            w.close()

    def test_an_empty_or_new_list_is_not_asked_about(self):
        self.write_session()
        w = self.window()
        self.arrive(w, receive.Incoming("X", self.new))
        self.assertEqual((self.boxes, len(w.items)), ([], 3))


class SaveTests(_Base):
    def setUp(self):
        super().setUp()
        self.out = self.tmp / "out"
        self.out.mkdir()
        for module in (main_window, auto_crop):
            self.patch(mock.patch.object(module.QFileDialog, "getExistingDirectory", lambda *a, **k: str(self.out)))

    def save(self, w):
        w._save_all()
        _wait(lambda: w._saver is None)

    def test_a_picture_that_comes_back_while_the_folder_is_picked_is_saved(self):
        a, b = self.write_past("a.jpg", "b.jpg")
        kept = b.read_bytes()
        b.unlink()
        w = self.window()

        def pick(*_a, **_k):
            b.write_bytes(kept)
            w.remember.look(w.items)
            _wait(lambda: not any(it.absent for it in w.items))
            return str(self.out)

        with mock.patch.object(main_window.QFileDialog, "getExistingDirectory", pick):
            self.save(w)
        self.assertEqual(sorted(p.name for p in self.out.iterdir()), ["a.jpg", "b.jpg"])
        self.assertNotIn("left out", self.boxes[-1][1])

    def test_missing_pictures_are_left_out_and_said_so(self):
        a, b, c = self.write_past("a.jpg", "b.jpg", "c.jpg")
        b.unlink()
        w = self.window()
        self.save(w)
        self.assertEqual(sorted(p.name for p in self.out.iterdir()), ["a.jpg", "c.jpg"])
        self.assertIn("Saved 2 of 2", self.boxes[-1][1])
        self.assertIn("1 picture was left out: its file wasn't there.", self.boxes[-1][1])
        self.assertNotIn("Problems", self.boxes[-1][1])
        self.assertFalse(w.remember.untouched)

    def test_when_none_is_there_it_says_so_and_does_nothing(self):
        for p in self.write_past("a.jpg", "b.jpg"):
            p.unlink()
        w = self.window()
        for do in (w._save_all, w._auto_crop):
            self.boxes.clear()
            with mock.patch.object(main_window, "AutoCropDialog", side_effect=AssertionError):
                do()
            self.assertEqual(len(self.boxes), 1)
            self.assertIn("nothing to save", self.boxes[0][1])
        self.assertEqual((list(self.out.iterdir()), w._saver), ([], None))

    def test_a_missing_pictures_name_is_never_taken_over(self):
        """Its file may come back: neither its own name nor its caption's may go to another picture."""
        gone = self.pictures("a.jpg", "b.png", folder="out")
        here = self.pictures("a.jpg", "b.jpg", "c.jpg")
        self.write_session(*((p, {}) for p in gone + here))
        for p in gone:
            p.unlink()
        w = self.window()
        self.save(w)
        self.assertEqual(sorted(p.name for p in self.out.iterdir()), ["a_prepared.jpg", "b_prepared.jpg", "c.jpg"])

    def test_no_disk_is_asked_about_a_missing_picture(self):
        gone = ImageItem(Path("/dead/share/a.jpg"), key=session.plain_key("/real/out/a.jpg"), state=CHECKING)
        a, = self.pictures("a.jpg")
        asked = []
        real = os.scandir
        with mock.patch.object(os, "scandir", lambda p=".": (asked.append(str(p)), real(p))[1]):
            output_paths([ImageItem(a)], self.out, [gone])
        self.assertFalse([p for p in asked if "dead" in p or "real" in p])
        dest, = output_paths([ImageItem(a)], Path("/real/out"), [gone])
        self.assertEqual(dest.name, "a_prepared.jpg")

    def test_a_picture_that_is_gone_when_the_save_starts_is_a_problem_as_before(self):
        a, b = self.write_past("a.jpg", "b.jpg")
        w = self.window()
        self.loaded(w)
        a.unlink()
        self.save(w)
        self.assertIn("Problems:\n• a.jpg", self.boxes[-1][1])
        self.assertNotIn("left out", self.boxes[-1][1])

    def test_auto_crop_leaves_them_out(self):
        a, b, c = self.write_past("a.jpg", "b.jpg", "c.jpg")
        b.unlink()
        w = self.window()
        got = {}

        def dialog(items, *args, library=None, left_out=0):
            got.update(items=[it.path for it in items], library=library, left_out=left_out)
            return mock.Mock(cropped=True)

        with mock.patch.object(main_window, "AutoCropDialog", dialog):
            w._auto_crop()
        self.assertEqual((got["items"], got["library"], got["left_out"]), ([a, c], w.items, 1))
        self.assertFalse(w.remember.untouched)

    def test_auto_crop_says_how_many_and_keeps_their_names_free(self):
        from PySide6.QtCore import QObject, Signal

        a, = self.pictures("a.jpg")
        gone = ImageItem(self.out / "a.png", key=session.plain_key(self.out / "a.png"), state=MISSING)
        jobs = []

        class Crop(QObject):
            progress, finished_all = Signal(int, str), Signal(int, list, list)

            def __init__(self, todo, *rest):
                super().__init__()
                jobs.extend(todo)
                self.masks, self.misfits = {}, []

            def start(self):
                self.finished_all.emit(1, [], [])

            def wait(self):
                pass

            def cancel(self):
                pass

        item = ImageItem(a)
        with mock.patch.object(auto_crop, "CropAll", Crop):
            dlg = auto_crop.AutoCropDialog([item], {"color": 0, "jpeg": 0, "detail": 0}, "balanced",
                                           library=[item, gone], left_out=1)
            dlg.prompt.setText("dog")
            dlg._crop()
        self.assertEqual(jobs[0][1].name, "a_prepared.jpg")
        self.assertIn("1 picture was left out", self.boxes[-1][1])
        self.assertTrue(dlg.cropped)
        dlg.reject()

    def test_clear_says_what_would_be_lost(self):
        self.write_past("a.jpg", "b.jpg", "c.jpg", shadow=PAINTED)
        w = self.window()
        self.answer = QMessageBox.No
        w._clear()
        self.assertIn("3 pictures have painted areas, crop boxes or their own values. These are lost.", self.boxes[-1][1])
        for it in w.items[:2]:
            it.shadow = None
        w._clear()
        self.assertIn("1 picture has painted areas, a crop box or its own values. These are lost.", self.boxes[-1][1])
        w.items[2].shadow = None
        w._clear()
        self.assertNotIn("lost", self.boxes[-1][1])
        self.assertEqual(len(w.items), 3)


class CardTests(_Base):
    def test_marks_are_painted_in_both_themes_and_the_badge_stays(self):
        a, b, c = self.write_past("a.jpg", "b.jpg", "c.jpg", custom=(("color", 9),))
        b.unlink()
        os.utime(c, (1, 1))
        w = self.window()
        self.loaded(w)
        for it in w.items:
            it.size = (2000, 1500)  # these tiny pictures would all be marked Small as well
        w.resize(1000, 700)
        w.show()
        self.addCleanup(theme.apply, app, theme.is_dark())
        for dark in (True, False):
            theme.apply(app, dark)
            _settle(0.3)
            fill = theme.C["warn_bg"]
            image = w.grid.viewport().grab().toImage()

            def has(row, color):
                r = w.grid.visualItemRect(w.grid.item(row))
                return any(image.pixelColor(x, y).name() == color
                           for x in range(r.left(), r.right(), 2) for y in range(r.top(), r.bottom(), 2))

            self.assertEqual([has(i, fill) for i in range(3)], [False, True, True])
            self.assertEqual([has(i, theme.C["accent"]) for i in range(3)], [True] * 3)  # Custom, on all three


class StartTests(_Base):
    CODE = """
import sys
from PySide6.QtCore import QSettings
from PySide6.QtWidgets import QApplication
from rulz import app, config
settings = QSettings(sys.argv.pop(1), QSettings.IniFormat)
config.settings = lambda: settings
from rulz.ui.main_window import MainWindow
def told(name):
    real = getattr(MainWindow, name)
    def call(self, *a, **k):
        out = real(self, *a, **k)
        print(name, [it.path.name for it in self.items], flush=True)
        return out
    setattr(MainWindow, name, call)
for name in ("open_session", "add_paths", "show", "start_receiving"):
    told(name)
def run(*a):
    [w.close() for w in QApplication.topLevelWidgets() if isinstance(w, MainWindow)]
    return 0
QApplication.exec = run
sys.exit(app.main())
"""

    def test_the_app_restores_first_then_adds_shows_and_receives(self):
        self.write_past("old.jpg")
        new, = self.pictures("new.jpg")
        done = subprocess.run([sys.executable, "-c", self.CODE, str(self.tmp / "s.ini"), str(new)],
                              text=True, timeout=60, cwd=Path(__file__).resolve().parents[1], stdout=subprocess.PIPE, stderr=subprocess.PIPE)
        self.assertEqual(done.returncode, 0, done.stderr)
        self.assertEqual(done.stdout.splitlines(), [
            "open_session ['old.jpg']", "add_paths ['old.jpg', 'new.jpg']", "show ['old.jpg', 'new.jpg']",
            "start_receiving ['old.jpg', 'new.jpg']"])
        self.assertEqual(self.saved_names(), ["old.jpg", "new.jpg"])


class BigListTests(_Base):
    N = 3000

    def test_restoring_and_writing_stay_quick(self):
        stroke = Stroke(tuple((i / 60, 0.5 + i / 1000) for i in range(60)), 0.05)
        folder = self.tmp / "none"
        self.write_session(*((folder / f"p{i:05d}.jpg", {"stamp": (i, i), "custom": (("color", i % 100),),
                                                          "shadow": ShadowEdit((stroke,) * 4, i % 100)})
                             for i in range(self.N)))
        began = time.perf_counter()
        w = self.window(checked=False)
        opened = time.perf_counter() - began
        self.assertEqual(len(w.items), self.N)
        _wait(lambda: all(it.state == MISSING for it in w.items))
        slowest = 0.0
        w.items[5].custom["color"] = 50
        began = time.perf_counter()
        w._on_item_changed(w.items[5])
        w.remember._write()
        gave = time.perf_counter() - began
        last = time.perf_counter()
        while w.remember._writer.unsaved:
            app.processEvents()
            now = time.perf_counter()
            slowest, last = max(slowest, now - last), now
        if os.environ.get("RULZ_TIMES"):
            print(f"\nopen {opened:.2f} s, handing over {gave * 1000:.0f} ms, slowest turn {slowest * 1000:.0f} ms, "
                  f"file {self.file.stat().st_size / 1e6:.0f} MB")
        self.assertLess(opened, 8.0)
        self.assertLess(gave, 0.5)
        self.assertLess(slowest, 0.5)
        self.assertEqual(self.saved()[5]["custom"], {"color": 50})


if __name__ == "__main__":
    unittest.main()
