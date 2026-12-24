"""Send to in the main window: pictures other RulZ apps hand over (taken at once, added when nothing is in the way),
and "Send to Training Captioner" after Save all. Offscreen; settings in a temporary file; every send folder is a
temporary one, and explorer.exe is never started (the starter is replaced, and the window is given its own)."""
import os
import tempfile
import time
import unittest
from pathlib import Path
from unittest import mock

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
os.environ["RULZ_SEND_DIR"] = ""  # Send to looks nowhere: never the real %APPDATA%\RulZ AI Tools Suite folder
os.environ["RULZ_EVENTS_DIR"] = ""
os.environ.pop("RULZ_BACKGROUND", None)  # an agent's shell sets it; these tests check the normal show/raise

import json  # noqa: E402
import threading  # noqa: E402

import cv2  # noqa: E402
import numpy as np  # noqa: E402
from PySide6.QtCore import QObject, QSettings, Signal  # noqa: E402
from PySide6.QtWidgets import QApplication, QListWidgetItem, QMessageBox, QProgressDialog  # noqa: E402

from rulz import config, rulz_sendto  # noqa: E402

_tmp = tempfile.TemporaryDirectory()
_settings = QSettings(str(Path(_tmp.name) / "settings.ini"), QSettings.IniFormat)
config.settings = lambda: _settings  # never the real registry


class StartedExplorer(BaseException):  # not an Exception: send() would turn that into "could not open"
    pass


def _refuse(link):
    raise StartedExplorer(f"a test tried to start explorer.exe with {link}")


rulz_sendto._start_explorer = _refuse

from rulz.ui import main_window, receive, theme  # noqa: E402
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


def _wait(cond, timeout=20.0):
    end = time.time() + timeout
    while not cond():
        if time.time() > end:
            raise TimeoutError
        app.processEvents()
        time.sleep(0.005)


def _settle(seconds=0.3):
    end = time.time() + seconds
    while time.time() < end:
        app.processEvents()
        time.sleep(0.005)


class _Base(unittest.TestCase):
    def setUp(self):
        self._dir = tempfile.TemporaryDirectory()
        self.addCleanup(self._dir.cleanup)
        self.tmp = Path(self._dir.name)
        self.root = self.tmp / "send"
        self.inbox = self.root / "inbox" / "image-preparer"
        self.inbox.mkdir(parents=True)
        (self.root / "requests").mkdir()
        (self.root / "launcher.lnk").write_bytes(b"shortcut")
        patcher = mock.patch.dict(os.environ, {"RULZ_SEND_DIR": str(self.root)})
        patcher.start()
        self.addCleanup(patcher.stop)
        config.settings().remove("global")
        self.win = MainWindow()
        self.win.resize(1000, 700)
        self.win.show()
        app.processEvents()
        self.opened = []
        self.win._send_start = self.opened.append  # Send to never starts the real Explorer here

    def tearDown(self):
        self.win.close()
        app.processEvents()

    def pictures(self, n, ext=".jpg", where=None):
        folder = where or (self.tmp / "pics")
        folder.mkdir(parents=True, exist_ok=True)
        out = []
        for i in range(n):
            path = folder / f"p{i:04d}{ext}"
            if ext in (".jpg", ".png"):
                cv2.imwrite(str(path), np.full((12, 16, 3), 40 + i % 200, np.uint8))
            else:
                path.write_bytes(b"not a picture this app opens")
            out.append(path)
        return out

    def hand_over(self, paths, kind="pictures", sender="rulz-image-crawler", token="0a1b2c3d", raw=None, at=None):
        at = int(time.time() * 1000) if at is None else at
        data = {"version": 1, "from": sender, "to": "image-preparer", "kind": kind, "paths": [str(p) for p in paths],
                "at": at}
        file = self.inbox / f"{at:013d}-{sender}-{token}.json"
        file.write_bytes(raw if raw is not None else json.dumps(data).encode("utf-8"))
        return file

    def status(self):
        return self.win.statusBar().currentMessage()


class ReceivingTests(_Base):
    def test_a_window_looks_in_no_inbox_until_it_is_told_to(self):
        pics = self.pictures(2)
        file = self.hand_over(pics)
        _settle(0.3)
        self.assertTrue(file.exists())
        self.assertEqual(len(self.win.items), 0)

    def test_pictures_are_added_and_said_so(self):
        pics = self.pictures(3)
        file = self.hand_over(pics)
        self.assertTrue(self.win.start_receiving(interval_ms=50))
        _wait(lambda: len(self.win.items) == 3)
        _wait(lambda: "Added" in self.status())
        self.assertEqual(self.status(), "Added 3 pictures from RulZ Image Crawler")
        self.assertFalse(file.exists())
        self.assertEqual(list(self.inbox.iterdir()), [])
        self.assertEqual(sorted(it.path for it in self.win.items), sorted(pics))
        self.assertEqual(self.win.grid.count(), 3)

    def test_pictures_from_an_app_an_agent_is_testing_are_added_without_coming_forward(self):
        forward = []
        self.win._bring_forward = lambda: forward.append(1)
        pics = self.pictures(2)
        at = int(time.time() * 1000)
        data = {"version": 1, "from": "rulz-image-crawler", "to": "image-preparer", "kind": "pictures",
                "paths": [str(p) for p in pics], "at": at, "background": True}
        self.hand_over(pics, raw=json.dumps(data).encode("utf-8"), at=at)
        self.assertTrue(self.win.start_receiving(interval_ms=50))
        _wait(lambda: "Added" in self.status())
        self.assertEqual(len(self.win.items), 2)
        self.assertEqual(forward, [])  # the user's work stays in front

    def test_a_normal_hand_over_brings_the_window_forward(self):
        forward = []
        self.win._bring_forward = lambda: forward.append(1)
        self.hand_over(self.pictures(1))
        self.assertTrue(self.win.start_receiving(interval_ms=50))
        _wait(lambda: "Added" in self.status())
        self.assertEqual(forward, [1])

    def test_one_picture_is_singular(self):
        self.hand_over(self.pictures(1))
        self.win.start_receiving(interval_ms=50)
        _wait(lambda: "Added" in self.status())
        self.assertEqual(self.status(), "Added 1 picture from RulZ Image Crawler")

    def test_no_send_folder_means_nothing_to_look_at(self):
        with mock.patch.dict(os.environ, {"RULZ_SEND_DIR": ""}):
            self.assertFalse(self.win.start_receiving(interval_ms=50))
        self.assertIsNone(self.win._recv_timer)

    def test_starting_twice_makes_one_timer(self):
        self.assertTrue(self.win.start_receiving(interval_ms=50))
        timer = self.win._recv_timer
        self.assertTrue(self.win.start_receiving(interval_ms=50))
        self.assertIs(self.win._recv_timer, timer)

    def test_a_folder_is_listed_with_its_subfolders(self):
        folder = self.tmp / "set"
        self.pictures(2, where=folder)
        self.pictures(2, ext=".png", where=folder / "more")
        (folder / "notes.txt").write_text("x")
        self.hand_over([folder], kind="folder", sender="image-organizer")
        self.win.start_receiving(interval_ms=50)
        _wait(lambda: "Added" in self.status())
        self.assertEqual(len(self.win.items), 4)
        self.assertEqual(self.status(), "Added 4 pictures from RulZ Image Organizer")

    def test_an_empty_folder_is_said_so(self):
        folder = self.tmp / "empty"
        folder.mkdir()
        self.hand_over([folder], kind="folder", sender="image-organizer")
        self.win.start_receiving(interval_ms=50)
        _wait(lambda: self.status())
        self.assertIn("no pictures in the folder", self.status())
        self.assertEqual(len(self.win.items), 0)

    def test_a_folder_that_cannot_be_read_is_not_called_empty(self):
        import shutil

        folder = self.tmp / "vanishing"
        self.pictures(2, where=folder)
        real = main_window._images_in

        def listing(f, stop=None):  # the folder goes away (or its drive does) after the hand-over was checked
            shutil.rmtree(f)
            return real(f, stop)

        self.hand_over([folder], kind="folder", sender="image-organizer")
        with mock.patch.object(main_window, "_images_in", listing):
            self.win.start_receiving(interval_ms=50)
            _wait(lambda: self.status())
        self.assertIn("could not be read", self.status())
        self.assertIn("RulZ Image Organizer", self.status())
        self.assertNotIn("no pictures", self.status())
        self.assertEqual(len(self.win.items), 0)

    def test_a_folder_that_has_no_pictures_but_can_be_read_is_still_called_empty(self):
        folder = self.tmp / "texts"
        folder.mkdir()
        (folder / "notes.txt").write_text("x")
        arrival = rulz_sendto.Arrival("image-organizer", rulz_sendto.Request(
            "image-organizer", "image-preparer", "folder", (str(folder),), 1))
        inc = receive.incoming_from(arrival, lambda f: [])
        self.assertIsNone(inc.problem)
        self.assertTrue(inc.folder and inc.paths == [])
        self.assertIn("no pictures in the folder", receive.message(inc, 0))

    def test_an_unreadable_top_folder_is_a_problem_but_the_listing_of_others_is_unchanged(self):
        gone = self.tmp / "gone"
        arrival = rulz_sendto.Arrival("image-organizer", rulz_sendto.Request(
            "image-organizer", "image-preparer", "folder", (str(gone),), 1))
        inc = receive.incoming_from(arrival, lambda f: [])
        self.assertIn("could not be read", inc.problem)
        self.assertEqual(main_window._images_in(gone), [])  # what the listing returns to its other callers

    def test_a_big_folder_is_listed_off_the_gui_thread(self):
        folder = self.tmp / "big"
        folder.mkdir()
        seen = []
        real = main_window._images_in

        def listing(f, stop=None):
            seen.append(threading.current_thread() is threading.main_thread())
            return real(f, stop)

        self.hand_over([folder], kind="folder", sender="image-organizer")
        with mock.patch.object(main_window, "_images_in", listing):
            self.win.start_receiving(interval_ms=50)
            _wait(lambda: seen and self.status())
        self.assertEqual(seen, [False])

    def test_pictures_this_app_cannot_open_are_counted(self):
        good = self.pictures(2)
        bad = self.pictures(2, ext=".gif", where=self.tmp / "other")
        self.hand_over(good + bad)
        self.win.start_receiving(interval_ms=50)
        _wait(lambda: "Added" in self.status())
        self.assertEqual(len(self.win.items), 2)
        self.assertIn("Added 2 pictures from RulZ Image Crawler", self.status())
        self.assertIn("2 could not be opened here", self.status())
        self.assertIn(".gif", self.status())

    def test_pictures_already_in_the_list_and_gone_pictures_are_counted(self):
        pics = self.pictures(3)
        self.win.add_paths([pics[0]])
        gone = self.tmp / "pics" / "gone.jpg"
        self.hand_over(pics + [gone])
        self.win.start_receiving(interval_ms=50)
        _wait(lambda: "Added" in self.status())
        self.assertEqual(len(self.win.items), 3)
        self.assertIn("Added 2 pictures", self.status())
        self.assertIn("1 already in the list", self.status())
        self.assertIn("1 not found", self.status())

    def test_what_cannot_be_used_is_said_in_plain_words(self):
        self.hand_over([], raw=b"{broken")
        self.win.start_receiving(interval_ms=50)
        _wait(lambda: self.status())
        self.assertIn("RulZ Image Crawler sent something that cannot be used", self.status())
        self.assertNotIn("Traceback", self.status())
        self.assertEqual(len(self.win.items), 0)
        self.assertEqual(list(self.inbox.iterdir()), [])

    def test_taken_at_once_but_added_when_a_dialog_is_closed(self):
        pics = self.pictures(2)
        file = self.hand_over(pics)
        self.win._dialogs = 1  # a native file dialog is open
        self.win.start_receiving(interval_ms=50)
        _wait(lambda: not file.exists() and self.win._arrived)  # taken and read at once
        _settle(0.3)
        self.assertEqual(len(self.win.items), 0)
        self.assertEqual(len(self.win._arrived), 1)
        self.win._dialogs = 0
        _wait(lambda: len(self.win.items) == 2)
        self.assertEqual(self.win._arrived, [])

    def test_taken_at_once_but_added_when_the_save_has_finished(self):
        file = self.hand_over(self.pictures(2))
        self.win._saver = object()
        self.win.start_receiving(interval_ms=50)
        _wait(lambda: not file.exists() and self.win._arrived)
        _settle(0.3)
        self.assertEqual(len(self.win.items), 0)
        self.win._saver = None
        _wait(lambda: len(self.win.items) == 2)

    def test_a_modal_dialog_holds_it_back_too(self):
        file = self.hand_over(self.pictures(1))
        with mock.patch.object(QApplication, "activeModalWidget", return_value=self.win):
            self.win.start_receiving(interval_ms=50)
            _wait(lambda: not file.exists() and self.win._arrived)
            _settle(0.3)
            self.assertEqual(len(self.win.items), 0)
        _wait(lambda: len(self.win.items) == 1)

    def test_closing_with_items_waiting_does_not_crash(self):
        file = self.hand_over(self.pictures(2))
        self.win._dialogs = 1
        self.win.start_receiving(interval_ms=50)
        _wait(lambda: not file.exists() and self.win._arrived)
        self.win.close()
        self.assertEqual(self.win._arrived, [])
        self.assertFalse(self.win._recv_timer.isActive())
        _settle(0.3)  # no timer or job comes back to a window that is gone
        self.assertEqual(len(self.win.items), 0)

    def test_a_second_hand_over_is_taken_while_a_listing_blocks(self):
        """The launcher opens a second window when a hand-over is still untaken after 8 s: taking never waits."""
        folder = self.tmp / "slow"
        self.pictures(1, where=folder)
        first = self.hand_over([folder], kind="folder", sender="image-organizer", token="00000001")
        started, gate = threading.Event(), threading.Event()
        real = main_window._images_in

        def listing(f, stop=None):
            started.set()
            gate.wait(20)  # a big folder on a slow drive
            return real(f, stop)

        later = self.pictures(1, where=self.tmp / "later")
        with mock.patch.object(main_window, "_images_in", listing):
            self.win.start_receiving(interval_ms=50)
            _wait(lambda: started.is_set())
            self.assertFalse(first.exists())  # taken before the listing began
            second = self.hand_over(later, token="00000002", sender="image-tournament")
            _wait(lambda: not second.exists(), timeout=3.0)  # taken while the listing is still stuck
            self.assertEqual(len(self.win.items), 0)  # nothing shown out of turn
            _wait(lambda: self.win._intake.waiting == 1, timeout=3.0)  # the second waits behind the first
            gate.set()
            _wait(lambda: len(self.win.items) == 2)
        self.assertEqual([it.path.parent.name for it in self.win.items], ["slow", "later"])  # in the order taken

    def test_a_look_that_runs_long_does_not_hold_back_the_next(self):
        gate = threading.Event()
        calls = []
        real = rulz_sendto.poll

        def poll(app_id, *a, **k):  # the first look sits on a sleeping drive
            calls.append(1)
            if len(calls) == 1:
                gate.wait(20)
                return []
            return real(app_id, *a, **k)

        with mock.patch.object(rulz_sendto, "poll", poll), mock.patch.object(receive, "LOOK_PATIENCE", 0.2):
            self.win.start_receiving(interval_ms=50)
            _wait(lambda: len(calls) == 1)
            file = self.hand_over(self.pictures(1))
            _wait(lambda: not file.exists(), timeout=3.0)  # a second look took it, the first still running
            self.assertGreaterEqual(len(calls), 2)
            _wait(lambda: len(self.win.items) == 1)
            gate.set()

    def test_looks_at_once_are_limited(self):
        gate = threading.Event()
        calls = []

        def poll(app_id, *a, **k):
            calls.append(1)
            gate.wait(20)
            return []

        with mock.patch.object(rulz_sendto, "poll", poll), mock.patch.object(receive, "LOOK_PATIENCE", 0.0):
            intake = receive.Intake(lambda f, stop: [])
            try:
                self.assertEqual([intake.look() for _ in range(5)], [True, True, True, False, False])
                _wait(lambda: len(calls) == receive.MAX_LOOKS)
            finally:
                gate.set()
                intake.stop()

    def test_a_look_in_progress_blocks_a_second_one_for_a_moment(self):
        gate = threading.Event()
        with mock.patch.object(rulz_sendto, "poll", lambda app_id, *a, **k: (gate.wait(20), [])[1]):
            intake = receive.Intake(lambda f, stop: [])
            try:
                self.assertEqual([intake.look(), intake.look()], [True, False])  # LOOK_PATIENCE has not passed
            finally:
                gate.set()
                intake.stop()

    def test_closing_with_a_look_and_a_listing_blocked_does_not_hang(self):
        folder = self.tmp / "dead"
        self.pictures(1, where=folder)
        self.hand_over([folder], kind="folder", sender="image-organizer", token="00000001")
        started, gate = threading.Event(), threading.Event()
        looks = []
        real_poll = rulz_sendto.poll

        def poll(app_id, *a, **k):
            looks.append(1)
            if len(looks) == 1:
                return real_poll(app_id, *a, **k)  # takes the folder hand-over
            gate.wait(30)  # the next look: stuck on a disconnected drive
            return []

        def listing(f, stop=None):
            started.set()
            gate.wait(30)  # not even looking at `stop`: stuck in the system
            return []

        with mock.patch.object(rulz_sendto, "poll", poll), mock.patch.object(main_window, "_images_in", listing), \
                mock.patch.object(receive, "LOOK_PATIENCE", 0.0):
            self.win.start_receiving(interval_ms=50)
            _wait(lambda: started.is_set() and len(looks) >= 2)
            threads = list(self.win._intake._threads)
            self.assertTrue(any(t.is_alive() for t in threads))
            began = time.monotonic()
            self.win.close()
            took = time.monotonic() - began
            self.assertLess(took, 4.0)  # about a second for the workers, not 30 s
            self.assertTrue(all(t.daemon for t in threads))  # the process does not wait for them
            gate.set()  # the drive wakes up after the window is gone
            for t in threads:
                t.join(5)
            self.assertFalse(any(t.is_alive() for t in threads))
            _settle(0.3)  # nothing comes back to the closed window
        self.assertEqual(len(self.win.items), 0)
        self.assertEqual(self.win._arrived, [])

    def test_closing_cancels_a_running_save_before_waiting_for_the_workers(self):
        order = []
        self.win._saver = mock.Mock()
        self.win._saver.isRunning.return_value = True
        self.win._saver.cancel.side_effect = lambda: order.append("cancel")
        self.win._saver.wait.side_effect = lambda: order.append("saved")
        real_stop = self.win._intake.stop
        self.win._intake.stop = lambda *a, **k: (order.append("stop"), real_stop(*a, **k))[1]
        self.win.close()
        self.assertEqual(order, ["cancel", "saved", "stop"])

    @unittest.skipUnless(os.name == "nt", "junctions are a Windows thing")
    def test_a_listing_follows_junctions_but_never_round(self):
        import _winapi

        top = self.tmp / "top"
        mine = self.pictures(1, where=top)[0]
        deeper = self.pictures(1, where=top / "real")[0]
        other = self.pictures(2, where=self.tmp / "other")
        link, loop = top / "link", top / "real" / "loop"
        _winapi.CreateJunction(str(self.tmp / "other"), str(link))  # to unrelated pictures
        _winapi.CreateJunction(str(top), str(loop))  # to a parent folder
        back = self.tmp / "other" / "back"
        _winapi.CreateJunction(str(top), str(back))  # out and back in again
        try:
            self.assertEqual(sorted(main_window._images_in(top)), sorted([mine, deeper, *(link / p.name for p in other)]))
            self.assertLessEqual({link / p.name for p in other}, set(main_window._images_in(link)))  # as the top
        finally:
            os.rmdir(link)  # the junction itself, before the temp folder is cleaned
            os.rmdir(loop)
            os.rmdir(back)

    def test_a_folder_is_a_junction_by_its_reparse_tag_before_python_3_12(self):
        import stat

        class Entry:  # an os.DirEntry of Python 3.10 or 3.11: no is_junction()
            def __init__(self, tag):
                self.tag = tag

            def stat(self, follow_symlinks=True):
                assert follow_symlinks is False
                return type("St", (), {} if self.tag is None else {"st_reparse_tag": self.tag})()

        junction = main_window._is_junction
        self.assertTrue(junction(Entry(stat.IO_REPARSE_TAG_MOUNT_POINT)))
        self.assertFalse(junction(Entry(0)))  # an ordinary folder
        self.assertFalse(junction(Entry(None)))  # no tag at all (other systems)
        self.assertFalse(junction(Entry(0x9000601A)))  # a OneDrive placeholder (cloud files) is not a junction
        self.assertFalse(junction(Entry(stat.IO_REPARSE_TAG_SYMLINK)))

    def test_a_listing_ends_early_when_told_to_stop(self):
        folder = self.tmp / "many"
        self.pictures(5, where=folder)
        stop = threading.Event()
        self.assertEqual(len(main_window._images_in(folder, stop)), 5)
        stop.set()
        self.assertEqual(main_window._images_in(folder, stop), [])  # looked at between folders

    def test_a_big_hand_over_is_added_in_chunks(self):
        pics = self.pictures(5)
        inc = receive.Incoming("RulZ Image Crawler", list(pics))
        with mock.patch.object(receive, "ADD_CHUNK", 2):
            self.win._arrived.append(inc)
            self.win._apply_arrivals()
            self.assertEqual(len(self.win.items), 0)  # nothing yet: the first chunk comes with the next turn
            self.win._add_chunk()
            self.assertEqual(len(self.win.items), 2)
            self.assertEqual(self.status(), "")
            self.win._add_chunk()
            self.win._add_chunk()
            self.assertEqual(len(self.win.items), 5)
            self.assertEqual(self.status(), "Added 5 pictures from RulZ Image Crawler")
            self.assertFalse(self.win._add_timer.isActive())

    def test_adding_pauses_while_a_dialog_is_open(self):
        inc = receive.Incoming("RulZ Image Crawler", self.pictures(4))
        with mock.patch.object(receive, "ADD_CHUNK", 2):
            self.win._arrived.append(inc)
            self.win._apply_arrivals()
            self.win._add_chunk()
            self.assertEqual(len(self.win.items), 2)
            self.win._dialogs = 1
            self.win._add_chunk()
            self.assertEqual(len(self.win.items), 2)
            self.assertFalse(self.win._add_timer.isActive())
            self.win._dialogs = 0
            self.win.start_receiving(interval_ms=50)
            _wait(lambda: len(self.win.items) == 4)

    def test_the_window_is_brought_forward(self):
        self.hand_over(self.pictures(1))
        with mock.patch.object(QApplication, "alert") as alert, \
                mock.patch.object(self.win, "raise_") as raise_, \
                mock.patch.object(self.win, "activateWindow") as activate:
            self.win.start_receiving(interval_ms=50)
            _wait(lambda: "Added" in self.status())
        raise_.assert_called()
        activate.assert_called()
        alert.assert_called()

    def test_a_minimised_window_is_restored(self):
        from PySide6.QtCore import Qt

        self.win.setWindowState(self.win.windowState() | Qt.WindowMinimized)
        app.processEvents()
        if not self.win.isMinimized():
            self.skipTest("this platform has no minimised windows")
        self.hand_over(self.pictures(1))
        self.win.start_receiving(interval_ms=50)
        _wait(lambda: "Added" in self.status())
        self.assertFalse(self.win.isMinimized())

    def test_a_hand_over_for_another_app_is_left_alone(self):
        other = self.root / "inbox" / "training-captioner"
        other.mkdir()
        data = {"version": 1, "from": "image-preparer", "to": "training-captioner", "kind": "folder",
                "paths": [str(self.tmp)], "at": int(time.time() * 1000)}
        file = other / f"{data['at']:013d}-image-preparer-0a1b2c3d.json"
        file.write_text(json.dumps(data))
        self.win.start_receiving(interval_ms=50)
        _settle(0.3)
        self.assertTrue(file.exists())

    def test_the_receive_declaration_ships_with_the_app(self):
        path = Path(__file__).resolve().parents[1] / "rulz-receive.json"
        self.assertEqual(json.loads(path.read_text(encoding="utf-8")), {"version": 1, "kinds": ["folder", "pictures"]})


class FakeSaver(QObject):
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

    def wait(self):
        return True


class SendToCaptionerTests(_Base):
    def setUp(self):
        super().setUp()
        for i in range(3):
            it = ImageItem(Path(f"x{i}.jpg"))
            it.thumb = np.zeros((20, 20, 3), np.uint8)
            self.win.items.append(it)
            li = QListWidgetItem()
            li.setData(ITEM_ROLE, it)
            self.win.grid.addItem(li)
            self.win._cards[id(it)] = li
        self.win._update_counts()
        self.out = self.tmp / "out"
        self.out.mkdir()
        self.boxes, self.warnings = [], []
        self.press = None  # text of the button the "user" clicks

    def save_all(self, saved, errors=(), cancel=False, out=None, reach_end=False):
        """Run Save all with a stand-in saver, and finish it; the result box is captured instead of shown."""
        box_state = {}

        def fake_exec(box):
            buttons = {b.text(): b for b in box.buttons()}
            box_state.update(text=box.text(), buttons=buttons, default=box.defaultButton(), box=box)
            self.boxes.append(box_state)
            return 0

        def fake_clicked(box):
            return box_state["buttons"].get(self.press) if self.press else None

        saved_refs = (main_window.SaveAll, main_window.ensure_ready, main_window.QFileDialog.getExistingDirectory)
        main_window.SaveAll = FakeSaver
        main_window.ensure_ready = lambda parent: True
        main_window.QFileDialog.getExistingDirectory = staticmethod(lambda *a, **k: out or str(self.out))
        try:
            with mock.patch.object(QMessageBox, "exec", fake_exec), \
                    mock.patch.object(QMessageBox, "clickedButton", fake_clicked), \
                    mock.patch.object(QMessageBox, "warning", lambda *a, **k: self.warnings.append(a[1:])):
                self.win._save_all()
                dlg = self.win.findChild(QProgressDialog)
                if cancel:
                    dlg.canceled.emit()
                if reach_end:  # the dialog's bar reaches its end, as it does in every save that runs through
                    self.win._saver.progress.emit(0, "x0.jpg")
                    self.win._saver.progress.emit(3, "")
                self.win._saver.finished_all.emit(saved, list(errors))
        finally:
            main_window.SaveAll, main_window.ensure_ready = saved_refs[:2]
            main_window.QFileDialog.getExistingDirectory = saved_refs[2]
        return box_state

    def requests(self):
        return sorted((self.root / "requests").iterdir())

    def test_the_button_sits_beside_open_folder_and_is_not_the_default(self):
        box = self.save_all(3)
        self.assertEqual(len([b for b in box["buttons"] if b != "Send to Training Captioner"]), 2)  # Open folder, OK
        self.assertIn("Open folder", box["buttons"])
        send = box["buttons"]["Send to Training Captioner"]
        self.assertIn("the whole folder", send.toolTip())
        self.assertIsNot(box["default"], send)
        self.assertIsNot(box["default"], box["buttons"]["Open folder"])
        self.assertEqual(self.requests(), [])  # showing it sends nothing

    def test_it_is_hidden_when_there_is_no_launcher(self):
        with mock.patch.dict(os.environ, {"RULZ_SEND_DIR": ""}):
            box = self.save_all(3)
        self.assertIn("Open folder", box["buttons"])
        self.assertNotIn("Send to Training Captioner", box["buttons"])

    def test_it_is_hidden_when_nothing_was_saved(self):
        box = self.save_all(0, [("x0.jpg", "disk full"), ("x1.jpg", "disk full"), ("x2.jpg", "disk full")])
        self.assertNotIn("Send to Training Captioner", box["buttons"])
        self.assertNotIn("incomplete", box["text"])

    def test_a_click_asks_the_launcher_to_open_the_whole_folder(self):
        self.press = "Send to Training Captioner"
        self.save_all(3)
        (req,) = self.requests()
        data = json.loads(req.read_bytes().decode("utf-8"))
        self.assertEqual((data["from"], data["to"], data["kind"], data["paths"]),
                         ("image-preparer", "training-captioner", "folder", [str(self.out)]))
        self.assertEqual(self.opened, [self.root / "launcher.lnk"])
        self.assertEqual(self.status(), "Asked the launcher to open this in Training Captioner")
        self.assertEqual(self.warnings, [])

    def test_no_click_sends_nothing(self):
        for press in (None, "Open folder"):
            self.press = press
            with mock.patch("PySide6.QtGui.QDesktopServices.openUrl", return_value=True):
                self.save_all(3)
        self.assertEqual((self.requests(), self.opened), ([], []))

    def test_some_files_failing_is_said_in_the_same_box(self):
        box = self.save_all(2, [("x2.jpg", "cannot write")])
        self.assertIn("Saved 2 of 3", box["text"])
        self.assertIn("x2.jpg: cannot write", box["text"])
        self.assertIn("The folder is incomplete", box["text"])
        self.assertIn("whole folder", box["text"])

    def test_a_cancelled_save_is_said_in_the_same_box(self):
        box = self.save_all(1, cancel=True)
        self.assertIn("You cancelled", box["text"])
        self.assertIn("The folder is incomplete", box["text"])
        self.assertIn("Send to Training Captioner", box["buttons"])

    def test_a_complete_save_says_nothing_about_incomplete(self):
        box = self.save_all(3, reach_end=True)
        self.assertNotIn("incomplete", box["text"])
        self.assertNotIn("cancelled", box["text"])

    def test_a_network_folder_gets_a_plain_message_and_no_request(self):
        self.press = "Send to Training Captioner"
        self.save_all(3, out="\\\\nas\\photos\\out")
        self.assertEqual(self.requests(), [])
        self.assertEqual(len(self.warnings), 1)
        title, text = self.warnings[0][0], self.warnings[0][1]
        self.assertEqual(title, "Send to Training Captioner")
        self.assertIn("network", text)
        self.assertNotIn("Traceback", text)
        self.assertEqual(self.opened, [])

    def test_the_launcher_not_starting_is_said_plainly_and_leaves_no_request(self):
        def failing(link):
            raise OSError("no explorer")

        self.win._send_start = failing
        self.press = "Send to Training Captioner"
        self.save_all(3)
        self.assertEqual(self.requests(), [])
        self.assertEqual(len(self.warnings), 1)
        self.assertIn("launcher", self.warnings[0][1])
        self.assertNotIn("no explorer", self.warnings[0][1])

    def test_closing_during_the_save_shows_nothing_and_sends_nothing(self):
        self.press = "Send to Training Captioner"
        with mock.patch.object(FakeSaver, "start", lambda _: setattr(self.win, "_closing", True)):
            self.save_all(3)
        self.assertEqual((self.boxes, self.requests()), ([], []))


if __name__ == "__main__":
    unittest.main()
