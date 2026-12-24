"""The file the app remembers its list in (rulz/session.py): what is written comes back, what is damaged, newer or
unreadable is kept and never stops the app, and only one window has it. Every file is in a temporary folder."""
import json
import math
import os
import subprocess
import sys
import tempfile
import threading
import time
import unittest
from pathlib import Path
from unittest import mock

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from rulz import config, imageio, session
from rulz.handbox import HandBox
from rulz.remove import RemoveEdit
from rulz.session import Entry
from rulz.shadows import ShadowEdit, Stroke

APP = Path(__file__).resolve().parents[1]
ROOT = "C:\\" if sys.platform == "win32" else "/"


def _path(name):
    return os.path.join(ROOT, "pics", name)


def _entry(name="a.jpg", **more):
    return Entry(_path(name), session.plain_key(_path(name)), **more)


PAINTED = ShadowEdit((Stroke(((0.1, 0.2), (0.30000000000000004, 1.0)), 0.05),
                      Stroke(((0.0, 0.0),), 0.2, True)), 55, 5, True)
REMOVED = RemoveEdit((Stroke(((0.1, 0.9), (0.4, 0.95)), 0.02), Stroke(((0.2, 0.9),), 0.01, True)))


class _Folder(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.dir = Path(tmp.name)
        self.file = self.dir / session.FILE_NAME

    def write(self, entries, path=None):
        writer = session.Writer(path or self.file)
        writer.put(list(entries))
        self.assertTrue(writer.wait(20))
        self.assertFalse(writer.unsaved)

    def doc(self, *pictures, **more):
        return {"format": session.FORMAT, "app": "0.14.0", "pictures": list(pictures), **more}

    def load(self, doc):
        """Load what `doc` says (bytes, text or something for JSON)."""
        if not isinstance(doc, bytes):
            doc = (doc if isinstance(doc, str) else json.dumps(doc)).encode()
        self.file.write_bytes(doc)
        return session.load(self.file)

    def damaged_files(self):
        return sorted(self.dir.glob("session.damaged-*.json"))


class RoundTripTests(_Folder):
    def test_everything_comes_back_in_order(self):
        entries = [_entry("b.jpg", stamp=(123, 1700000000123456789), custom=(("color", 0), ("detail", 100)),
                          shadow=PAINTED, box=HandBox((1, 2, 30, 40), (50, 60)), remove=REMOVED),
                   _entry("a.png", box=HandBox((0, 2, 60, 40), (50, 60), "x")),
                   _entry("c.tif", stamp=(0, -5), custom=(("jpeg", 7),)), _entry("d.jpg", remove=REMOVED)]
        self.write(entries)
        got = session.load(self.file)
        self.assertEqual((got.status, got.entries, got.left_out, got.parts_lost, got.writable),
                         (session.LOADED, entries, 0, 0, True))
        self.assertEqual(self.damaged_files(), [])

    def test_the_file_is_as_agreed_with_empty_fields_left_out(self):
        self.write([_entry("a.jpg", stamp=(5, 6), custom=(("color", 40),), shadow=PAINTED),
                    _entry("b.jpg", shadow=ShadowEdit(), remove=RemoveEdit()), _entry("c.jpg", remove=REMOVED)])
        doc = json.loads(self.file.read_bytes())
        self.assertEqual((doc["format"], doc["app"]), (3, config.APP_VERSION))
        a, b, c = doc["pictures"]
        self.assertEqual(a, {"path": _path("a.jpg"), "key": session.plain_key(_path("a.jpg")), "stamp": [5, 6],
                             "custom": {"color": 40}, "shadow": PAINTED.to_dict()})
        self.assertEqual(set(b), {"path", "key"})
        self.assertEqual(c, {"path": _path("c.jpg"), "key": session.plain_key(_path("c.jpg")),
                             "remove": {"strokes": [{"p": [[0.1, 0.9], [0.4, 0.95]], "r": 0.02, "e": False},
                                                    {"p": [[0.2, 0.9]], "r": 0.01, "e": True}]}})

    def test_a_file_from_before_there_was_a_remove_brush(self):
        box = HandBox((1, 2, 30, 40), (50, 60))
        got = self.load({"format": 2, "app": "0.18.0", "pictures": [
            {"path": _path("a.jpg"), "key": "a", "shadow": PAINTED.to_dict(), "crop": box.to_dict()}]})
        self.assertEqual((got.status, got.parts_lost, got.writable), (session.LOADED, 0, True))
        self.assertEqual(got.entries, [Entry(_path("a.jpg"), "a", None, (), PAINTED, box)])

    def test_a_file_from_before_there_were_crop_boxes(self):
        got = self.load({"format": 1, "app": "0.16.0", "pictures": [
            {"path": _path("a.jpg"), "key": "a", "stamp": [5, 6], "custom": {"color": 40},
             "shadow": PAINTED.to_dict()}]})
        self.assertEqual((got.status, got.parts_lost, got.writable), (session.LOADED, 0, True))
        self.assertEqual(got.entries, [Entry(_path("a.jpg"), "a", (5, 6), (("color", 40),), PAINTED)])
        self.write(got.entries)
        self.assertEqual(json.loads(self.file.read_bytes())["format"], 3)  # an older app leaves it alone from now on

    def test_odd_paths_survive(self):
        names = ["ä ö 写真.jpg", "\U0001f600.png", "half \ud83d.jpg", "raw \udcff\udc80.jpg",
                 'quo"te\n.jpg', "x" * 300 + ".jpg"]
        self.write([_entry(n) for n in names])
        self.assertEqual([e.path for e in session.load(self.file).entries], [_path(n) for n in names])

    def test_an_empty_list_is_a_list(self):
        self.write([_entry()])
        self.write([])
        got = session.load(self.file)
        self.assertEqual((got.status, got.entries), (session.LOADED, []))

    def test_no_file_and_no_folder_is_nothing(self):
        for path in (self.file, self.dir / "no" / "such" / "session.json"):
            got = session.load(path)
            self.assertEqual((got.status, got.entries, got.writable), (session.NOTHING, [], True))
        self.assertEqual(list(self.dir.iterdir()), [])  # looking makes nothing

    def test_the_same_picture_twice_counts_once_and_is_no_damage(self):
        a = {"path": _path("a.jpg"), "key": "k", "custom": {"color": 1}}
        got = self.load(self.doc(a, {**a, "custom": {"color": 2}}))
        self.assertEqual([dict(e.custom) for e in got.entries], [{"color": 1}])
        self.assertEqual((got.left_out, got.parts_lost, self.damaged_files()), (0, 0, []))

    def test_a_relative_path_is_made_whole(self):
        self.assertTrue(os.path.isabs(session.full_path("a.jpg")))
        self.assertEqual(session.full_path(_path("a.jpg")), _path("a.jpg"))


class DamagedTests(_Folder):
    def assert_set_aside(self, data: bytes):
        for f in self.damaged_files():
            f.unlink()
        got = self.load(data)
        self.assertEqual((got.status, got.entries, got.writable), (session.DAMAGED, [], True), data[:60])
        self.assertFalse(self.file.exists())
        (kept,) = self.damaged_files()
        self.assertEqual((kept.name, kept.read_bytes()), (got.kept_as, data))
        self.assertRegex(kept.name, r"^session\.damaged-\d{8}-\d{6}\.json$")

    def test_what_is_no_list_is_kept_under_another_name(self):
        deep = b'{"format": 1, "pictures": ' + b"[" * 200000 + b"]" * 200000 + b"}"
        for data in (b"", b"\0" * 4096, b"{broken", b"\xff\xfe\x00a", b"null", b"[]", b"7", b'"x"', b"{}",
                     b'{"format": 1}', b'{"format": 1, "pictures": {}}', b'{"format": 1, "pictures": null}',
                     b'{"format": "1", "pictures": []}', b'{"format": true, "pictures": []}',
                     b'{"format": 0, "pictures": []}', b'{"format": NaN, "pictures": []}',
                     b'{"pictures": []}', deep, b'{"format": 1, "pictures": [' + b"9" * 10000 + b"]}"):
            with self.subTest(data=data[:40]):
                self.assert_set_aside(data)

    def test_cut_off_anywhere(self):
        self.write([_entry("a.jpg", stamp=(5, 6), custom=(("color", 40),), shadow=PAINTED), _entry("ü.jpg")])
        whole = self.file.read_bytes()
        for n in range(0, len(whole.rstrip())):
            with self.subTest(n=n):
                self.assert_set_aside(whole[:n])

    def test_a_damaged_file_never_replaces_another(self):
        with mock.patch.object(session.time, "strftime", return_value="20260101-120000"):
            names = [self.load(b"broken %d" % i).kept_as for i in range(3)]
        self.assertEqual(names, ["session.damaged-20260101-120000.json", "session.damaged-20260101-120000-2.json",
                                 "session.damaged-20260101-120000-3.json"])
        self.assertEqual([(self.dir / n).read_bytes() for n in names], [b"broken 0", b"broken 1", b"broken 2"])

    def test_when_it_cannot_be_renamed_nothing_may_be_written(self):
        with mock.patch.object(session.os, "rename", side_effect=PermissionError):
            got = self.load(b"broken")
        self.assertEqual((got.status, got.entries, got.writable, got.kept_as), (session.DAMAGED, [], False, ""))
        self.assertEqual(self.file.read_bytes(), b"broken")

    def test_a_newer_file_is_left_alone(self):
        for doc in (b'{"format": 4}', b'{"format": 99, "pictures": "elsewhere"}',
                    b'{"format": 1000000000000000000000}'):
            got = self.load(doc)
            self.assertEqual((got.status, got.entries, got.writable), (session.NEWER, [], False))
            self.assertEqual(self.file.read_bytes(), doc)
        self.assertEqual(self.damaged_files(), [])


class DamagedRemoveStrokes(_Folder):
    def test_they_are_left_out_and_counted(self):
        nan = float("nan")
        good = {"p": [[0.1, 0.2]], "r": 0.05, "e": False}
        for bad in (7, [], {"strokes": 5}, {"strokes": [5]}, {"strokes": [good, {"p": [], "r": 0.1}]},
                    {"strokes": [{"r": 0.1}]}, {"strokes": [{**good, "r": 0}]}, {"strokes": [{**good, "r": nan}]},
                    {"strokes": [{**good, "r": 0.6}]},  # as a shadow stroke it would do
                    {"strokes": [{**good, "r": "0.1"}]}, {"strokes": [{**good, "e": 1}]},
                    {"strokes": [{**good, "p": [[0.1]]}]}, {"strokes": [{**good, "p": [[0.1, 5]]}]},
                    {"strokes": [{**good, "p": [[nan, 0.1]]}]}):
            with self.subTest(bad=bad):
                got = self.load(self.doc({"path": _path("a.jpg"), "key": "a", "custom": {"color": 5},
                                          "shadow": PAINTED.to_dict(), "remove": bad}))
                self.assertEqual((got.status, got.parts_lost, got.left_out, got.writable),
                                 (session.LOADED, 1, 0, True))
                self.assertEqual(got.entries, [Entry(_path("a.jpg"), "a", None, (("color", 5),), PAINTED)])
                self.assertTrue(got.kept_as)
        got = self.load(self.doc({"path": _path("a.jpg"), "key": "a", "shadow": 7, "remove": {"strokes": [good]}}))
        self.assertEqual(got.parts_lost, 1)
        self.assertEqual(got.entries[0].remove, RemoveEdit.from_dict({"strokes": [good]}))


class PartlyDamagedTests(_Folder):
    GOOD = {"path": _path("good.jpg"), "key": "good", "stamp": [1, 2], "custom": {"color": 5},
            "shadow": PAINTED.to_dict()}

    def one(self, **change):
        """The good picture with some fields changed, written as text (Python writes NaN and Infinity)."""
        got = self.load(self.doc({**self.GOOD, **change}, {"path": _path("other.jpg"), "key": "other"}))
        self.assertEqual((got.status, got.writable), (session.LOADED, True))
        self.assertEqual(got.entries[-1].key, "other")
        return got

    def test_a_damaged_crop_box_goes_alone(self):
        good = {"box": [1, 2, 30, 40], "size": [50, 60]}
        got = self.one(crop=good)
        self.assertEqual((got.entries[0].box, got.parts_lost), (HandBox((1, 2, 30, 40), (50, 60)), 0))
        for bad in ({**good, "box": [1, 2, 99, 40]}, {"box": good["box"]}, [1, 2, 30, 40], 7, {**good, "whole": "y"}):
            got = self.one(crop=bad)
            self.assertEqual((got.entries[0].box, got.parts_lost, got.left_out), (None, 1, 0), bad)
            self.assertEqual((dict(got.entries[0].custom), got.entries[0].shadow), ({"color": 5}, PAINTED))

    def test_a_picture_that_cannot_be_told_is_left_out_and_the_file_copied_first(self):
        for bad in (None, 5, "x", [], {}, {"path": 5}, {"path": ""}, {"path": "a.jpg"}, {"path": _path("a\0.jpg")}):
            with self.subTest(bad=bad):
                for f in self.damaged_files():
                    f.unlink()
                got = self.load(self.doc(bad, self.GOOD))
                self.assertEqual((got.status, got.left_out, got.parts_lost), (session.LOADED, 1, 0))
                self.assertEqual([e.key for e in got.entries], ["good"])
                (kept,) = self.damaged_files()
                self.assertEqual(kept.name, got.kept_as)
                self.assertEqual(kept.read_bytes(), self.file.read_bytes())  # a copy: the file is still there

    def test_bad_own_values_go_and_the_good_ones_stay(self):
        for bad in (-1, 101, 5.0, "5", None, True, [], math.nan, math.inf, 10 ** 400):
            got = self.one(custom={"color": 7, "jpeg": bad})
            self.assertEqual((got.entries[0].custom, got.parts_lost), ((("color", 7),), 1), bad)
            self.assertEqual(got.entries[0].shadow, PAINTED)
        got = self.one(custom={"sparkle": 7})
        self.assertEqual((got.entries[0].custom, got.parts_lost), ((), 1))
        self.assertEqual(self.one(custom=[1]).parts_lost, 1)

    def test_bad_painted_areas_go_and_the_picture_stays(self):
        stroke = {"p": [[0.5, 0.5]], "r": 0.1, "e": False}
        bad = [5, [], "x", {"strokes": 5}, {"strokes": [5]}, {"strokes": [{}]}]
        bad += [{"strokes": [{**stroke, "p": p}]} for p in ([], 5, [5], [[1]], [[1, 2, 3]], [["a", 0]], [[True, 0]],
                [[None, 0]], [[math.nan, 0]], [[0, math.inf]], [[0, -math.inf]], [[0, 5]], [[10 ** 400, 0]])]
        bad += [{"strokes": [{**stroke, "r": v}]} for v in (0, -1, 50, math.nan, math.inf, "1", None, True, 10 ** 400)]
        bad += [{"strokes": [{**stroke, "e": "yes"}]}]
        bad += [{"strokes": [stroke], k: v} for k in ("strength", "blend")
                for v in (-1, 101, 5.5, "5", None, True, 10 ** 400)]
        bad += [{"strokes": [stroke], "spots": 1}]
        for shadow in bad:
            with self.subTest(shadow=str(shadow)[:80]):
                got = self.one(shadow=shadow)
                e = got.entries[0]
                self.assertEqual((e.shadow, e.custom, e.stamp, got.parts_lost), (None, (("color", 5),), (1, 2), 1))

    def test_points_a_little_outside_and_whole_numbers_are_fine(self):
        got = self.one(shadow={"strokes": [{"p": [[-0.2, 1], [1.1, 0]], "r": 1}]})
        self.assertEqual(got.parts_lost, 0)
        self.assertEqual(got.entries[0].shadow, ShadowEdit((Stroke(((-0.2, 1.0), (1.1, 0.0)), 1.0),)))

    def test_a_number_too_big_to_be_one(self):
        self.write([_entry()])
        for text in ("1e999", "-1e999", "NaN", "Infinity"):
            shadow = '{"strokes": [{"p": [[%s, 0]], "r": 0.1}]}' % text
            got = self.load('{"format": 1, "pictures": [{"path": %s, "shadow": %s}]}'
                            % (json.dumps(_path("a")), shadow))
            self.assertEqual((len(got.entries), got.parts_lost), (1, 1), text)

    def test_a_bad_stamp_is_no_stamp(self):
        for bad in (5, [1], [1, 2, 3], ["1", 2], [1.5, 2], [True, 2], [-1, 2], [1, 10 ** 30]):
            got = self.one(stamp=bad)
            self.assertEqual((got.entries[0].stamp, got.entries[0].custom, got.parts_lost),
                             (None, (("color", 5),), 1), bad)

    def test_a_missing_key_is_worked_out_from_the_path(self):
        for key in (None, 5, ""):
            got = self.one(key=key)
            self.assertEqual((got.entries[0].key, got.parts_lost), (session.plain_key(_path("good.jpg")), 0))

    def test_when_it_cannot_be_copied_the_good_ones_come_back_but_nothing_may_be_written(self):
        real = open

        def no_new_files(path, mode="r", *a, **k):
            if "x" in mode:
                raise OSError(28, "disk full")
            return real(path, mode, *a, **k)

        with mock.patch.object(session, "open", no_new_files, create=True):
            got = self.load(self.doc(5, self.GOOD))
        self.assertEqual((got.status, len(got.entries), got.left_out, got.writable), (session.LOADED, 1, 1, False))

    def test_half_a_copy_is_taken_away(self):
        with mock.patch.object(session.os, "fsync", side_effect=OSError(28, "disk full")):
            got = self.load(self.doc(5, self.GOOD))
        self.assertFalse(got.writable)
        self.assertEqual(self.damaged_files(), [])


class UnreadableTests(_Folder):
    def assert_untouched(self, got, data):
        self.assertEqual((got.status, got.entries, got.writable), (session.UNREADABLE, [], False))
        self.assertEqual((self.file.read_bytes(), self.damaged_files()), (data, []))

    def test_a_locked_file_is_left_alone(self):
        self.write([_entry()])
        data = self.file.read_bytes()
        for error in (PermissionError(13, "in use"), OSError(5, "input/output error"), MemoryError()):
            with mock.patch.object(session, "READ_WAIT", 0), \
                    mock.patch.object(session, "open", side_effect=error, create=True):
                got = session.load(self.file)
            self.assert_untouched(got, data)

    def test_one_that_is_locked_for_a_moment_is_read_after_all(self):
        self.write([_entry()])
        real, tries = open, []

        def busy(*a, **k):
            tries.append(1)
            if len(tries) < 3:
                raise PermissionError(13, "in use")
            return real(*a, **k)

        with mock.patch.object(session, "READ_WAIT", 0), mock.patch.object(session, "open", busy, create=True):
            self.assertEqual(session.load(self.file).status, session.LOADED)

    def test_too_little_memory_says_nothing_about_the_file(self):
        self.write([_entry()])
        data = self.file.read_bytes()
        with mock.patch.object(session.json, "loads", side_effect=MemoryError):
            self.assert_untouched(session.load(self.file), data)

    def test_a_huge_file_is_not_read(self):
        self.write([_entry()])
        data = self.file.read_bytes()
        with mock.patch.object(session, "MAX_BYTES", len(data) - 1):
            self.assert_untouched(session.load(self.file), data)
        with mock.patch.object(session, "MAX_BYTES", len(data)):
            self.assertEqual(session.load(self.file).status, session.LOADED)

    def test_a_folder_of_that_name(self):
        self.file.mkdir()
        with mock.patch.object(session, "READ_WAIT", 0):
            got = session.load(self.file)
        self.assertEqual((got.status, got.writable), (session.UNREADABLE, False))
        self.assertTrue(self.file.is_dir())


class WriterTests(_Folder):
    def test_the_newest_state_wins_and_none_lands_out_of_order(self):
        gate, landed, running = threading.Event(), [], []
        real = imageio.write_atomic

        def slow(path, data):
            running.append(1)
            self.assertEqual(len(running) - len(landed), 1)  # one at a time
            if not landed:
                gate.wait(20)
            real(path, data)
            landed.append(len(json.loads(data)["pictures"]))

        with mock.patch.object(session.imageio, "write_atomic", slow):
            writer = session.Writer(self.file)
            writer.put([_entry("0")])
            while not running:
                time.sleep(0.005)
            for n in range(2, 8):
                writer.put([_entry(str(i)) for i in range(n)])  # returns at once
            self.assertTrue(writer.unsaved)
            self.assertFalse(writer.wait(0.05))
            gate.set()
            self.assertTrue(writer.wait(20))
        self.assertEqual(landed, [1, 7])  # those in between were never written
        self.assertEqual(len(session.load(self.file).entries), 7)

    def test_a_failure_is_told_keeps_the_old_file_and_the_next_write_works(self):
        told = []
        writer = session.Writer(self.file, told.append)
        writer.put([_entry("a")])
        writer.wait(20)
        old = self.file.read_bytes()
        with mock.patch.object(session.imageio.os, "replace", side_effect=OSError(28, "disk full")):
            writer.put([_entry("b")])
            writer.wait(20)
        self.assertTrue(writer.unsaved)
        self.assertEqual(self.file.read_bytes(), old)
        self.assertEqual([p.name for p in self.dir.iterdir()], [session.FILE_NAME])  # no half file left
        writer.put([_entry("c")])
        writer.wait(20)
        self.assertFalse(writer.unsaved)
        self.assertEqual([type(e) for e in told], [type(None), OSError, type(None)])

    def test_painted_areas_are_made_into_text_once(self):
        writer = session.Writer(self.file)
        writer.text([_entry("a", shadow=PAINTED), _entry("b", shadow=PAINTED)])
        with mock.patch.object(ShadowEdit, "to_dict", side_effect=AssertionError):
            text = writer.text([_entry("a", shadow=PAINTED, custom=(("color", 3),))])
        self.assertEqual(json.loads(text)["pictures"][0]["custom"], {"color": 3})
        self.assertEqual(len(writer._painted), 1)  # b isn't held any more
        writer.text([])
        self.assertEqual(writer._painted, {})

    def test_the_two_brushes_are_kept_apart(self):
        writer = session.Writer(self.file)
        both = _entry("a", shadow=PAINTED, remove=REMOVED)
        first = writer.text([both])
        self.assertEqual(len(writer._painted), 2)
        with mock.patch.object(ShadowEdit, "to_dict", side_effect=AssertionError), \
                mock.patch.object(RemoveEdit, "to_dict", side_effect=AssertionError):
            self.assertEqual(writer.text([both]), first)
        doc = json.loads(writer.text([_entry("a", shadow=PAINTED, remove=RemoveEdit(REMOVED.strokes[:1]))]))
        self.assertEqual(doc["pictures"][0]["remove"], RemoveEdit(REMOVED.strokes[:1]).to_dict())
        self.assertEqual(doc["pictures"][0]["shadow"], PAINTED.to_dict())

    def test_what_a_killed_run_left_is_swept(self):
        left = self.dir / f".session.{'0' * 32}.part"
        left.write_bytes(b"half")
        os.utime(left, (1, 1))
        self.write([_entry()])
        self.assertFalse(left.exists())


class LockTests(_Folder):
    CHILD = ("import sys\nfrom pathlib import Path\nfrom rulz import session\n"
             "lock = session.Lock(Path(sys.argv[1]))\nlock.take()\nprint('held', flush=True)\nsys.stdin.read()\n")

    def child(self, lock):
        p = subprocess.Popen([sys.executable, "-c", self.CHILD, str(lock)], cwd=APP, stdin=subprocess.PIPE,
                             stdout=subprocess.PIPE, text=True, env={**os.environ, "PYTHONDONTWRITEBYTECODE": "1"})
        self.addCleanup(p.stdout.close)
        self.addCleanup(p.stdin.close)
        self.addCleanup(p.wait)
        self.addCleanup(p.kill)
        self.assertEqual(p.stdout.readline().strip(), "held")
        return p

    def test_between_processes_and_after_a_crash(self):
        lock = session.Lock(self.dir / session.LOCK_NAME)
        first = self.child(lock.path)
        self.assertTrue(lock.taken_elsewhere())
        with self.assertRaises(session.Taken):
            lock.take()
        first.kill()  # as in a crash: nothing is tidied up
        first.wait()
        self.assertFalse(lock.taken_elsewhere())
        lock.take()
        self.addCleanup(lock.release)

    def test_in_one_process(self):
        a, b = (session.Lock(self.dir / session.LOCK_NAME) for _ in range(2))
        a.take()
        self.assertTrue(b.taken_elsewhere())
        a.release()
        self.assertFalse(b.taken_elsewhere())
        self.assertFalse(b.taken_elsewhere())  # testing it doesn't keep it
        a.take()
        a.release()
        a.release()  # twice is fine

    def test_opening_waits_out_a_window_that_only_tests_the_lock(self):
        a, b = (session.Lock(self.dir / session.LOCK_NAME) for _ in range(2))
        a.take()
        threading.Timer(0.1, a.release).start()
        b.take()
        b.release()

    def test_no_folder_for_it(self):
        lock = session.Lock(self.dir / "none" / "session.lock")
        with self.assertRaises(OSError):
            lock.take()
        self.assertFalse(lock.taken_elsewhere())


class SwitchTests(unittest.TestCase):
    def test_off_while_an_agent_tests_unless_asked_for(self):
        for background, asked, on in ((None, None, True), ("1", None, False), ("1", "1", True), (None, "1", True),
                                      ("1", "0", False)):
            env = {k: v for k, v in (("RULZ_BACKGROUND", background), ("RULZ_SESSION", asked)) if v is not None}
            with mock.patch.dict(os.environ):
                os.environ.pop("RULZ_BACKGROUND", None)
                os.environ.pop("RULZ_SESSION", None)
                os.environ.update(env)
                self.assertIs(config.session_enabled(), on, env)


if __name__ == "__main__":
    unittest.main()
