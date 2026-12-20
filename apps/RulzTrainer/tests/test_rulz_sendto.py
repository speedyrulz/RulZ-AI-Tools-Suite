"""rulztrainer/rulz_sendto.py, the Send to module every app shares (docs/send-to-contract.md): the contract's own test cases
(tests/fixtures/send-to.json at the suite's root), sending, and receiving. Every folder here is a temporary one, and
explorer.exe is never started."""
import json
import os
import re
import sys
import tempfile
import threading
import time
import unittest
from pathlib import Path
from unittest import mock

os.environ["RULZ_SEND_DIR"] = ""  # Send to looks nowhere: never the real %APPDATA%\RulZ AI Tools Suite folder
os.environ["RULZ_EVENTS_DIR"] = ""

from rulztrainer import rulz_sendto as rs  # noqa: E402


class StartedExplorer(BaseException):  # not an Exception: send() would turn that into "could not open"
    pass


def _refuse(link):
    raise StartedExplorer(f"a test tried to start explorer.exe with {link}")


rs._start_explorer = _refuse


def _fixture() -> dict:
    for parent in Path(__file__).resolve().parents:
        found = parent / "tests" / "fixtures" / "send-to.json"
        if found.is_file():
            return json.loads(found.read_text(encoding="utf-8"))
    return {}  # a source install of this app alone has no suite repository around it


FIXTURE = _fixture()
for _key in ("paths", "loraNames", "requests"):
    FIXTURE.setdefault(_key, [])
GOOD = {"version": 1, "from": "image-organizer", "to": "image-preparer", "kind": "pictures", "paths": ["F:\\cats\\a.jpg"],
        "at": 1765780000000}


class Folder(unittest.TestCase):
    """A send folder as the launcher leaves it: the shortcut, the requests folder, and an inbox for the Preparer."""

    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.tmp = Path(self._tmp.name)
        self.root = self.tmp / "send"
        (self.root / "requests").mkdir(parents=True)
        (self.root / "inbox" / "image-preparer").mkdir(parents=True)
        (self.root / "launcher.lnk").write_bytes(b"shortcut")
        patcher = mock.patch.dict(os.environ, {"RULZ_SEND_DIR": str(self.root)})
        patcher.start()
        self.addCleanup(patcher.stop)
        os.environ.pop("RULZ_BACKGROUND", None)  # an agent's shell sets it; these tests check what a normal send writes

    def requests(self):
        return sorted((self.root / "requests").iterdir())

    def handover(self, data, *, at=None, receiver="image-preparer", sender="image-organizer", raw=None, token="0a1b2c3d"):
        at = int(time.time() * 1000) if at is None else at
        path = self.root / "inbox" / receiver / f"{at:013d}-{sender}-{token}.json"
        path.write_bytes(raw if raw is not None else json.dumps(data).encode("utf-8"))
        return path

    def good(self, paths, kind="pictures", **extra):
        return {**GOOD, "kind": kind, "paths": list(paths), **extra}


@unittest.skipUnless(FIXTURE["paths"], "tests/fixtures/send-to.json is in the suite repository only")
class ContractCases(unittest.TestCase):
    def test_path_rule(self):
        for case in FIXTURE["paths"]:
            with self.subTest(kind=case["kind"], why=case["why"]):
                self.assertIs(rs.valid_path(case["kind"], case["path"]), case["ok"])
                self.assertIs(rs.path_problem(case["kind"], case["path"]) is None, case["ok"])

    def test_lora_name_rule(self):
        for case in FIXTURE["loraNames"]:
            with self.subTest(name=case["name"][:30]):
                self.assertIs(rs.valid_lora_name(case["name"]), case["ok"])

    def test_request_rule(self):
        for case in FIXTURE["requests"]:
            with self.subTest(why=case["why"]):
                self.assertIs(rs.is_valid_request(case["data"]), case["ok"])
                if case["ok"]:
                    got = rs.parse_request(case["data"])
                    self.assertEqual((got.sender, got.to, list(got.paths)),
                                     (case["data"]["from"], case["data"]["to"], case["data"]["paths"]))
                else:
                    with self.assertRaises(rs.Refused):  # only Refused, whatever the data is
                        rs.parse_request(case["data"])

    def test_every_pair_in_the_table_is_accepted_and_nothing_else(self):
        pairs = {(s, r, k) for s, to in rs.PAIRS.items() for r, kinds in to.items() for k in kinds}
        self.assertEqual(pairs, {
            ("rulz-image-crawler", "image-preparer", "pictures"), ("image-organizer", "image-preparer", "pictures"),
            ("image-organizer", "image-preparer", "folder"), ("image-tournament", "image-preparer", "pictures"),
            ("image-preparer", "training-captioner", "folder"), ("training-captioner", "rulz-trainer", "folder"),
            ("rulz-trainer", "rulz-studio", "lora")})
        paths = {"folder": ["F:\\cats"], "pictures": ["F:\\cats\\a.jpg"], "lora": ["F:\\x.safetensors"]}
        for s in rs.NAMES:
            for r in rs.NAMES:
                for k in rs.KINDS:
                    data = {"version": 1, "from": s, "to": r, "kind": k, "paths": paths[k], "at": 1,
                            "lora": "x.safetensors"}
                    with self.subTest(pair=(s, r, k)):
                        self.assertIs(rs.is_valid_request(data), (s, r, k) in pairs)

    def test_more_than_20000_pictures_are_refused(self):
        ok = {"version": 1, "from": "rulz-image-crawler", "to": "image-preparer", "kind": "pictures", "at": 1}
        self.assertTrue(rs.is_valid_request({**ok, "paths": [f"F:\\c\\{i}.jpg" for i in range(20000)]}))
        self.assertFalse(rs.is_valid_request({**ok, "paths": [f"F:\\c\\{i}.jpg" for i in range(20001)]}))

    def test_booleans_and_floats_are_not_numbers(self):
        base = {"from": "rulz-image-crawler", "to": "image-preparer", "kind": "pictures", "paths": ["F:\\a.jpg"]}
        self.assertTrue(rs.is_valid_request({**base, "version": 1, "at": 5}))
        for bad in (True, 1.0, "1", None):
            with self.subTest(bad=bad):
                self.assertFalse(rs.is_valid_request({**base, "version": bad, "at": 5}))
                self.assertFalse(rs.is_valid_request({**base, "version": 1, "at": bad}))

    def test_the_text_of_a_path_is_all_that_is_looked_at(self):
        self.assertTrue(rs.valid_path("folder", "Q:\\no\\such\\folder"))
        self.assertFalse(rs.valid_path("folder", "Q:\\no\\such\\folder\\"))


class Where(Folder):
    def test_tests_have_no_send_folder_by_default(self):
        with mock.patch.dict(os.environ, {"RULZ_SEND_DIR": ""}):
            self.assertIsNone(rs.send_dir())
            self.assertIsNone(rs.launcher_link())
            self.assertFalse(rs.available())
            self.assertFalse(rs.can_receive())
            self.assertEqual(rs.poll("image-preparer"), [])

    def test_the_variable_names_the_folder_and_unset_means_the_windows_one(self):
        self.assertEqual(rs.send_dir(), self.root)
        env = {k: v for k, v in os.environ.items() if k != "RULZ_SEND_DIR"}
        env["APPDATA"] = str(self.tmp / "roaming")
        with mock.patch.dict(os.environ, env, clear=True):
            with mock.patch.object(sys, "platform", "win32"):
                self.assertEqual(rs.send_dir(), self.tmp / "roaming" / "RulZ AI Tools Suite" / "send")
            with mock.patch.object(sys, "platform", "linux"):
                self.assertIsNone(rs.send_dir())  # not Windows: quietly nothing
                self.assertFalse(rs.available())
                self.assertEqual(rs.poll("image-preparer"), [])
            del os.environ["APPDATA"]
            with mock.patch.object(sys, "platform", "win32"):
                self.assertIsNone(rs.send_dir())
        self.assertFalse((self.tmp / "roaming").exists())  # nothing was made

    def test_available_follows_the_shortcut(self):
        self.assertTrue(rs.available())
        (self.root / "launcher.lnk").unlink()
        self.assertFalse(rs.available())
        (self.root / "launcher.lnk").mkdir()  # a folder of that name is no shortcut
        self.assertFalse(rs.available())


class Sending(Folder):
    def test_send_writes_the_request_then_opens_the_shortcut(self):
        opened = []
        name = rs.send("rulz-image-crawler", "image-preparer", "pictures", ["F:\\cats\\a.jpg"],
                       start=lambda link: opened.append((link, [p.name for p in self.requests()])), now_ms=1765780000000)
        self.assertRegex(name, r"^1765780000000-rulz-image-crawler-[0-9a-f]{8}\.json$")
        self.assertEqual(opened, [(self.root / "launcher.lnk", [name])])  # whole, and there, when the shortcut opened
        raw = (self.root / "requests" / name).read_bytes()
        self.assertFalse(raw.startswith(b"\xef\xbb\xbf"))
        self.assertEqual(json.loads(raw.decode("utf-8")), {
            "version": 1, "from": "rulz-image-crawler", "to": "image-preparer", "kind": "pictures",
            "paths": ["F:\\cats\\a.jpg"], "at": 1765780000000})
        self.assertEqual([p.name for p in self.requests()], [name])  # no .tmp left

    def test_the_captioner_request_the_preparer_sends(self):
        rs.send("image-preparer", "training-captioner", "folder", [Path("F:/cats/out")], start=lambda link: None)
        (path,) = self.requests()
        data = json.loads(path.read_bytes().decode("utf-8"))
        self.assertEqual((data["from"], data["to"], data["kind"], data["paths"]),
                         ("image-preparer", "training-captioner", "folder", [str(Path("F:/cats/out"))]))

    def test_non_ascii_text_stays_readable_utf8_and_a_lora_name_goes_along(self):
        rs.send("rulz-trainer", "rulz-studio", "lora", ["F:\\out\\caf\u00e9\\x.safetensors"], lora="krea2/x.safetensors",
                start=lambda link: None)
        (path,) = self.requests()
        data = json.loads(path.read_bytes().decode("utf-8"))
        self.assertEqual((data["paths"], data["lora"]), (["F:\\out\\caf\u00e9\\x.safetensors"], "krea2/x.safetensors"))
        self.assertIn("caf\u00e9".encode("utf-8"), path.read_bytes())

    def test_a_start_that_fails_removes_the_request_and_says_so_plainly(self):
        def start(link):
            raise OSError(2, "explorer.exe is not there", "C:\\Windows\\explorer.exe")

        with self.assertRaises(rs.SendError) as e:
            rs.send("rulz-image-crawler", "image-preparer", "pictures", ["F:\\a.jpg"], start=start)
        self.assertEqual(self.requests(), [])
        text = str(e.exception)
        self.assertIn("launcher", text)
        for bad in ("Traceback", "explorer.exe", "\n"):
            self.assertNotIn(bad, text)

    def test_nothing_is_made_when_there_is_no_launcher(self):
        with mock.patch.dict(os.environ, {"RULZ_SEND_DIR": str(self.tmp / "none")}):
            calls = []
            with self.assertRaises(rs.SendError) as e:
                rs.send("rulz-image-crawler", "image-preparer", "pictures", ["F:\\a.jpg"], start=calls.append)
            self.assertIn("launcher", str(e.exception))
            self.assertEqual(calls, [])
            self.assertFalse((self.tmp / "none").exists())  # only the launcher makes the folders

    def test_a_shortcut_without_a_requests_folder_makes_none(self):
        (self.root / "requests").rmdir()
        with self.assertRaises(rs.SendError):
            rs.send("rulz-image-crawler", "image-preparer", "pictures", ["F:\\a.jpg"], start=lambda link: None)
        self.assertFalse((self.root / "requests").exists())

    def test_a_refused_request_writes_nothing_and_starts_nothing(self):
        calls = []
        for to, kind, paths in [
            ("image-preparer", "pictures", ["\\\\server\\share\\a.jpg"]),  # network
            ("image-preparer", "pictures", ["F:/cats/a.jpg"]),
            ("image-preparer", "folder", ["F:\\cats"]),  # not allowed from the Crawler
            ("rulz-trainer", "pictures", ["F:\\a.jpg"]),  # a pair that does not exist
            ("image-preparer", "pictures", []),
        ]:
            with self.subTest(to=to, kind=kind, paths=paths):
                with self.assertRaises(rs.SendError) as e:
                    rs.send("rulz-image-crawler", to, kind, paths, start=calls.append)
                self.assertNotIn("Traceback", str(e.exception))
        self.assertEqual((calls, self.requests()), ([], []))

    def test_a_network_folder_and_a_whole_drive_are_refused_in_plain_words(self):
        for folder, word in (("\\\\nas\\photos\\done", "network"), ("F:\\", "whole drive")):
            with self.subTest(folder=folder):
                with self.assertRaises(rs.SendError) as e:
                    rs.send("image-preparer", "training-captioner", "folder", [folder], start=lambda link: None)
                self.assertIn(word, str(e.exception))

    def test_a_list_over_8_mb_is_refused_before_anything_is_written(self):
        calls = []
        paths = [f"F:\\{'d' * 500}\\{i:05d}{'f' * 480}.jpg" for i in range(20000)]
        self.assertLessEqual(max(map(len, paths)), 1024)
        with self.assertRaises(rs.SendError) as e:
            rs.send("rulz-image-crawler", "image-preparer", "pictures", paths, start=calls.append)
        self.assertIn("too long", str(e.exception))
        self.assertEqual((calls, self.requests()), ([], []))

    def test_two_sends_leave_two_files_with_different_names(self):
        a = rs.send("rulz-image-crawler", "image-preparer", "pictures", ["F:\\a.jpg"], start=lambda l: None, now_ms=1765780000000)
        b = rs.send("rulz-image-crawler", "image-preparer", "pictures", ["F:\\a.jpg"], start=lambda l: None, now_ms=1765780000000)
        self.assertNotEqual(a, b)
        self.assertEqual(len(self.requests()), 2)

    def test_the_real_starter_is_replaced_in_tests(self):
        """send() without a `start` would open explorer.exe: here that stops the test instead."""
        with self.assertRaises(BaseException) as e:
            rs.send("rulz-image-crawler", "image-preparer", "pictures", ["F:\\a.jpg"])
        self.assertNotIsInstance(e.exception, Exception)
        self.assertIn("explorer.exe", str(e.exception))


class Background(Folder):
    """RULZ_BACKGROUND (a coding agent is testing the sender): the request says so, and so does what the receiver gets."""

    def test_background_mode_values(self):
        for value in ("1", "true", " Yes ", "ON"):
            self.assertIs(rs.background_mode({"RULZ_BACKGROUND": value}), True, value)
        for value in ("", "0", "false", "off", "2"):
            self.assertIs(rs.background_mode({"RULZ_BACKGROUND": value}), False, value)
        self.assertIs(rs.background_mode({}), False)

    def test_a_send_says_so_only_in_background_mode(self):
        rs.send("image-preparer", "training-captioner", "folder", ["F:\\cats\\out"], start=lambda link: None)
        with mock.patch.dict(os.environ, {"RULZ_BACKGROUND": "1"}):
            rs.send("image-preparer", "training-captioner", "folder", ["F:\\cats\\out"], start=lambda link: None)
        sent = [json.loads(p.read_bytes().decode("utf-8")) for p in self.requests()]
        self.assertEqual(sorted(str(d.get("background")) for d in sent), ["None", "True"])

    def test_it_counts_only_when_it_is_exactly_true(self):
        self.assertIs(rs.parse_request({**GOOD, "background": True}).background, True)
        for value in (None, False, "true", 1):
            self.assertIs(rs.parse_request({**GOOD, "background": value}).background, False, value)
        self.assertIs(rs.parse_request(GOOD).background, False)

    def test_poll_hands_it_on(self):
        pic = self.tmp / "a.jpg"
        pic.write_bytes(b"x")
        self.handover(self.good([str(pic)], background=True), token="0a1b2c3d")
        self.handover(self.good([str(pic)]), token="0a1b2c3e")
        got = rs.poll("image-preparer")
        self.assertEqual([a.request.background for a in got], [True, False])


class Receiving(Folder):
    def test_poll_takes_reads_and_deletes_the_file(self):
        pic = self.tmp / "a.jpg"
        pic.write_bytes(b"x")
        file = self.handover(self.good([str(pic)]))
        got = rs.poll("image-preparer")
        self.assertEqual(len(got), 1)
        self.assertEqual((got[0].problem, got[0].missing, got[0].sender), (None, 0, "image-organizer"))
        self.assertEqual((got[0].request.paths, got[0].request.kind), ((str(pic),), "pictures"))
        self.assertEqual(rs.display_name(got[0].sender), "RulZ Image Organizer")
        self.assertFalse(file.exists())
        self.assertEqual(list(file.parent.iterdir()), [])  # no .taken left either
        self.assertEqual(rs.poll("image-preparer"), [])

    def test_poll_checks_again_and_counts_what_is_gone(self):
        here = self.tmp / "a.jpg"
        here.write_bytes(b"x")
        self.handover(self.good([str(here), str(self.tmp / "gone.jpg")]))
        (got,) = rs.poll("image-preparer")
        self.assertEqual((got.request.paths, got.missing), ((str(here),), 1))

    def test_poll_reports_what_cannot_be_used_in_plain_words(self):
        pic = self.tmp / "a.jpg"
        pic.write_bytes(b"x")
        cases = [
            self.handover(None, raw=b"{not json", token="00000001"),
            self.handover(None, raw=b"\xff\xfe\x00", token="00000002"),
            self.handover({**self.good([str(pic)]), "version": 2}, token="00000003"),
            self.handover(self.good(["\\\\server\\share\\a.jpg"]), token="00000004"),  # fails the path rule
            self.handover(self.good([str(self.tmp / "gone.jpg")]), token="00000005"),  # nothing is there any more
            self.handover({**self.good([str(pic)]), "to": "training-captioner", "from": "image-preparer", "kind": "folder"},
                          token="00000006"),
            self.handover(None, raw=b"x" * (8 * 1024 * 1024 + 1), token="00000007"),
        ]
        got = rs.poll("image-preparer")
        self.assertEqual(len(got), len(cases))
        for g in got:
            self.assertIsNone(g.request)
            self.assertTrue(g.problem)
            self.assertIn("RulZ Image Organizer", g.problem)
            self.assertNotIn("Traceback", g.problem)
            self.assertNotIn("\n", g.problem)
        self.assertEqual([p for p in cases if p.exists()], [])  # every file was taken and deleted: it counts as arrived

    def test_poll_leaves_a_file_another_copy_took_first(self):
        pic = self.tmp / "a.jpg"
        pic.write_bytes(b"x")
        file = self.handover(self.good([str(pic)]))
        with mock.patch.object(rs.os, "replace", side_effect=FileNotFoundError("taken")):
            self.assertEqual(rs.poll("image-preparer"), [])
        self.assertEqual(list(file.parent.iterdir()), [file])  # not ours: nothing shown, nothing deleted or left behind

    def test_of_several_looks_at_once_one_takes_the_file(self):
        # On Windows several renames of one file that start together can all succeed: the name is claimed first.
        pic = self.tmp / "a.jpg"
        pic.write_bytes(b"x")
        for _ in range(40):
            file = self.handover(self.good([str(pic)]))
            barrier, got = threading.Barrier(4), []

            def look():
                barrier.wait()
                got.extend(rs.poll("image-preparer"))

            threads = [threading.Thread(target=look) for _ in range(4)]
            for t in threads:
                t.start()
            for t in threads:
                t.join()
            self.assertEqual([(a.problem, a.request is not None) for a in got], [(None, True)])
            self.assertEqual(list(file.parent.iterdir()), [])

    def test_a_file_being_read_by_another_copy_is_left_alone(self):
        pic = self.tmp / "a.jpg"
        pic.write_bytes(b"x")
        file = self.handover(self.good([str(pic)]))
        taken = Path(str(file) + ".taken")
        file.rename(taken)
        self.assertEqual(rs.poll("image-preparer"), [])
        self.assertTrue(taken.exists())

    def test_poll_deletes_old_files_unread_and_ignores_others(self):
        now = int(time.time() * 1000)
        pic = self.tmp / "a.jpg"
        pic.write_bytes(b"x")
        old = self.handover(self.good([str(pic)]), at=now - 11 * 60 * 1000)
        left = self.handover(self.good([str(pic)]), at=now - 12 * 60 * 1000, token="0a1b2c3e")
        left = left.rename(str(left) + ".taken")
        tmp_file = self.root / "inbox" / "image-preparer" / f"{now:013d}-image-organizer-0a1b2c3f.json.tmp"
        tmp_file.write_bytes(b"{")
        stranger = self.root / "inbox" / "image-preparer" / "notes.txt"
        stranger.write_text("mine")
        self.assertEqual(rs.poll("image-preparer"), [])
        self.assertFalse(old.exists() or left.exists())
        self.assertTrue(tmp_file.exists() and stranger.exists())

    def test_poll_takes_the_oldest_first_and_each_app_reads_only_its_own_inbox(self):
        now = int(time.time() * 1000)
        a, b = self.tmp / "a.jpg", self.tmp / "b.jpg"
        a.write_bytes(b"x")
        b.write_bytes(b"x")
        (self.root / "inbox" / "training-captioner").mkdir()
        self.handover(self.good([str(b)]), at=now - 1000, token="00000002")
        self.handover(self.good([str(a)]), at=now - 2000, token="00000001")
        other = self.handover(self.good([str(a)]), receiver="training-captioner")
        self.assertEqual([g.request.paths for g in rs.poll("image-preparer")], [(str(a),), (str(b),)])
        self.assertTrue(other.exists())

    def test_a_folder_hand_over_needs_the_folder(self):
        folder = self.tmp / "set"
        folder.mkdir()
        self.handover(self.good([str(folder)], kind="folder"))
        (got,) = rs.poll("image-preparer")
        self.assertEqual((got.request.kind, got.request.paths), ("folder", (str(folder),)))

    def test_poll_never_raises(self):
        self.assertEqual((rs.poll("../../x"), rs.poll(""), rs.poll(None)), ([], [], []))  # not an app id
        with mock.patch.object(rs.os, "listdir", side_effect=PermissionError("denied")):
            self.assertEqual(rs.poll("image-preparer"), [])

    def test_poll_without_an_inbox_makes_none(self):
        (self.root / "inbox" / "image-preparer").rmdir()
        self.assertEqual(rs.poll("image-preparer"), [])
        self.assertFalse((self.root / "inbox" / "image-preparer").exists())


if __name__ == "__main__":
    unittest.main()
