"""Tests for rental_check.py. No network, no GPU: a fake vast.ai on 127.0.0.1 (tests/rental/fake_vast.py), a few seconds.

Run: ``C:\\ai\\ComfyUI\\venv\\Scripts\\python.exe engine/win/test_rental_check.py`` in the app's folder.
"""
from __future__ import annotations

import contextlib
import io
import json
import os
import subprocess
import sys
import tempfile
import unittest
import unittest.mock
from pathlib import Path

WIN_DIR = Path(__file__).resolve().parent
ENGINE_DIR = WIN_DIR.parent
RENTAL_TESTS = ENGINE_DIR.parent / "tests" / "rental"
SCRIPT = WIN_DIR / "rental_check.py"
for folder in (RENTAL_TESTS, ENGINE_DIR, WIN_DIR):
    sys.path.insert(0, str(folder))
import rental_check  # noqa: E402
import requests  # noqa: E402
from fake_vast import ACCOUNT, KEY, FakeVast  # noqa: E402
from mqo.remote import reaper  # noqa: E402

MINE, OTHER, STRANGER = "mqo-rmm-job1-0a1b2c3d", "mqo-rmm-job2-11112222", "mqo-rmm-elsewhere-ffff0000"


class Base(unittest.TestCase):
    def setUp(self):
        self.server = FakeVast()
        self.addCleanup(self.server.close)
        self.dir = Path(tempfile.mkdtemp(prefix="rulz-rental-check-"))
        self.waits = []

    def http(self, method, url, **kwargs):
        """To the fake server only."""
        self.assertTrue(url.startswith(reaper.BASE), url)
        self.assertTrue(kwargs.get("timeout"))
        with requests.Session() as session:
            session.trust_env = False
            return session.request(method, f"http://127.0.0.1:{self.server.port}/api/v0/" + url[len(reaper.BASE):], **kwargs)

    def client(self, http=None, key=KEY):
        return rental_check.Client(key, http=http or self.http, sleep=self.waits.append)

    def check(self, *known, http=None, key=KEY):
        entries = [{"id": "a", "label": MINE, "instances": list(known)}, {"id": "b", "label": OTHER, "instances": []}]
        return rental_check.check(entries, "mqo-rmm-", self.client(http, key))


class Rentals(Base):
    def test_a_whole_list(self):
        self.server.add(10, MINE)
        self.server.add(11, MINE, "loading")
        self.server.add(12, MINE, "destroying")
        self.server.add(13, None)
        self.server.add(14, "training")
        self.server.add(15, STRANGER, None)
        self.server.add(16, MINE + "x")
        self.server.add(17, MINE.upper())
        self.server.add(18, STRANGER, "destroyed")
        got = self.check(10, 12, 99)
        self.assertEqual(got, {
            "account": ACCOUNT, "complete": True, "error": None,
            "entries": [
                {"id": "a", "listed": [{"id": 10, "status": "running", "dph": 0.7}, {"id": 11, "status": "loading", "dph": 0.7}],
                 "known": [{"id": 10, "state": "alive"}, {"id": 12, "state": "gone"}, {"id": 99, "state": "gone"}]},
                {"id": "b", "listed": [], "known": []}],
            "strangers": [{"id": 15, "status": None, "dph": 0.7, "label": STRANGER},
                          {"id": 16, "status": "running", "dph": 0.7, "label": MINE + "x"}]})

    def test_an_empty_list_is_whole(self):
        got = self.check(5)
        self.assertEqual((got["complete"], got["error"], got["entries"][0]["known"]), (True, None, [{"id": 5, "state": "gone"}]))

    def test_errors_of_the_list(self):
        for status, tries, text in ((401, 1, "did not accept"), (403, 1, "did not accept"), (404, 1, "404"), (429, 3, "too many"),
                                    (500, 3, "500"), (502, 3, "502"), (204, 1, "204"), (206, 1, "206")):
            with self.subTest(status):
                self.server.requests.clear()
                self.server.answers = {"list": (status, {"instances": []})}
                got = self.check()
                self.assertFalse(got["complete"])
                self.assertIn(text, got["error"])
                self.assertEqual(len(self.server.seen("GET", "instances/")), tries)

    def test_answers_that_are_no_whole_list(self):
        one = {"id": 10, "label": MINE, "actual_status": "running"}
        for name, body in {
            "html": b"<html>maintenance</html>", "empty": b"", "cut": b'{"instances": [', "null": None, "a list": [one], "text": "x",
            "no instances": {}, "instances null": {"instances": None}, "instances text": {"instances": "none"}, "an empty object": {"instances": {}},
            "an error with 200": {"success": False, "instances": []}, "an error text": {"error": "x", "instances": []},
            "an id missing": {"instances": [{"label": None}]}, "an id of zero": {"instances": [{"id": 0, "label": None}]},
            "an id true": {"instances": [{"id": True, "label": None}]}, "no object": {"instances": [7]},
            "no label field": {"instances": [{"id": 10}]}, "a label that is a number": {"instances": [{"id": 10, "label": 5}]},
            "a count that says more": {"instances_found": 1, "instances": []}, "total": {"total": 3, "instances": [one]},
            "a count hidden by a double": {"instances_found": 2, "instances": [one, one]},
            "a count that is no number": {"instances_found": "many", "instances": []},
            "another page": {"next_token": "abc", "instances": []}, "has more": {"has_more": True, "instances": []},
            "two labels for one id": {"instances": [one, {**one, "label": "x"}]},
        }.items():
            with self.subTest(name):
                self.server.answers = {"list": (200, body if isinstance(body, bytes) else json.dumps(body).encode())}
                got = self.check()
                self.assertIs(got["complete"], False)
                self.assertTrue(got["error"])

    def test_what_an_incomplete_list_has_is_still_reported(self):
        machines = [{"id": 10, "label": MINE, "actual_status": "running", "dph_total": 0.4}, {"id": 11, "label": STRANGER}]
        for body in ({"instances_found": 5, "instances": machines}, {"next_token": "x", "instances": machines}, {"instances": machines + [None]}):
            self.server.answers = {"list": (200, body)}
            got = self.check()
            self.assertFalse(got["complete"])
            self.assertEqual(got["entries"][0]["listed"], [{"id": 10, "status": "running", "dph": 0.4}])
            self.assertEqual([s["id"] for s in got["strangers"]], [11])
        self.server.answers = {"list": (200, {"instances": machines[0]})}   # one machine, not in a list
        got = self.check(10)
        self.assertEqual((got["complete"], got["entries"][0]["known"]), (False, [{"id": 10, "state": "alive"}]))

    def test_harmless_oddities(self):
        one = {"id": 10, "label": MINE, "actual_status": None, "dph_total": "free"}
        self.server.answers = {"list": (200, {"instances_found": 1, "next_token": None, "success": True, "instances": [one, one]})}
        got = self.check()
        self.assertEqual((got["complete"], got["entries"][0]["listed"]), (True, [{"id": 10, "status": None, "dph": None}]))

    def test_known_ids(self):
        self.server.add(10, MINE)
        self.server.answers = {"list": (200, {"instances": []})}   # the list does not have it, the machine itself answers
        self.assertEqual(self.check(10)["entries"][0]["known"], [{"id": 10, "state": "alive"}])
        for state, answers in {
            "gone": [(404, b""), (404, {"error": "x"}), (200, {"instances": None}), (200, {"instances": []}),
                     (200, {"instances": {"id": 10, "actual_status": "destroying"}})],
            "unknown": [(401, {}), (403, {}), (429, {}), (500, b""), (503, b"<html>"), (200, b"<html>"), (200, b""), (200, {}), (200, []),
                        (200, {"instances": {"id": 11, "actual_status": "running"}}),
                        (200, {"instances": {"id": 11, "actual_status": "destroyed"}}), (200, {"instances": {"actual_status": "destroying"}})],
            "alive": [(200, {"instances": {"id": 10}}), (200, {"instances": [{"id": 10, "actual_status": "exited"}]})],
        }.items():
            for answer in answers:
                with self.subTest(state=state, answer=answer):
                    self.server.answers["machine"] = answer
                    self.assertEqual(self.check(10)["entries"][0]["known"], [{"id": 10, "state": state}])
        # In the list and alive there: a 404 for the machine alone does not make it gone.
        self.server.answers = {"machine": (404, b"")}
        self.assertEqual(self.check(10)["entries"][0]["known"], [{"id": 10, "state": "alive"}])

    def test_account(self):
        for answer in ((401, {}), (500, b""), (200, b"<html>"), (200, {}), (200, {"id": None}), (200, {"id": True}), (200, {"id": "x"}), (200, [1])):
            with self.subTest(answer):
                self.server.answers = {"account": answer}
                got = self.check()
                self.assertEqual((got["account"], got["complete"]), (None, True))
                self.assertIn("which account", got["error"])

    def test_no_connection_and_timeouts(self):
        calls = []

        def http(method, url, **kwargs):
            calls.append(url)
            raise requests.ReadTimeout(f"with the key {KEY} in it")
        got = self.check(10, http=http)
        self.assertEqual((got["account"], got["complete"], got["error"]), (None, False, "vast.ai could not be reached"))
        self.assertEqual(got["entries"][0]["known"], [{"id": 10, "state": "unknown"}])
        self.assertEqual(len(calls), 9)

    def test_one_failure_is_tried_again(self):
        self.server.add(10, MINE)
        self.server.list_failures = 2
        got = self.check()
        self.assertEqual((got["complete"], len(got["entries"][0]["listed"]), self.waits), (True, 1, [2.0, 4.0]))

    def test_the_time_budget(self):
        now = [0.0]

        def http(*args, **kwargs):
            now[0] += 30
            raise requests.ReadTimeout()
        client = rental_check.Client(KEY, http=http, sleep=lambda s: None, clock=lambda: now[0])
        got = rental_check.check([{"id": "a", "label": MINE, "instances": list(range(1, 50))}], "mqo-rmm-", client)
        self.assertLessEqual(now[0], 90)
        self.assertFalse(got["complete"])
        self.assertEqual({k["state"] for k in got["entries"][0]["known"]}, {"unknown"})


class Destroy(Base):
    def destroy(self, number, label=MINE, http=None):
        with contextlib.redirect_stderr(io.StringIO()):
            return rental_check.destroy(number, label, self.client(http), destroy_with_retry=lambda *a, **k: reaper.destroy_with_retry(
                *a, http=http or self.http, sleep=self.waits.append, **k))

    def test_the_right_machine(self):
        self.server.add(10, MINE)
        self.server.add(11, OTHER)
        self.server.delete_failures = 2
        self.assertEqual(self.destroy(10), {"ok": True, "error": None})
        self.assertEqual(set(self.server.machines), {11})

    def test_refused(self):
        self.server.add(10, MINE)
        self.server.add(11, None)
        self.server.add(12, "training")
        for number, label in ((10, OTHER), (10, MINE + "x"), (10, MINE.upper()), (11, MINE), (12, "training"), (12, MINE), (13, MINE), (10, ""), (10, MINE + "\n")):
            with self.subTest(number=number, label=label):
                got = self.destroy(number, label)
                self.assertFalse(got["ok"])
                self.assertIn("nothing was destroyed", got["error"])
        self.assertEqual(self.server.seen("DELETE", ".*"), [])

    def test_a_machine_that_cannot_be_read_is_not_destroyed(self):
        self.server.add(10, MINE)
        for answer in ((401, {}), (500, b""), (200, b"<html>"), (200, {}), (200, {"instances": {"id": 11, "label": MINE}}),
                       (200, {"instances": {"label": MINE}})):
            with self.subTest(answer):
                self.server.answers = {"machine": answer}
                self.assertFalse(self.destroy(10)["ok"])
        self.assertEqual(self.server.seen("DELETE", ".*"), [])

    def test_not_confirmed(self):
        self.server.add(10, MINE)
        self.server.delete_failures = 10 ** 9
        got = self.destroy(10)
        self.assertFalse(got["ok"])
        self.assertIn("vastai destroy instance 10", got["error"])


class Script(Base):
    """As the app runs it: a process of its own, sent to the fake server by tests/rental/site."""

    def run_script(self, *args, **env):
        full = {k: v for k, v in os.environ.items() if k not in ("VAST_API_KEY", "HF_TOKEN", "CIVITAI_TOKEN")}
        full.update(VAST_API_KEY=KEY, PYTHONPATH=os.pathsep.join([str(RENTAL_TESTS / "site"), str(ENGINE_DIR)]), CUDA_VISIBLE_DEVICES="-1",
                    USERPROFILE=str(self.dir), RENTAL_TEST_PORT=str(self.server.port), RENTAL_TEST_DIR=str(self.dir), RENTAL_TEST_SLEEP="0.05")
        full.update(env)
        done = subprocess.run([sys.executable, str(SCRIPT), *map(str, args)], env=full, capture_output=True, text=True, encoding="utf-8",
                              timeout=60, stdin=subprocess.DEVNULL, creationflags=0x08000000)
        for text in (KEY, "bad key", "Traceback", "example.test", "<html>"):
            self.assertNotIn(text, done.stdout + done.stderr)
        return done

    def request(self, value):
        path = self.dir / "request.json"
        path.write_text(value if isinstance(value, str) else json.dumps(value), encoding="utf-8")
        return path

    def last(self, done, mark):
        self.assertEqual(done.returncode, 0, done.stderr)
        line = done.stdout.splitlines()[-1]
        self.assertTrue(line.startswith(mark + " "), line)
        return json.loads(line[len(mark):])

    GOOD = {"entries": [{"id": "a", "label": MINE, "instances": [10, 77]}], "namespace": "mqo-rmm-"}

    def test_request_and_destroy(self):
        self.server.add(10, MINE)
        self.server.add(11, STRANGER)
        got = self.last(self.run_script("--request", self.request(self.GOOD)), "RULZ_RENTALS")
        self.assertEqual((got["account"], got["complete"]), (ACCOUNT, True))
        self.assertEqual(got["entries"][0]["known"], [{"id": 10, "state": "alive"}, {"id": 77, "state": "gone"}])
        self.server.delete_failures = 1
        self.assertEqual(self.last(self.run_script("--destroy", 10, "--label", MINE), "RULZ_DESTROY"), {"ok": True, "error": None})
        self.assertEqual(set(self.server.machines), {11})

    def test_keys(self):
        path = self.request(self.GOOD)
        for key, text in (("", "no vast.ai API key"), ("bad key\nwith a line", "could not be reached"), ("bad key \u2603", "could not be reached"),
                          ("bad key", "did not accept")):
            with self.subTest(key):
                got = self.last(self.run_script("--request", path, VAST_API_KEY=key), "RULZ_RENTALS")
                self.assertEqual((got["account"], got["complete"]), (None, False))
                self.assertIn(text, got["error"])
                self.assertEqual([k["state"] for k in got["entries"][0]["known"]], ["unknown", "unknown"])
                self.assertFalse(self.last(self.run_script("--destroy", 10, "--label", MINE, VAST_API_KEY=key), "RULZ_DESTROY")["ok"])

    def test_the_users_own_key_files_are_never_read(self):
        (self.dir / ".vast_api_key").write_text(KEY, encoding="utf-8")
        got = self.last(self.run_script("--request", self.request(self.GOOD), VAST_API_KEY=""), "RULZ_RENTALS")
        self.assertIn("no vast.ai API key", got["error"])

    def test_bad_requests(self):
        entry = self.GOOD["entries"][0]
        for value in ("not json", [], {}, {"entries": []}, {**self.GOOD, "namespace": ""}, {**self.GOOD, "namespace": "x"},
                      {**self.GOOD, "entries": [{**entry, "label": "training"}]}, {**self.GOOD, "entries": [{**entry, "instances": ["x"]}]},
                      {**self.GOOD, "entries": [{**entry, "instances": 5}]}, {**self.GOOD, "entries": [7]}):
            with self.subTest(value):
                out = io.StringIO()
                with contextlib.redirect_stdout(out), unittest.mock.patch.dict(os.environ, VAST_API_KEY=KEY):
                    self.assertEqual(rental_check.main(["--request", str(self.request(value))]), 0)
                got = json.loads(out.getvalue()[len("RULZ_RENTALS"):])
                self.assertEqual((got["complete"], got["entries"]), (False, []))
                self.assertIn("request file", got["error"])
        self.assertEqual(self.server.requests, [])

    def test_command_line(self):
        for args in ([], ["--request"], ["--destroy", "10"], ["--destroy", "x", "--label", MINE], ["--destroy", "0", "--label", MINE]):
            with contextlib.redirect_stderr(io.StringIO()):
                self.assertEqual(rental_check.main(args), 2)

    def test_without_the_engine(self):
        done = self.run_script("--request", self.request(self.GOOD), PYTHONPATH=str(RENTAL_TESTS / "site"))
        got = self.last(done, "RULZ_RENTALS")
        self.assertEqual((got["complete"], got["error"]), (False, "The check failed (ModuleNotFoundError)"))


if __name__ == "__main__":
    unittest.main()
