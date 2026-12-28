"""Speed audit of 2026-12-28, the app: logs of ended jobs are not read at every poll, and a build keeps the model's
checksum. Standard library only, no jobs are started."""

import json
import os
import tempfile
import time
import unittest
from pathlib import Path
from unittest import mock

from mqo.app import jobs, server

LOG = ("Offer 99: RTX 5090, $0.412/hour; estimate 1.50 hours, $0.62 (limit $3.00), machine 5\n"
       "Vast instance 1234 created (mqo-flux-1a2b3c4d)\nInstance rate $0.450/hour (used for the spend cap)\n"
       "[mqo] measured 7/120 layers\n")


class PollTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.data = Path(self.tmp.name)
        now = time.time()
        for i in range(3):
            d = self.data / "jobs" / f"job{i}"
            d.mkdir(parents=True)
            (d / "log.txt").write_text(LOG, encoding="utf-8", newline="\n")
            (d / "job.json").write_text(json.dumps(
                {"id": f"job{i}", "name": "n", "command": "run", "args": ["job.json"], "job_file": None, "run_dir": None,
                 "target": "local", "heavy": True, "dry_run": False, "status": "succeeded", "created": now + i,
                 "started": now, "ended": now + 5, "exit_code": 0, "pid": None, "display": "mqo run"}), encoding="utf-8")
        self.m = jobs.JobManager(self.data)
        self.addCleanup(self.m.close)
        self.assertEqual(len(self.m.jobs), 3)

    def count(self):
        """The logs parsed by one question of the page, and its answer."""
        with mock.patch.object(jobs, "parse_log", side_effect=jobs.parse_log) as parsed:
            out = self.m.list()
        return parsed.call_count, out

    def test_the_log_of_an_ended_job_is_read_once(self):
        first, out = self.count()
        self.assertEqual(first, 3)
        self.assertEqual(out[0]["progress"]["step"], 7)
        again, same = self.count()
        self.assertEqual(again, 0)
        self.assertEqual([r["progress"] for r in same], [r["progress"] for r in out])
        self.m.detail("job1", -1)
        self.assertEqual(self.count()[0], 0)

    def test_a_log_that_changed_is_read_again(self):
        self.count()
        with open(self.data / "jobs" / "job1" / "log.txt", "a", encoding="utf-8", newline="\n") as f:
            f.write("mqo: error: boom\n")
        parsed, out = self.count()
        self.assertEqual(parsed, 1)
        self.assertEqual({r["id"]: r["progress"].get("error") for r in out},
                         {"job0": None, "job1": "mqo: error: boom", "job2": None})

    def test_a_running_job_is_read_every_time(self):
        self.count()
        self.m.jobs["job1"]["status"] = "running"
        self.assertEqual([self.count()[0], self.count()[0]], [1, 1])
        self.m.jobs["job1"]["status"] = "succeeded"

    def test_what_a_caller_does_with_an_answer_stays_out_of_the_next_one(self):
        self.count()[1][0]["progress"]["step"] = 99
        self.assertEqual(self.count()[1][0]["progress"]["step"], 7)

    def test_nothing_is_kept_of_a_removed_job_or_a_log_that_is_gone(self):
        self.count()
        self.m.remove("job1")
        self.assertEqual(sorted(self.m._parsed), ["job0", "job2"])
        os.unlink(self.data / "jobs" / "job2" / "log.txt")
        self.assertEqual({r["id"]: "step" in r["progress"] for r in self.count()[1]}, {"job0": True, "job2": False})


class BuildTest(unittest.TestCase):
    def test_a_build_keeps_the_checksum_in_the_apps_folder(self):
        with tempfile.TemporaryDirectory() as d:
            data = Path(d)

            def args(model):
                body = {"kind": "build", "recipe": "r.json", "model": model, "out": "o.safetensors"}
                command, out, job_file = server.build_command(body, data)
                self.assertEqual((command, job_file), ("build", None))
                self.assertEqual(out[:-2], ["r.json", "--model", model, "--out", "o.safetensors"])
                self.assertEqual(out[-2], "--sha-cache")
                return Path(out[-1])

            one, two = args(str(data / "a" / "m.safetensors")), args(str(data / "b" / "m.safetensors"))
            self.assertEqual(one, args(str(data / "a" / "m.safetensors")))
            self.assertNotEqual(one, two)
            self.assertEqual(one.parent, data / "checksums")

    def test_without_a_data_folder_the_command_is_plain(self):
        body = {"kind": "build", "recipe": "r.json", "model": "m.safetensors", "out": "o.safetensors"}
        self.assertEqual(server.build_command(body), ("build", ["r.json", "--model", "m.safetensors", "--out", "o.safetensors"], None))


if __name__ == "__main__":
    unittest.main()
