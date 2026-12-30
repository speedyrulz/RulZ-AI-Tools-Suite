"""The app's job runner and server (mqo.app). CPU only, no network: jobs run tests.app_fake instead of mqo."""
import contextlib
import json
import os
import subprocess
import sys
import tempfile
import time
import unittest
import unittest.mock
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path
from unittest import mock

from mqo.app import jobs, server

FAKE = "tests.app_fake:main"


def wait_for(cond, timeout=30.0):
    end = time.monotonic() + timeout
    while time.monotonic() < end:
        if cond():
            return True
        time.sleep(0.1)
    return False


class ParseLogTest(unittest.TestCase):
    def test_a_failed_destroy_is_an_error(self):
        info = jobs.parse_log("Vast instance 5 created (mqo-a-1a2b3c4d)\nDestroy failed for instance 5; run: vastai destroy instance 5\n")
        self.assertIn("Destroy failed", info["destroy_failed"])
        self.assertEqual(info["error"], info["destroy_failed"])

    def test_vast_offer_instance_and_rate(self):
        info = jobs.parse_log(
            "Offer 99: RTX 5090, $0.412/hour; estimate 1.50 hours, $0.62 (limit $3.00), machine 5\n"
            "Vast instance 1234 created (mqo-flux-1a2b3c4d)\n"
            "Instance rate $0.450/hour (used for the spend cap)\n"
            "starting\nrunning\n[mqo] measured 7/120 layers\n")
        self.assertEqual(info["gpu"], "RTX 5090")
        self.assertEqual(info["instance"], 1234)
        self.assertEqual(info["label"], "mqo-flux-1a2b3c4d")
        self.assertEqual(info["rate"], 0.45)
        self.assertEqual(info["limit_usd"], 3.0)
        self.assertEqual((info["phase"], info["step"], info["steps"]), ("Measuring layers", 7, 120))

    def test_a_later_line_does_not_replace_the_rental(self):
        info = jobs.parse_log("Vast instance 5 created (mqo-a-1a2b3c4d)\nrunning\nVast instance 6 created (mqo-b-1a2b3c4d)\n")
        self.assertEqual((info["instance"], info["label"], info["phase"]), (5, "mqo-a-1a2b3c4d", "Running on instance"))

    def test_block_test_progress(self):
        info = jobs.parse_log("[mqo] block-removal test, single blocks, run 1/2 seed=1\n")
        self.assertEqual((info["phase"], info["step"], info["steps"]), ("Testing single blocks", 1, 2))
        info = jobs.parse_log("[mqo] block-removal test: 9 set(s)\n[mqo] block-removal test, sets, run 2/2 seed=4\n")
        self.assertEqual((info["phase"], info["step"], info["steps"]), ("Testing sets of blocks", 2, 2))

    def test_phase_clears_steps_and_errors(self):
        info = jobs.parse_log("[mqo] calibration run 2/4 seed=3\n[mqo] verify mixed seed=1\nmqo: error: boom\n")
        self.assertEqual(info["phase"], "Verifying")
        self.assertEqual(info["detail"], "mixed")
        self.assertNotIn("step", info)
        self.assertEqual(info["error"], "mqo: error: boom")

    def test_only_the_stop_message_of_the_ram_guard_is_an_error(self):
        start = "[mqo] RAM guard: stop at 90.0 GB used by mqo or under 8.0 GB available\n"
        self.assertNotIn("error", jobs.parse_log(start + "mqo: warning: could not read total RAM, so the RAM guard is off\n"))
        stopped = "mqo: RAM guard stopped the run (exit 86): 4.0 GB available"
        self.assertEqual(jobs.parse_log(start + stopped + "\n")["error"], stopped)


class ReadLogTest(unittest.TestCase):
    def test_whole_lines_and_offsets(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "log.txt"
            p.write_bytes("one\ntwo\npart".encode())
            first = jobs.read_log(p)
            self.assertEqual(first["text"], "one\ntwo\n")
            self.assertTrue(first["reset"])
            with open(p, "ab") as f:
                f.write("ial line é\n".encode())
            nxt = jobs.read_log(p, first["end"])
            self.assertEqual(nxt["text"], "partial line é\n")
            self.assertFalse(nxt["reset"])
            self.assertEqual(jobs.read_log(p, nxt["end"])["text"], "")


class CommandTest(unittest.TestCase):
    def test_build_command(self):
        with tempfile.TemporaryDirectory() as d:
            job = Path(d) / "job.json"
            job.write_text("{}", encoding="utf-8")
            self.assertEqual(server.build_command({"kind": "dry-run", "job_file": str(job)}),
                             ("run", [str(job), "--dry-run"], str(job)))
            self.assertEqual(server.build_command({"kind": "run", "job_file": str(job), "force_local": True}),
                             ("run", [str(job), "--force-local"], str(job)))
            self.assertEqual(server.build_command({"kind": "custom", "args": 'mqo inspect "C:/a b/m.safetensors"'}),
                             ("inspect", ["C:/a b/m.safetensors"], None))
            self.assertEqual(server.build_command({"kind": "custom", "args": f'mqo run "{job}" --dry-run'}),
                             ("run", [str(job), "--dry-run"], str(job)))
            self.assertEqual(server.build_command({"kind": "depth", "job_file": str(job)}), ("depth", [str(job)], str(job)))
            self.assertEqual(server.build_command({"kind": "custom", "args": f'depth "{job}"'}),
                             ("depth", [str(job)], str(job)))
            self.assertEqual(
                server.build_command({"kind": "blocks-prune", "model": "C:/m.safetensors", "drop": "6-11,13",
                                      "out": "C:/o.safetensors"}),
                ("blocks", ["prune", "C:/m.safetensors", "--drop=6-11,13", "--out", "C:/o.safetensors"], None))
            self.assertEqual(
                server.build_command({"kind": "blocks-lora", "lora": "C:/l.safetensors", "model": "C:/o.safetensors",
                                      "out": "C:/l2.safetensors"}),
                ("blocks", ["lora", "C:/l.safetensors", "--model", "C:/o.safetensors", "--out", "C:/l2.safetensors"],
                 None))
            self.assertEqual(
                server.build_command({"kind": "blocks-prune", "model": "m", "out": "o",
                                      "drop": "double_blocks:3, 4; single_blocks:5-9"})[1][2:4],
                ["--drop=double_blocks:3, 4", "--drop=single_blocks:5-9"])
            for missing in ({"kind": "blocks-prune", "model": "m", "out": "o"},
                            {"kind": "blocks-lora", "lora": "l", "model": "m"}):
                with self.assertRaises(ValueError):
                    server.build_command(missing)
            with self.assertRaises(ValueError):
                server.build_command({"kind": "verify", "job_file": str(job)})
            with self.assertRaises(ValueError):
                server.build_command({"kind": "run", "job_file": str(job) + ".missing"})


class ManagerTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.data = Path(self.tmp.name)
        (self.data / "settings.json").write_text(json.dumps({"python": sys.executable, "max_local": 1}), encoding="utf-8")
        self.m = jobs.JobManager(self.data, entry=FAKE)
        self.fake_instances, self.destroyed = [], []
        self.no_vast(self.m)

    def no_vast(self, m):
        """The tests never reach the vast.ai account."""
        m._vast_instances = lambda _va: list(self.fake_instances)
        m._vast_destroy = lambda _va, i: self.destroyed.append(i)

    def tearDown(self):
        for job_id, rec in list(self.m.jobs.items()):
            if rec["status"] in jobs.ACTIVE:
                with contextlib.suppress(ValueError):
                    self.m.kill(job_id)
        self.m.close()
        wait_for(lambda: not any(p.poll() is None for p in self.m.procs.values()), 10)
        self.tmp.cleanup()

    def settle(self, job_id, timeout=60):
        def done():
            self.m.refresh()
            return self.m.get(job_id)["status"] not in jobs.ACTIVE
        self.assertTrue(wait_for(done, timeout), self.m.detail(job_id)["log"]["text"])
        return self.m.get(job_id)

    def test_success_and_progress(self):
        rec = self.m.submit("calibrate", ["ok"])
        rec = self.settle(rec["id"])
        self.assertEqual(rec["status"], "succeeded")
        self.assertEqual(rec["exit_code"], 0)
        d = self.m.detail(rec["id"])
        self.assertIn("[mqo] done: runs/x", d["log"]["text"])
        self.assertEqual(d["progress"]["phase"], "Done")

    def test_failure(self):
        rec = self.settle(self.m.submit("calibrate", ["fail"])["id"])
        self.assertEqual((rec["status"], rec["exit_code"]), ("failed", 2))

    def test_local_queue_and_stop(self):
        a = self.m.submit("calibrate", ["sleep"])
        b = self.m.submit("measure", ["ok"])
        self.assertTrue(wait_for(lambda: "Vast instance 777" in self.m.detail(a["id"])["log"]["text"], 30))
        self.m.refresh()
        self.assertEqual(self.m.get(b["id"])["status"], "queued")  # one heavy job at a time
        self.m.stop(a["id"])
        rec = self.settle(a["id"])
        self.assertEqual(rec["status"], "stopped")
        self.assertEqual(rec["exit_code"], 130)
        self.assertIn("cleanup ran", self.m.detail(a["id"])["log"]["text"])
        self.assertEqual(self.settle(b["id"])["status"], "succeeded")

    def test_stop_file_reaches_a_job_the_app_does_not_own(self):
        a = self.m.submit("calibrate", ["sleep"])
        self.assertTrue(wait_for(lambda: "Vast instance" in self.m.detail(a["id"])["log"]["text"], 30))
        proc = self.m.procs.pop(a["id"])  # as after an app restart: only the pid is known
        self.m.stop(a["id"])
        proc.wait(30)
        rec = self.settle(a["id"])
        self.assertEqual((rec["status"], rec["exit_code"]), ("stopped", 130))

    def test_stop_wakes_a_long_sleep(self):
        a = self.m.submit("calibrate", ["longsleep"])
        self.assertTrue(wait_for(lambda: "sleeping" in self.m.detail(a["id"])["log"]["text"], 30))
        t = time.monotonic()
        self.m.stop(a["id"])
        rec = self.settle(a["id"], timeout=15)
        self.assertLess(time.monotonic() - t, 10)
        self.assertEqual((rec["status"], rec["exit_code"]), ("stopped", 130))
        self.assertIn("cleanup ran", self.m.detail(a["id"])["log"]["text"])

    def test_cancel_queued_and_records_survive_a_restart(self):
        a = self.m.submit("calibrate", ["sleep"])
        b = self.m.submit("calibrate", ["ok"])
        self.m.stop(b["id"])
        self.assertEqual(self.m.get(b["id"])["status"], "cancelled")
        again = jobs.JobManager(self.data, entry=FAKE)
        self.no_vast(again)
        self.assertEqual(again.get(b["id"])["status"], "cancelled")
        self.assertIn(again.get(a["id"])["status"], ("starting", "running"))
        self.m.kill(a["id"])
        self.assertEqual(self.settle(a["id"])["status"], "killed")

    def test_vast_summary_cost(self):
        job_file = self.data / "job.json"
        job_file.write_text(json.dumps({"name": "v", "target": "vast", "output": {"dir": str(self.data / "out")}}),
                            encoding="utf-8")
        a = self.m.submit("run", [str(job_file)], job_file=str(job_file))
        self.assertFalse(a["heavy"])
        self.assertEqual(a["target"], "vast")
        self.assertEqual(a["run_dir"], str(self.data / "out"))
        self.assertEqual(a["vast_label_prefix"], "mqo-v-")
        with contextlib.suppress(ValueError):
            self.m.kill(a["id"])

    def test_kill_of_a_vast_run_destroys_only_its_own_rental(self):
        job_file = self.data / "job.json"
        job_file.write_text(json.dumps({"name": "my job!", "target": "vast"}), encoding="utf-8")
        a = self.m.submit("run", [str(job_file)], job_file=str(job_file))
        now = time.time()
        self.fake_instances = [
            {"id": 1, "label": "mqo-my-job-0123abcd", "start_date": now},        # this run's rental, not yet logged
            {"id": 2, "label": "mqo-other-0123abcd", "start_date": now},         # another job
            {"id": 3, "label": "mqo-my-job-0123abcd", "start_date": now - 3600},  # rented before this job started
            {"id": 4, "label": "mqo-my-job-extra-0123abcd", "start_date": now},  # a longer name
        ]
        self.m._vast_cleanup(a["id"], rounds=1, wait_s=0)
        self.assertEqual(self.destroyed, [1])
        self.assertEqual(self.m.get(a["id"])["cleanup"], {"state": "done", "destroyed": [1], "error": None})

    def test_a_label_the_job_sets_itself_is_searched_for(self):
        job_file = self.data / "job.json"
        job_file.write_text(json.dumps({"name": "v", "target": "vast", "vast": {"label": "mqo-mine"}}), encoding="utf-8")
        rec = self.settle(self.m.submit("run", [str(job_file)], job_file=str(job_file))["id"])
        self.fake_instances = [{"id": 1, "label": "mqo-mine", "start_date": time.time()},
                               {"id": 2, "label": "mqo-mine-2", "start_date": time.time()},
                               {"id": 3, "label": "mqo-v-0123abcd", "start_date": time.time()}]  # not a label this job gives
        self.m._vast_cleanup(rec["id"], rounds=1, wait_s=0)
        self.assertEqual(self.destroyed, [1])
        self.fake_instances = [{"id": 6, "label": "train", "start_date": time.time()}]
        rec["vast_label"] = "train"  # the runner refuses such a label, so this machine is somebody else's
        self.m._vast_cleanup(rec["id"], rounds=1, wait_s=0)
        self.assertEqual(self.destroyed, [1])
        rec["vast_label"] = "mqo-mine"
        # Run again was used, and the new run's rental (4) has the same label: 5 is still the old run's.
        new = dict(rec, id="new", status="running", ended=None)
        (self.m.jobs_dir / "new").mkdir()
        (self.m.jobs_dir / "new" / "log.txt").write_text("Vast instance 4 created (mqo-mine)\n", encoding="utf-8")
        self.m.jobs["new"] = new
        self.fake_instances = [{"id": i, "label": "mqo-mine", "start_date": time.time()} for i in (4, 5)]
        self.m._vast_cleanup(rec["id"], rounds=1, wait_s=0)
        self.m.jobs.pop("new")
        self.assertEqual(self.destroyed, [1, 5])

    def vast_job(self, name="v"):
        job_file = self.data / f"{name}.json"
        job_file.write_text(json.dumps({"name": name, "target": "vast"}), encoding="utf-8")
        return self.m.submit("run", [str(job_file)], job_file=str(job_file))

    def ended_vast_job(self, cleanup):
        """The record of a vast.ai run that was ended at once an hour ago."""
        rec = self.settle(self.vast_job()["id"])
        rec.update(status="killed", killed=True, started=time.time() - 3700, ended=time.time() - 3600, cleanup=cleanup)
        self.m._save(rec)
        return rec

    def test_remove_waits_for_the_search_for_the_rental(self):
        import threading

        asked, answer = threading.Event(), threading.Event()

        def instances(_va):
            asked.set()
            answer.wait(30)
            return list(self.fake_instances)
        self.m._vast_instances = instances
        rec = self.vast_job("wait")
        self.assertTrue(wait_for(lambda: self.m.get(rec["id"])["status"] == "running"))
        self.fake_instances = [{"id": 5, "label": "mqo-wait-0123abcd", "start_date": rec["started"]}]
        self.m.kill(rec["id"])
        self.settle(rec["id"])
        self.assertTrue(asked.wait(30))
        with self.assertRaisesRegex(ValueError, "still looking"):
            self.m.remove(rec["id"])
        answer.set()
        self.m.close()  # the search ends after the look it is at
        self.assertEqual(self.destroyed, [5])
        self.m.remove(rec["id"])  # now it can go
        self.assertNotIn(rec["id"], self.m.jobs)

    def test_a_record_that_cannot_be_saved_does_not_end_the_search(self):
        rec = self.settle(self.vast_job()["id"])
        (self.m.jobs_dir / rec["id"] / "log.txt").write_text("Vast instance 6 created (mqo-v-0123abcd)\n", encoding="utf-8")
        self.fake_instances = [{"id": 6, "label": "mqo-v-0123abcd", "start_date": time.time()}]
        with unittest.mock.patch.object(self.m, "_save", side_effect=OSError(28, "No space left on device")):
            self.m._vast_cleanup(rec["id"], rounds=1, wait_s=0)
        self.assertEqual(self.destroyed, [6])

    def write_log(self, rec, text):
        (self.m.jobs_dir / rec["id"] / "log.txt").write_text(text, encoding="utf-8")

    def test_a_line_from_the_rented_machine_does_not_name_the_instance_to_destroy(self):
        rec = self.settle(self.vast_job()["id"])
        self.write_log(rec, "[mqo-app] start\nVast instance 6 created (mqo-v-0123abcd)\nstarting\nrunning\n"
                            "Vast instance 9 created (mqo-other-4567abcd)\nVast instance 10 created (mqo-v-0123abcd)\n")
        old = time.time() - 9000  # too old for the search by label: only the log could name them
        self.fake_instances = [{"id": 6, "label": "mqo-v-0123abcd", "start_date": old},
                               {"id": 9, "label": "mqo-other-4567abcd", "start_date": old},
                               {"id": 10, "label": "training", "start_date": old}]
        progress = self.m.summary(rec)["progress"]
        self.assertEqual((progress["instance"], progress["label"]), (6, "mqo-v-0123abcd"))
        self.m._vast_cleanup(rec["id"], rounds=1, wait_s=0)
        self.assertEqual((self.destroyed, rec["cleanup"]), ([6], {"state": "done", "destroyed": [6], "error": None}))

    def test_the_first_line_counts_also_when_the_end_of_a_long_log_has_another(self):
        rec = self.settle(self.vast_job()["id"])
        rec["vast"] = {"instance": 9, "label": "mqo-other-4567abcd"}  # an earlier version kept what the tail said
        self.write_log(rec, "Vast instance 6 created (mqo-v-0123abcd)\n" + "a line of pip\n" * 30000
                       + "Vast instance 9 created (mqo-other-4567abcd)\n")
        self.fake_instances = [{"id": i, "label": label, "start_date": None} for i, label in
                               ((6, "mqo-v-0123abcd"), (9, "mqo-other-4567abcd"))]
        self.assertEqual(self.m.summary(rec)["progress"]["instance"], 6)
        self.assertEqual(rec["vast"]["instance"], 6)
        self.m._vast_cleanup(rec["id"], rounds=1, wait_s=0)
        self.assertEqual(self.destroyed, [6])

    def test_an_instance_with_another_label_on_the_account_is_left_alone(self):
        rec = self.settle(self.vast_job()["id"])
        for logged, listed in (("mqo-v-0123abcd", "training"), ("mqo-v-0123abcd", None), ("mqo-v-0123abcd", "mqo-v-4567abcd"),
                               ("training", "training"), ("mqo-other-0123abcd", "mqo-other-0123abcd"),
                               ("mqo-v-0123abcdef", "mqo-v-0123abcdef")):
            with self.subTest(logged=logged, listed=listed):
                self.m._rentals.clear()
                self.write_log(rec, f"Vast instance 6 created ({logged})\n")
                self.fake_instances = [{"id": 6, "label": listed, "start_date": time.time()}]
                self.m._vast_cleanup(rec["id"], rounds=1, wait_s=0)
                self.assertEqual(self.destroyed, [])
                self.assertEqual(rec["cleanup"], {"state": "done", "destroyed": [], "error": None,
                                                  "left": [{"id": 6, "label": listed or ""}]})

    def test_a_logged_rental_with_the_label_the_job_sets_itself(self):
        job_file = self.data / "job.json"
        job_file.write_text(json.dumps({"name": "v", "target": "vast", "vast": {"label": "mqo-mine"}}), encoding="utf-8")
        rec = self.settle(self.m.submit("run", [str(job_file)], job_file=str(job_file))["id"])
        self.write_log(rec, "Vast instance 6 created (mqo-mine)\n")
        self.fake_instances = [{"id": 6, "label": "mqo-mine", "start_date": None}]
        self.m._vast_cleanup(rec["id"], rounds=1, wait_s=0)
        self.assertEqual(self.destroyed, [6])

    def test_a_search_cut_short_goes_on_at_the_next_start(self):
        rec = self.ended_vast_job({"state": "cut short", "destroyed": [], "error": None})
        other = self.ended_vast_job({"state": "done", "destroyed": [], "error": None})
        self.fake_instances = [
            {"id": 7, "label": "mqo-v-0123abcd", "start_date": rec["ended"] - 10},
            {"id": 8, "label": "mqo-v-4567abcd", "start_date": rec["ended"] + 1800},  # a later run, from a terminal
        ]
        again = jobs.JobManager(self.data, entry=FAKE)
        self.no_vast(again)
        again.start()
        try:
            self.assertTrue(wait_for(lambda: self.destroyed == [7]))
        finally:
            again.close()
        self.assertEqual(list(again._cleanups), [rec["id"]])
        self.assertEqual(again.get(other["id"])["cleanup"]["state"], "done")
        self.assertEqual(self.destroyed, [7])

    def test_the_search_leaves_a_new_run_of_the_same_job_alone(self):
        rec = self.settle(self.vast_job()["id"])
        started, now = rec["started"], time.time()
        # Run again was used: that run has rented, and its log does not say so yet.
        new = dict(rec, id="new", status="running", started=now + 200, created=now + 200, ended=None)
        (self.m.jobs_dir / "new").mkdir()
        self.m.jobs["new"] = new
        log = self.m.jobs_dir / "new" / "log.txt"
        self.fake_instances = [{"id": 1, "label": "mqo-v-0123abcd", "start_date": started},
                               {"id": 2, "label": "mqo-v-4567abcd", "start_date": now + 210}]
        self.m._vast_cleanup(rec["id"], rounds=1, wait_s=0)
        self.assertEqual(self.destroyed, [1])
        self.assertEqual(rec["cleanup"]["state"], "cut short")  # instance 2 could be the old run's as well
        log.write_text("Vast instance 2 created (mqo-v-4567abcd)\n", encoding="utf-8")
        self.m._vast_cleanup(rec["id"], rounds=1, wait_s=0)
        self.m.jobs.pop("new")
        self.assertEqual(self.destroyed, [1])
        self.assertEqual(rec["cleanup"], {"state": "done", "destroyed": [1], "error": None})

    def test_the_search_reads_the_logs_after_the_account(self):
        rec = self.settle(self.vast_job()["id"])
        new = dict(rec, id="new", status="running", started=time.time(), ended=None)
        (self.m.jobs_dir / "new").mkdir()
        self.m.jobs["new"] = new

        def instances(_va):  # the new run's rental reaches its log while vast.ai answers
            (self.m.jobs_dir / "new" / "log.txt").write_text("Vast instance 2 created (mqo-v-4567abcd)\n", encoding="utf-8")
            return [{"id": 2, "label": "mqo-v-4567abcd", "start_date": time.time()}]
        self.m._vast_instances = instances
        self.m._vast_cleanup(rec["id"], rounds=1, wait_s=0)
        self.m.jobs.pop("new")
        self.assertEqual((self.destroyed, rec["cleanup"]["state"]), ([], "done"))

    def test_a_run_stopped_at_its_spend_limit_has_not_succeeded(self):
        rec = self.settle(self.vast_job("capped")["id"])
        self.assertEqual((rec["status"], rec["exit_code"]), ("failed", 0))
        self.assertIn("spend limit", rec["error"])
        self.assertEqual(self.settle(self.vast_job("fine")["id"])["status"], "succeeded")

    def test_an_ended_jobs_log_is_read_once(self):
        rec = self.settle(self.m.submit("calibrate", ["ok"])["id"])
        self.m.summary(rec)
        with unittest.mock.patch.object(jobs, "parse_log", side_effect=jobs.parse_log) as parse:
            first = self.m.summary(rec)["progress"]
            first["phase"] = "changed by a caller"
            self.assertEqual(self.m.summary(rec)["progress"]["phase"], "Done")
            self.assertEqual(parse.call_count, 0)
            with open(self.m._dir(rec["id"]) / "log.txt", "a", encoding="utf-8") as f:
                f.write("mqo: error: late\n")
            self.assertEqual(self.m.summary(rec)["progress"]["error"], "mqo: error: late")
            self.assertEqual(parse.call_count, 1)

    def test_kill_refuses_an_ended_job(self):
        rec = self.settle(self.m.submit("calibrate", ["ok"])["id"])
        with self.assertRaises(ValueError):
            self.m.kill(rec["id"])

    def test_the_same_job_twice_is_refused(self):
        a = self.m.submit("calibrate", ["sleep"])
        with self.assertRaises(ValueError):
            self.m.submit("calibrate", ["sleep"])
        self.m.stop(a["id"])
        self.settle(a["id"])
        self.m.submit("calibrate", ["ok"])  # fine once the first has ended

    def test_the_same_job_file_spelled_another_way_is_refused(self):
        (self.data / "sub").mkdir()
        job_file = self.data / "wait.json"
        job_file.write_text(json.dumps({"name": "wait"}), encoding="utf-8")
        other = os.path.join(self.data, "sub", "..", "wait.json")
        a = self.m.submit("run", [str(job_file)], job_file=str(job_file))
        self.assertIn(a["status"], jobs.ACTIVE)
        with self.assertRaisesRegex(ValueError, "already"):
            self.m.submit("run", [other], job_file=other)
        self.m.submit("run", [other, "--dry-run"], job_file=other)  # a dry run writes nothing: fine next to it

    def test_process_identity(self):
        start = jobs.proc_start(os.getpid())
        self.assertIsNotNone(start)
        self.assertTrue(jobs.same_process(os.getpid(), start))
        self.assertFalse(jobs.same_process(os.getpid(), start + 1))  # a later process with the same id
        self.assertFalse(jobs.same_process(None, None))

    def test_a_reused_pid_is_not_the_job(self):
        a = self.m.submit("calibrate", ["longsleep"])
        self.assertTrue(wait_for(lambda: jobs.read_json(self.data / "jobs" / a["id"] / "pid"), 30))
        proc = self.m.procs.pop(a["id"])  # as after an app restart
        rec = self.m.get(a["id"])
        real = int((self.data / "jobs" / a["id"] / "pid").read_text())
        try:
            (self.data / "jobs" / a["id"] / "pid_start").write_text("1", encoding="utf-8")  # as if the id was reused
            rec["pid_start"] = 1
            self.m.refresh()
            self.assertEqual(self.m.get(a["id"])["status"], "lost")
            self.assertTrue(jobs.pid_alive(real))  # and nothing was ended
        finally:
            proc.kill()
            if os.name == "nt":
                subprocess.run(["taskkill", "/F", "/PID", str(real)], capture_output=True)
            else:
                with contextlib.suppress(OSError):
                    os.kill(real, 9)


class BrowseTest(unittest.TestCase):
    def test_a_path_the_windows_code_page_cannot_write(self):
        picked = "C:/Users/\u0141ukasz/\u6a21\u578b/job.json"
        with tempfile.TemporaryDirectory() as d:
            # A stand-in for tkinter: no window opens, and the "dialog" answers with a path that cp1252 has no letters for.
            (Path(d) / "tkinter").mkdir()
            (Path(d) / "tkinter" / "__init__.py").write_text(
                "class Tk:\n    def withdraw(self): pass\n    def attributes(self, *a): pass\n", encoding="utf-8")
            (Path(d) / "tkinter" / "filedialog.py").write_text(
                f"def askopenfilename(**k): return {ascii(picked)}\n", encoding="utf-8")
            with unittest.mock.patch.dict(os.environ, {"PYTHONPATH": d, "PYTHONIOENCODING": "cp1252"}):
                self.assertEqual(server.browse("json", "Choose a job file", None), picked)


class SaveFileTest(unittest.TestCase):
    def test_a_file_that_appears_after_the_check_is_not_replaced(self):
        from unittest import mock

        with tempfile.TemporaryDirectory() as d, tempfile.TemporaryDirectory() as app_data:
            target = Path(d) / "job.json"
            target.write_text('{"theirs": 1}', encoding="utf-8")
            # as if another save made it between the existence check and the write
            with mock.patch.object(Path, "exists", lambda self: False), self.assertRaises(FileExistsError):
                server.save_json_file(str(target), '{"mine": 1}', False, Path(app_data))
            self.assertEqual(json.loads(target.read_text(encoding="utf-8")), {"theirs": 1})
            self.assertEqual([p.name for p in Path(d).iterdir()], ["job.json"])  # no temporary file left
            server.save_json_file(str(target), '{"mine": 1}', True, Path(app_data))
            self.assertEqual(json.loads(target.read_text(encoding="utf-8")), {"mine": 1})


class ServerTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import threading

        cls.tmp = tempfile.TemporaryDirectory()
        data = Path(cls.tmp.name)
        (data / "settings.json").write_text(json.dumps({"python": sys.executable}), encoding="utf-8")
        cls.thread = threading.Thread(target=server.serve, kwargs={"port": 18765, "open_window": False, "data": data},
                                      daemon=True)
        cls.thread.start()
        cls.data = data
        assert wait_for(lambda: (data / "server.json").is_file(), 10)
        cls.port = json.loads((data / "server.json").read_text())["port"]
        cls.base = f"http://127.0.0.1:{cls.port}"
        html = urllib.request.urlopen(cls.base + "/").read().decode()
        cls.token = json.loads((data / "server.json").read_text())["token"]
        assert cls.token not in html  # the page never carries the token

    @classmethod
    def tearDownClass(cls):
        req = urllib.request.Request(cls.base + "/api/quit", data=b"{}", method="POST",
                                     headers={"X-RulZ-Token": cls.token, "Content-Type": "application/json"})
        urllib.request.urlopen(req).read()
        cls.thread.join(10)
        cls.tmp.cleanup()

    def call(self, path, body=None, token=True, host=None):
        headers = {"Content-Type": "application/json"}
        if token:
            headers["X-RulZ-Token"] = self.token
        if host:
            headers["Host"] = host
        req = urllib.request.Request(self.base + path, data=None if body is None else json.dumps(body).encode(),
                                     headers=headers, method="GET" if body is None else "POST")
        with urllib.request.urlopen(req) as r:
            return json.loads(r.read())

    def test_state_needs_the_token(self):
        self.assertEqual(self.call("/api/state")["app"], server.APP_NAME)
        with self.assertRaises(urllib.error.HTTPError) as e:
            self.call("/api/state", token=False)
        self.assertEqual(e.exception.code, 403)

    def test_other_hosts_are_refused(self):
        with self.assertRaises(urllib.error.HTTPError) as e:
            self.call("/api/state", host="evil.example:80")
        self.assertEqual(e.exception.code, 403)

    def test_static_files_stay_in_the_folder(self):
        self.assertIn(b"app.css", urllib.request.urlopen(self.base + "/").read())
        with self.assertRaises(urllib.error.HTTPError):
            urllib.request.urlopen(self.base + "/..%2f..%2fjobs.py")

    def test_bad_job_is_a_400(self):
        with self.assertRaises(urllib.error.HTTPError) as e:
            self.call("/api/jobs", {"kind": "run", "job_file": "Z:/no/such.json"})
        self.assertEqual(e.exception.code, 400)


    def test_a_wrong_or_odd_token_is_refused(self):
        for token in ("nope", "\u00e9t\u00e9"):
            req = urllib.request.Request(self.base + "/api/state", headers={"X-RulZ-Token": token.encode().decode("latin-1")})
            with self.assertRaises(urllib.error.HTTPError) as e:
                urllib.request.urlopen(req)
            self.assertEqual(e.exception.code, 403)

    def test_a_negative_length_is_a_400(self):
        import http.client

        c = http.client.HTTPConnection("127.0.0.1", self.port, timeout=5)
        c.putrequest("POST", "/api/settings", skip_host=True)
        c.putheader("Host", f"127.0.0.1:{self.port}")
        c.putheader("X-RulZ-Token", self.token)
        c.putheader("Content-Length", "-1")
        c.endheaders()
        self.assertEqual(c.getresponse().status, 400)
        c.close()

    def raw(self, path, body=None, token=True):
        headers = {"Content-Type": "application/json"}
        if token:
            headers["X-RulZ-Token"] = self.token
        req = urllib.request.Request(self.base + path, data=None if body is None else json.dumps(body).encode(),
                                     headers=headers, method="GET" if body is None else "POST")
        return urllib.request.urlopen(req)

    def code(self, path, body=None, token=True):
        try:
            return self.raw(path, body, token).status
        except urllib.error.HTTPError as e:
            return e.code

    def test_tools_page_is_the_dashboard_with_the_apps_look_and_bridge(self):
        with urllib.request.urlopen(self.base + "/tools") as r:
            html = r.read().decode()
            csp = r.headers["Content-Security-Policy"]
        self.assertTrue(html.startswith("<!DOCTYPE html>"))
        self.assertIn('id="tab-btn-job"', html)
        self.assertNotIn("fonts.googleapis", html)  # nothing from outside this PC
        self.assertLess(html.index("tools-skin.css"), html.index('<div class="app-wrapper">'))
        self.assertLess(html.index('<script src="tools-bridge.js"></script>'), html.index("<script>\n"))
        self.assertNotIn(self.token, html)
        self.assertIn("frame-ancestors 'self'", csp)  # only the app's own page may frame it
        for name in ("tools-bridge.js", "tools-skin.css"):
            self.assertEqual(urllib.request.urlopen(self.base + "/" + name).status, 200)

    def test_file_reads_json_and_png_only_with_the_token(self):
        folder = Path(self.tmp.name) / "run"
        folder.mkdir(exist_ok=True)
        (folder / "report.json").write_text('{"kind": "report"}', encoding="utf-8")
        (folder / "a.png").write_bytes(b"\x89PNG\r\n")
        (folder / "notes.txt").write_text("not served", encoding="utf-8")
        q = lambda p: "/api/file?path=" + urllib.parse.quote(str(p))
        with self.raw(q(folder / "report.json")) as r:
            self.assertEqual(json.loads(r.read()), {"kind": "report"})
        with self.raw(q(folder / "a.png")) as r:
            self.assertEqual(r.headers["Content-Type"], "image/png")
        self.assertEqual(self.code(q(folder / "report.json"), token=False), 403)
        for bad in (folder / "notes.txt", folder / "missing.json", "report.json", "",
                    r"\\server\share\a.png", "//server/share/a.png", r"\\?\C:\x.json", r"\\.\C:\x.json"):
            self.assertEqual(self.code(q(bad)), 400, bad)

    def test_savefile_writes_json_asks_before_replacing_and_keeps_out_of_app_data(self):
        outside = tempfile.TemporaryDirectory()  # not in the app's data folder, which is refused
        self.addCleanup(outside.cleanup)
        folder = Path(outside.name)
        target = str(folder / "job.json")
        self.assertEqual(self.call("/api/savefile", {"path": target, "text": '{"a": 1}'})["path"], str(Path(target).resolve()))
        self.assertEqual(json.loads(Path(target).read_text(encoding="utf-8")), {"a": 1})
        self.assertEqual(self.code("/api/savefile", {"path": target, "text": '{"a": 2}'}), 409)
        self.assertEqual(json.loads(Path(target).read_text(encoding="utf-8")), {"a": 1})  # not replaced
        self.call("/api/savefile", {"path": target, "text": '{"a": 2}', "overwrite": True})
        self.assertEqual(json.loads(Path(target).read_text(encoding="utf-8")), {"a": 2})
        self.assertEqual(sorted(p.name for p in folder.iterdir()), ["job.json"])  # no temporary file left
        for body in ({"path": str(folder / "x.txt"), "text": "{}"}, {"path": str(folder / "b.json"), "text": "nope"},
                     {"path": "rel.json", "text": "{}"}, {"path": str(folder / "no" / "c.json"), "text": "{}"},
                     {"path": str(folder / "d.json"), "text": 5},
                     {"path": str(folder / "x.json:s.json"), "text": "{}"}, {"path": str(folder / "a?.json"), "text": "{}"},
                     {"path": r"\\server\share\job.json", "text": "{}"},
                     {"path": str(self.data / "server.json"), "text": "{}", "overwrite": True}):
            self.assertEqual(self.code("/api/savefile", body), 400, body)
        self.assertEqual(self.code("/api/savefile", {"path": str(folder / "e.json"), "text": "{}"}, token=False), 403)
        self.assertFalse((folder / "e.json").exists())
        self.assertEqual(sorted(p.name for p in folder.iterdir()), ["job.json"])  # nothing stray from the refusals
        self.assertIn("token", json.loads((self.data / "server.json").read_text()))  # untouched


    def test_one_server_per_data_folder_and_port(self):
        self.assertEqual(server.serve(port=self.port, open_window=False, data=self.data), 1)
        import socket

        s = server._Server.address_family
        with socket.socket(s, socket.SOCK_STREAM) as sock:
            with self.assertRaises(OSError):
                sock.bind(("127.0.0.1", self.port))


    def test_state_and_ping_say_the_version(self):
        from mqo import __version__
        self.assertEqual(self.call("/api/ping", token=False)["version"], __version__)
        with mock.patch.object(server, "disk_version", return_value="99.0.0"):
            state = self.call("/api/state")
        self.assertEqual((state["version"], state["disk_version"]), (__version__, "99.0.0"))

    def test_restart_needs_the_token_and_opens_the_app_again_on_this_port(self):
        with mock.patch.object(server, "spawn_launch") as spawn:
            with self.assertRaises(urllib.error.HTTPError) as e:
                self.call("/api/restart", {}, token=False)
            self.assertEqual(e.exception.code, 403)
            spawn.assert_not_called()
            self.assertTrue(self.call("/api/restart", {})["ok"])
        spawn.assert_called_once_with(self.port)


class UpdatedWhileRunningTests(unittest.TestCase):
    """An update replaces the files under a running server; opening the app must not land on the old one."""

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.data = Path(self.tmp.name)
        env = mock.patch.dict(os.environ, {"MQO_APP_DATA": self.tmp.name, "RULZ_BACKGROUND": "1"})
        env.start()
        self.addCleanup(env.stop)
        self.addCleanup(self.stop)

    def stop(self):
        s = server._running(self.data)
        if s:
            self.assertTrue(server.quit_server(s))

    def start_old(self, version):
        """A real server process that says it is `version`; None: from before the ping had one."""
        code = ("import sys\nfrom pathlib import Path\nfrom mqo.app import server\n"
                f"server.__version__ = {version!r}\n"
                "server.serve(18865, open_window=False, data=Path(sys.argv[1]))\n")
        p = subprocess.Popen([sys.executable, "-c", code, self.tmp.name], cwd=str(server.PROJECT),
                             stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        self.addCleanup(p.wait, 30)
        self.addCleanup(self.stop)  # runs before the wait
        self.assertTrue(wait_for(lambda: server._running(self.data), 20))
        return server._running(self.data)

    @unittest.skipUnless(os.name == "nt", "elsewhere launch() serves in this process")
    def test_an_older_server_is_replaced_on_its_port(self):
        from mqo import __version__
        for version in ("0.7.0", None):
            old = self.start_old(version)
            self.assertEqual(server.launch(), 0)
            new = server._running(self.data)
            self.assertNotEqual(new["pid"], old["pid"])
            self.assertFalse(server.jobs_mod.pid_alive(old["pid"]))
            self.assertEqual((new["version"], new["port"]), (__version__, old["port"]))
            self.assertEqual(server.launch(), 0)  # the same version: only another window
            self.assertEqual(server._running(self.data)["pid"], new["pid"])
            self.stop()

    def test_a_server_that_is_still_quitting_gets_no_window(self):
        old = {"port": 1, "pid": os.getpid(), "token": "t", "version": "0.7.0"}
        with mock.patch.object(server.urllib.request, "urlopen"), self.assertRaises(TimeoutError):
            server.quit_server(old, wait_s=0)
        with mock.patch.object(server, "_running", return_value=old), \
                mock.patch.object(server, "quit_server", side_effect=TimeoutError), \
                mock.patch.object(server, "open_app_window") as window, \
                mock.patch.object(server.subprocess, "Popen", side_effect=AssertionError("no second server")):
            self.assertEqual(server.launch(), 1)
        window.assert_not_called()

    def test_a_refused_quit_is_told_apart(self):
        s = self.start_old("0.7.0")
        self.assertFalse(server.quit_server({**s, "token": "wrong"}))

    def test_a_server_that_does_not_quit_is_opened_as_it_is(self):
        old = {"port": 1, "pid": 2, "token": "t", "version": "0.7.0"}
        with mock.patch.object(server, "_running", return_value=old), \
                mock.patch.object(server, "quit_server", return_value=False), \
                mock.patch.object(server, "open_app_window") as window, \
                mock.patch.object(server.subprocess, "Popen", side_effect=AssertionError("no second server")):
            self.assertEqual(server.launch(), 0)
        self.assertEqual(window.call_args[0][0], "http://127.0.0.1:1/#t=t")

    def test_disk_version(self):
        from mqo import __version__
        p = self.data / "v.py"
        self.assertEqual(server.disk_version(p), __version__)  # missing for a moment during an update
        p.write_text('"""doc"""\n__version__ = "9.9.9"\n', encoding="utf-8")
        self.assertEqual(server.disk_version(p), "9.9.9")
        self.assertEqual(server.disk_version(), __version__)


class BackgroundModeTests(unittest.TestCase):
    """RULZ_BACKGROUND: a coding agent testing the app; no window may pop up in front of the user's work."""

    def test_values(self):
        for value in ("1", "true", "TRUE", " yes ", "On"):
            self.assertTrue(server.background_mode({"RULZ_BACKGROUND": value}), value)
        for value in ("", "0", "false", "no", "off", "enabled"):
            self.assertFalse(server.background_mode({"RULZ_BACKGROUND": value}), value)
        self.assertFalse(server.background_mode({}))

    def test_no_window_opens_in_background_mode(self):
        from unittest import mock
        with mock.patch.dict(os.environ, {"RULZ_BACKGROUND": "1"}), \
                mock.patch.object(server, "_edge", side_effect=AssertionError("no window may open")), \
                mock.patch("webbrowser.open", side_effect=AssertionError("no browser may open")):
            server.open_app_window("http://127.0.0.1:1/", Path(tempfile.gettempdir()))


if __name__ == "__main__":
    unittest.main()
