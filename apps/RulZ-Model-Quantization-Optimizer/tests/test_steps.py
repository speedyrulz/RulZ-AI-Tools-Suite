"""What the app says a job is doing: a whole vast.ai run as its log grows, moment by moment, and logs of older versions."""
import contextlib
import io
import json
import tempfile
import time
import unittest
from pathlib import Path
from unittest import mock

from mqo.app import jobs, steps
from mqo.remote import progress
from test_own_app import MINE, OFFER, Base

GB = 10 ** 9
MODEL = 26_280_000_000
JOB = {"name": "v", "target": "vast", "model": {"source": "D:/m.safetensors"}, "vast": {"max_total_usd": 2, "max_hours": 4},
       "extra_files": [{"comfy_folder": "vae", "name": "v.safetensors", "source": "hf:a/b/v.safetensors"}],
       "measure": {"formats": ["int8_convrot"], "sensitivity": {"enabled": True}}}
WARNING = ("/root/mqo-venv/lib/python3.12/site-packages/torch/cuda/__init__.py:61: FutureWarning: The pynvml package is "
           "deprecated. Please install nvidia-ml-py instead.\n  import pynvml  # type: ignore[import]\n")

# (seconds after the start, what the log got then): a rental, a 26 GB model from this PC, 25 minutes of upload.
RUN = [
    (0, "[mqo-app] 2026-12-28 18:00:00 mqo run v.json\n"),
    (2, "[mqo] step: to upload: 1 file(s), 26280000000 bytes, about 2.92 hours at 20 Mbit/s (a guess)\n"),
    (5, "Offer 311: RTX 5090, $0.500/hour; estimate 0.73 hours, $0.37 (limit $2.00)\n"),
    (8, "Vast instance 900 created (mqo-v-0123abcd)\n[mqo] step: waiting for the machine\n"),
    (20, "[mqo] step: waiting for the machine: Pulling from vastai/pytorch\nInstance rate $0.510/hour (used for the spend cap)\n"),
    (68, "[mqo] step: connecting\n"),
    (78, "[mqo] step: upload 1/1 m.safetensors 0/26280000000 bytes\n"),
    *[(78 + 10 * n, f"[mqo] step: upload 1/1 m.safetensors {n * 175_200_000}/26280000000 bytes\n") for n in range(1, 150)],
    (1578, "[mqo] step: upload 1/1 m.safetensors 26280000000/26280000000 bytes\n[mqo] step: installing\n"),
    (1590, "starting\nCloning into '/root/ComfyUI'...\n" + WARNING),
    (1710, "[mqo] step: the machine answers; nothing new from the job for 2 minutes\n"),
    (1720, "running\n[mqo] step: downloading model files\n"),
    (1760, "[mqo] 120 quantizable layers in m.safetensors\n[mqo] step: testing\n[mqo] calibration run 1/3 seed=1\n"),
    (1800, "[mqo] calibration run 3/3 seed=3\n"),
    (1840, "[mqo] model-output test: group targets, formats ['int8_convrot'], 4 steps x 1 run(s)\n[mqo] step: testing 0/720 evaluations\n"),
    *[(1840 + 10 * n, f"[mqo] step: testing {n * 12}/720 evaluations\n") for n in range(1, 60)],
    (2440, "[mqo] measured 1/120 layers\n"),
    (2470, "[mqo] measured 120/120 layers\n[mqo] done: /root/mqo-work/results\n"),
    (2480, "complete\n[mqo] step: copying results\n[mqo] step: copy results 0/40000000 bytes\n"),
    (2490, "[mqo] step: copy results 30000000/40000000 bytes\n"),
    (2500, "[mqo] step: deleting the machine\n"),
    (2505, "[mqo] done: D:/runs/v\n"),
]


class WholeRunTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.dir = Path(tmp.name)
        self.log = self.dir / "log.txt"
        self.plan = steps.plan_for("run", "vast", JOB)
        self.t0 = 1_800_000_000.0
        self.tracker = self.new()
        self.left = list(RUN)
        self.at = 0

    def new(self):
        return steps.Tracker(self.dir, "vast", self.plan, started=self.t0)

    def play(self, until):
        """The log grows and the app looks at it once a second."""
        while self.at < until:
            self.at += 1
            with open(self.log, "ab") as f:
                while self.left and self.left[0][0] <= self.at:
                    f.write(self.left.pop(0)[1].encode())
            self.tracker.read(self.log, self.t0 + self.at)

    def view(self, active=True, succeeded=False, hours=4):
        return self.tracker.view(active=active, succeeded=succeeded, ended=None if active else self.t0 + self.at,
                                 at=self.t0 + self.at, hours=hours, rate=0.5, usd=2.0)

    def states(self, **how):
        return {x["key"]: x["state"] for x in self.view(**how)["list"]}

    def phase(self):
        return jobs.parse_log(self.log.read_text(encoding="utf-8"))

    def test_every_moment_of_it(self):
        self.play(6)
        v = self.view()
        self.assertEqual([(x["title"], x["state"]) for x in v["list"]], [
            ("Checking the job", "now"), ("Waiting for the machine", "todo"), ("Connecting", "todo"), ("Uploading files", "todo"), ("Installing", "todo"),
            ("Downloading model files", "todo"), ("Calibrating", "todo"), ("Model-output test", "todo"), ("Measuring layers", "todo"),
            ("Copying results", "todo"), ("Deleting the machine", "todo")])
        self.assertIn("Nothing is rented yet", v["text"])
        self.assertNotIn("limits", v)

        self.play(30)
        v = self.view()
        self.assertIn("vast.ai says: Pulling from vastai/pytorch", v["text"])
        self.assertEqual((v["limits"]["used_s"], v["limits"]["limit_s"], v["limits"]["by_cost"]), (22, 4 * 3600, False))

        self.play(78 + 600)  # 10 of 25 minutes of upload: this is where it said "Instance starting"
        v = self.view()
        self.assertEqual(self.states()["upload"], "now")
        self.assertIn("Copying m.safetensors from this PC to the machine, which costs money meanwhile.", v["text"])
        self.assertEqual((v["bar"]["done"], v["bar"]["size"]), (60 * 175_200_000, MODEL))
        self.assertAlmostEqual(v["bar"]["speed"], 17_520_000, delta=1)
        self.assertAlmostEqual(v["bar"]["left_s"], 900, delta=1)
        self.assertIsNone(v["warning"])
        self.assertEqual(self.phase()["phase"], "Uploading files")
        self.assertEqual(self.phase()["moved"], {"done": 60 * 175_200_000, "size": MODEL})
        self.assertIn("the upload needs about 15 minutes more and the work after it about 44 minutes", self.view(hours=1)["warning"])
        self.assertIn("The upload alone needs about 15 minutes more", self.view(hours=0.3)["warning"])

        self.play(1712)
        v = self.view()
        self.assertEqual(self.states()["install"], "now")
        self.assertIn("The machine still answers, but nothing new came from the job for 2 minutes.", v["text"])
        self.assertEqual(self.phase()["quiet"], 2)

        self.play(1730)
        self.assertEqual(self.view()["text"], "The machine downloads the model files.")
        self.play(1790)
        self.assertEqual((self.states()["calibrate"], self.phase()["phase"], self.phase()["step"]), ("now", "Calibrating", 1))

        self.play(2140)
        v = self.view()
        self.assertEqual((self.states()["outputs"], v["bar"]["done"], v["bar"]["size"]), ("now", 360, 720))
        self.assertAlmostEqual(v["bar"]["left_s"], 300, delta=1)
        self.assertEqual((self.phase()["phase"], self.phase()["step"], self.phase()["steps"]), ("Model-output test", 360, 720))
        self.assertIsNone(v["warning"])
        self.assertIn("This step alone needs about 5 minutes more", self.view(hours=0.6)["warning"])

        self.play(2475)  # the machine has said "done", and nothing of it is here
        self.assertNotIn("copy", [k for k, s in self.states().items() if s == "done"])
        self.play(2495)
        v = self.view()
        self.assertEqual((self.states()["copy"], self.states()["delete"]), ("now", "todo"))
        self.assertEqual((v["text"], v["bar"]["done"], v["bar"]["size"]), ("Copying the results to this PC.", 30_000_000, 40_000_000))
        self.play(2503)
        self.assertIn("Deleting the rented machine", self.view()["text"])

        self.play(2510)
        v = self.view(active=False, succeeded=True)
        self.assertEqual({x["state"] for x in v["list"]}, {"done"})
        took = {x["key"]: x["took"] for x in v["list"]}
        self.assertEqual(took, {"offer": 8, "machine": 60, "connect": 10, "upload": 1500, "install": 142, "download": 40,
                                "calibrate": 80, "outputs": 600, "measure": 40, "copy": 20, "delete": 10})
        self.assertEqual(sum(took.values()), 2510)
        self.assertNotIn("text", v)

    def test_the_app_was_closed_for_a_while(self):
        self.play(100)
        self.tracker = self.new()  # opened again at once: it goes on where it was
        self.assertEqual((self.tracker.now, self.tracker.seen["connect"]), ("upload", self.t0 + 68))
        self.play(300)
        self.assertIsNotNone(self.view()["bar"]["left_s"])
        with open(self.log, "ab") as f:  # and now for 25 minutes
            while self.left and self.left[0][0] <= 1800:
                f.write(self.left.pop(0)[1].encode())
        self.at = 1800
        self.tracker = self.new()
        self.tracker.read(self.log, self.t0 + self.at)
        v = {x["key"]: x for x in self.view()["list"]}
        self.assertEqual((v["calibrate"]["state"], v["calibrate"]["took"]), ("now", None))  # nobody saw when it began
        self.assertEqual((v["upload"]["state"], v["upload"]["took"]), ("done", None))
        self.assertEqual(v["connect"]["took"], 10)
        raw = self.log.read_bytes()
        times = self.tracker.line_times(0, raw)
        self.assertEqual(len(times), raw.count(b"\n"))
        self.assertEqual((times[0], times[2]), (self.t0 + 1, self.t0 + 5))
        self.assertIsNone(times[-1])
        self.play(2510)
        self.assertEqual({x["key"]: x["took"] for x in self.view(active=False, succeeded=True)["list"]}["outputs"], 600)

    def test_a_run_that_was_stopped(self):
        self.play(500)
        states = self.states(active=False)
        self.assertEqual((states["connect"], states["upload"], states["install"], states["delete"]),
                         ("done", "stopped", "missed", "missed"))

    def test_a_rental_is_deleted_after_a_failure_too(self):
        def states(text, **how):
            t = steps.Tracker(None, "vast", self.plan, started=0)
            t.feed(text, 1)
            return {x["key"]: x["state"] for x in t.view(**{"active": False, "succeeded": False, "ended": 9, **how})["list"]}
        failed = "Vast instance 5 created (x)\n[mqo] step: installing\nrunning\n[mqo] step: testing\nfailed\n[mqo] step: deleting the machine\n"
        s = states(failed)
        self.assertEqual((s["install"], s["calibrate"], s["delete"]), ("done", "stopped", "stopped"))
        self.assertEqual(states(failed, active=True)["calibrate"], "stopped")
        s = states(failed + "[mqo] step: the machine is deleted\n")
        self.assertEqual((s["calibrate"], s["delete"]), ("stopped", "done"))
        copied = "[mqo] step: copying results\n[mqo] step: deleting the machine\n[mqo] step: the machine is deleted\n"
        self.assertEqual(states(copied)["copy"], "stopped")  # the job failed, so not all of it came
        self.assertEqual(states(copied, active=True)["copy"], "done")
        self.assertEqual(states(copied, succeeded=True)["copy"], "done")
        info = jobs.parse_log(failed + "[mqo] step: the machine is deleted\n")
        self.assertEqual(info["phase"], "Deleting the machine")

    def test_two_files(self):
        t = steps.Tracker(None, "vast", self.plan, started=0)
        t.feed("[mqo] step: to upload: 2 file(s), 300 bytes, about 0.00 hours at 20 Mbit/s (a guess)\n"
               "[mqo] step: upload 1/2 a [1] 2/3.bin 0/100 bytes\n", 0)
        t.feed("[mqo] step: upload 1/2 a [1] 2/3.bin 100/100 bytes\n[mqo] step: upload 2/2 b 0/200 bytes\n", 10)
        t.feed("[mqo] step: upload 2/2 b 100/200 bytes\n", 20)
        v = t.view(active=True, succeeded=False, ended=None, at=20)
        self.assertEqual((v["bar"]["done"], v["bar"]["size"], v["bar"]["speed"], v["bar"]["left_s"]), (200, 300, 10, 10))
        self.assertIn("Copying b (file 2 of 2)", v["text"])

    def test_the_engines_own_lines_are_understood(self):
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            progress.step(progress.upload_line(1, 2, "a\nb.safetensors", 5, 10))
            progress.step(progress.copy_line("models", 5))
            progress.step(progress.copy_line("results", 5, 9))
        self.assertEqual([steps.step_line(line)[0] for line in out.getvalue().splitlines()], ["upload", "copied", "copied"])
        with contextlib.redirect_stdout(io.StringIO()) as out:
            log = progress.Follower()
            log.since = time.monotonic() - 125
            log.show("", "")
        self.assertEqual(steps.step_line(out.getvalue().strip())[0], "quiet")
        doc = (jobs.PROJECT / "docs" / "CONTRACTS.md").read_text(encoding="utf-8")
        self.assertEqual(doc.count("\n[mqo] step: "), len(steps._LINES) )


class OldLogTest(unittest.TestCase):
    OLD = ("Offer 311: RTX 5090, $0.500/hour; estimate 3.00 hours, $1.50 (limit $2.00)\nVast instance 900 created (mqo-v-0123abcd)\n"
           "Instance rate $0.510/hour (used for the spend cap)\n"
           "starting\nCloning\nstarting\nCloning\nCollecting torch\nrunning\nCollecting torch\n[mqo] calibration run 1/3 seed=1\n"
           "running\nCollecting torch\n[mqo] calibration run 1/3 seed=1\n[mqo] measured 11/120 layers\n")

    def test_the_steps_it_has(self):
        t = steps.Tracker(None, "vast", steps.plan_for("run", "vast", None), started=0)
        t.feed(self.OLD, None)
        self.assertEqual(t.now, "measure")
        t.feed("complete\n[mqo] measured 11/120 layers\n[mqo] measured 120/120 layers\n[mqo] done: D:/x\n", None)
        v = t.view(active=False, succeeded=True, ended=9)
        self.assertEqual([(x["key"], x["state"], x["took"]) for x in v["list"]], [
            (k, "done", None) for k in ("offer", "machine", "install", "calibrate", "measure", "copy")])

    def test_a_repeated_status_word_does_not_undo_the_step(self):
        info = jobs.parse_log(self.OLD + "running\nCollecting torch\n")
        self.assertEqual((info["phase"], info["step"], info["steps"]), ("Measuring layers", 11, 120))

    def test_a_job_for_this_pc(self):
        job = {"model": {"source": "hf:a/b/c.safetensors"}, "recipe": "r.json"}
        t = steps.Tracker(None, "local", steps.plan_for("run", "local", job), started=0)
        self.assertEqual(t.plan, ["start", "download", "calibrate", "measure", "build", "verify"])
        t.feed("[mqo] step: downloading model files\n", 3)
        self.assertIn("are not downloaded again", t.view(active=True, succeeded=False, ended=None, at=4)["text"])
        t.feed("running\ncomplete\n[mqo] calibration run 1/1 seed=1\n", 5)  # no machine: these words mean nothing here
        self.assertEqual(t.now, "calibrate")
        t.feed("[mqo] measured 5/5 layers\n", 9)
        self.assertEqual(t.now, "build")
        t.feed("[mqo] wrote D:/x.safetensors (5 bytes)\n[mqo] verify mix seed=1\n", 20)
        v = t.view(active=True, succeeded=False, ended=None, at=30, hours=4)
        self.assertEqual((t.now, v["list"][-1]["took"]), ("verify", 10))
        self.assertNotIn("limits", v)

    def test_plans(self):
        self.assertEqual(steps.plan_for("inspect", "local", None), [])
        self.assertEqual(steps.plan_for("depth", "local", {}), ["start", "blocks"])
        self.assertEqual(steps.plan_for("run", "instance", {"compare": {"models": [{"source": "hf:a/b/c"}]}}),
                         ["offer", "connect", "install", "download", "compare", "copy"])
        for odd in ({"model": 3}, {"measure": []}, {"extra_files": "x"}, {"compare": 1}, {"input_files": [1]}):
            self.assertIsInstance(steps.plan_for("run", "vast", odd), list)
        self.assertEqual([steps.limit_hours(j) for j in (None, {}, {"vast": {"max_hours": 2}}, {"vast": {"max_hours": True}})], [4, 4, 2, 4])

    def test_damaged_files_do_not_matter(self):
        with tempfile.TemporaryDirectory() as d:
            (Path(d) / "steps.json").write_text('{"now": "x"}', encoding="utf-8")
            (Path(d) / "log_times.txt").write_text("5 nonsense\n", encoding="utf-8")
            t = steps.Tracker(Path(d), "vast", ["offer"], started=1.0)
            t.read(Path(d) / "log.txt", 2.0)  # no log yet
            self.assertEqual((t.now, t.seen), ("offer", {"offer": 1.0}))


class ManagerTest(Base):
    DONE = "[mqo] step: copying results\n[mqo] done: /root/mqo-own/0123abcd/results\n"

    def test_it_never_says_done_while_the_job_runs(self):
        rec = self.run_job()
        self.log(rec, OFFER + "complete\n[mqo] done: /root/mqo-own/0123abcd/results\n")
        self.assertEqual(self.m.summary(rec)["progress"]["phase"], "Copying results")
        d = self.m.detail(rec["id"])
        self.assertEqual(next(x["title"] for x in d["steps"]["list"] if x["state"] == "now"), "Copying results")
        self.assertEqual(len(d["log"]["times"]), d["log"]["text"].count("\n"))
        self.assertTrue(all(isinstance(t, float) for t in d["log"]["times"]))
        self.end(rec)
        self.assertEqual(self.m.summary(rec)["progress"]["phase"], "Done")
        d = self.m.detail(rec["id"])
        self.assertEqual({x["state"] for x in d["steps"]["list"]}, {"done"})
        self.assertNotIn("text", d["steps"])

    def test_results_that_did_not_come_are_not_done_either(self):
        rec = self.run_job()
        self.log(rec, OFFER + "complete\n[mqo] done: /root/mqo-own/0123abcd/results\n")
        self.end(rec, 1)
        self.assertEqual(self.m.summary(rec)["progress"]["phase"], "Copying results")

    def test_the_last_line_does_not_take_it_back_to_the_copy(self):
        rec = self.run_job()
        self.log(rec, OFFER + "complete\n[mqo] step: copying results\n[mqo] step: deleting the machine\n")
        self.assertEqual(self.m.summary(rec)["progress"]["phase"], "Deleting the machine")
        self.log(rec, OFFER + "complete\n[mqo] step: copying results\n[mqo] step: deleting the machine\n[mqo] done: D:/runs/x\n")
        self.assertEqual(self.m.summary(rec)["progress"]["phase"], "Finishing")

    def test_a_job_on_this_pc_is_finishing(self):
        rec = self.run_job(self.job_file(target="local"))
        self.log(rec, "[mqo] done: D:/runs/x\n")
        self.assertEqual(self.m.summary(rec)["progress"]["phase"], "Finishing")

    def test_what_is_written_down_and_taken_away(self):
        rec = self.run_job()
        self.assertEqual((rec["plan"][0], rec["max_hours"]), ("offer", 2))
        self.log(rec, OFFER)
        self.m.refresh()
        folder = self.m.jobs_dir / rec["id"]
        self.assertTrue((folder / "steps.json").is_file() and (folder / "log_times.txt").is_file())
        again = jobs.JobManager(self.data)
        self.addCleanup(again.close)
        self.assertEqual(again.detail(rec["id"])["steps"]["list"][1]["title"], "Connecting")
        self.assertNotIn("steps", self.m.detail(self.run_job(None, "--dry-run")["id"]))
        self.end(rec)
        self.m.remove(rec["id"])
        self.assertFalse(folder.exists() or rec["id"] in self.m._trackers)

    def test_the_time_and_cost_of_the_users_instance_count_from_its_first_use(self):
        rec = self.run_job()
        self.log(rec, OFFER)
        limits = self.m.detail(rec["id"])["steps"]["limits"]
        self.assertEqual((limits["limit_s"], limits["limit_usd"]), (7200, 3.0))

    def test_a_job_from_before_this_version(self):
        rec = self.run_job()
        for key in ("plan", "max_hours"):
            rec.pop(key)
        self.end(rec)
        self.m._trackers.clear()
        folder = self.m.jobs_dir / rec["id"]
        for name in ("steps.json", "log_times.txt"):
            (folder / name).unlink(missing_ok=True)
        rec.update(started=time.time() - 9000, ended=time.time() - 5000)
        self.log(rec, OFFER + "running\n[mqo] calibration run 1/1 seed=1\ncomplete\n[mqo] done: D:/x\n")
        d = self.m.detail(rec["id"])
        self.assertEqual([x["key"] for x in d["steps"]["list"]], ["offer", "connect", "calibrate", "copy"])
        self.assertTrue(all(t is None for t in d["log"]["times"][1:]))

    def test_trouble_with_the_steps_does_not_stop_the_tracking(self):
        rec = self.run_job()
        with mock.patch.object(steps.Tracker, "feed", side_effect=RuntimeError("x")), contextlib.redirect_stderr(io.StringIO()):
            self.log(rec, OFFER)
            self.assertNotIn("steps", self.m.detail(rec["id"]))
            self.assertEqual(self.end(rec)["status"], "succeeded")


if __name__ == "__main__":
    unittest.main()
