"""The app's side of a run on the user's own vast.ai instance. No job process is started, no network, no GPU: the
job's process is a stand-in and any call to the vast.ai account fails the test unless the test fakes it."""
import json
import os
import sys
import tempfile
import time
import types
import unittest
from pathlib import Path
from unittest import mock

import test_guide as tg
from mqo.app import guide, jobs, server, vastacct

MINE = 4711
OFFER = (f"Your instance {MINE}: RTX 5090, $0.412/hour; estimate 1.50 hours, $0.62 (limit $3.00)\n"
         "Run folder on your instance: /root/mqo-own/0123abcd\n")
LEFT = f"Your instance {MINE} was left running; it keeps costing money until you stop it on vast.ai\n"
UNSURE = f"Could not confirm that the job on your instance {MINE} has stopped\n"


REAL_LABEL = jobs.JobManager._own_label


def no_network(*_a, **_k):
    raise AssertionError("a test reached the vast.ai account")


class FakeProc:
    """Stands in for the job's process: alive until the test ends it."""
    count = 0

    def __init__(self, cmd, **kwargs):
        FakeProc.count += 1
        self.pid, self.code = 4_000_000_000 + FakeProc.count, None
        self.cmd, self.env = cmd, kwargs["env"]

    def poll(self):
        return self.code

    def kill(self):
        self.code = 1


class Base(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.data = Path(tmp.name).resolve()
        (self.data / "settings.json").write_text(json.dumps({"python": sys.executable, "max_local": 1}),
                                                 encoding="utf-8")
        self.procs, self.stops, self.stop_answers, self.destroyed, self.labels = [], [], [], [], {}

        def popen(cmd, **kwargs):
            self.procs.append(FakeProc(cmd, **kwargs))
            return self.procs[-1]

        def own_stop(_manager, rec, state_file):
            self.stops.append((rec["id"], Path(state_file)))
            return self.stop_answers.pop(0) if self.stop_answers else None

        for patcher in (mock.patch.object(jobs.subprocess, "Popen", popen),
                        mock.patch.object(jobs.JobManager, "_run_own_stop", own_stop),
                        mock.patch.object(jobs, "OWN_STOP_WAIT_S", 0),
                        mock.patch.object(jobs.JobManager, "_own_label", staticmethod(lambda i: self.labels.get(i, ""))),
                        mock.patch.object(vastacct, "_call", no_network)):
            patcher.start()
            self.addCleanup(patcher.stop)
        self.m = jobs.JobManager(self.data)
        self.addCleanup(self.m.close)

    def job_file(self, name="own", target="instance", instance_id=MINE, **vast):
        path = self.data / f"{name}.json"
        v = {"max_total_usd": 3, "max_hours": 2, **vast}
        if instance_id is not None:
            v["instance_id"] = instance_id
        path.write_text(json.dumps({"name": name, "target": target, "vast": v}), encoding="utf-8")
        return path

    def run_job(self, path=None, *args):
        path = path or self.job_file()
        return self.m.submit("run", [str(path), *args], job_file=str(path))

    def log(self, rec, text):
        with open(self.m.jobs_dir / rec["id"] / "log.txt", "a", encoding="utf-8") as f:
            f.write(text)

    def state(self, rec, state="active"):
        jobs.write_json(self.m.jobs_dir / rec["id"] / jobs.OWN_STATE,
                        {"schema": "mqo/1", "kind": "own_run", "instance_id": MINE, "host": "h", "port": 1,
                         "run_id": "0123abcd", "state": state})

    def end(self, rec, code=0):
        self.m.procs[rec["id"]].code = code
        self.m.refresh()
        self.finish_stop(rec)
        return self.m.get(rec["id"])

    def finish_stop(self, rec):
        thread = self.m._own_stops.get(rec["id"])
        if thread:
            thread.join(10)
            self.assertFalse(thread.is_alive())


class ReadingTest(unittest.TestCase):
    def test_only_a_positive_whole_number_is_an_instance(self):
        for value in (True, False, 0, -1, "5", 5.0, None):
            self.assertIsNone(jobs.own_instance_id({"vast": {"instance_id": value}}), value)
        self.assertEqual(jobs.own_instance_id({"vast": {"instance_id": 5}}), 5)
        self.assertIsNone(jobs.own_instance_id({"vast": [5]}))

    def test_the_log_lines_of_a_run_on_the_users_instance(self):
        info = jobs.parse_log(OFFER)
        self.assertEqual((info["own_instance"], info["gpu"], info["rate"], info["estimate_usd"], info["limit_usd"]),
                         (MINE, "RTX 5090", 0.412, 0.62, 3.0))
        self.assertEqual(info["run_folder"], "/root/mqo-own/0123abcd")
        self.assertNotIn("instance", info)  # "instance" is a rental's, which the app may destroy
        info = jobs.parse_log(OFFER + "Remote run reached its time or spend limit\n" + LEFT)
        self.assertTrue(info["capped"] and info["own_left"])
        self.assertNotIn("error", info)
        self.assertNotIn("instance", info)
        self.assertTrue(jobs.parse_log(UNSURE)["own_unconfirmed"])
        self.assertNotIn("error", jobs.parse_log(f"[mqo-app] own-stop: {UNSURE}[mqo-app] own-stop: mqo: error: x\n"))


class CostTest(Base):
    def test_the_cost_of_an_earlier_run_on_the_same_instance_is_not_this_ones(self):
        rec = self.run_job()
        folder = Path(rec["run_dir"])
        folder.mkdir(parents=True)
        self.log(rec, OFFER)  # its run folder is /root/mqo-own/0123abcd
        for run_id, shown in (("89abcdef", None), (None, None), ("0123abcd", 0.7)):
            jobs.write_json(folder / "remote_run.json", {"instance_id": MINE, "run_id": run_id, "cost_usd": 0.7})
            self.assertEqual(self.m.summary(rec).get("cost_final"), shown, run_id)


class RentalLabelTest(Base):
    def test_a_machine_an_optimizer_job_rented_is_not_the_users_own(self):
        self.labels[MINE] = "mqo-flux-0123abcd"
        for args in ((), ("--dry-run",), ("--force-local",)):
            with self.subTest(args), self.assertRaisesRegex(ValueError, "was rented by an optimizer job"):
                self.run_job(None, *args)
        path = self.job_file()
        with self.assertRaisesRegex(ValueError, "was rented by an optimizer job"):
            self.m.submit("calibrate", [str(path)], job_file=str(path))
        self.assertEqual((self.m.jobs, self.procs, list(self.m.jobs_dir.iterdir()), self.m.own_instances()), ({}, [], [], set()))

    def test_a_label_of_the_users_is_fine_and_is_asked_again_later(self):
        self.labels[MINE] = "my box"
        rec = self.run_job()
        self.assertEqual(rec["status"], "running")
        self.end(rec)
        self.labels[MINE] = "mqo-flux-0123abcd"
        self.m._labels[MINE] = (time.monotonic() - 31, "my box")
        with self.assertRaisesRegex(ValueError, "was rented by an optimizer job"):
            self.run_job()

    def test_without_an_answer_from_vast_ai_nothing_runs_on_it(self):
        with mock.patch.object(jobs.JobManager, "_own_label", side_effect=vastacct.VastAccountError("HTTP 500")):
            with self.assertRaisesRegex(ValueError, "vast.ai did not say what instance 4711 is.*HTTP 500"):
                self.run_job()
            self.assertEqual(self.m.jobs, {})
            self.assertEqual(self.run_job(None, "--force-local")["target"], "local")  # this PC does the work
            # nobody said that it is the user's own, so a rental stays one the app can destroy, and it is asked again
            self.assertNotIn(MINE, self.m.own_instances())
            with self.assertRaisesRegex(ValueError, "did not say what instance 4711 is"):
                self.run_job()

    def test_the_label_comes_from_the_account(self):
        with mock.patch.object(vastacct, "instances", return_value=[{"id": 1, "label": "x"}, {"id": MINE, "label": "mqo-a"}]):
            self.assertEqual([REAL_LABEL(MINE), REAL_LABEL(5)], ["mqo-a", ""])


class SubmitTest(Base):
    def test_it_starts_at_once_and_is_not_a_rental(self):
        first = self.m.submit("calibrate", ["a.json"])  # takes the one local slot
        rec = self.run_job()
        self.assertEqual((first["status"], rec["status"], rec["heavy"], rec["own_instance"]),
                         ("running", "running", False, MINE))
        self.assertNotIn("vast_label_prefix", rec)
        self.assertNotIn("vast_label", rec)
        self.assertNotIn("vast_label_prefix", self.run_job(self.job_file("o2", instance_id=5, label="mqo-x")))

    def test_the_environment_of_the_run(self):
        inherited = {"MQO_EXPECT_INSTANCE": "1", "MQO_OWN_STATE": "x", "MQO_NO_RENT": "1"}
        self.m.settings["max_local"] = 9  # so that every job here starts at once
        with mock.patch.dict(os.environ, inherited):
            rec = self.run_job()
            env = self.procs[-1].env
            self.assertEqual(env["MQO_NO_RENT"], "1")
            self.assertEqual(env["MQO_EXPECT_INSTANCE"], str(MINE))
            self.assertEqual(Path(env["MQO_OWN_STATE"]), self.m.jobs_dir / rec["id"] / jobs.OWN_STATE)
            for path, more in ((self.job_file("pc", "local", None), ()), (self.job_file("v", "vast", None), ()),
                               (self.job_file("f"), ("--force-local",))):
                started = len(self.procs)
                self.assertEqual(self.run_job(path, *more)["status"], "running", path)  # nor is it refused
                self.assertEqual(len(self.procs), started + 1, path)
                env = self.procs[-1].env
                self.assertNotIn("MQO_EXPECT_INSTANCE", env, path)
                self.assertNotIn("MQO_OWN_STATE", env, path)

    def test_forced_local_and_other_commands_run_on_this_pc(self):
        forced = self.run_job(self.job_file("f"), "--force-local")
        self.assertEqual((forced["target"], forced["heavy"]), ("local", True))
        path = self.job_file("d")
        depth = self.m.submit("depth", [str(path)], job_file=str(path))
        self.assertEqual((depth["heavy"], depth["target"], depth["own_instance"]), (True, "local", MINE))

    def test_one_active_job_per_instance(self):
        rec = self.run_job()
        with self.assertRaisesRegex(ValueError, f"instance {MINE} is already"):
            self.run_job(self.job_file("other"))
        self.run_job(self.job_file("plan"), "--dry-run")  # a dry run uses nothing
        self.run_job(self.job_file("another", instance_id=12))
        self.assertEqual(self.m.claimed_instances(), {MINE, 12})
        self.end(rec)
        self.run_job(self.job_file("other"))

    def test_a_job_that_names_no_instance_is_refused(self):
        for bad in (None, True, "4711", 0):
            with self.assertRaisesRegex(ValueError, "which instance"):
                self.run_job(self.job_file("bad", instance_id=bad))
        self.assertFalse(self.m.jobs)

    def test_a_typed_command_is_tracked_as_that_instance(self):
        path = self.job_file()
        rec = self.m.submit("run", [str(path)], rent_ok=False)
        self.assertEqual((rec["target"], rec["own_instance"], rec["heavy"]), ("instance", MINE, False))

    def test_a_job_file_changed_after_submit_does_not_run(self):
        for before, after in ((dict(), dict(instance_id=12)), (dict(), dict(target="vast")),
                              (dict(), dict(target="local")), (dict(target="local"), dict()),
                              (dict(target="vast"), dict())):
            path = self.job_file("c", **before)
            with mock.patch.object(self.m, "refresh"):
                rec = self.run_job(path)
            self.job_file("c", **after)
            started = len(self.procs)
            self.m.refresh()
            self.assertEqual((self.m.get(rec["id"])["status"], len(self.procs)), ("failed", started), (before, after))
            self.assertIn("Start it again", rec["error"])

    def test_a_run_stopped_at_its_limit_has_not_succeeded(self):
        rec = self.run_job()
        self.log(rec, OFFER + "Remote run reached its time or spend limit\n" + LEFT)
        self.state(rec, "ended")
        done = self.end(rec)
        self.assertEqual(done["status"], "failed")
        self.assertIn("spend limit", done["error"])
        self.assertNotIn("own_stop", done)
        self.assertFalse(self.stops)

    def test_what_the_page_is_told_about_the_job(self):
        rec = self.run_job()
        rec["started"] = time.time() - 3600
        self.log(rec, OFFER)
        out = self.m.summary(rec)
        self.assertNotIn("instance", out["progress"])
        self.assertEqual(out["progress"]["own_instance"], MINE)
        self.assertAlmostEqual(out["cost_so_far"], 0.412, places=2)


class OwnStopTest(Base):
    def setUp(self):
        super().setUp()
        self.m._vast_instances = no_network  # the rental search never runs for these jobs
        self.m._vast_destroy = lambda _va, i: self.destroyed.append(i)

    def test_end_at_once_stops_the_job_on_the_instance_and_leaves_the_instance(self):
        rec = self.run_job()
        self.log(rec, OFFER)
        self.state(rec)
        self.m.kill(rec["id"])
        self.m.refresh()
        self.finish_stop(rec)
        rec = self.m.get(rec["id"])
        self.assertEqual(rec["status"], "killed")
        self.assertEqual(rec["own_stop"], {"state": "stopped", "tries": 1, "error": None})
        self.assertEqual(self.stops, [(rec["id"], self.m.jobs_dir / rec["id"] / jobs.OWN_STATE)])
        self.assertNotIn("cleanup", rec)
        self.assertFalse(self.m._cleanups)
        self.m._vast_cleanup(rec["id"], rounds=1, wait_s=0)  # even asked for by hand it does nothing
        self.assertFalse(self.destroyed)

    def test_a_runner_that_died_is_tried_a_bounded_number_of_times(self):
        rec = self.run_job()
        self.state(rec)
        self.stop_answers = ["no route", "no route", "no route", "never asked"]
        done = self.end(rec, code=1)
        self.assertEqual(done["own_stop"], {"state": "failed", "tries": jobs.OWN_STOP_TRIES, "error": "no route"})
        self.assertEqual(len(self.stops), jobs.OWN_STOP_TRIES)

    def test_nothing_to_stop(self):
        self.end(self.run_job(self.job_file("a")), code=2)  # refused before anything was started: no state file
        rec = self.run_job(self.job_file("b"))
        self.state(rec, "ended")
        self.end(rec, code=1)
        self.assertFalse(self.stops)

    def test_an_unreadable_state_file_is_reported_not_ignored(self):
        rec = self.run_job()
        (self.m.jobs_dir / rec["id"] / jobs.OWN_STATE).write_text("{", encoding="utf-8")
        self.stop_answers = ["bad state file"] * 3
        self.assertEqual(self.end(rec, code=1)["own_stop"]["state"], "failed")

    def test_a_stop_cut_short_goes_on_at_the_next_start(self):
        rec = self.run_job()
        self.state(rec)
        self.stop_answers = ["no route"]
        self.m._stop.set()  # the app is quitting
        self.assertEqual(self.end(rec, code=1)["own_stop"]["state"], "cut short")
        again = jobs.JobManager(self.data)
        self.addCleanup(again.close)
        again.start()
        again._own_stops[rec["id"]].join(10)
        self.assertEqual(again.get(rec["id"])["own_stop"]["state"], "stopped")

    def test_a_runner_that_died_while_the_app_was_closed(self):
        rec = self.run_job()
        self.log(rec, OFFER)
        self.state(rec)  # the record says running, the job's process is gone
        again = jobs.JobManager(self.data)
        self.addCleanup(again.close)
        again._vast_instances = no_network
        again.start()
        again.refresh()
        again._own_stops[rec["id"]].join(10)
        found = again.get(rec["id"])
        self.assertNotIn(found["status"], jobs.ACTIVE)
        self.assertEqual(found["own_stop"]["state"], "stopped")
        self.assertEqual(len(self.stops), 1)
        self.assertNotIn("cleanup", found)
        self.assertFalse(again._cleanups)

    def test_a_job_is_not_removed_while_it_is_being_stopped(self):
        rec = self.run_job()
        self.end(rec)
        self.m._own_stops[rec["id"]] = types.SimpleNamespace(is_alive=lambda: True, join=lambda _t=None: None)
        with self.assertRaisesRegex(ValueError, "still stopping"):
            self.m.remove(rec["id"])
        del self.m._own_stops[rec["id"]]
        self.m.remove(rec["id"])


class OwnStopCommandTest(unittest.TestCase):
    def test_the_command_and_its_log(self):
        with tempfile.TemporaryDirectory() as d:
            m = jobs.JobManager(Path(d))
            (m.jobs_dir / "x").mkdir()
            asked = {}

            def run(cmd, **kwargs):
                asked.update(cmd=cmd, **kwargs)
                return types.SimpleNamespace(returncode=asked["code"], stdout="", stderr="mqo: error: no route\n")

            with mock.patch.object(jobs.subprocess, "run", run):
                asked["code"] = 1
                why = m._run_own_stop({"id": "x", "python": "py.exe"}, Path("C:/s.json"))
                self.assertEqual(why, "mqo: error: no route")
                asked["code"] = 0
                self.assertIsNone(m._run_own_stop({"id": "x", "python": "py.exe"}, Path("C:/s.json")))
            self.assertEqual(asked["cmd"], ["py.exe", "-m", "mqo", "own-stop", "--state", str(Path("C:/s.json"))])
            self.assertEqual(asked["env"]["MQO_NO_RENT"], "1")
            self.assertTrue(0 < asked["timeout"] <= 300)
            log = (m.jobs_dir / "x" / "log.txt").read_text(encoding="utf-8")
            self.assertIn("[mqo-app] own-stop: mqo: error: no route", log)
            self.assertNotIn("error", jobs.parse_log(log))


class NeverDestroyedTest(Base):
    def account(self):
        gone = []
        return gone, types.SimpleNamespace(destroy=gone.append)

    def test_the_gate_refuses_every_instance_a_job_names_as_the_users_own(self):
        rec = self.run_job(self.job_file("dry"), "--dry-run")
        from_log = self.m.submit("calibrate", ["a.json"])
        self.log(from_log, "Your instance 12 was left running; it keeps costing money until you stop it on vast.ai\n")
        self.m.summary(from_log)
        jobs.write_json(self.m.jobs_dir / rec["id"] / jobs.OWN_STATE, {"instance_id": 13, "state": "ended"})
        gone, account = self.account()
        for own in (MINE, str(MINE), 13):
            with self.assertRaisesRegex(ValueError, "your own"):
                self.m._vast_destroy(account, own)
        # A log also holds what a rented machine printed: it cannot make a rental the user's own.
        self.m._vast_destroy(account, 12)
        self.m._vast_destroy(account, 99)
        self.assertEqual(gone, [12, 99])

    def rental(self, **more):
        path = self.data / "rent.json"
        path.write_text(json.dumps({"name": "rent", "target": "vast", **more}), encoding="utf-8")
        rec = self.m.submit("run", [str(path)], job_file=str(path))
        self.m.procs[rec["id"]].code = 1
        self.m.refresh()
        return self.m.get(rec["id"])

    def test_the_rental_search_leaves_the_users_instance_even_with_a_rentals_label(self):
        self.run_job()
        rec = self.rental()
        gone, _ = self.account()
        self.m._vast_instances = lambda _va: [{"id": MINE, "label": "mqo-rent-0123abcd", "start_date": time.time()},
                                              {"id": 8, "label": "mqo-rent-4567abcd", "start_date": time.time()}]
        with mock.patch.object(vastacct, "destroy", gone.append):
            self.m._vast_cleanup(rec["id"], rounds=1, wait_s=0)
        self.assertEqual(gone, [8])

    def test_a_rental_without_a_start_date_counts_as_started_with_its_job(self):
        own = self.run_job()  # MINE is the user's own
        rec = self.rental()
        self.m._vast_instances = lambda _va: [{"id": 7, "label": "mqo-rent-0123abcd", "start_date": None},
                                              {"id": 8, "label": "mqo-rent-4567abcd"},
                                              {"id": 9, "label": "mqo-other-4567abcd"}, {"id": 10, "label": None},
                                              {"id": MINE, "label": "mqo-rent-89ababcd"}]
        self.m._vast_destroy = lambda _va, i: self.destroyed.append(i)
        self.m._vast_cleanup(rec["id"], rounds=1, wait_s=0)
        self.assertEqual((self.destroyed, rec["cleanup"]["state"]), ([7, 8], "done"))
        self.assertEqual(self.m.get(own["id"])["own_instance"], MINE)

    def test_such_a_rental_waits_while_a_new_run_of_the_job_has_not_logged_its_own(self):
        rec = self.rental()
        new = self.m.submit("run", rec["args"], job_file=rec["job_file"])
        self.m._vast_instances = lambda _va: [{"id": 7, "label": "mqo-rent-0123abcd", "start_date": None}]
        self.m._vast_destroy = lambda _va, i: self.destroyed.append(i)
        self.m._vast_cleanup(rec["id"], rounds=1, wait_s=0)
        self.assertEqual((self.destroyed, rec["cleanup"]["state"]), ([], "cut short"))
        self.log(new, "Vast instance 7 created (mqo-rent-0123abcd)\n")  # it is the new run's
        self.m._vast_cleanup(rec["id"], rounds=1, wait_s=0)
        self.assertEqual((self.destroyed, rec["cleanup"]["state"]), ([], "done"))


class AccountViewTest(Base):
    def test_which_instances_can_be_picked_and_which_were(self):
        app = server.App(0, self.data)
        self.addCleanup(app.manager.close)
        path = self.job_file()
        first = app.manager.submit("run", [str(path)], job_file=str(path))
        other = self.job_file("plan")  # a newer job that is over does not hide the one that is still running
        plan = app.manager.submit("run", [str(other), "--dry-run"], job_file=str(other))
        plan["created"] = first["created"] + 1
        app.manager.procs[plan["id"]].code = 0
        app.manager.refresh()
        self.assertEqual([j["name"] for j in app.manager.list()], ["plan", "own"])
        running = {"actual_status": "running"}
        listed = [{"id": MINE, "label": None, **running}, {"id": 2, "label": "mqo-a-0123abcd", **running},
                  {"id": 3, "label": "mine", "actual_status": "exited"}, {"id": 4, "label": None, **running}]
        with mock.patch.object(vastacct, "instances", lambda: [dict(i) for i in listed]), \
                mock.patch.object(vastacct, "balance", lambda: 5.0):
            view = app.vast_view()
        why = {i["id"]: i["why_not"] for i in view["instances"]}
        self.assertEqual(why[MINE], "a job here is using it")
        self.assertIn("mqo-", why[2])
        self.assertEqual(why[3], "it is not running")
        self.assertIsNone(why[4])
        picked = {i["id"]: i["picked"] for i in view["instances"]}
        self.assertEqual(picked[MINE]["name"], "own")
        self.assertIsNone(picked[4])
        self.assertEqual(app.guide.instances()[1], None)  # New job checks against this look, without asking again


class CheckTest(tg.Base):
    def setUp(self):
        super().setUp()
        self.listed, self.asked, self.fail = [{"id": MINE, "actual_status": "running", "label": "mine"}], 0, None
        for patcher in (mock.patch.object(vastacct, "instances", self.instances),
                        mock.patch.object(vastacct, "_call", no_network)):
            patcher.start()
            self.addCleanup(patcher.stop)

    def instances(self):
        self.asked += 1
        if self.fail:
            raise vastacct.VastAccountError(self.fail)
        return [dict(i) for i in self.listed]

    def run_check(self, target="instance", level="block", action="run", **vast):
        v = {"instance_id": MINE, "max_total_usd": 3, "max_hours": 2, **vast}
        obj = tg.job(target=target, vast={k: x for k, x in v.items() if x is not None})
        origin = self.origin(self.own(obj))
        self.guide._account = None  # a fresh look, as after the kept one is too old
        found = self.check(origin, action=action)
        return [p["text"] for p in found["problems"] if p["step"] == "where" and p["level"] == level]

    def test_a_running_instance_of_the_users_is_fine(self):
        self.assertEqual(self.run_check(), [])
        self.assertEqual(self.run_check(level="warn"), [])

    def test_what_blocks_start(self):
        self.assertIn("Choose your vast.ai instance.", self.run_check(instance_id=None))
        self.assertIn("not on your vast.ai account any more", self.run_check(instance_id=12)[0])
        for change, why in (({"actual_status": "exited"}, "not running"), ({"label": "mqo-a-1"}, "mqo-")):
            self.listed = [{"id": MINE, "actual_status": "running", "label": "mine", **change}]
            self.assertIn(why, self.run_check()[0])
        self.listed = [{"id": MINE, "actual_status": "running"}]
        with mock.patch.object(self.manager, "claimed_instances", lambda: {MINE}):
            self.assertIn("a job here is using it", self.run_check()[0])
        self.assertIn("total cost", self.run_check(max_total_usd=None)[0])
        self.assertIn("hours", self.run_check(max_hours=0)[0])
        self.assertIn("send_tokens", self.run_check(send_tokens="no")[0])
        with mock.patch.object(guide, "_vast_key", lambda: False):
            self.assertIn("No vast.ai key", self.run_check()[0])

    def test_an_account_that_cannot_be_read_is_a_warning(self):
        self.fail = "HTTP 500"
        self.assertEqual(self.run_check(), [])
        self.assertIn("could not be read", self.run_check(level="warn")[0])

    def test_offer_settings_and_this_pc_are_not_checked(self):
        self.assertEqual(self.run_check(max_dph=None, gpu_names=[]), [])
        self.assertEqual(self.run_check(action="measure", instance_id=None), [])

    def test_the_account_is_not_asked_for_every_keystroke(self):
        origin = self.origin(self.own(tg.job(target="instance", vast={"instance_id": MINE})))
        for _ in range(3):
            self.check(origin)
        self.assertEqual(self.asked, 1)

    def test_the_files_are_uploaded_as_for_a_rental(self):
        obj = tg.job(target="instance", vast={"instance_id": MINE},
                     input_files=[{"source": "civitai:1", "name": "a.png"}],
                     extra_files=[{"comfy_folder": "vae", "name": "sub/v.safetensors", "source": "hf:o/r/v"}])
        texts = " ".join(self.texts(self.check(self.origin(self.own(obj)))))
        self.assertIn("vast.ai takes a file or a Hugging Face address", texts)
        self.assertIn("plain file name", texts)


if __name__ == "__main__":
    unittest.main()
