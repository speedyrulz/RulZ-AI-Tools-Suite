"""Rentals from end to end with real processes and a vast.ai that costs nothing (fake_vast.py).

    C:\\ai\\ComfyUI\\venv\\Scripts\\python.exe tests/rental/test_rental_e2e.py [-v] [EndToEnd.test_...]      (in the app's folder)

A process standing in for the app -> winhost.py --rental -> mqo_run.py -> the engine -> its real reaper. Windows only,
no GPU, no network. Every case checks: each machine the fake vast.ai ever rented out is deleted, in time and by whom;
machines of other labels are left alone; no process of the run is left; the made-up keys are in no file, output or
command line. Where a machine can be left behind, the case shows it, and that rental_check.py finds it by its label.

The engine and its reaper wait a tenth of their usual times between two looks (RENTAL_TEST_SLEEP), except in the cases
named "...as_shipped". At the end a table says who destroyed the machine and after how many seconds. Without test names
three cases run at a time (about two and a half minutes).
"""
import json
import os
import re
import subprocess
import sys
import tempfile
import time
import unittest
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

if sys.platform != "win32":
    raise SystemExit("test_rental_e2e.py runs on Windows only")

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import procs  # noqa: E402
import psutil  # noqa: E402
from fake_vast import ACCOUNT, KEY, FakeVast  # noqa: E402
from procs import ROOT, WIN_DIR, App, read, wait_for  # noqa: E402

HF, CIVITAI, SSH_KEY = "made-up-hf-token-51be02d4", "made-up-civitai-token-88ac41", "made-up-private-ssh-key-e07f"
SECRETS = (KEY, HF, CIVITAI, SSH_KEY)
STRANGERS = {31: "my own training", 32: None, 33: "mqo-rmm-other-aaaaaaaa", 34: "mqo-rental-test"}
TABLE = []


class Rental:
    """One run: its folders, its fake vast.ai, its app."""

    def __init__(self, test, *, sleep=0.1, plan=None, vast=None, grace=None, **switches):
        self.test = test
        self.base = Path(tempfile.mkdtemp(prefix="rulz-rental-e2e-"))
        self.run_dir = self.base / "run"
        for name in ("run", "home", "app", "key"):
            (self.base / name).mkdir()
        self.server = FakeVast()
        test.addCleanup(self.server.close)
        for name, value in switches.items():
            self.assert_known(name)
            setattr(self.server, name, value)
        for number, label in STRANGERS.items():
            self.server.add(number, label)
        self.label = f"mqo-rmm-{self.base.name[-8:]}-0a1b2c3d"
        (self.base / "model.safetensors").write_bytes(b"not a real model")
        (self.base / "key" / "id_ed25519").write_text(SSH_KEY, encoding="utf-8")
        (self.run_dir / "workflow.json").write_text("{}", encoding="utf-8")
        (self.base / "plan.json").write_text(json.dumps({"complete_after": 1.0, **(plan or {})}), encoding="utf-8")
        (self.run_dir / "job.json").write_text(json.dumps({
            "schema": "mqo/1", "kind": "job", "name": "rental-test", "target": "vast", "workflow": "workflow.json",
            "model": {"source": str(self.base / "model.safetensors"), "name": "model.safetensors"},
            "calibration": {"steps": 1}, "output": {"dir": str(self.run_dir)},
            "vast": {"label": self.label, "max_total_usd": 2, "max_hours": 2, **(vast or {})}}), encoding="utf-8")
        # Nothing of the user's: no real key can be read, not even by mistake.
        self.env = {k: v for k, v in os.environ.items() if not re.search("KEY|TOKEN|SECRET|PASS|VAST|^HF_|HUGGING|CIVITAI|PROXY", k.upper())}
        self.env.update(
            VAST_API_KEY=KEY, HF_TOKEN=HF, CIVITAI_TOKEN=CIVITAI, USERPROFILE=str(self.base / "home"), HOME=str(self.base / "home"),
            HF_HOME=str(self.base / "home" / "hf"), MQO_SSH_KEY=str(self.base / "key" / "id_ed25519"), MQO_REAPER_MUST_OUTLIVE="1",
            CUDA_VISIBLE_DEVICES="-1", PYTHONDONTWRITEBYTECODE="1", PYTHONPATH=str(HERE / "site"),
            RENTAL_TEST_PORT=str(self.server.port), RENTAL_TEST_DIR=str(self.base), RENTAL_TEST_SLEEP=str(sleep))
        self.app = App([procs.PYTHON, WIN_DIR / "mqo_run.py", "run", self.run_dir / "job.json"], env=self.env, grace=grace,
                       folder=self.base / "app")
        test.addCleanup(self.app.finish)
        self.acted = None

    def assert_known(self, name):
        if name not in ("offers_delay", "create_delay", "create_answer", "boots_after", "delete_failures", "list_failures", "answers"):
            raise TypeError(name)

    # --- where the run is ------------------------------------------------------------------------------------
    def reach(self, point):
        self.app.info()
        ssh = lambda: read(self.base / "ssh.txt").splitlines()
        what = {
            "before the offer": lambda: self.server.seen("POST", "bundles/"),
            "create": lambda: self.server.created,
            "loading": lambda: self.server.seen("GET", r"instances/\d{4}/", "runner"),
            "uploading": lambda: "upload" in ssh(),
            "running": lambda: "status running" in ssh(),
            "fetching": lambda: "fetch" in ssh(),
        }[point]
        wait_for(what, 40, lambda: f"the point '{point}'; {self.state()}")
        return self

    POINTS = {
        "before the offer": {"offers_delay": 2.0},
        "create": {"create_delay": 2.0},
        "loading": {"boots_after": None},
        "uploading": {"plan": {"hold": "upload"}},
        "running": {"plan": {"complete_after": None}},
        "fetching": {"plan": {"hold": "fetch"}},
    }

    def pythons(self, role):
        out = []
        for line in read(self.base / "pythons.txt").splitlines():
            try:
                entry = json.loads(line)
            except ValueError:
                continue
            if entry["role"] == role:
                out.append(entry["pid"])
        return out

    def reaper(self, nth=1):
        """The nth reaper's interpreter, once it runs."""
        return psutil.Process(wait_for(lambda: self.pythons("reaper")[nth - 1:], 20, lambda: f"reaper {nth}; {self.state()}")[0])

    def act(self, what):
        self.acted = self.server.now()
        what()
        return self

    def state(self):
        return (f"\napp stdout: {self.app.out[-2500:]}\napp stderr: {self.app.err[-2500:]}\nssh: {read(self.base / 'ssh.txt')[-400:]}"
                f"\nrequests: {self.server.requests[-14:]}\nreaper log: {self.reaper_log()}\nalive: {self.app.family.alive()}")

    def reaper_log(self):
        return "".join(read(p) for p in self.run_dir.glob(".mqo-*.reaper.log"))

    # --- what must hold --------------------------------------------------------------------------------------
    def check(self, case, *, by, within, exit_code=None, machines=1):
        """Every machine is deleted by ``by`` within ``within`` seconds of the act, and nothing else is left or touched."""
        test, server = self.test, self.server
        started = self.acted if self.acted is not None else 0.0
        if machines:
            wait_for(lambda: server.created and not set(server.created) - set(server.deleted), within + 30,
                     lambda: f"the machine's end; {self.state()}")
        if exit_code is not None:
            test.assertEqual(self.app.exit_code(40), exit_code, self.state())
        wait_for(lambda: not self.app.family.alive(), 20, lambda: f"these processes to end: {self.app.family.alive()} {self.state()}")
        for role in ("runner", "reaper"):
            for pid in self.pythons(role):
                test.assertFalse(psutil.pid_exists(pid) and "python" in psutil.Process(pid).name().lower(), f"{role} {pid} is left")
        test.assertEqual(len(server.created), machines, self.state())
        test.assertEqual(set(server.machines), set(STRANGERS), self.state())
        for number, gone in server.deleted.items():
            test.assertIn(number, server.created, "a machine of another label was destroyed")
            took = gone["at"] - started
            TABLE.append((case, gone["by"].split(":")[0], f"{took:.1f}"))
            test.assertEqual(gone["by"].split(":")[0], by, self.state())
            test.assertLessEqual(took, within, self.state())
        if not machines:
            TABLE.append((case, "nothing was rented", "-"))
        for request in server.requests:
            if request["method"] == "DELETE":
                test.assertIn(int(request["path"].split("/")[-2]), server.created)
            test.assertTrue(request["key_ok"], request)
        self.no_secrets()
        return self

    def no_secrets(self):
        for path in self.base.rglob("*"):
            if path.is_file() and path.parent.name != "key":
                data = path.read_bytes()
                for secret in SECRETS:
                    self.test.assertNotIn(secret.encode(), data, f"a key is in {path}")
        self.test.assertTrue(self.app.family.argv)
        for argv in self.app.family.argv.values():
            for secret in SECRETS:
                self.test.assertNotIn(secret, " ".join(argv or []), "a key is on a command line")

    def rental_check(self, *args):
        """rental_check.py as the app runs it: (what its last line says, all it printed)."""
        env = dict(self.env, PYTHONPATH=os.pathsep.join([str(HERE / "site"), str(ROOT / "engine")]))
        done = subprocess.run([procs.PYTHON, str(WIN_DIR / "rental_check.py"), *map(str, args)], env=env, capture_output=True,
                              text=True, encoding="utf-8", timeout=120, creationflags=procs.NO_WINDOW, stdin=subprocess.DEVNULL)
        self.test.assertEqual(done.returncode, 0, done.stderr)
        for secret in SECRETS:
            self.test.assertNotIn(secret, done.stdout + done.stderr)
        return json.loads(done.stdout.splitlines()[-1].split(" ", 1)[1])

    def look(self, instances=()):
        request = self.base / "request.json"
        request.write_text(json.dumps({"entries": [{"id": "job-1", "label": self.label, "instances": list(instances)}],
                                       "namespace": "mqo-rmm-"}), encoding="utf-8")
        return self.rental_check("--request", request)


class EndToEnd(unittest.TestCase):
    maxDiff = None

    def rental(self, point=None, **more):
        """A run that will stand still at ``point``, brought there."""
        options = {**(Rental.POINTS[point] if point else {}), **more}
        rental = Rental(self, **options)
        return rental.reach(point) if point else rental

    # --- the run by itself -----------------------------------------------------------------------------------
    def test_normal_end(self):
        r = self.rental()
        r.check("normal end (seconds since the start)", by="runner", within=40, exit_code=0)
        self.assertEqual(json.loads(read(r.run_dir / "report.json"))["made_by"], "fake")
        self.assertEqual(json.loads(read(r.run_dir / "remote_run.json"))["outcome"], "complete")
        self.assertEqual(r.server.payloads[0]["label"], r.label)
        self.assertEqual(r.server.payloads[0]["env"]["HF_TOKEN"], HF)   # the tokens go to the rental, and nowhere else
        self.assertEqual([p.read_text() for p in r.run_dir.glob(".mqo-*.state")], ["destroyed"])
        self.assertIn(f"({r.label})", r.app.out)
        self.assertIn("step \u2588", r.app.out)
        self.assertNotIn("UNKNOWN", read(r.base / "ssh.txt"))
        result = r.look([next(iter(r.server.created))])
        self.assertEqual((result["account"], result["complete"], result["error"]), (ACCOUNT, True, None))
        self.assertEqual(result["entries"], [{"id": "job-1", "listed": [], "known": [{"id": 5001, "state": "gone"}]}])
        self.assertEqual([s["id"] for s in result["strangers"]], [33])

    def test_remote_job_fails(self):
        r = self.rental(plan={"outcome": "failed"})
        r.check("the job on the machine fails (since the start)", by="runner", within=40, exit_code=2)

    def test_cap_reached(self):
        r = self.rental("running", vast={"max_hours": 9 / 3600})
        created = next(iter(r.server.created.values()))["at"]
        r.acted = created
        r.check("time cap of 9 s reached (since the rental)", by="runner", within=9 + 6, exit_code=0)
        self.assertIn("Remote run reached its time or spend limit", r.app.out)
        self.assertEqual(json.loads(read(r.run_dir / "remote_run.json"))["outcome"], "capped")

    def test_stop_while_the_engine_starts(self):
        """Its imports take seconds, and some code in them catches a KeyboardInterrupt and goes on."""
        for delay in (0.6, 1.2, 2.5):
            r = self.rental()
            wait_for(lambda: r.pythons("runner"), 20, r.state)
            time.sleep(delay)
            r.act(r.app.stop)
            r.check(f"stop: {delay} s after the engine's start", by="", within=0, machines=0, exit_code=130)
            self.assertEqual(r.server.requests, [])

    # --- stop at every point ---------------------------------------------------------------------------------
    def stop_at(self, point, within, machines=1):
        r = self.rental(point)
        r.act(r.app.stop)
        r.check(f"stop: {point}", by="runner", within=within, machines=machines)
        self.assertEqual(r.app.stops(), [{"sent": True, "why": "asked", "exit": 0}])
        self.assertEqual(r.app.exit_code(1), 130)

    def test_stop_before_the_offer(self):
        self.stop_at("before the offer", 0, machines=0)

    def test_stop_during_a_slow_create_answer(self):
        self.stop_at("create", 2 + 6)

    def test_stop_while_loading(self):
        self.stop_at("loading", 6)

    def test_stop_while_uploading(self):
        self.stop_at("uploading", 6)

    def test_stop_while_running(self):
        self.stop_at("running", 6)

    def test_stop_while_fetching(self):
        self.stop_at("fetching", 6)

    def test_stop_sent_twice(self):
        r = self.rental("running", delete_failures=2)
        r.act(lambda: (r.app.stop(), r.app.stop()))
        wait_for(lambda: r.server.seen("DELETE", ".*"), 10, r.state)
        r.app.stop()   # and once more in the middle of the destroy
        r.check("stop three times, two DELETEs fail", by="runner", within=10, exit_code=130)
        self.assertEqual(len(r.app.stops()), 1)

    # --- the app is killed at every point --------------------------------------------------------------------
    def killed_at(self, point, within, machines=1, name="app killed", **more):
        r = self.rental(point, **more)
        r.act(r.app.kill)
        r.check(f"{name}: {point}", by="runner", within=within, machines=machines)
        return r

    def test_app_killed_before_the_offer(self):
        self.killed_at("before the offer", 0, machines=0)

    def test_app_killed_during_a_slow_create_answer(self):
        self.killed_at("create", 2 + 6)

    def test_app_killed_while_loading(self):
        self.killed_at("loading", 6)

    def test_app_killed_while_uploading(self):
        self.killed_at("uploading", 6)

    def test_app_killed_while_running(self):
        self.killed_at("running", 6)

    def test_app_killed_while_fetching(self):
        self.killed_at("fetching", 6)

    def test_app_killed_while_running_as_shipped(self):
        self.killed_at("running", 6, name="app killed, waits as shipped", sleep=1)

    def test_app_killed_right_after_stop(self):
        r = self.rental("running")
        r.act(lambda: (r.app.stop(), r.app.kill()))
        r.check("app killed right after stop", by="runner", within=6)

    def test_app_killed_while_the_machine_is_being_destroyed(self):
        r = self.rental("running", delete_failures=3)
        r.act(r.app.stop)
        wait_for(lambda: r.server.seen("DELETE", ".*"), 10, r.state)
        r.app.kill()
        r.check("app killed during the destroy, three DELETEs fail", by="runner", within=10)

    # --- the processes in between ----------------------------------------------------------------------------
    def test_stage_1_killed(self):
        r = self.rental("running")
        r.act(psutil.Process(json.loads(read(r.base / "app" / "app.json"))["child_pid"]).kill)
        r.check("winhost stage 1 killed", by="runner", within=6)

    def test_stage_2_killed(self):
        r = self.rental("running")
        r.reaper()
        r.act(r.app.stage_2().kill)
        r.check("winhost stage 2 killed", by="reaper", within=6)
        self.assertIn("runner process is gone", r.reaper_log())

    def test_stage_2_killed_as_shipped(self):
        r = self.rental("running", sleep=1)
        r.reaper()
        r.act(r.app.stage_2().kill)
        r.check("winhost stage 2 killed, waits as shipped", by="reaper", within=5 + 5)

    def test_stage_2_killed_and_deletes_fail(self):
        r = self.rental("running", delete_failures=3)
        r.reaper()
        r.act(r.app.stage_2().kill)
        r.check("stage 2 killed, three DELETEs fail", by="reaper", within=10)

    def test_engine_killed(self):
        r = self.rental("running")
        r.reaper()
        r.act(psutil.Process(r.app.info()["real_pid"]).kill)
        r.check("the engine's process killed", by="reaper", within=6)

    def test_engine_hangs_and_the_app_is_gone(self):
        r = self.rental("running", grace=3)
        r.reaper()
        psutil.Process(r.app.info()["real_pid"]).suspend()
        r.act(r.app.kill)
        r.check("the engine hangs, app killed, 3 s grace", by="reaper", within=3 + 6)

    def test_reaper_killed_while_the_run_goes_on(self):
        r = self.rental("running")
        r.reaper().kill()
        second = r.reaper(2)
        self.assertIn("starting it again", r.app.out)
        self.assertFalse(r.server.deleted)
        self.assertTrue(second.is_running())
        r.act(r.app.stage_2().kill)
        r.check("reaper killed, then stage 2 killed", by="reaper", within=6)

    # --- vast.ai has trouble ---------------------------------------------------------------------------------
    def test_first_deletes_fail(self):
        r = self.rental("running", delete_failures=3)
        r.act(r.app.stop)
        r.check("stop: running, three DELETEs fail", by="runner", within=10, exit_code=130)

    def test_the_runner_gives_up_and_the_reaper_goes_on(self):
        r = self.rental("running", delete_failures=8)
        r.act(r.app.stop)
        r.check("stop: running, eight DELETEs fail", by="reaper", within=30)
        self.assertIn("Destroy failed for instance", r.app.err)

    def test_list_fails_before_the_rental(self):
        r = self.rental(list_failures=10 ** 9)
        r.check("the list of machines fails: nothing is rented", by="", within=0, exit_code=2, machines=0)
        self.assertIn("nothing was rented", r.app.err)

    def test_list_fails_after_a_stop_during_create(self):
        r = self.rental("create")
        r.server.list_failures = 4
        r.act(r.app.stop)
        r.check("stop: create, then four lists fail", by="runner", within=2 + 8, exit_code=130)

    def test_unreadable_create_answer(self):
        r = self.rental(create_answer=(502, b"<html>Bad Gateway</html>"))
        r.check("create answers 502 but rents (since the start)", by="runner", within=30, exit_code=2)

    # --- what can be left behind, and how it is found --------------------------------------------------------
    def left_behind(self, r, case):
        """The machine still runs and nobody looks after it; rental_check.py finds it by its label and destroys it."""
        wait_for(lambda: not r.app.family.alive(), 20, r.state)
        number = next(iter(r.server.created))
        time.sleep(1)
        self.assertIn(number, r.server.machines)
        found = r.look()
        self.assertTrue(found["complete"])
        self.assertEqual(found["account"], ACCOUNT)
        self.assertEqual([m["id"] for m in found["entries"][0]["listed"]], [number])
        self.assertEqual([m["id"] for m in found["strangers"]], [33])
        # Not with another label, and never another machine.
        self.assertFalse(r.rental_check("--destroy", number, "--label", "mqo-rmm-other-aaaaaaaa")["ok"])
        self.assertFalse(r.rental_check("--destroy", 31, "--label", r.label)["ok"])
        self.assertIn(number, r.server.machines)
        self.assertEqual(r.rental_check("--destroy", number, "--label", r.label), {"ok": True, "error": None})
        self.assertEqual(r.look([number])["entries"], [{"id": "job-1", "listed": [], "known": [{"id": number, "state": "gone"}]}])
        self.assertEqual(set(r.server.machines), set(STRANGERS))
        self.assertTrue(r.server.deleted[number]["by"].startswith("check"))
        TABLE.append((case, "left; rental_check", "by hand"))
        r.no_secrets()

    def test_everything_killed_during_the_create_answer(self):
        r = self.rental("create")
        r.act(r.app.stage_2().kill)
        self.left_behind(r, "stage 2 killed: create")

    def test_list_stays_broken_after_a_stop_during_create(self):
        r = self.rental("create")
        r.server.list_failures = 10 ** 9
        r.act(r.app.stop)
        self.assertEqual(r.app.exit_code(60), 130)
        self.assertIn(f"No instance labelled {r.label} was found; check the vast.ai console", r.app.out)
        r.server.list_failures = 0
        self.left_behind(r, "stop: create, and the list fails for a minute")


def table():
    width = max((len(row[0]) for row in TABLE), default=0)
    print("\n" + "case".ljust(width) + "  destroyed by        seconds")
    for case, by, took in sorted(TABLE):
        print(f"{case.ljust(width)}  {by.ljust(18)}  {took}")
    sys.stdout.flush()


def run_all(at_once=3):
    began = time.monotonic()

    def one(case):
        result = unittest.TestResult()
        case.run(result)
        bad = result.failures + result.errors
        print(("FAIL " if bad else "ok   ") + case._testMethodName, flush=True)
        return [text for _, text in bad]

    cases = list(unittest.defaultTestLoader.loadTestsFromTestCase(EndToEnd))
    with ThreadPoolExecutor(at_once) as pool:
        bad = [text for texts in pool.map(one, cases) for text in texts]
    table()
    for text in bad:
        print("\n" + text)
    print(f"\nRan {len(cases)} tests in {time.monotonic() - began:.0f} s: " + (f"{len(bad)} FAILED" if bad else "OK"))
    return 1 if bad else 0


if __name__ == "__main__":
    if len(sys.argv) == 1:
        sys.exit(run_all())
    unittest.main(exit=False)
    table()
