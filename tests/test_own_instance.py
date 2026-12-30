"""A run on the user's own vast.ai instance (mqo.remote.own, own_supervisor.py, own_job.sh).

No network, no GPU, no real ssh: the instance is a temp folder that stands for /root/mqo-own, with made-up processes.
Its supervisor really runs, in a thread, on a clock that goes 100 times as fast. Any request that is not a GET of the
one instance, and any command or copy outside /root/mqo-own, fails the test.
"""
import contextlib
import io
import itertools
import json
import os
import re
import shutil
import signal
import subprocess
import sys
import tempfile
import threading
import time
import unittest
import urllib.request
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import requests

from mqo import cli, pipeline, ramguard
from mqo.remote import install_packs, own, transfer
from mqo.remote import own_supervisor as sup

REMOTE_DIR = Path(own.__file__).parent
MINE, PORT, KEY = 77, 40022, "vast-account-key"
SPEED = 100
LEFT = f"Your instance {MINE} was left running; it keeps costing money until you stop it on vast.ai"
UNSURE = f"Could not confirm that the job on your instance {MINE} has stopped"
LIMIT = "Remote run reached its time or spend limit"


class FastTime:
    """time.monotonic and time.sleep, sped up; every thread sees the same clock."""

    @staticmethod
    def monotonic():
        return time.monotonic() * SPEED

    @staticmethod
    def sleep(seconds):
        time.sleep(seconds / SPEED)


class Process:
    def __init__(self, pid, env, stubborn=False):
        self.pid, self.env, self.stubborn = pid, env, stubborn
        self.start, self.code, self.signals = pid * 10, None, []

    def poll(self):
        return self.code

    def signal(self, signum):
        self.signals.append(signum)
        if self.code is None and (signum == sup.SIGKILL or not self.stubborn):
            self.code = -signum


class Host:
    """The user's instance: a folder, its processes and what its job does."""

    def __init__(self, base, job="complete"):
        self.base, self.job = Path(base), job
        self.container = {"CONTAINER_ID": f"C.{MINE}", "CONTAINER_API_KEY": "instance-key", "PATH": "/usr/bin", "HF_HUB_CACHE": "/data/hf"}
        self.numbers = itertools.count(100)
        self.processes, self.threads = {}, []
        self.user = self.spawn({"PATH": "/usr/bin", "CONTAINER_ID": f"C.{MINE}"})  # a program of the user
        self.gpu_mb, self.free, self.python = 300, 500 * 10 ** 9, "/opt/conda/bin/python3"
        self.job_envs, self.token_modes = [], []
        self.stubborn = False
        self.models = {"mixed.safetensors": b"mixed model"}

    def spawn(self, env, stubborn=False):
        process = Process(next(self.numbers), env, stubborn)
        self.processes[process.pid] = process
        return process

    def running(self):
        return [p for p in self.processes.values() if p.code is None and p is not self.user]

    def machine(self, process=None):
        return FakeMachine(self, process or self.spawn(dict(self.container)))

    def popen(self, command, **kwargs):
        env = kwargs["env"]
        assert kwargs["start_new_session"] and Path(kwargs["cwd"]).parent == self.base, kwargs
        if "supervise" in command:
            process = self.spawn(env)
            args = command[command.index("supervise"):]

            def supervise():
                try:
                    sup.main(args, str(self.base), FakeMachine(self, process))
                finally:
                    process.code = 0 if process.code is None else process.code
        else:
            assert command[0] == "bash" and command[1] == command[2] + "/own_job.sh", command
            process = self.spawn(env, self.stubborn)
            helper = self.spawn(env)  # something the job started that left its group
            self.job_envs.append(env)
            run = Path(command[2])
            self.seen_tokens = (run / ".tokens").exists()

            def supervise():
                try:
                    self.run_job(process, run)
                finally:
                    if process.code == 0:
                        helper.code = 0
        thread = threading.Thread(target=supervise, daemon=True)
        self.threads.append(thread)
        thread.start()
        return process

    def run_job(self, process, run):
        FastTime.sleep(15)
        (run / "progress.log").write_text("[mqo] 3 quantizable layers in m\n", encoding="utf-8")
        sup.set_status(str(run), "running")
        results = run / "results"
        (results / "calibration").mkdir(parents=True)
        (results / "calibration" / "a.bin").write_bytes(b"capture")
        if self.job == "clips":
            for tag in ("a", "b"):
                (results / "compare" / tag).mkdir(parents=True)
                (results / "compare" / tag / "clip.mp4").write_bytes(b"clip")
            (results / "compare" / "a" / "result.json").write_text("{}", encoding="utf-8")
            (results / "compare.json").write_text("{}", encoding="utf-8")
        else:
            (results / "report.json").write_text('{"kind": "report"}', encoding="utf-8")
        while self.job in ("hang", "clips") and process.code is None:
            FastTime.sleep(1)
        FastTime.sleep(25)
        if process.code is not None:
            return
        if self.job == "fail":
            process.code = 1
            return
        (run / "models").mkdir()
        for name, data in self.models.items():
            (run / "models" / name).write_bytes(data)
        process.code = 0


class FakeMachine(sup.Machine):
    def __init__(self, host, process):
        self.host, self.process, self.pid = host, process, process.pid
        self.env = process.env
        self.sleep, self.clock = FastTime.sleep, FastTime.monotonic

    def home(self):
        return str(self.host.base / "no-home")

    def start_time(self, pid):
        process = self.host.processes.get(pid)
        return process.start if process and process.code is None else None

    def environ(self, pid):
        if pid == 1:
            return self.host.container
        process = self.host.processes.get(pid)
        return process.env if process and process.code is None else {}

    def pids(self):
        return [1] + [pid for pid, p in list(self.host.processes.items()) if p.code is None]

    def kill(self, pid, signum):
        self.host.processes[pid].signal(signum)

    def kill_group(self, child, signum):
        child.signal(signum)

    def popen(self, command, **kwargs):
        return self.host.popen(command, **kwargs)

    def output(self, command, timeout=20):
        if command[0] == "nvidia-smi":
            return f"0, RTX 5090, {self.host.gpu_mb}, 32607\n1, RTX 5090, 9000, 32607\n"
        raise AssertionError(f"unexpected command: {command}")

    def free_bytes(self, path):
        return self.host.free


FROM_STDIN = re.escape(own._PYTHON + own._FROM_STDIN)
FROM_FILE = re.escape(own._PYTHON) + r"/root/mqo-own/([0-9a-f]{8})/own_supervisor\.py "
COMMAND = re.compile(rf"(?:{FROM_STDIN}|{FROM_FILE})(probe|start|place|go|poll|manifest|stop|delete) (\d+)((?: [0-9a-z.]+)*)")


class Ssh:
    """Stands in for own._run. ``at(stage, before)`` is called around every command and copy."""

    def __init__(self, host):
        self.host, self.log, self.wrong = host, [], []
        self.at = lambda stage, before: None
        self.dead = False
        self.short = None  # the name of a file that arrives cut short
        self.hang = {}  # {what is copied: how many times such a copy brings nothing}

    def fail(self, text):
        self.wrong.append(text)
        raise AssertionError(text)

    def __call__(self, args, data=None, timeout=60, watch=None):
        assert timeout > 0
        args = [Path(args[0]).stem] + args[1:]  # on Windows the whole path of its own ssh
        assert watch is None or args[0] == "scp"
        if KEY in " ".join(args) or "hf_mine" in " ".join(args):
            self.fail("a secret in the command line")
        if self.dead:
            return subprocess.CompletedProcess(args, 255, "", "ssh: connect to host: Connection timed out")
        return self.ssh(args, data) if args[0] == "ssh" else self.scp(args, data, watch)

    def ssh(self, args, data):
        if args[-4:-1] != ["-p", str(PORT), "root@1.2.3.4"]:
            self.fail(f"unexpected machine: {args}")
        match = COMMAND.fullmatch(args[-1])
        if not match:
            self.fail(f"unexpected command: {args[-1]}")
        folder, command, instance, words = match.groups()
        words = words.split()
        if folder and folder != words[0]:
            self.fail(f"another run's folder: {args[-1]}")
        source = None
        if not folder:
            source = data.decode("utf-8")
            if "\r" in source or source != own._lf(own.SUPERVISOR).decode():
                self.fail("the supervisor did not arrive as it is")
        self.log.append(command)
        self.at(command, True)
        before = self.host.snapshot() if command == "probe" else None
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            process = self.host.spawn(dict(self.host.container))
            with patch.object(sup, "pythons", lambda machine: {"python": self.host.python, "torch": "2.9.1"} if self.host.python else {}):
                code = sup.main([command, instance, *words], str(self.host.base), FakeMachine(self.host, process),
                                source=source, stdin=io.BytesIO(data))
            process.code = code
        if before is not None and before != self.host.snapshot():
            self.fail("the first look wrote something")
        self.at(command, False)
        return subprocess.CompletedProcess(args, code, "Welcome to vast.ai\n" + out.getvalue(), "")

    def local(self, spec):
        match = re.fullmatch(r"root@1\.2\.3\.4:/root/mqo-own/([0-9a-f]{8})/([A-Za-z0-9_./-]*)", spec)
        if not match or ".." in match.group(2):
            self.fail(f"a copy outside the run folder: {spec}")
        return self.host.base / match.group(1) / match.group(2)

    def scp(self, args, data, watch=None):
        assert args[0] == "scp" and data is None and args[-3] == "--" and args[args.index("-P") + 1] == str(PORT)
        source, target = args[-2:]
        up = target.startswith("root@")
        if source.startswith("root@") == up:
            self.fail(f"unexpected copy: {args}")
        stage = ("up:" + Path(source).name) if up else "down:" + source.rsplit("/", 1)[1]
        self.log.append(stage)
        self.at(stage, True)
        while self.hang.get(stage):
            FastTime.sleep(1)
            try:
                watch(None)
            except own._Stalled:
                self.hang[stage] -= 1
                raise
        source, target = (Path(source), self.local(target)) if up else (self.local(source), Path(target))
        if not source.exists():
            return subprocess.CompletedProcess(args, 1, "", f"scp: {source.name}: No such file or directory")
        if source.is_dir():
            if "-r" not in args:
                self.fail("a folder without -r")
            shutil.copytree(source, target / source.name, dirs_exist_ok=True)
        else:
            shutil.copyfile(source, target)
        if self.short and not up:
            for path in Path(target).rglob(self.short) if target.is_dir() else []:
                path.write_bytes(path.read_bytes()[:-1])
        self.at(stage, False)
        return subprocess.CompletedProcess(args, 0, "", "")


def _snapshot(self):
    return sorted(str(p) for p in self.base.rglob("*")) if self.base.exists() else None


Host.snapshot = _snapshot


class OwnBase(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory(ignore_cleanup_errors=True)
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        (self.root / "workflow.json").write_text("{}", encoding="utf-8")
        (self.root / "my model.safetensors").write_bytes(b"weights")
        self.job = {"kind": "job", "name": "own", "target": "instance", "workflow": "workflow.json",
                    "model": {"source": str(self.root / "my model.safetensors")},
                    "vast": {"instance_id": MINE, "max_total_usd": 10, "max_hours": 4, "gpu_names": ["ignored"], "max_dph": 0.01},
                    "output": {"model_dir": str(self.root / "models")}}
        self.out = self.root / "out"
        self.state_file = self.root / "app" / "own.json"
        self.host = Host(self.root / "instance")
        self.host.base.mkdir()
        (self.host.base / "theirs").mkdir()  # not ours: must survive everything
        (self.host.base / "theirs" / "file").write_text("keep", encoding="utf-8")
        self.ssh = Ssh(self.host)
        self.info = {"id": MINE, "actual_status": "running", "dph_total": 0.5, "gpu_name": "RTX 5090", "machine_id": 9,
                     "public_ipaddr": "1.2.3.4", "ports": {"22/tcp": [{"HostIp": "0.0.0.0", "HostPort": str(PORT)}]},
                     "ssh_host": "ssh5.vast.ai", "ssh_port": 12345}
        self.requests, self.bad_requests, self.status = [], [], 200
        self.secrets = {"VAST_API_KEY": (KEY, ".env"), "HF_TOKEN": ("hf_mine", ".env"), "CIVITAI_TOKEN": ("cv_held", "launcher")}

        def request(session, method, url, **kwargs):
            self.requests.append((method.upper(), url))
            if method.upper() != "GET" or url != f"https://console.vast.ai/api/v0/instances/{MINE}/":
                self.bad_requests.append((method, url))
                raise AssertionError(f"unexpected request: {method} {url}")
            return SimpleNamespace(status_code=self.status, json=lambda: {"instances": self.info})

        def urlopen(*args, **kwargs):
            self.bad_requests.append(args)
            raise AssertionError("unexpected request")

        for p in (patch.object(requests.sessions.Session, "request", request), patch.object(urllib.request, "urlopen", urlopen),
                  patch.object(own, "secret_sources", lambda: self.secrets), patch.object(own, "time", FastTime),
                  patch.object(own, "_run", self.ssh), patch.dict(os.environ, {"MQO_OWN_STATE": str(self.state_file)})):
            p.start()
            self.addCleanup(p.stop)
        for name in ("MQO_NO_RENT", "MQO_EXPECT_INSTANCE", "MQO_SSH_KEY"):
            os.environ.pop(name, None)
        self.addCleanup(self.always)

    def always(self):
        """What holds after every test, whatever happened in it."""
        for thread in self.host.threads:
            thread.join(10)
        self.assertEqual((self.bad_requests, self.ssh.wrong), ([], []))
        self.assertIsNone(self.host.user.code)
        self.assertEqual(self.host.user.signals, [])
        self.assertEqual((self.host.base / "theirs" / "file").read_text(encoding="utf-8"), "keep")

    def run_job(self, **kwargs):
        """Run it; returns (printed lines, the exception or None)."""
        out, error = io.StringIO(), None
        with contextlib.redirect_stdout(out):
            try:
                own.run_own(self.root / "job.json", self.job, self.out, **kwargs)
            except BaseException as exc:  # noqa: BLE001 - interrupts are part of the tests
                error = exc
        if isinstance(error, AssertionError):
            raise error
        self.text = out.getvalue()
        return self.text.splitlines(), error

    def folders(self):
        return [p for p in self.host.base.iterdir() if re.fullmatch("[0-9a-f]{8}", p.name)]

    def state(self):
        return json.loads(self.state_file.read_text(encoding="utf-8"))

    def record(self):
        return json.loads((self.out / "remote_run.json").read_text(encoding="utf-8"))

    def assert_stopped(self, lines):
        """The job is over, nothing of it runs, the lock is free, and the last line says that the machine still costs money."""
        for thread in self.host.threads:
            thread.join(10)
        self.assertEqual(self.host.running(), [])
        self.assertFalse((self.host.base / "lock").exists())
        self.assertEqual(self.state()["state"], "ended")
        self.assertEqual(lines[-1], LEFT)
        self.assertNotIn(UNSURE, lines)
        self.assertEqual([str(p) for p in self.host.base.rglob(".tokens")], [])


class CompleteTest(OwnBase):
    def test_results_come_back_and_only_our_folder_goes(self):
        states = []
        self.ssh.at = lambda stage, before: states.append((stage, before, self.state()["state"] if self.state_file.exists() else None))
        lines, error = self.run_job()
        self.assertIsNone(error)
        self.assert_stopped(lines)
        self.assertEqual(lines[0], f"Your instance {MINE}: RTX 5090, $0.500/hour; estimate 1.27 hours, $0.63 (limit $10.00)")
        lines = [line for line in lines if not line.startswith("[mqo] step: ")]
        self.assertRegex(lines[1], r"^Run folder on your instance: /root/mqo-own/[0-9a-f]{8}$")
        for status in ("starting", "running", "complete"):
            self.assertIn(status, lines)
        self.assertEqual((self.out / "report.json").read_text(encoding="utf-8"), '{"kind": "report"}')
        self.assertEqual((self.out / "calibration" / "a.bin").read_bytes(), b"capture")
        self.assertEqual((self.root / "models" / "mixed.safetensors").read_bytes(), b"mixed model")
        self.assertEqual(self.folders(), [])
        self.assertEqual([p.name for p in self.out.iterdir() if p.name.startswith(".mqo")], [])
        self.assertNotIn("stop", self.ssh.log)
        self.assertEqual({k: self.record()[k] for k in ("schema", "kind", "own_instance", "gpu", "instance_id", "machine_id",
                                                        "remote_folder", "outcome")},
                         {"schema": "mqo/1", "kind": "remote_run", "own_instance": True, "gpu": "RTX 5090", "instance_id": MINE,
                          "machine_id": 9, "remote_folder": None, "outcome": "complete"})
        self.assertGreater(self.record()["cost_usd"], 0)
        # the record of the run is there before the first write on the machine
        self.assertEqual(states[:3], [("probe", True, None), ("probe", False, None), ("start", True, "active")])
        self.assertEqual({k: v for k, v in self.state().items() if k != "run_id"},
                         {"schema": "mqo/1", "kind": "own_run", "instance_id": MINE, "host": "1.2.3.4", "port": PORT, "state": "ended"})
        self.assertRegex(self.state()["run_id"], "^[0-9a-f]{8}$")

    def test_what_the_job_gets(self):
        sent = {}

        def look(stage, before):
            if stage == "go" and before:
                run = self.folders()[0]
                sent["crlf"] = [str(p) for p in run.rglob("*") if p.suffix in (".py", ".sh") and b"\r" in p.read_bytes()]
                sent["programs"] = len([p for p in run.rglob("*.py")])
                sent["names"] = {p.relative_to(run).as_posix() for p in run.rglob("*")}
                sent["job"] = json.loads((run / "job.json").read_text(encoding="utf-8"))
        self.ssh.at = look
        self.run_job()
        self.assertEqual(sent["crlf"], [])
        self.assertGreater(sent["programs"], 20)
        self.assertLessEqual({"own_job.sh", "own_supervisor.py", "workflow.json", "mqo/cli.py", "inputs/0/my model.safetensors"}, sent["names"])
        self.assertFalse([n for n in sent["names"] if n.startswith("mqo/app") or "__pycache__" in n or ".env" in n])
        job, env = sent["job"], self.host.job_envs[0]
        run = f"/root/mqo-own/{self.state()['run_id']}"
        self.assertEqual((job["target"], job["local"]["comfy_root"], job["output"]), (
            "local", run + "/ComfyUI", {"dir": run + "/results", "model_dir": run + "/models"}))
        self.assertEqual(job["model"]["source"], run + "/inputs/0/my model.safetensors")
        self.assertNotIn("/root/mqo-work", json.dumps(job))
        self.assertNotIn("CONTAINER_API_KEY", env)
        self.assertNotIn("HF_HUB_CACHE", env)
        self.assertEqual((env["HF_TOKEN"], env["CIVITAI_TOKEN"]), ("hf_mine", ""))  # one only the launcher holds stays here
        folder = str(self.host.base / self.state()["run_id"])
        for name in ("XDG_CACHE_HOME", "PIP_CACHE_DIR", "TORCH_HOME", "HF_HOME", "TMPDIR"):
            self.assertTrue(env[name].startswith(folder), name)
        self.assertEqual(env["MQO_OWN_RUN"], self.state()["run_id"])
        self.assertFalse(self.host.seen_tokens)  # read and deleted before the job starts
        self.assertNotIn("hf_mine", self.text)
        self.assertNotIn(KEY, self.text)

    def test_no_tokens_when_the_job_says_so(self):
        self.job["vast"]["send_tokens"] = False
        self.assertIsNone(self.run_job()[1])
        self.assertEqual(self.host.job_envs[0]["HF_TOKEN"], "")

    def test_a_file_that_arrives_short_keeps_the_folder(self):
        self.ssh.short = "mixed.safetensors"
        lines, error = self.run_job()
        self.assertRegex(str(error), "not all results were copied.*mixed.safetensors did not arrive whole")
        self.assertIn("Could not retrieve all remote results", lines)
        self.assert_stopped(lines)
        self.assertNotIn("delete", self.ssh.log)
        self.assertTrue((self.folders()[0] / "models" / "mixed.safetensors").exists())
        self.assertIn(f"The files of this run were kept on your instance: /root/mqo-own/{self.folders()[0].name}", lines)
        self.assertEqual(self.record()["outcome"], "results_missing")
        self.assertFalse((self.root / "models").exists())  # never half a model under its name

    def test_captures_that_are_not_wanted_are_not_deleted_early(self):
        self.job["vast"]["fetch_calibration"] = False
        kept = []
        self.ssh.at = lambda stage, before: stage == "down:results" and kept.extend(self.host.base.glob("*/calibration-not-copied/a.bin"))
        self.assertIsNone(self.run_job()[1])
        self.assertTrue(kept)
        self.assertFalse((self.out / "calibration").exists())
        self.assertEqual(self.folders(), [])

    def test_the_state_goes_to_the_run_folder_without_the_variable(self):
        os.environ.pop("MQO_OWN_STATE")
        self.run_job()
        files = list(self.out.glob(".mqo-*.own.json"))
        self.assertEqual(json.loads(files[0].read_text(encoding="utf-8"))["state"], "ended")

    def test_compare_models_are_copied_while_it_runs(self):
        self.compare_job()
        self.job["vast"]["max_hours"] = 0.2
        lines, error = self.run_job()
        self.assertIsNone(error)
        self.assertIn(LIMIT, lines)
        self.assertTrue((self.out / "compare" / "a" / "clip.mp4").is_file())
        self.assertFalse((self.out / "compare" / "b").exists())  # not finished
        self.assertTrue((self.out / "compare.json").is_file())
        self.assert_stopped(lines)

    def compare_job(self):
        self.host.job = "clips"
        self.job["compare"] = {}
        for p in (patch.object(own, "plan_inputs", lambda *a, **k: ({"model": None}, self.root / "workflow.json", [])),
                  patch.object(own, "_hours", lambda job, size=None: 1), patch.object(own, "_check_bucket", lambda job: None)):
            p.start()
            self.addCleanup(p.stop)


    def at_the_limit(self):
        """The limit is reached right when the job is complete, before the next look at it."""
        def follow(run):
            while sup.status_of(str(self.host.base / run.run_id)) != "complete":
                FastTime.sleep(1)
            run.limit_s = 0
            run.within()  # what the real one asks before every look
            raise AssertionError("the limit was not reached")
        p = patch.object(own._Run, "follow", follow)
        p.start()
        self.addCleanup(p.stop)

    def test_a_job_that_is_complete_at_the_limit_is_a_success_and_all_of_it_is_copied(self):
        self.at_the_limit()
        lines, error = self.run_job()
        self.assertIsNone(error)
        self.assertNotIn(LIMIT, lines)
        self.assertIn("complete", lines)
        self.assertEqual((self.record()["outcome"], self.record()["run_id"]), ("complete", self.state()["run_id"]))
        self.assertEqual((self.root / "models" / "mixed.safetensors").read_bytes(), b"mixed model")
        self.assertEqual(self.folders(), [])
        self.assertNotIn("stop", self.ssh.log)
        self.assert_stopped(lines)

    def test_a_job_that_ends_while_the_limit_is_reached_is_a_success(self):
        self.at_the_limit()
        real, polls = own._Link.ask, []

        def ask(link, command, *words, **more):
            answer = real(link, command, *words, **more)
            if command == "poll" and not polls:  # the machine is still tidying up after the job
                polls.append(answer["status"])
                return dict(answer, status="running")
            return answer
        with patch.object(own._Link, "ask", ask):
            lines, error = self.run_job()
        self.assertIsNone(error)
        self.assertEqual(polls, ["complete"])
        self.assertNotIn(LIMIT, lines)
        self.assertEqual((self.record()["outcome"], self.ssh.log.count("stop"), self.folders()), ("complete", 1, []))
        self.assertEqual((self.root / "models" / "mixed.safetensors").read_bytes(), b"mixed model")

    def test_a_copy_that_brings_nothing_new_is_begun_again_and_then_given_up(self):
        with patch.object(own, "STALL_S", 60):
            self.ssh.hang = {"down:models": 1}
            lines, error = self.run_job()
            self.assertIsNone(error)
            self.assertEqual(self.ssh.log.count("down:models"), 2)
            self.assertEqual((self.root / "models" / "mixed.safetensors").read_bytes(), b"mixed model")
            self.ssh.hang = {"down:results": 3}
            lines, error = self.run_job()
        self.assertRegex(str(error), "nothing new arrived for 1 minutes")
        self.assertEqual((self.record()["outcome"], len(self.folders())), ("results_missing", 1))  # and nothing is lost
        self.assertNotIn(LIMIT, lines)

    def test_a_copy_that_grows_is_not_given_up(self):
        folder = self.root / "stage"
        folder.mkdir()
        with patch.object(own, "STALL_S", 30), contextlib.redirect_stdout(io.StringIO()) as out:
            watch = own._copy_watch(folder, lambda done: f"copy models {done}/90 bytes")
            for n in range(9):
                (folder / f"{n}").write_bytes(b"x" * 10)
                FastTime.sleep(11)
                watch(None)
            with patch.object(own.progress, "read_bytes", side_effect=range(100, 109)):
                for _ in range(9):  # the same files again: the folder does not grow, but scp gets data
                    FastTime.sleep(11)
                    watch(None)
            with self.assertRaises(own._Stalled):
                for _ in range(9):
                    FastTime.sleep(11)
                    watch(None)
        self.assertIn("[mqo] step: copy models 90/90 bytes", out.getvalue().splitlines())

    def test_the_lines_that_say_what_happens(self):
        lines, _ = self.run_job()
        steps = [line[len("[mqo] step: "):] for line in lines if line.startswith("[mqo] step: ")]
        self.assertEqual(steps, ["to upload: 1 file(s), 7 bytes, about 0.00 hours at 20 Mbit/s (a guess)", "connecting",
                                 "upload 1/1 my model.safetensors 0/7 bytes", "upload 1/1 my model.safetensors 7/7 bytes",
                                 "installing", "copying results", "copy results 25/25 bytes".replace("25/", "0/"),
                                 "copy models 0/11 bytes"])
        self.assertEqual(lines.count("[mqo] 3 quantizable layers in m"), 1)  # not once more for every look
        self.assertIn(f'To stop this job later, also when this program is gone: python -m mqo own-stop --state "{self.state_file}"', lines)


@unittest.skipUnless(os.name == "nt", "a Windows job object")
class TiedTest(unittest.TestCase):
    """End at once in the app ends only the runner's process; what it copies with must not go on."""

    def test_a_running_copy_ends_with_the_runner(self):
        code = ("import sys\nfrom mqo.remote import own\n"
                "own._run([sys.executable, '-c', 'import os, time; print(os.getpid(), flush=True); time.sleep(60)'], None, 60,"
                " lambda p: print(p.pid, flush=True))")
        runner = subprocess.Popen([sys.executable, "-c", code], stdout=subprocess.PIPE, text=True, cwd=REMOTE_DIR.parents[1])
        self.addCleanup(runner.stdout.close)
        self.addCleanup(runner.wait)
        self.addCleanup(runner.kill)
        from mqo.app.jobs import pid_alive

        child = int(runner.stdout.readline())
        self.assertTrue(pid_alive(child))
        runner.kill()  # as taskkill /F: no cleanup runs
        end = time.monotonic() + 10
        while pid_alive(child) and time.monotonic() < end:
            time.sleep(0.05)
        self.assertFalse(pid_alive(child))

    def test_output_and_exit_code_are_as_before(self):
        done = own._run([sys.executable, "-c", "import sys; print(sys.stdin.read()); sys.exit(3)"], b"hello", 60)
        self.assertEqual((done.returncode, done.stdout.strip()), (3, "hello"))


class EndingTest(OwnBase):
    @unittest.skipUnless(hasattr(signal, "SIGBREAK"), "Windows")
    def test_ctrl_break_and_a_closed_console_stop_the_job(self):
        self.host.job = "hang"
        before = signal.getsignal(signal.SIGBREAK)
        self.addCleanup(signal.signal, signal.SIGBREAK, before)
        signal.signal(signal.SIGBREAK, signal.SIG_DFL)
        looks = []

        def at(stage, is_before):
            if stage == "poll" and not is_before:
                looks.append(1)
                if len(looks) == 2:
                    signal.raise_signal(signal.SIGBREAK)
        self.ssh.at = at
        lines, error = self.run_job()
        self.assertIsInstance(error, KeyboardInterrupt)
        self.assert_stopped(lines)
        self.assertEqual(signal.getsignal(signal.SIGBREAK), signal.SIG_DFL)
        with own._break_guard():
            self.assertNotEqual(signal.getsignal(signal.SIGBREAK), signal.SIG_DFL)

    @unittest.skipUnless(hasattr(signal, "SIGBREAK"), "Windows")
    def test_the_apps_own_handler_for_a_stop_stays(self):
        before = signal.getsignal(signal.SIGBREAK)
        self.addCleanup(signal.signal, signal.SIGBREAK, before)
        def handler(*_args):
            pass
        signal.signal(signal.SIGBREAK, handler)
        with own._break_guard():
            self.assertIs(signal.getsignal(signal.SIGBREAK), handler)
        self.assertIs(signal.getsignal(signal.SIGBREAK), handler)

    def test_a_failed_job(self):
        self.host.job = "fail"
        lines, error = self.run_job()
        self.assertEqual(str(error), "Remote job failed")
        self.assert_stopped(lines)
        self.assertEqual(self.record()["outcome"], "failed")
        self.assertEqual(self.record()["remote_folder"], f"/root/mqo-own/{self.folders()[0].name}")
        self.assertTrue((self.out / "report.json").is_file())
        self.assertIn("quantizable", (self.out / "remote_progress.log").read_text(encoding="utf-8"))
        self.assertLess(self.ssh.log.index("stop"), self.ssh.log.index("down:progress.log"))

    def test_the_limit(self):
        for name, value in (("max_hours", 0.1), ("max_total_usd", 0.05)):
            with self.subTest(name), patch.object(own, "_hours", lambda job, size=None: 0.01):
                self.host.job = "hang"
                self.job["vast"].update({"max_hours": 4, "max_total_usd": 10, name: value})
                lines, error = self.run_job()
                self.assertIsNone(error)
                self.assertIn(LIMIT, lines)
                self.assert_stopped(lines)
                self.assertEqual(self.record()["outcome"], "capped")
                self.assertAlmostEqual(self.record()["hours"], 0.1, delta=0.05)

    def test_the_machine_keeps_the_limit_when_this_pc_is_gone(self):
        self.host.job = "hang"
        start = sup.main
        with contextlib.redirect_stdout(io.StringIO()):
            start(["start", str(MINE), "0123abcd", "60"], str(self.host.base), self.host.machine(), source="x")
        for thread in self.host.threads:  # nobody says go, stop or anything else
            thread.join(10)
        self.assertEqual(sup.status_of(str(self.host.base / "0123abcd")), "capped")
        self.assertFalse((self.host.base / "lock").exists())

    def test_a_job_that_ignores_the_first_signal(self):
        self.host.job, self.host.stubborn = "hang", True
        self.ssh.at = self.interrupt_at("poll", False, KeyboardInterrupt, skip=3)
        lines, error = self.run_job()
        self.assertIsInstance(error, KeyboardInterrupt)
        self.assert_stopped(lines)

    @staticmethod
    def interrupt_at(stage, before, kind, skip=0):
        left = [skip]

        def at(now, is_before):
            if now == stage and is_before == before:
                if left[0] == 0:
                    left[0] = -1
                    raise kind(143) if kind is SystemExit else kind()
                left[0] -= 1
        return at

    def test_interrupts_at_every_stage(self):
        stages = ["start", "up:mqo", "up:own_job.sh", "up:workflow.json", "up:my model.safetensors", "place", "up:job.json", "go", "poll"]
        for stage, before, kind in itertools.product(stages, (True, False), (KeyboardInterrupt, SystemExit)):
            with self.subTest(stage=stage, before=before, kind=kind.__name__):
                self.host.job = "hang"
                self.ssh.log.clear()
                self.ssh.at = self.interrupt_at(stage, before, kind, skip=2 if stage == "poll" else 0)
                lines, error = self.run_job()
                self.assertIsInstance(error, kind)
                self.assert_stopped(lines)
                self.assertIn("stop", self.ssh.log)
                self.assertNotIn("delete", self.ssh.log)
                self.assertEqual(self.record()["outcome"], "failed")
                started = stage in ("go", "poll")
                self.assertEqual("down:progress.log" in self.ssh.log, started)

    def test_interrupts_while_the_results_are_copied(self):
        for stage, before in itertools.product(("manifest", "down:results", "down:models"), (True, False)):
            with self.subTest(stage=stage, before=before):
                self.ssh.log.clear()
                self.ssh.at = self.interrupt_at(stage, before, KeyboardInterrupt)
                lines, error = self.run_job()
                self.assertIsInstance(error, KeyboardInterrupt)
                self.assert_stopped(lines)
                self.assertFalse({"stop", "delete"} & set(self.ssh.log))  # it was complete; everything is still there
                self.assertEqual(self.record()["outcome"], "results_missing")
                self.assertTrue(self.record()["remote_folder"])

    def test_nothing_was_started_before_the_first_write(self):
        for before in (True, False):
            with self.subTest(before=before):
                self.ssh.at = self.interrupt_at("probe", before, KeyboardInterrupt)
                lines, error = self.run_job()
                self.assertIsInstance(error, KeyboardInterrupt)
                self.assertNotIn(LEFT, lines)
                self.assertFalse(self.state_file.exists())
                self.assertEqual(self.folders(), [])

    def test_a_second_interrupt_only_ends_the_copies(self):
        self.host.job = "hang"
        first, second = self.interrupt_at("poll", False, KeyboardInterrupt, skip=2), self.interrupt_at("down:progress.log", True, KeyboardInterrupt)
        self.ssh.at = lambda *a: (first(*a), second(*a))
        lines, error = self.run_job()
        self.assertIsInstance(error, KeyboardInterrupt)
        self.assert_stopped(lines)
        self.assertTrue((self.out / "remote_run.json").is_file())

    def test_a_machine_that_does_not_answer_the_stop(self):
        self.host.job = "hang"
        interrupt = self.interrupt_at("poll", False, KeyboardInterrupt, skip=3)

        def at(*args):
            try:
                interrupt(*args)
            except KeyboardInterrupt:
                self.ssh.dead = True
                raise
        self.ssh.at = at
        lines, error = self.run_job()
        self.assertIsInstance(error, KeyboardInterrupt)
        self.assertEqual(lines[-1], LEFT)
        self.assertIn(UNSURE, lines)
        self.assertEqual(self.state()["state"], "active")
        self.assertEqual(self.record()["outcome"], "failed")
        # the app then does this, once the machine answers again
        self.ssh.dead, self.ssh.at = False, lambda *a: None
        with contextlib.redirect_stdout(io.StringIO()):
            self.assertEqual(own.own_stop(self.state_file), 0)
        self.assertEqual(self.state()["state"], "ended")
        self.assertEqual(self.host.running(), [])

    def test_a_lost_connection_during_the_stop_is_tried_again(self):
        self.host.job = "hang"
        interrupt, tries = self.interrupt_at("poll", False, KeyboardInterrupt, skip=2), []

        def at(stage, before):
            interrupt(stage, before)
            if stage == "stop" and before:
                tries.append(1)
                if len(tries) == 1:
                    raise subprocess.TimeoutExpired("ssh", 5)
        self.ssh.at = at
        lines, _ = self.run_job()
        self.assertEqual(len(tries), 2)
        self.assert_stopped(lines)

    def test_a_supervisor_that_was_killed(self):
        self.host.job = "hang"

        def at(stage, before):
            if stage == "poll" and before and self.ssh.log.count("poll") == 3:
                run = self.folders()[0]
                pid = json.loads((run / "supervisor.json").read_text(encoding="utf-8"))["pid"]
                self.host.processes[pid].env = {}  # as dead as it gets in a thread: no mark and not the same process
                self.host.processes[pid].start = 1
        self.ssh.at = at
        lines, error = self.run_job()
        self.assertRegex(str(error), "ended without a result")
        self.assertEqual(lines[-1], LEFT)
        self.assertEqual(self.state()["state"], "ended")
        self.assertEqual([p for p in self.host.running() if p.env.get("MQO_OWN_RUN")], [])

    def test_a_machine_that_was_stopped_during_the_job(self):
        self.host.job = "hang"

        def at(stage, before):
            if stage == "poll" and not before:
                self.ssh.dead = True
                self.info = dict(self.info, actual_status="exited")
        self.ssh.at = at
        lines, error = self.run_job()
        self.assertRegex(str(error), r"stopped during the job \(vast.ai says: exited\)")
        self.assertEqual((self.state()["state"], lines[-1]), ("ended", LEFT))
        self.ssh.dead = False
        with contextlib.redirect_stdout(io.StringIO()):
            sup.main(["stop", str(MINE), self.state()["run_id"], "40"], str(self.host.base), self.host.machine())


class RefusalTest(OwnBase):
    def refused(self, pattern, **kwargs):
        lines, error = self.run_job(**kwargs)
        self.assertRegex(str(error), pattern)
        self.assertEqual(self.folders(), [])
        self.assertFalse((self.host.base / "lock").exists() and not kwargs)
        self.assertFalse(self.state_file.exists())
        self.assertNotIn(LEFT, lines)
        self.assertLessEqual(set(self.ssh.log), {"probe"})
        return lines

    def test_the_wrong_machine(self):
        self.info["ssh_host"] = None
        self.host.container["CONTAINER_ID"] = "C.78"
        self.refused("is instance 78, not 77")
        self.host.container = {"PATH": "/usr/bin"}
        self.refused("does not say which")

    def test_a_machine_in_use(self):
        self.host.gpu_mb = 9000
        self.refused("Something else is using the first GPU")

    def test_a_full_disk(self):
        self.host.free = 59 * 10 ** 9
        self.refused("59 GB of free disk space; this job needs 60 GB")
        with patch.object(own, "FREE_BYTES", 10 ** 9):
            self.host.free = 10 ** 9 + 3  # room for the reserve, not for the upload (7 bytes) as well
            self.refused("free disk space")

    def test_no_pytorch(self):
        self.host.python = None
        self.refused("with PyTorch")

    def test_another_job_there(self):
        other = self.host.spawn({"MQO_OWN_RUN": "aaaaaaaa"})
        self.assertIsNone(sup.take_lock(str(self.host.base), "aaaaaaaa", self.host.machine(other)))
        lines, error = self.run_job()
        self.assertRegex(str(error), "run aaaaaaaa")
        self.assertEqual((other.signals, self.folders()), ([], []))
        self.assertTrue((self.host.base / "lock" / "owner.json").exists())

    def test_what_vast_ai_says(self):
        good = self.info
        for change, pattern in (({"actual_status": "exited"}, "is not running"), ({"dph_total": None}, "what your instance 77 costs"),
                                ({"id": 78}, "has no instance 77"),
                                ({"public_ipaddr": "-oProxyCommand=x", "ssh_host": None}, "no ssh address")):
            with self.subTest(change):
                self.info = dict(good, **change)
                self.refused(pattern)
        self.info = None
        self.refused("has no instance 77")
        self.info, self.status = good, 404
        self.refused("has no instance 77")
        self.status = 500
        self.refused(r"vast.ai did not answer \(HTTP 500\)")
        self.assertEqual(self.ssh.log, [])

    def test_a_machine_that_an_optimizer_job_rented(self):
        for label in ("mqo-flux-0123abcd", " mqo-mine"):
            self.info["label"] = label
            for dry in ({}, {"dry_run": True}):
                with self.subTest(label=label, **dry):
                    self.refused("was rented by an optimizer job", **dry)
        self.assertEqual((self.ssh.log, self.out.exists()), ([], False))
        self.info["label"] = "my mqo- box"
        self.assertIsNone(self.run_job()[1])

    def test_the_cost(self):
        self.job["vast"]["max_total_usd"] = 0.1
        self.refused("Estimated cost exceeds max_total_usd")

    def test_bad_ids(self):
        for bad in (None, True, 0, -1, "77", 7.0):
            with self.subTest(bad):
                self.job["vast"]["instance_id"] = bad
                self.refused("vast.instance_id must be")
        self.assertEqual(self.requests, [])

    def test_a_dry_run_only_asks_vast_ai(self):
        lines, error = self.run_job(dry_run=True)
        self.assertIsNone(error)
        self.assertEqual((len(lines), len(self.requests), self.ssh.log, self.out.exists()), (2, 1, [], False))
        self.assertTrue(lines[1].startswith("[mqo] step: to upload: 1 file(s), 7 bytes"))

    def test_a_key_that_is_not_on_the_instance(self):
        denied = subprocess.CompletedProcess([], 255, "", "root@1.2.3.4: Permission denied (publickey).\n")
        with patch.object(own, "_run", return_value=denied) as run:
            self.refused("this PC's ssh key is not on that instance. Add it on vast.ai under the instance's ssh keys")
        self.assertEqual(run.call_count, 2)  # each route once, no waiting

    def test_no_ssh_answer(self):
        self.ssh.dead = True
        began = FastTime.monotonic()
        self.refused("did not answer over ssh: ssh: connect to host: Connection timed out")
        self.assertLess(FastTime.monotonic() - began, 120)

    def test_the_second_route_is_used(self):
        asked = []

        def run(args, data=None, timeout=60):
            asked.append(args[-2])
            if args[-2] == "root@1.2.3.4":
                return subprocess.CompletedProcess(args, 255, "", "Connection refused")
            return subprocess.CompletedProcess(args, 3, '@mqo {"error": "reached"}\n', "")
        with patch.object(own, "_run", run):
            self.refused("reached")
        self.assertEqual(asked, ["root@1.2.3.4", "root@ssh5.vast.ai"])
        self.assertEqual(own._routes(dict(self.info, image_runtype="jupyter_direc ssh_direc ssh_proxy")),
                         [("1.2.3.4", PORT), ("ssh5.vast.ai", 12346)])


class OwnStopTest(OwnBase):
    def stop(self, **change):
        state = {"schema": "mqo/1", "kind": "own_run", "instance_id": MINE, "host": "1.2.3.4", "port": PORT, "run_id": "0123abcd", "state": "active"}
        state.update(change)
        self.state_file.parent.mkdir(exist_ok=True)
        self.state_file.write_text(json.dumps(state), encoding="utf-8")
        out, err = io.StringIO(), io.StringIO()
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
            code = cli.main(["own-stop", "--state", str(self.state_file)])
        self.printed = out.getvalue()
        return code

    def test_every_field_is_checked(self):
        for change in ({"schema": "x"}, {"kind": "job"}, {"instance_id": True}, {"instance_id": "77"}, {"instance_id": 0},
                       {"host": "-oProxyCommand=calc"}, {"host": "a b"}, {"host": "x;y"}, {"host": None}, {"port": 0}, {"port": 70000},
                       {"port": "22"}, {"port": True}, {"run_id": "../../etc"}, {"run_id": "0123ABCD"}, {"run_id": "0123abcd\n"},
                       {"state": "done"}):
            with self.subTest(change):
                self.assertEqual(self.stop(**change), 1)
        self.assertEqual(self.ssh.log, [])
        with contextlib.redirect_stderr(io.StringIO()):
            self.assertEqual(own.own_stop(self.root / "missing.json"), 1)

    def test_already_ended(self):
        self.assertEqual((self.stop(state="ended"), self.ssh.log), (0, []))

    def test_no_key_and_no_request(self):
        with patch.object(own, "secret_sources", side_effect=AssertionError("read the keys")), \
                patch("mqo.config._read", side_effect=AssertionError("read a key file")):
            self.assertEqual(self.stop(), 0)  # nothing of that run is there
        self.assertEqual((self.ssh.log, self.requests, self.state()["state"]), (["stop"], [], "ended"))

    def test_a_late_start_finds_the_run_stopped(self):
        self.assertEqual(self.stop(), 0)
        with contextlib.redirect_stdout(io.StringIO()) as out:
            sup.main(["start", str(MINE), "0123abcd", "60"], str(self.host.base), self.host.machine(), source="x")
        self.assertIn("stopped before it started", out.getvalue())
        self.assertEqual(self.host.threads, [])

    def test_one_try_when_nothing_answers(self):
        calls = []
        with patch.object(own, "_run", side_effect=lambda *a: (calls.append(a[2]), subprocess.CompletedProcess([], 255, "", "no route"))[1]):
            self.assertEqual(self.stop(), 1)
        self.assertEqual(calls, [90])
        self.assertEqual((self.printed.strip(), self.state()["state"]), (UNSURE, "active"))

    def test_another_machine_at_that_address(self):
        self.host.container["CONTAINER_ID"] = "78"
        self.assertEqual((self.stop(), self.state()["state"], self.folders()), (1, "active", []))


class SupervisorTest(OwnBase):
    RUN = "0123abcd"

    def setUp(self):
        super().setUp()
        self.base = str(self.host.base)
        self.m = self.host.machine()

    def make(self):
        return sup.make_run(self.base, self.RUN)

    def test_ids(self):
        for raw, wanted in (("C.77", 77), ("77", 77), (" 77\n", 77), ("", None), (None, None), ("C.", None), ("0", None), ("7 7", None), ("77x", None)):
            self.assertEqual(sup.parse_id(raw), wanted, raw)
        self.m.env = {}
        self.assertEqual(sup.identity(self.m), {77})  # from the first process
        self.host.container = {"VAST_CONTAINERLABEL": "C.5"}
        self.assertEqual(sup.identity(self.m), {5})
        self.host.container = {}
        home = Path(self.m.home())
        home.mkdir()
        (home / ".vast_containerlabel").write_text("C.6\n", encoding="utf-8")
        self.assertEqual(sup.identity(self.m), {6})
        shutil.rmtree(home)
        self.assertEqual(sup.identity(self.m), set())
        self.m.env, self.host.container = {"CONTAINER_ID": "77"}, {"CONTAINER_ID": "C.78"}  # they disagree
        with self.assertRaises(sup.Problem):
            sup.check_identity(self.m, 77)

    def test_reading_proc(self):
        machine = sup.Machine()
        machine.proc = str(self.root / "proc")
        for pid, state in ((12, "S"), (13, "Z")):
            folder = self.root / "proc" / str(pid)
            folder.mkdir(parents=True)
            (folder / "stat").write_text(f"{pid} (a (b) c) {state} " + " ".join(str(n) for n in range(4, 50)), encoding="utf-8")
            (folder / "environ").write_bytes(b"A=1\0MQO_OWN_RUN=0123abcd\0B=x=y\0")
        (self.root / "proc" / "self").mkdir()
        self.assertEqual(sorted(machine.pids()), [12, 13])
        self.assertEqual((machine.start_time(12), machine.start_time(13), machine.start_time(14)), (22, None, None))
        self.assertEqual(machine.environ(12), {"A": "1", "MQO_OWN_RUN": "0123abcd", "B": "x=y"})
        self.assertEqual(sup.marked(machine, "0123abcd"), [12])
        self.assertEqual(sup.marked(machine, "0123abc"), [])

    def test_the_sweep_only_ends_what_has_our_mark(self):
        ours, hard = self.host.spawn({"MQO_OWN_RUN": self.RUN}), self.host.spawn({"MQO_OWN_RUN": self.RUN}, stubborn=True)
        other = self.host.spawn({"MQO_OWN_RUN": "ffffffff", "NOTE": self.RUN})
        self.assertEqual(sup.sweep(self.m, self.RUN), [])
        self.assertEqual((len(ours.signals), len(hard.signals), other.signals, other.code), (1, 2, [], None))

    def test_the_lock(self):
        first, second = self.host.spawn({}), self.host.spawn({})
        self.assertIsNone(sup.take_lock(self.base, "aaaaaaaa", self.host.machine(first)))
        self.assertEqual(sup.take_lock(self.base, "bbbbbbbb", self.host.machine(second))["run_id"], "aaaaaaaa")
        sup.release_lock(self.base, "bbbbbbbb", self.host.machine(second))
        sup.release_lock(self.base, "aaaaaaaa", self.host.machine(second))  # its owner lives
        self.assertTrue((self.host.base / "lock").is_dir())
        first.start = 5  # the number belongs to another process now
        self.assertIsNone(sup.take_lock(self.base, "bbbbbbbb", self.host.machine(second)))
        sup.release_lock(self.base, "aaaaaaaa", self.host.machine(first))  # no longer its own
        self.assertEqual(sup.lock_holder(self.base, self.m)["run_id"], "bbbbbbbb")
        second.code = 0
        sup.release_lock(self.base, "bbbbbbbb", self.m)
        self.assertFalse((self.host.base / "lock").exists())
        (self.host.base / "lock").mkdir()  # its maker ended before it wrote its name
        self.assertIsNone(sup.take_lock(self.base, "cccccccc", self.m))

    def test_a_supervisor_that_finds_the_lock_taken_touches_nothing(self):
        other = self.host.spawn({"MQO_OWN_RUN": "aaaaaaaa"})
        sup.take_lock(self.base, "aaaaaaaa", self.host.machine(other))
        with contextlib.redirect_stdout(io.StringIO()) as out:
            self.assertEqual(sup.main(["start", str(MINE), self.RUN, "60"], self.base, self.m, source="x"), 3)
        self.assertIn("run aaaaaaaa", out.getvalue())
        self.assertEqual((other.signals, sup.lock_holder(self.base, self.m)["run_id"]), ([], "aaaaaaaa"))

    def test_deleting(self):
        for bad in ("theirs", "", ".", "..", "../x", "0123abcd/..", "0123ABCD", None):
            with self.subTest(bad), self.assertRaises(sup.Problem):
                sup.delete(self.base, MINE, bad, self.m)
        run = Path(self.make())
        with self.assertRaisesRegex(sup.Problem, "not complete"):
            sup.delete(self.base, MINE, self.RUN, self.m)
        sup.set_status(str(run), "complete")
        (run / sup.SENTINEL).write_text("ffffffff", encoding="utf-8")
        with self.assertRaisesRegex(sup.Problem, "not the one of this run"):
            sup.delete(self.base, MINE, self.RUN, self.m)
        (run / sup.SENTINEL).write_text(self.RUN, encoding="utf-8")
        with self.assertRaisesRegex(sup.Problem, "not 78"):
            sup.delete(self.base, 78, self.RUN, self.m)
        busy = self.host.spawn({"MQO_OWN_RUN": self.RUN})
        with self.assertRaisesRegex(sup.Problem, "still runs"):
            sup.delete(self.base, MINE, self.RUN, self.m)
        busy.code = 0
        self.assertEqual(sup.delete(self.base, MINE, self.RUN, self.m), {"deleted": True})
        self.assertFalse(run.exists())

    def test_links_are_refused(self):
        real = self.root / "elsewhere"
        real.mkdir()
        (real / sup.SENTINEL).write_text(self.RUN, encoding="utf-8")
        (real / "status").write_text("complete", encoding="utf-8")
        try:
            os.symlink(real, self.host.base / self.RUN, target_is_directory=True)
        except OSError:  # Windows without the right to make links: say it is one
            os.rename(real, self.host.base / self.RUN)
            real = self.host.base / self.RUN
            stack = patch.object(sup, "real_dir", lambda path: Path(path).name != self.RUN and os.path.isdir(path))
        else:
            stack = contextlib.nullcontext()
        with stack, self.assertRaises(sup.Problem):
            sup.delete(self.base, MINE, self.RUN, self.m)
        self.assertTrue((real / "status").exists())

    def test_paths_inside_the_run(self):
        run = self.make()
        self.assertEqual(sup.inside(run, "inputs/0/a b.bin"), os.path.join(run, "inputs", "0", "a b.bin"))
        for bad in ("", "/etc/passwd", "../x", "a/../../x", "a//b", None, 5, "a\0b"):
            with self.subTest(bad), self.assertRaises(sup.Problem):
                sup.inside(run, bad)

    def test_the_newest_pytorch_is_used(self):
        found = {"/usr/bin/python3": "ok 2.1.0", "/opt/conda/bin/python3": "ok 2.10.1+cu130", "/venv/main/bin/python3": "ok"}
        self.m.output = lambda command, timeout=20: found.get(command[0])
        with patch.object(sup.os.path, "exists", lambda p: p in found), patch.object(sup.os, "access", lambda *a: True):
            self.assertEqual(sup.pythons(self.m), {"python": "/opt/conda/bin/python3", "torch": "2.10.1+cu130"})

    def test_an_error_is_an_answer(self):
        with contextlib.redirect_stdout(io.StringIO()) as out:
            self.assertEqual(sup.main(["poll", str(MINE), self.RUN], self.base, self.m), 3)
            self.assertEqual(sup.main(["nonsense", str(MINE)], self.base, self.m), 4)
        self.assertEqual([line.startswith('@mqo {"error"') for line in out.getvalue().splitlines()], [True, True])


class CliTest(OwnBase):
    def cli(self, *extra, job=None, env=None):
        path = self.root / "job.json"
        path.write_text(json.dumps(job or self.job), encoding="utf-8")
        self.err = io.StringIO()
        with patch.dict(os.environ, env or {}), contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(self.err), \
                patch.object(own, "run_own", return_value="there") as mine, patch.object(pipeline, "run_local", return_value="here") as here, \
                patch("mqo.remote.vast.run_vast", return_value="rented") as rent, patch.object(ramguard, "start") as guard:
            code = cli.main(["run", str(path), *extra])
        return code, [name for name, m in (("own", mine), ("local", here), ("vast", rent), ("guard", guard)) if m.called]

    def test_where_each_target_runs(self):
        vast, local, none, odd = (dict(self.job, target=t) for t in ("vast", "local", None, "instnace"))
        mine, no_rent = {"MQO_NO_RENT": "1", "MQO_EXPECT_INSTANCE": str(MINE)}, {"MQO_NO_RENT": "1"}
        for args, job, env, wanted in (
                ((), self.job, None, (0, ["own"])), ((), self.job, mine, (0, ["own"])), ((), self.job, no_rent, (0, ["own"])),
                (("--dry-run",), self.job, mine, (0, ["own"])), (("--force-local",), self.job, no_rent, (0, ["local", "guard"])),
                ((), vast, None, (0, ["vast"])), ((), vast, no_rent, (2, [])), ((), local, None, (0, ["local", "guard"])),
                ((), none, None, (0, ["local", "guard"])),
                # only an own-instance run of that instance may start
                ((), vast, mine, (2, [])), ((), vast, {"MQO_EXPECT_INSTANCE": str(MINE)}, (2, [])), ((), local, mine, (2, ["guard"])),
                (("--force-local",), self.job, mine, (2, ["guard"])), (("--dry-run",), vast, mine, (2, [])),
                ((), self.job, {"MQO_EXPECT_INSTANCE": "78"}, (2, [])), ((), self.job, {"MQO_EXPECT_INSTANCE": "7"}, (2, [])),
                # never this PC instead
                ((), odd, None, (2, ["guard"])), (("--force-local",), odd, None, (2, ["guard"])), (("--dry-run",), odd, None, (2, []))):
            with self.subTest(args=args, target=job["target"], env=env):
                self.assertEqual(self.cli(*args, job=job, env=env), wanted, self.err.getvalue())

    def test_targets(self):
        self.assertEqual([pipeline.target_of({"target": t}) for t in ("local", "vast", "instance", None, "")], ["local", "vast", "instance", "local", "local"])
        for bad in ("Instance", " vast", 5, ["vast"], True):
            with self.subTest(bad), self.assertRaisesRegex(ValueError, "unknown target"):
                pipeline.target_of({"target": bad})


class PartsTest(unittest.TestCase):
    def test_no_way_to_rent_or_end_a_machine(self):
        texts = {name: (REMOTE_DIR / name).read_text(encoding="utf-8") for name in ("own.py", "own_job.sh", "own_supervisor.py")}
        texts["transfer.py"] = (REMOTE_DIR / "transfer.py").read_text(encoding="utf-8")
        for name, text in texts.items():
            with self.subTest(name):
                self.assertNotRegex(text, r"\bDELETE\b|\bPUT\b|\bPOST\b|reaper|watchdog|asks/")
                self.assertNotRegex(text, r"/root/ComfyUI|/root/mqo-venv|/root/mqo-work")
                self.assertNotRegex(text, r"import vast|remote\.vast import|from \.vast")
        calls = re.findall(r"\brequests\.(\w+)\(|\bSession\b|urllib|http\.client", texts["own.py"])
        self.assertEqual(calls, ["get"])
        self.assertNotIn("requests", texts["own_supervisor.py"])
        self.assertNotRegex(texts["own_supervisor.py"], r"urllib|http\.client|socket")
        self.assertNotIn("CONTAINER_API_KEY", texts["own.py"] + texts["own_job.sh"])
        self.assertEqual(texts["own_supervisor.py"].count("CONTAINER_API_KEY"), 1)
        self.assertIn("CONTAINER_API_KEY", sup.DROPPED)
        self.assertEqual(own.OWN_ROOT, sup.BASE)

    def test_importing_it_loads_nothing_that_rents(self):
        code = ("import sys, mqo.remote.own, mqo.cli\n"
                "print([m for m in ('mqo.remote.reaper', 'mqo.remote.vast') if m in sys.modules])")
        done = subprocess.run([sys.executable, "-c", code], cwd=REMOTE_DIR.parents[1], capture_output=True, text=True, timeout=120)
        self.assertEqual((done.returncode, done.stdout.strip()), (0, "[]"), done.stderr)

    def test_the_job_script(self):
        raw = (REMOTE_DIR / "own_job.sh").read_bytes()
        text = own._lf(REMOTE_DIR / "own_job.sh").decode()
        self.assertNotIn("\r", text)
        self.assertTrue(raw)
        self.assertEqual(set(re.findall(r"/root/[\w-]+", text)), {"/root/mqo-own"})
        self.assertLess(text.index("mqo node-packs"), text.index("mqo run job.json --force-local"))
        self.assertNotRegex(text, r"\b(kill|pkill|killall|shutdown|reboot|rm)\b")
        bash = shutil.which("bash")
        if bash:
            self.assertEqual(subprocess.run([bash, "-n"], input=text.encode(), timeout=60).returncode, 0)

    def test_the_pack_installer_takes_the_run_folders(self):
        with patch.dict(os.environ, {"MQO_OWN_RUN": "0123abcd"}), self.assertRaisesRegex(ValueError, "must name its folders"):
            install_packs.main()
        with self.assertRaisesRegex(ValueError, "go together"):
            install_packs.main("/x")
        with tempfile.TemporaryDirectory() as tmp:
            import tarfile

            root = Path(tmp)
            for name, data in (("node.py", b"pass"), ("requirements.txt", b"six\n")):
                (root / name).write_bytes(data)
            with tarfile.open(root / "p.tar.gz", "w:gz") as tar:
                for name in ("node.py", "requirements.txt"):
                    tar.add(root / name, name)
            (root / "job.json").write_text(json.dumps({"custom_node_packs": [{"name": "p", "archive": str(root / "p.tar.gz"), "single_file": False}]}), encoding="utf-8")
            real = open
            with patch.object(install_packs, "open", lambda p, **k: real(root / p, **k), create=True), \
                    patch.object(install_packs.subprocess, "call", return_value=0) as call:
                install_packs.main(str(root / "nodes"), "/run/venv/bin/python", "/run/constraints.txt")
            self.assertTrue((root / "nodes" / "p" / "node.py").is_file())
            self.assertEqual(call.call_args.args[0][:6], ["/run/venv/bin/python", "-m", "pip", "install", "-c", "/run/constraints.txt"])

    def test_the_plan_uses_the_folder_it_is_given(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for name in ("w.json", "m.safetensors", "i.png"):
                (root / name).write_bytes(b"{}")
            job = {"workflow": "w.json", "model": {"source": "m.safetensors"}, "input_files": [{"source": "i.png", "name": "i.png"}],
                   "build": {"targets": [{"kind": "all", "format": "nvfp4"}], "upload": {"bucket": "me/b"}}, "vast": {}}
            with patch.object(transfer.upload, "validate_build", return_value={"upload": {"bucket": "me/b"}}):
                remote, _, uploads = transfer.plan_inputs(root / "job.json", job, "/there/run", "/there/run/C")
        self.assertNotIn("/root", json.dumps(remote))
        self.assertEqual([path for _, path in uploads], ["/there/run/inputs/0/m.safetensors", "/there/run/inputs/input_0_i.png"])
        self.assertEqual(remote["output"]["build_dir"], "/there/run/build")


class RunCommandTest(unittest.TestCase):
    """own._run, with real programs."""

    def test_bytes_go_in_and_text_comes_out(self):
        data = b"a\nb\r\n" * 20000
        code = "import sys; d = sys.stdin.buffer.read(); print(len(d), d.count(b'\\r')); print('caf\\u00e9', file=sys.stderr); sys.exit(3)"
        with patch.dict(os.environ, {"PYTHONIOENCODING": "utf-8"}):
            done = own._run([sys.executable, "-c", code], data, 60)
        self.assertEqual((done.returncode, done.stdout.split(), done.stderr.strip()), (3, ["100000", "20000"], "caf\u00e9"))

    def test_a_command_that_hangs(self):
        with self.assertRaises(subprocess.TimeoutExpired):
            own._run([sys.executable, "-c", "import time; time.sleep(60)"], None, 1)

    def test_an_interrupt_gets_through_at_once(self):
        import signal

        def interrupt():
            time.sleep(1)
            signal.raise_signal(signal.SIGINT)
        old = signal.signal(signal.SIGINT, signal.default_int_handler)
        self.addCleanup(signal.signal, signal.SIGINT, old)
        threading.Thread(target=interrupt, daemon=True).start()
        began = time.monotonic()
        with self.assertRaises(KeyboardInterrupt):
            own._run([sys.executable, "-c", "import time; time.sleep(30)"], None, 60)
        self.assertLess(time.monotonic() - began, 10)

    @unittest.skipUnless(shutil.which("sh"), "no sh here")
    def test_the_command_line_survives_the_shell(self):
        python = "'" + sys.executable.replace("\\", "/") + "' -B "
        source = b"import sys\nprint(__name__, sys.argv[1:], 'print' in SOURCE)\n"
        done = own._run([shutil.which("sh"), "-c", python + own._FROM_STDIN + "probe 77"], source, 60)
        self.assertEqual(done.stdout.strip(), "__main__ ['probe', '77'] True", done.stderr)


if __name__ == "__main__":
    unittest.main()
