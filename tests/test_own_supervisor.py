"""own_supervisor.py by itself: what it does on the user's instance, with real processes where that is possible.

LinuxTest needs /proc, flock and signals, so it is skipped elsewhere. It runs the program the way mqo.remote.own does over
ssh (from stdin, then from the copy in the run folder), in a temporary folder that stands for /root/mqo-own, with a small
stand-in for own_job.sh. It ends only processes it started. Needs python3, bash and nothing else:

    python3 tests/test_own_supervisor.py -v
"""
import contextlib
import importlib.util
import json
import os
import re
import shutil
import signal
import subprocess
import sys
import tempfile
import time
import unittest
from pathlib import Path

PROGRAM = Path(__file__).resolve().parents[1] / "mqo" / "remote" / "own_supervisor.py"
spec = importlib.util.spec_from_file_location("own_supervisor_alone", str(PROGRAM))
sup = importlib.util.module_from_spec(spec)
spec.loader.exec_module(sup)

INSTANCE, OTHER_RUN, SECRET = 77, "ffffffff", "hf_secret_of_the_test"
LINUX = sys.platform.startswith("linux") and shutil.which("bash") is not None
# What an image or its user may have set. Nothing of it may reach the job, except what is in KEPT.
FOREIGN = {
    "CONTAINER_API_KEY": "k1", "VAST_API_KEY": "k2", "NVIDIA_API_KEY": "k3", "PIP_INDEX_URL": "http://x.invalid", "PIP_TARGET": "/x",
    "PIP_CONFIG_FILE": "/x/pip.conf", "PYTHONUSERBASE": "/x", "PYTHONSTARTUP": "/x", "VIRTUAL_ENV": "/x", "CONDA_PREFIX": "/x",
    "HF_HUB_CACHE": "/x", "HF_ENDPOINT": "http://x.invalid", "HUGGINGFACE_HUB_CACHE": "/x", "HUGGING_FACE_HUB_TOKEN": "k4",
    "TRANSFORMERS_CACHE": "/x", "GIT_DIR": "/x", "GIT_CONFIG_GLOBAL": "/x", "GIT_SSH_COMMAND": "x", "XDG_CONFIG_HOME": "/x",
    "XDG_DATA_HOME": "/x", "TRITON_CACHE_DIR": "/x", "MPLCONFIGDIR": "/x", "NUMBA_CACHE_DIR": "/x",
    "CUDA_CACHE_PATH": "/x", "CUDA_VISIBLE_DEVICES": "3", "LD_PRELOAD_NOT": "x", "BASH_ENV": "", "AWS_SECRET_ACCESS_KEY": "k5"}
KEPT = {"LD_LIBRARY_PATH": "/opt/nowhere/lib", "NVIDIA_VISIBLE_DEVICES": "all", "CUDA_HOME": "/usr/local/cuda", "LANG": "C.UTF-8"}
OURS = {"MQO_OWN_RUN", "MQO_NO_RENT", "HOME", "TMPDIR", "XDG_CACHE_HOME", "PIP_CACHE_DIR", "TORCH_HOME", "HF_HOME", "CUDA_CACHE_PATH",
        "TRITON_CACHE_DIR", "NUMBA_CACHE_DIR", "MPLCONFIGDIR", "XDG_CONFIG_HOME", "XDG_DATA_HOME",
        "PIP_CONFIG_FILE", "PYTHONNOUSERSITE", "GIT_CONFIG_GLOBAL", "GIT_TERMINAL_PROMPT", "HF_TOKEN", "CIVITAI_TOKEN",
        "HF_XET_HIGH_PERFORMANCE", "PYTHONUNBUFFERED", "CUDA_DEVICE_ORDER", "CUDA_VISIBLE_DEVICES"}


class MadeUp(sup.Machine):
    """A machine of made-up processes: {pid: [environment, start time]}. Its clock only moves when something waits."""

    def __init__(self, pid=10):
        self.env, self.pid, self.now = {"CONTAINER_ID": "C.%d" % INSTANCE}, pid, 0.0
        self.all = {pid: [{}, pid * 10]}
        self.immortal, self.signals = set(), []

    def sleep(self, seconds):
        self.now += seconds

    def clock(self):
        return self.now

    def home(self):
        return "/nonexistent"

    def pids(self):
        return list(self.all)

    def environ(self, pid):
        return self.all[pid][0] if pid in self.all else {}

    def start_time(self, pid):
        return self.all[pid][1] if pid in self.all else None

    def kill(self, pid, signum):
        self.signals.append((pid, signum))
        if pid not in self.immortal:
            self.all.pop(pid, None)


class LogicTest(unittest.TestCase):
    RUN = "0123abcd"

    def setUp(self):
        self.root = os.path.realpath(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, self.root, ignore_errors=True)
        self.base = os.path.join(self.root, "own")
        os.mkdir(self.base)
        self.m = MadeUp()

    def write(self, *parts, text=""):
        path = os.path.join(self.root, *parts)
        with open(path, "w", encoding="utf-8") as stream:
            stream.write(text)
        return path

    def link(self, target, path):
        try:
            os.symlink(target, path, target_is_directory=os.path.isdir(target))
        except OSError:
            self.skipTest("no right to make links here")

    def stale_lock(self, run_id):
        """The lock of a run whose supervisor (pid 50) is gone."""
        os.mkdir(os.path.join(self.base, "lock"))
        self.write("own", "lock", "owner.json", text=json.dumps({"run_id": run_id, "pid": 50, "start": 500}))

    def test_the_syntax_is_old_enough(self):
        import ast
        if sys.version_info >= (3, 8):
            ast.parse(PROGRAM.read_text(encoding="utf-8"), feature_version=(3, 6))

    def test_the_environment_of_the_job(self):
        image = dict(FOREIGN, **KEPT)
        image.update(PATH="/usr/bin", PYTHONPATH="/x", PYTHONHOME="/x", HOME="/root", LD_PRELOAD="/x.so")
        env = sup.job_env(image, "/r", self.RUN, {"HF_TOKEN": "a"})
        self.assertEqual(set(env), OURS | set(KEPT) | {"PATH"})
        self.assertEqual({k: env[k] for k in KEPT}, KEPT)
        self.assertEqual((env["HOME"], env["PIP_CONFIG_FILE"], env["GIT_CONFIG_GLOBAL"], env["PYTHONNOUSERSITE"], env["CUDA_VISIBLE_DEVICES"],
                          env["CUDA_CACHE_PATH"], env["HF_TOKEN"], env["CIVITAI_TOKEN"], env["MQO_OWN_RUN"]),
                         ("/r/home", "/dev/null", "/dev/null", "1", "0", "/r/cache/cuda", "a", "", self.RUN))
        folders = {k: v for k, v in env.items() if re.search("HOME$|DIR$|CACHE_PATH$", k) and k not in KEPT}
        self.assertEqual((len(folders), [k for k, v in folders.items() if not v.startswith("/r/")]), (12, []))
        self.assertEqual(sup.clean_env({"PATH": "/a", "CUDA_HOME": "/c"}, {"PATH": "/b"}), {"PATH": "/b", "CUDA_HOME": "/c"})

    def test_taking_over_ends_the_old_run_first(self):
        old = sup.make_run(self.base, "aaaaaaaa")
        sup.set_status(old, "running")
        self.write("own", "aaaaaaaa", ".tokens", text="{}")
        self.write("own", "aaaaaaaa", ".tokens.part", text="{")
        self.stale_lock("aaaaaaaa")
        self.m.all.update({60: [{sup.MARK: "aaaaaaaa"}, 600], 61: [{sup.MARK: "bbbbbbbb"}, 610], 62: [{}, 620]})
        self.assertIsNone(sup.take_lock(self.base, self.RUN, self.m))
        self.assertEqual((sorted(self.m.all), [pid for pid, _ in self.m.signals]), ([10, 61, 62], [60]))
        self.assertEqual((sup.status_of(old), sorted(os.listdir(old))), ("failed", [sup.SENTINEL, "status"]))
        self.assertEqual(sup.lock_holder(self.base, self.m)["run_id"], self.RUN)

    def test_no_takeover_while_something_of_the_old_run_lives(self):
        self.stale_lock("aaaaaaaa")
        self.m.all[60] = [{sup.MARK: "aaaaaaaa"}, 600]
        self.m.immortal.add(60)
        with self.assertRaisesRegex(sup.Problem, "run aaaaaaaa.*process 60 of it could not be ended"):
            sup.take_lock(self.base, self.RUN, self.m)
        self.assertEqual(sup.read_object(os.path.join(self.base, "lock", "owner.json"))["run_id"], "aaaaaaaa")
        self.assertEqual([s for _, s in self.m.signals], [signal.SIGTERM, sup.SIGKILL])
        run = sup.make_run(self.base, self.RUN)
        self.assertEqual(sup.supervise(self.base, self.RUN, 60, self.m), 3)
        said = sup.read_object(os.path.join(run, "supervisor.json"))
        self.assertEqual((said["state"], sup.status_of(run)), ("refused", "failed"))
        self.assertIn("could not be ended", said["why"])
        self.m.immortal.clear()
        self.assertIsNone(sup.take_lock(self.base, self.RUN, self.m))

    def test_the_end_of_a_run_that_left_something_keeps_the_lock(self):
        run = sup.make_run(self.base, self.RUN)
        sup.take_lock(self.base, self.RUN, self.m)
        self.write("own", self.RUN, ".tokens", text="{}")
        sup.finish(self.base, self.RUN, "failed", self.m, left=[60])
        self.assertTrue(os.path.isdir(os.path.join(self.base, "lock")))
        sup.finish(self.base, self.RUN, "stopped", self.m)
        self.assertFalse(os.path.exists(os.path.join(self.base, "lock")))
        self.assertEqual((sup.status_of(run), os.path.exists(os.path.join(run, ".tokens"))), ("failed", False))

    def test_only_the_process_that_was_found_is_signalled(self):
        self.m.all[60] = [{sup.MARK: self.RUN}, 600]
        self.m.kill_marked(60, 599, self.RUN, signal.SIGTERM)  # another one got its number
        self.m.kill_marked(60, 600, "aaaaaaaa", signal.SIGTERM)
        self.m.kill_marked(61, 610, self.RUN, signal.SIGTERM)
        self.assertEqual(self.m.signals, [])
        self.m.kill_marked(60, 600, self.RUN, signal.SIGTERM)
        self.assertEqual(self.m.signals, [(60, signal.SIGTERM)])

    def test_tokens_are_only_written_for_a_run_that_can_remove_them(self):
        run = sup.make_run(self.base, self.RUN)
        sup.set_status(run, "waiting")
        self.m.all.update({50: [{}, 500], 51: [{}, 510]})
        request = {"HF_TOKEN": SECRET, "python": "/p", "more": "x"}

        def left():
            return [n for n in os.listdir(run) if n.startswith(".tokens") or n == "go"]
        self.write("own", self.RUN, "supervisor.json", text='{"pid": 50, "start": 500}')
        with self.assertRaises(sup.Problem):  # no limiter
            sup.go(self.base, INSTANCE, self.RUN, self.m, request)
        self.write("own", self.RUN, "limiter.json", text='{"pid": 51, "start": 510}')
        stop = self.write("own", self.RUN, "stop")
        with self.assertRaises(sup.Problem):
            sup.go(self.base, INSTANCE, self.RUN, self.m, request)
        os.unlink(stop)
        self.assertEqual(left(), [])
        sup.go(self.base, INSTANCE, self.RUN, self.m, request)
        self.assertEqual(sorted(left()), [".tokens", "go"])
        self.assertEqual(sup.read_go(run), {"HF_TOKEN": SECRET, "python": "/p"})
        self.assertEqual(sup.go(self.base, INSTANCE, self.RUN, self.m, request), {})  # asked twice
        self.assertEqual(left(), ["go"])

    def test_placing_through_a_link_is_refused(self):
        run = sup.make_run(self.base, self.RUN)
        outside = os.path.join(self.root, "outside")
        os.mkdir(outside)
        os.mkdir(os.path.join(run, "inputs"))
        self.write("own", self.RUN, "inputs", "up", text="data")
        self.write("own", self.RUN, "file", text="data")

        def place(source, target):
            return sup.place(self.base, INSTANCE, self.RUN, self.m, {"from": source, "to": target})
        for target in ("file/x", "../x", "/x", ""):
            with self.subTest(target), self.assertRaises(sup.Problem):
                place("inputs/up", target)
        self.link(outside, os.path.join(run, "inputs", "evil"))
        self.link(self.write("theirs", text="theirs"), os.path.join(run, "inputs", "name"))
        for source, target in (("inputs/up", "inputs/evil/x"), ("inputs/up", "inputs/evil/deep/er/x"), ("inputs/name", "inputs/y"),
                               ("inputs/evil", "inputs/y"), ("inputs/missing", "inputs/y")):
            with self.subTest(source=source, target=target), self.assertRaises(sup.Problem):
                place(source, target)
        self.assertEqual(os.listdir(outside), [])
        place("inputs/up", "inputs/new/deep/name")
        os.rename(os.path.join(run, "file"), os.path.join(run, "inputs", "up"))
        place("inputs/up", "inputs/name")  # the link itself is replaced
        self.assertEqual(Path(self.root, "theirs").read_text(encoding="utf-8"), "theirs")
        self.assertFalse(os.path.islink(os.path.join(run, "inputs", "name")))


JOB_SH = '#!/usr/bin/env bash\n"$2" "$1/job.py" "$1"\n'
JOB_PY = r'''
import json, os, signal, subprocess, sys, time
run = sys.argv[1]
mode = open(run + "/mode").read().strip()
if mode == "stubborn":
    signal.signal(signal.SIGTERM, signal.SIG_IGN)  # the helper gets this too
helper = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(600)"], start_new_session=True)
env = dict(os.environ)
seen = {"job": os.getpid(), "helper": helper.pid, "shell": os.getppid(), "tokens": [len(env.pop(n)) for n in ("HF_TOKEN", "CIVITAI_TOKEN")],
        "files": sorted(os.listdir(run)), "cwd": os.getcwd(), "env": env}
with open(run + "/seen.part", "w") as f:
    json.dump(seen, f)
os.replace(run + "/seen.part", run + "/seen.json")
while mode == "install":  # like own_job.sh under pip: no GPU in use yet, and the status is still "starting"
    with open(run + "/installed", "a") as f:
        f.write("x")
    time.sleep(0.05)
with open(run + "/status.job", "w") as f:
    f.write("running\n")
os.replace(run + "/status.job", run + "/status")
print("the job runs", flush=True)
if mode != "finish":
    time.sleep(600)
os.mkdir(run + "/results")
with open(run + "/results/report.json", "w") as f:
    f.write("{}")
time.sleep(2)
'''
FROM_STDIN = ('import sys; s = sys.stdin.buffer.read().decode(); '
              'exec(compile(s, "own_supervisor", "exec"), {"__name__": "__main__", "SOURCE": s})')


@unittest.skipUnless(LINUX, "needs Linux and bash")
class LinuxTest(unittest.TestCase):
    A, B = "0123abcd", "4567cdef"

    def setUp(self):
        self.root = os.path.realpath(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, self.root, ignore_errors=True)
        self.base = os.path.join(self.root, "own")
        self.m = sup.Machine()
        self.source = PROGRAM.read_text(encoding="utf-8")
        self.set("BASE", repr(self.base))
        self.set("TERM_S, KILL_S, SWEEP_S", "2, 3, 2")
        self.set("LATE_S", "3")
        self.env = dict(FOREIGN, PATH=os.environ.get("PATH") or os.defpath, HOME=self.root, CONTAINER_ID="C.%d" % INSTANCE, **KEPT)
        # Programs of the user: they must outlive every test.
        os.mkdir(os.path.join(self.root, "theirs"))
        program = os.path.join(self.root, "theirs", "own_supervisor.py")
        Path(program).write_text("import time\ntime.sleep(600)\n", encoding="utf-8")
        plain = {"PATH": self.env["PATH"]}
        self.bystanders = [
            self.spawn([sys.executable, program, "supervise", self.A, "60"], plain),  # the same name and words
            self.spawn([sys.executable, program, "supervise", self.B, "60"], dict(plain, **{sup.MARK: OTHER_RUN})),
            self.spawn([sys.executable, program], dict(plain, NOTE="%s=%s" % (sup.MARK, self.A), **{"X" + sup.MARK: self.A})),
            self.spawn([sys.executable, program], dict(plain, **{sup.MARK: self.A + "0"}))]
        self.addCleanup(self.end_everything)

    def tearDown(self):
        self.assertEqual([p.poll() for p in self.bystanders], [None] * len(self.bystanders), "a program of the user was ended")

    def end_everything(self):
        for run_id in (self.A, self.B):
            for pid in sup.marked(self.m, run_id):
                with contextlib.suppress(OSError):
                    os.kill(pid, signal.SIGKILL)
        for process in self.bystanders:
            process.kill()
            process.wait()

    def spawn(self, command, env, **kwargs):
        return subprocess.Popen(command, env=env, stdin=subprocess.DEVNULL, start_new_session=True, **kwargs)

    def set(self, name, value):
        self.source, count = re.subn(r"(?m)^%s = [^#\n]*" % re.escape(name), lambda _: "%s = %s  " % (name, value), self.source)
        self.assertEqual(count, 1, name)

    def wait(self, what, seconds=30):
        until = time.monotonic() + seconds
        while time.monotonic() < until:
            value = what()
            if value:
                return value
            time.sleep(0.05)
        logs = {str(p): p.read_text(errors="replace")[-1500:] for p in Path(self.base).glob("*/*.log")}
        self.fail("waited %d seconds in vain; logs: %s" % (seconds, json.dumps(logs, indent=1)))

    def program(self, command, *words, copy=False):
        first = [self.path(words[0], "own_supervisor.py")] if copy else ["-c", FROM_STDIN]
        return [sys.executable, "-B"] + first + [command, str(INSTANCE)] + [str(w) for w in words]

    def answer(self, out, err=b""):
        lines = [line[5:] for line in out.decode().splitlines() if line.startswith("@mqo ")]
        self.assertEqual(len(lines), 1, (out, err))
        return json.loads(lines[0])

    def ask(self, command, *words, data=None):
        """One command, as own.py sends it."""
        done = subprocess.run(self.program(command, *words, copy=data is not None), env=self.env, cwd=self.root, timeout=100,
                              input=self.source.encode() if data is None else json.dumps(data).encode(),
                              stdout=subprocess.PIPE, stderr=subprocess.PIPE)
        return self.answer(done.stdout, done.stderr)

    def path(self, run_id, *parts):
        return os.path.join(self.base, run_id, *parts)

    def there(self, run_id, name):
        return os.path.lexists(self.path(run_id, name))

    def object(self, run_id, name):
        return sup.read_object(self.path(run_id, name))

    def status(self, run_id):
        return sup.status_of(self.path(run_id))

    def lock(self):
        return sup.read_object(os.path.join(self.base, "lock", "owner.json")).get("run_id")

    def begin(self, run_id, seconds=120):
        self.assertEqual(self.ask("start", run_id, seconds), {"run": self.path(run_id)})
        self.assertEqual((self.status(run_id), self.lock()), ("waiting", run_id))

    def upload(self, run_id, mode):
        for n, (name, text) in enumerate((("own_job.sh", JOB_SH), ("job.py", JOB_PY), ("mode", mode), ("inputs/0/a b.bin", "x"))):
            Path(self.path(run_id, "inputs", ".upload-%d" % n)).write_text(text, encoding="utf-8")
            self.assertEqual(self.ask("place", run_id, data={"from": "inputs/.upload-%d" % n, "to": name}), {})

    def go(self, run_id):
        self.assertEqual(self.ask("go", run_id, data={"HF_TOKEN": SECRET, "python": sys.executable}), {})

    def run_job(self, run_id, mode, seconds=120):
        """Up to the moment that the job runs; what the job saw."""
        self.begin(run_id, seconds)
        self.upload(run_id, mode)
        self.go(run_id)
        self.wait(lambda: self.there(run_id, "seen.json"))
        seen = self.object(run_id, "seen.json")
        running = set(sup.marked(self.m, run_id))
        self.assertLessEqual({seen["job"], seen["helper"], seen["shell"], self.pid(run_id), self.pid(run_id, "limiter")}, running)
        return seen

    def pid(self, run_id, who="supervisor"):
        return self.object(run_id, who + ".json")["pid"]

    def over(self, run_id, status, seconds=30):
        """The run ends by itself, with this status, and leaves no process, lock or token."""
        self.wait(lambda: self.status(run_id) in sup.FINAL and not sup.marked(self.m, run_id), seconds)
        self.assertEqual((self.status(run_id), self.lock(), self.there(run_id, ".tokens"), self.there(run_id, ".tokens.part")),
                         (status, None, False, False))

    # ---------- one run ----------

    def test_start_and_finish_and_delete(self):
        seen = self.run_job(self.A, "finish")
        for who in ("supervisor", "limiter"):  # no key of the instance in them either
            self.assertLessEqual(set(self.m.environ(self.pid(self.A, who))),
                                 {"PATH", sup.MARK, "CUDA_VISIBLE_DEVICES", "CUDA_CACHE_PATH", "LC_CTYPE"} | set(KEPT))
        self.assertEqual((seen["tokens"], seen["cwd"]), ([len(SECRET), 0], self.path(self.A)))
        self.assertNotIn(".tokens", seen["files"])
        extra = set(seen["env"]) - OURS - set(KEPT) - {"PATH", "PWD", "OLDPWD", "SHLVL", "_", "LC_CTYPE"}  # those are bash's and Python's
        self.assertEqual(extra, set())
        self.assertEqual((seen["env"]["HOME"], seen["env"]["CUDA_VISIBLE_DEVICES"], seen["env"]["CUDA_HOME"]),
                         (self.path(self.A, "home"), "0", KEPT["CUDA_HOME"]))
        self.over(self.A, "complete")  # its helper, which left the job's group, too
        poll = self.ask("poll", self.A)
        self.assertEqual((poll["status"], poll["alive"], poll["report"], poll["tail"].strip()), ("complete", False, True, "the job runs"))
        self.assertEqual(self.ask("manifest", self.A, "all")["results"], {"report.json": 2})
        for path in Path(self.base).rglob("*"):
            if path.is_file():
                self.assertNotIn(SECRET.encode(), path.read_bytes(), str(path))

        # Deleting: this folder, and nothing it links to or that lies beside it.
        theirs = Path(self.root, "theirs", "model.bin")
        theirs.write_text("theirs", encoding="utf-8")
        os.symlink(str(theirs.parent), self.path(self.A, "results", "link"))
        os.mkdir(self.path(self.B))
        Path(self.path(self.B, "status")).write_text("complete\n", encoding="utf-8")  # not a run: no file of ours in it
        self.assertIn("error", self.ask("delete", self.B))
        self.assertIn("error", self.ask("delete", "../theirs"))
        self.assertEqual(self.ask("delete", self.A), {"deleted": True})
        self.assertEqual((sorted(os.listdir(self.base)), theirs.read_text(encoding="utf-8")), ([".guard", self.B], "theirs"))
        self.assertTrue(self.there(self.B, "status"))

    def test_a_job_that_is_not_complete_is_not_deleted(self):
        self.run_job(self.A, "hang")
        self.assertIn("not complete", self.ask("delete", self.A)["error"])
        self.assertEqual(self.ask("stop", self.A, 20), {"stopped": True, "status": "stopped"})
        self.assertIn("not complete", self.ask("delete", self.A)["error"])
        self.over(self.A, "stopped")

    def test_the_stop_file(self):
        self.run_job(self.A, "hang")
        Path(self.path(self.A, "stop")).touch()
        self.over(self.A, "stopped")

    def test_a_job_that_ignores_the_first_signal(self):
        self.run_job(self.A, "stubborn")
        self.assertEqual(self.ask("stop", self.A, 20), {"stopped": True, "status": "stopped"})
        self.over(self.A, "stopped")

    def test_the_time_limit(self):
        began = time.monotonic()
        self.run_job(self.A, "hang", 10)
        self.over(self.A, "capped")
        self.assertGreater(time.monotonic() - began, 9)

    def test_the_time_limit_before_go(self):
        self.begin(self.A, 3)
        self.over(self.A, "capped")
        self.assertIn("error", self.ask("go", self.A, data={"HF_TOKEN": SECRET}))
        self.assertFalse(self.there(self.A, ".tokens"))

    def test_the_end_of_the_shell_that_started_it(self):
        """As when ssh is cut off: its session gets SIGHUP, then everything in its group is killed."""
        program = Path(self.root, "program.py")
        program.write_text(self.source, encoding="utf-8")
        out = Path(self.root, "answer")
        words = " ".join("'%s'" % w for w in self.program("start", self.A, 120))
        with open(str(out), "wb") as stream:
            shell = self.spawn(["bash", "-c", "%s < '%s'; sleep 600" % (words, program)], self.env, stdout=stream, cwd=self.root)
        try:
            self.wait(lambda: b"\n" in out.read_bytes())
            self.assertEqual(self.answer(out.read_bytes()), {"run": self.path(self.A)})
        finally:
            os.killpg(shell.pid, signal.SIGHUP)
            time.sleep(0.3)
            with contextlib.suppress(OSError):
                os.killpg(shell.pid, signal.SIGKILL)
            shell.wait()
        time.sleep(0.5)
        self.assertTrue(sup.alive(self.m, self.object(self.A, "supervisor.json")))
        self.assertTrue(sup.alive(self.m, self.object(self.A, "limiter.json")))
        self.upload(self.A, "finish")
        self.go(self.A)
        self.over(self.A, "complete")

    # ---------- something ends the supervisor ----------

    def test_a_supervisor_that_is_killed(self):
        for mode in ("hang", "stubborn"):
            with self.subTest(mode):
                self.run_job(self.A, mode)
                os.kill(self.pid(self.A), signal.SIGKILL)
                self.over(self.A, "failed")
                self.assertIn("ended from outside", sup.read_text(self.path(self.A, "progress.log")))
                shutil.rmtree(self.path(self.A))

    def test_a_supervisor_that_hangs(self):
        self.run_job(self.A, "hang", 10)
        os.kill(self.pid(self.A), signal.SIGSTOP)
        self.over(self.A, "capped")

    def test_a_supervisor_that_is_killed_while_the_tokens_lie_there(self):
        self.begin(self.A)
        self.upload(self.A, "finish")
        os.kill(self.pid(self.A), signal.SIGSTOP)
        time.sleep(0.3)
        self.go(self.A)
        self.assertEqual(os.stat(self.path(self.A, ".tokens")).st_mode & 0o777, 0o600)
        os.kill(self.pid(self.A), signal.SIGKILL)
        self.over(self.A, "failed")
        self.assertFalse(self.there(self.A, "seen.json"))

    def test_a_limiter_that_is_killed_is_replaced(self):
        self.run_job(self.A, "hang")
        first = self.pid(self.A, "limiter")
        os.kill(first, signal.SIGKILL)
        self.wait(lambda: self.object(self.A, "limiter.json").get("pid") not in (None, first))
        os.kill(self.pid(self.A), signal.SIGKILL)
        self.over(self.A, "failed")

    # ---------- two runs ----------

    def cut_off(self, mode):
        """Run A with its supervisor killed and a limiter that cannot do its work: its job goes on, its lock is stale."""
        seen = self.run_job(self.A, mode)
        os.kill(self.pid(self.A, "limiter"), signal.SIGSTOP)
        time.sleep(0.3)
        os.kill(self.pid(self.A), signal.SIGKILL)
        self.wait(lambda: not sup.alive(self.m, self.object(self.A, "supervisor.json")))
        Path(self.path(self.A, ".tokens")).write_text(SECRET, encoding="utf-8")
        self.assertIsNotNone(self.m.start_time(seen["job"]))
        self.assertEqual(self.lock(), self.A)
        return seen

    def test_a_stale_lock_is_taken_over_after_ending_the_old_run(self):
        self.cut_off("stubborn")
        self.begin(self.B)
        self.assertEqual(sup.marked(self.m, self.A), [])
        self.assertEqual((self.status(self.A), self.there(self.A, ".tokens")), ("failed", False))
        self.upload(self.B, "finish")
        self.go(self.B)
        self.over(self.B, "complete")

    def test_two_jobs_never_overlap_when_the_first_was_cut_off_while_installing(self):
        """Nothing of that job is on the GPU yet, so the look at the GPU says that the instance is free."""
        for limiter_works in (True, False):
            with self.subTest(limiter_works=limiter_works):
                if limiter_works:
                    seen = self.run_job(self.A, "install")
                    os.kill(self.pid(self.A), signal.SIGKILL)
                else:
                    seen = self.cut_off("install")
                    self.assertEqual(self.status(self.A), "starting")
                    self.assertIsNone(self.ask("probe")["busy"])  # what the PC sees before it starts another job
                    size = os.path.getsize(self.path(self.A, "installed"))
                    self.wait(lambda: os.path.getsize(self.path(self.A, "installed")) > size)  # it does go on
                self.begin(self.B)  # returns when B has the lock
                self.assertEqual([self.m.start_time(seen[who]) for who in ("job", "helper", "shell")], [None] * 3)
                self.assertEqual((sup.marked(self.m, self.A), self.status(self.A)), ([], "failed"))
                size = os.path.getsize(self.path(self.A, "installed"))
                time.sleep(0.5)
                self.assertEqual(os.path.getsize(self.path(self.A, "installed")), size)
                self.upload(self.B, "finish")
                self.go(self.B)
                self.over(self.B, "complete")
                for run_id in (self.A, self.B):
                    shutil.rmtree(self.path(run_id))

    def test_stopping_a_run_that_was_cut_off(self):
        self.cut_off("hang")
        self.assertEqual(self.ask("stop", self.A, 5), {"stopped": True, "status": "stopped"})
        self.over(self.A, "stopped")

    def test_no_takeover_while_something_of_the_old_run_lives(self):
        seen = self.cut_off("hang")
        run = sup.make_run(self.base, self.B)
        self.m.kill = self.m.kill_marked = lambda *args: None  # as if it could not be ended
        with self.assertRaisesRegex(sup.Problem, r"\b%d\b.* could not be ended" % seen["job"]):
            sup.take_lock(self.base, self.B, self.m)
        self.assertEqual((self.lock(), sup.status_of(run)), (self.A, ""))

    def test_two_starts_at_once(self):
        for _ in range(3):
            both = {run_id: subprocess.Popen(self.program("start", run_id, 60), env=self.env, cwd=self.root, stdin=subprocess.PIPE,
                                             stdout=subprocess.PIPE, stderr=subprocess.PIPE) for run_id in (self.A, self.B)}
            for process in both.values():
                process.stdin.write(self.source.encode())
                process.stdin.flush()
            answers = {}
            for process in both.values():
                process.stdin.close()
                process.stdin = None
            for run_id, process in both.items():
                answers[run_id] = self.answer(*process.communicate(timeout=60))
            first = self.lock()
            second = self.B if first == self.A else self.A
            self.assertEqual(answers[first], {"run": self.path(first)})
            self.assertEqual(answers[second], {"error": "another optimizer job (run %s) is using this instance" % first})
            self.wait(lambda: not sup.marked(self.m, second))
            self.assertEqual((self.status(first), self.status(second)), ("waiting", "failed"))
            self.assertEqual(self.ask("probe").get("busy"), first)
            self.assertEqual(self.ask("stop", second, 5), {"stopped": True, "status": "failed"})  # the other run goes on
            self.assertEqual((self.lock(), len(sup.marked(self.m, first))), (first, 2))
            self.assertEqual(self.ask("stop", first, 20)["stopped"], True)
            self.over(first, "stopped")
            for run_id in both:
                shutil.rmtree(self.path(run_id))

    # ---------- signals and links ----------

    def test_signals_go_to_the_process_that_was_checked(self):
        ours = self.spawn([sys.executable, "-c", "import time; time.sleep(600)"], {sup.MARK: self.A})
        self.addCleanup(ours.wait)
        self.addCleanup(ours.kill)
        self.wait(lambda: sup.marked(self.m, self.A) == [ours.pid])
        start = self.m.start_time(ours.pid)
        for pidfd in (self.m.pidfd, False):
            self.m.pidfd = pidfd
            self.m.kill_marked(ours.pid, start + 1, self.A, signal.SIGKILL)
            self.m.kill_marked(ours.pid, start, self.B, signal.SIGKILL)
            time.sleep(0.2)
            self.assertIsNone(ours.poll())
        other = self.spawn([sys.executable, "-c", "import time; time.sleep(600)"], {sup.MARK: self.A})
        self.addCleanup(other.wait)
        self.addCleanup(other.kill)
        for process, pidfd in ((ours, sup.Machine().pidfd), (other, False)):
            self.m.pidfd = pidfd
            self.wait(lambda: self.m.environ(process.pid).get(sup.MARK) == self.A)
            self.m.kill_marked(process.pid, self.m.start_time(process.pid), self.A, signal.SIGTERM)
            self.assertEqual(process.wait(10), -signal.SIGTERM)

    def test_a_number_that_is_used_again(self):
        """The process ends after its handle was opened, and what has its number now looks just like it."""
        try:
            os.close(os.pidfd_open(os.getpid()))
        except (AttributeError, OSError):
            self.skipTest("no pidfd here")
        ours = self.spawn([sys.executable, "-c", "import time; time.sleep(600)"], {sup.MARK: self.A})
        sent = []

        class Reused(sup.Machine):
            def environ(self, pid):
                ours.kill()
                ours.wait()
                return {sup.MARK: LinuxTest.A}

            def start_time(self, pid):
                return 5

            def kill(self, pid, signum):
                sent.append(pid)
        Reused().kill_marked(ours.pid, 5, self.A, signal.SIGTERM)
        self.assertEqual((ours.returncode, sent), (-signal.SIGKILL, []))

    def test_links_are_not_followed(self):
        outside = Path(self.root, "outside")
        outside.write_text("theirs", encoding="utf-8")
        missing = os.path.join(self.root, "missing")
        os.mkdir(self.base)
        guard, lock = os.path.join(self.base, ".guard"), os.path.join(self.base, "lock")
        for target in (str(outside), missing):
            os.symlink(target, guard)
            self.assertIn("guard file", self.ask("start", self.A, 60)["error"])
            os.unlink(guard)
            shutil.rmtree(self.path(self.A))
        os.symlink(os.path.join(self.root, "theirs"), lock)
        self.assertIn("is not a folder", self.ask("start", self.A, 60)["error"])
        os.unlink(lock)
        shutil.rmtree(self.path(self.A))
        os.mkdir(lock)
        os.symlink(str(outside), os.path.join(lock, "owner.json"))
        self.begin(self.A)  # a lock without an owner; the link itself went
        os.symlink(str(outside), self.path(self.A, "inputs", "file"))
        os.symlink(self.root, self.path(self.A, "inputs", "folder"))
        for source, target in (("inputs/file", "x"), ("inputs/folder/outside", "x"), ("inputs/.up", "inputs/folder/x")):
            Path(self.path(self.A, "inputs", ".up")).write_text("up", encoding="utf-8")
            self.assertIn("error", self.ask("place", self.A, data={"from": source, "to": target}))
        self.assertEqual(self.ask("stop", self.A, 20), {"stopped": True, "status": "stopped"})

        run = self.path(self.A)
        os.symlink(str(outside), os.path.join(run, ".tokens"))
        with self.assertRaises(OSError):
            sup.read_go(run)
        self.assertFalse(self.there(self.A, ".tokens"))
        sup.set_status(run, "complete")
        os.unlink(os.path.join(run, sup.SENTINEL))
        named = Path(self.root, "named")
        named.write_text(self.A + "\n", encoding="utf-8")
        os.symlink(str(named), os.path.join(run, sup.SENTINEL))
        self.assertIn("not the one of this run", self.ask("delete", self.A)["error"])
        os.unlink(os.path.join(run, sup.SENTINEL))
        Path(run, sup.SENTINEL).write_text(self.A, encoding="utf-8")
        os.rename(run, os.path.join(self.root, "moved"))
        os.symlink(os.path.join(self.root, "moved"), run)
        self.assertIn("not the one of this run", self.ask("delete", self.A)["error"])
        self.assertTrue(os.path.exists(os.path.join(self.root, "moved", "status")))
        self.assertEqual((outside.read_text(encoding="utf-8"), os.path.lexists(missing)), ("theirs", False))


if __name__ == "__main__":
    unittest.main()
