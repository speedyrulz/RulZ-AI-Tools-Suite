"""The run queue: a run starts once, never while something else has the cards, and never when the user took them back.

No NiceGUI. The trainer is a stand-in that is started as the real one is (`python -m rulzllm.train <config> --job-dir
<folder>`), so the process scan, the run lock, the job record and the status file are the real ones. `tick()` is called
by the tests; the clock is theirs, so the waits of 5, 15 and 60 seconds take no time."""
import json
import os
import subprocess
import sys
import threading
import time
from pathlib import Path

import psutil
import pytest

from rulzllm import keepawake
from rulzllm.runlock import RunLock
from rulzllm.status import StatusWriter
from rulzllm.webui import jobs, runconfig, state
from rulzllm.webui import train_queue as tq

APP = Path(__file__).resolve().parents[1]
FAKE = str(Path(__file__).with_name("webui_fake_trainer.py"))

# ./rulzllm/train.py of the stand-in app: each start leaves a line in starts.log, `modes.json` says what a run does. The
# rest of the package is the real one.
STAND_IN = '''
import json, os, sys, time
from pathlib import Path
from rulzllm.runlock import RunLock
from rulzllm.status import StatusWriter, stop_requested

here = Path.cwd()
job = Path(sys.argv[sys.argv.index("--job-dir") + 1]) if "--job-dir" in sys.argv else here / "nowhere"
with open(here / "starts.log", "a", encoding="utf-8") as f:
    f.write(f"{job.name} {os.getpid()}\\n")
modes = json.loads((here / "modes.json").read_text(encoding="utf-8"))
mode = modes.get(job.name, modes[""])

def until(fn):
    end = time.time() + 300
    while not fn() and time.time() < end:
        time.sleep(0.03)

if "--check" in sys.argv or "--fit-check" in sys.argv:
    until(lambda: (here / "release").exists())
    sys.exit(0)
if mode == "silent":  # the first seconds of a trainer: a process, and nothing on disk yet
    until(lambda: (here / "release").exists())
    mode = "quick"
if mode == "refuse":
    print("some line")
    print("the data cannot be read", file=sys.stderr)
    sys.exit(1)
job.mkdir(parents=True, exist_ok=True)
lock = RunLock(job)
assert lock.acquire()
status = StatusWriter(job, job.name, 10, vram=lambda: None)
if mode == "wait":
    status.set_state("training")
    until(lambda: stop_requested(job))
    status.finish("stopped")
elif mode == "fail":
    status.finish("failed", "CUDA out of memory")
    sys.exit(1)
else:
    status.finish("done")
    if mode == "slow_end":  # the status says done, the process works on
        until(lambda: (here / "release").exists())
lock.release()
'''

# a copy of the app without its pages: argv is {"folder", "app", "die"}; prints "ready", then ticks until it is killed
OTHER_APP = '''
import json, os, sys, time
from pathlib import Path
from rulzllm.webui import jobs, state, train_queue as tq
a = json.loads(sys.argv[1])
folder, app = Path(a["folder"]), Path(a["app"])
os.environ["RULZLLM_APP_DIR"] = str(folder)
st = state.AppState()
st.jobs = jobs.JobManager(cwd=app)
jobs.link_jobs(st.jobs, st.fit, st.export)
class Clock:
    t = time.time()
    def __call__(self):
        self.t += 1.0
        return self.t
cards = [{"index": 0, "name": "Card", "gb": 15.9, "free_gb": 15.5}]
r = tq.QueueRunner(st, st.queue, cards=lambda: cards, scan=lambda roots: None, clock=Clock())
r.tick()
print("owner" if r.view["owner"] else "second", flush=True)
real = jobs._popen
def after_popen(*x, **k):
    real(*x, **k)
    os._exit(9)
if a.get("die") == "after_popen":
    jobs._popen = after_popen
elif a.get("die") == "before_popen":
    jobs._popen = lambda *x, **k: os._exit(9)
elif a.get("die") == "after_mark":
    st.jobs.start = lambda *x, **k: os._exit(9)
if a.get("die"):
    st.queue.resume()
end = time.time() + 300
while time.time() < end:
    r.tick()
    time.sleep(0.05)
'''


def poll(fn, seconds=60.0):
    end = time.time() + seconds
    while time.time() < end:
        if value := fn():
            return value
        time.sleep(0.05)
    raise AssertionError("it did not happen in time")


class Clock:
    def __init__(self):
        self.t = time.time()

    def __call__(self):
        return self.t


def card(index=0, free=15.5, gb=15.9):
    return {"index": index, "name": f"Card {index}", "gb": gb, "free_gb": free}


class Jobs(jobs.JobManager):
    """The real one; `mine` are the processes it started itself, whose exit codes it notes."""

    def __init__(self, **kw):
        super().__init__(**kw)
        self.mine = set()

    def _launch(self, *a, **k):
        rec = super()._launch(*a, **k)
        self.mine.add(rec["pid"])
        return rec


class Rig:
    """An app folder, its state, a queue with a runner, and the stand-in trainer."""

    def __init__(self, tmp_path):
        self.tmp, self.root, self.app = tmp_path, tmp_path / "out", tmp_path / "app"
        package = self.app / "rulzllm"
        package.mkdir(parents=True)
        (package / "__init__.py").write_text(f"__path__.append({str(APP / 'rulzllm')!r})\n", encoding="utf-8")
        (package / "train.py").write_text(STAND_IN, encoding="utf-8")
        for name in ("helper", "taskscores", "prepare"):
            (package / f"{name}.py").write_text("import time\ntime.sleep(120)\n", encoding="utf-8")
        self.modes("quick")
        self.model = tmp_path / "model"
        self.model.mkdir()
        (self.model / "config.json").write_text(json.dumps({
            "model_type": "qwen3", "hidden_size": 4096, "intermediate_size": 12288, "num_hidden_layers": 36,
            "num_attention_heads": 32, "num_key_value_heads": 8, "head_dim": 128, "vocab_size": 151936,
            "tie_word_embeddings": False}), encoding="utf-8")
        self.data = tmp_path / "data" / "train.jsonl"
        self.data.parent.mkdir()
        self.data.write_text(json.dumps({"messages": [{"role": "user", "content": "a"},
                                                      {"role": "assistant", "content": "b"}]}) + "\n", encoding="utf-8")
        self.clock, self.cards, self.outside = Clock(), [card(0), card(1)], None
        self.st = self.state()
        self.queue = self.st.queue
        self.runners = []
        self.runner = self.new_runner()

    def state(self):
        st = state.AppState()
        st.settings.output_dir = str(self.root)
        st.jobs = Jobs(cwd=self.app)
        jobs.link_jobs(st.jobs, st.fit, st.export)
        return st

    def new_runner(self, st=None, **kw):
        st = st or self.st
        kw = {"cards": lambda: self.cards, "scan": lambda roots: self.outside, "clock": self.clock, **kw}
        self.runners.append(tq.QueueRunner(st, st.queue, **kw))
        return self.runners[-1]

    def restart(self):
        """The app closed and opened again."""
        self.runner.close()
        self.st = self.state()
        self.queue = self.st.queue
        self.runner = self.new_runner()

    def modes(self, default, **by_name):
        (self.app / "modes.json").write_text(json.dumps({"": default, **by_name}), encoding="utf-8")

    def starts(self):
        try:
            return [ln.split()[0] for ln in (self.app / "starts.log").read_text(encoding="utf-8").splitlines()]
        except OSError:
            return []

    def raw(self, name, **form):
        values = {**runconfig.form_defaults(str(self.root), name), "model_path": str(self.model), "base_format": "int8",
                  "sources": [{"path": str(self.data), "kind": "auto"}], **form}
        res = runconfig.build(values, self.root / name)
        assert res.ok, res.problem
        return res.raw

    def add(self, name, **form):
        return self.queue.add(self.raw(name, **form), name, self.root, self.app)

    def go(self):
        """The first look of a session, which pauses a queue that holds runs, and the user's Continue."""
        self.runner.tick()
        assert self.runner.view["owner"]
        self.queue.resume()

    def entry(self, name):
        return next((e for e in self.queue.peek()["entries"] if e["name"] == name), None)

    def state_of(self, name):
        return (self.entry(name) or {}).get("state")

    def text(self):
        return self.runner.view["waiting_for"]

    def by(self):
        return (self.queue.peek()["paused"] or {}).get("by")

    def result(self, name):
        return next((r["result"] for r in self.queue.peek()["recent"] if r["name"] == name), None)

    def tick(self, seconds=1.0):
        """One look, `seconds` later. A process of ours that is gone has its exit code noted first: the test's clock
        runs ahead of the thread that writes it."""
        rec = self.st.jobs.record()
        if rec and rec["pid"] in self.st.jobs.mine and not jobs.process_alive(rec["pid"], rec["create_time"]):
            poll(lambda: "exit_code" in self.st.jobs.record())
        self.clock.t += seconds
        self.runner.tick()

    def drive(self, fn, seconds=90.0):
        def once():
            self.tick()
            return fn()
        try:
            return poll(once, seconds)
        except AssertionError:
            raise AssertionError(f"not reached: {self.runner.view} {self.queue.peek()}") from None

    def quiet(self, n=25):
        """`n` more looks over more than a minute of the queue's time start nothing."""
        before = self.starts()
        for _ in range(n):
            self.tick(4.0)
        assert self.starts() == before
        assert not self.st.jobs.is_running()

    def other_app(self, die=""):
        proc = subprocess.Popen([sys.executable, "-c", OTHER_APP, json.dumps(
            {"folder": str(self.tmp), "app": str(self.app), "die": die})], cwd=str(APP), stdout=subprocess.PIPE,
            text=True)
        assert (first := proc.stdout.readline().strip()) in ("owner", "second")
        proc.first = first
        return proc

    def end_run(self, name, state=None, code=0, *, start=True, mode="start", record=True, **fields):
        """The queue's next run as it looks once its process is gone. `state` None: no status.json."""
        entry = self.entry(name)
        folder = self.root / name
        folder.mkdir(parents=True, exist_ok=True)
        (folder / "config.yaml").write_text("x: 1\n", encoding="utf-8")
        (folder / "console.log").write_text("line one\nthe reason\n", encoding="utf-8")
        rec = {"pid": 2 ** 22 + 1, "job_dir": str(folder), "started": time.time(), "create_time": 1.0, "mode": mode}
        if entry is not None and start:
            assert self.queue.begin(entry["id"])
            self.queue.started(entry["id"], rec)
        if state is not None:
            w = StatusWriter(folder, name, 10, vram=lambda: None)
            w.data.update({k: v for k, v in fields.items() if k != "forced"})
            w.finish(state, "why it failed" if state == "failed" else None) if state in jobs.FINAL_STATES \
                else w.set_state(state)
        if code is not None:
            rec.update(exit_code=code, ended=time.time())
        if fields.get("forced"):
            rec["forced"] = True
        if record:
            jobs._write_record(self.st.jobs.record_path, rec)
        return folder


@pytest.fixture
def rig(tmp_path, monkeypatch):
    monkeypatch.setenv("RULZLLM_APP_DIR", str(tmp_path))
    mine, real_iter = str(tmp_path), psutil.process_iter

    def only_mine(attrs=None, *a, **k):  # another trainer on the machine that runs the tests is none of their business
        for p in real_iter(attrs, *a, **k):
            try:
                if any(mine in part for part in p.cmdline()):
                    yield p
            except psutil.Error:
                pass

    monkeypatch.setattr(tq.psutil, "process_iter", only_mine)
    r = Rig(tmp_path)
    yield r
    for one in r.runners:
        one.close()
    (r.app / "release").touch()
    for p in list(only_mine(["pid"])):
        try:
            p.kill()
        except psutil.Error:
            pass


# ---------------------------------------------------------------------------------------------------- the queue file

def test_add_move_remove_keep_the_order_and_another_copy_sees_it(rig):
    a, b, c = (rig.add(n) for n in ("a", "b", "c"))
    other = tq.TrainQueue()
    names = lambda q: [e["name"] for e in q.peek()["entries"]]  # noqa: E731
    assert names(other) == ["a", "b", "c"]
    first = other.peek()
    assert other.peek() is first  # parsed once
    assert rig.queue.move(c["id"], -1) and names(other) == ["a", "c", "b"]
    assert rig.queue.move(c["id"], -9) and names(other) == ["c", "a", "b"]
    assert not rig.queue.move(c["id"], -1) and not rig.queue.move("nothing", 1)
    assert rig.queue.remove(a["id"]) and not rig.queue.remove(a["id"])
    assert names(other) == ["c", "b"] == names(rig.queue)
    assert b["state"] == "waiting" and rig.queue.reserved_names(rig.root) == {"b", "c"}
    assert rig.queue.reserved_names(rig.tmp) == set()


@pytest.mark.parametrize("gpus", [{}, *({"gpu_mode": m, "gpu_second": 1} for m in ("two_copies", "split",
                                                                                   "train_helper"))])
def test_the_config_comes_back_as_it_went_in(rig, gpus):
    raw = rig.raw("a", **gpus)
    rig.queue.add(raw, "a", rig.root, rig.app)
    assert runconfig.to_yaml(tq.TrainQueue().peek()["entries"][0]["config"]) == runconfig.to_yaml(raw)


def test_a_queued_run_starts_with_the_config_start_would_have_written(rig):
    rig.add("a")
    rig.go()
    rig.drive(lambda: rig.result("a") == "done")
    assert (rig.root / "a" / "config.yaml").read_bytes() == runconfig.to_yaml(rig.raw("a")).encode("utf-8")


def test_no_add_is_lost(rig, monkeypatch):
    monkeypatch.setattr(tq, "LOCK_SECONDS", 60.0)  # (a slow machine is not what this is about)
    raw = json.dumps(rig.raw("p"))
    code = ("import json, sys\nfrom rulzllm.webui import train_queue\nraw = json.loads(sys.argv[1])\n"
            "train_queue.LOCK_SECONDS = 60.0\n"
            "for i in range(5): train_queue.TrainQueue().add(raw, f'p{i}', sys.argv[2], None)\n")
    proc = subprocess.Popen([sys.executable, "-c", code, raw, str(rig.root)], cwd=str(APP))
    errors = []

    def adds(t):
        try:
            for i in range(5):
                rig.queue.add(json.loads(raw), f"t{t}-{i}", rig.root)
        except Exception as e:  # noqa: BLE001
            errors.append(e)

    threads = [threading.Thread(target=adds, args=(t,)) for t in range(4)]
    for t in threads:
        t.start()
    for t in threads:
        t.join(120)
    assert proc.wait(120) == 0 and not errors
    assert {e["name"] for e in rig.queue.peek()["entries"]} == {f"p{i}" for i in range(5)} | {
        f"t{t}-{i}" for t in range(4) for i in range(5)}


@pytest.mark.parametrize("text", ["{half", "[]", '{"version": 2, "entries": []}', '{"version": 1}',
                                  '{"version": 1, "entries": [{"id": "1", "name": "a", "output_root": "x", '
                                  '"state": "waiting"}]}',
                                  '{"version": 1, "entries": [{"id": "1", "name": "a", "output_root": "x", '
                                  '"config": {}, "state": "odd"}]}'])
def test_a_damaged_file_is_kept_aside_and_starts_nothing(rig, text):
    rig.queue.path.write_text(text, encoding="utf-8")
    data = rig.queue.peek()
    assert data["damaged"] and data["entries"] == [] and data["paused"]["by"] == "damaged"
    assert rig.queue.path.read_text(encoding="utf-8") == text  # reading changes nothing
    rig.runner.tick()
    data = rig.queue.peek()
    kept = list(rig.tmp.glob(".webui_queue.json.corrupt-*"))
    assert len(kept) == 1 and kept[0].read_text(encoding="utf-8") == text
    assert not data["damaged"] and data["paused"]["by"] == "damaged"
    assert data["paused"]["text"] == f"The queue file was damaged. It was kept as {kept[0].name}; the queue is empty."
    rig.add("a")
    rig.quiet()
    assert rig.state_of("a") == "waiting"


def test_a_damaged_file_that_cannot_be_moved_is_not_written_over(rig, monkeypatch):
    rig.queue.path.write_text("{half", encoding="utf-8")
    monkeypatch.setattr(tq.settings, "_move_aside", lambda path: None)
    with pytest.raises(tq.QueueError, match="damaged"):
        rig.queue.pause()
    assert rig.queue.path.read_text(encoding="utf-8") == "{half"


def test_an_unreadable_file_is_not_written_over(rig, monkeypatch):
    rig.add("a")
    rig.go()
    before = rig.queue.path.read_bytes()
    real = Path.read_bytes

    def locked(self):
        if self == rig.queue.path:
            raise PermissionError(13, "used by another process")
        return real(self)

    with monkeypatch.context() as m:
        m.setattr(Path, "read_bytes", locked)
        rig.queue._seen = None
        assert "cannot be read" in rig.queue.peek()["error"]
        with pytest.raises(tq.QueueError, match="cannot be read"):
            rig.queue.remove("x")
        rig.quiet(3)
        assert "cannot be read" in rig.text()
    assert rig.queue.path.read_bytes() == before
    rig.drive(lambda: rig.result("a") == "done")
    assert rig.starts() == ["a"]


def test_a_change_waits_for_another_process_only_so_long(rig, monkeypatch):
    rig.add("a")
    code = ("import sys, time\nfrom pathlib import Path\nfrom rulzllm.webui import jobs\n"
            "lock = jobs._OsLock(Path(sys.argv[1]))\nlock.acquire()\nprint('held', flush=True)\ntime.sleep(120)\n")
    proc = subprocess.Popen([sys.executable, "-c", code, str(rig.tmp / tq.QUEUE_LOCK)], cwd=str(APP),
                            stdout=subprocess.PIPE, text=True)
    try:
        assert proc.stdout.readline().strip() == "held"
        monkeypatch.setattr(tq, "LOCK_SECONDS", 0.3)
        with pytest.raises(tq.QueueError, match="The queue is busy. Try again."):
            rig.queue.pause()
        assert rig.queue.peek()["entries"]  # reading needs no lock
    finally:
        proc.kill()
        proc.wait(10)
    monkeypatch.setattr(tq, "LOCK_SECONDS", 30.0)
    rig.queue.pause()
    assert rig.by() == "user"


def test_nothing_slow_happens_under_the_lock(rig, monkeypatch):
    rig.add("a")
    rig.go()
    monkeypatch.setattr(tq, "LOCK_SECONDS", 0.2)
    done = []

    def meanwhile(label, fn):
        def call(*a, **k):
            tq.TrainQueue().pause("user")  # (a second handle on the lock file, as another copy of the app has)
            tq.TrainQueue().resume()
            done.append(label)
            return fn(*a, **k)
        return call

    monkeypatch.setattr(tq, "files_of", meanwhile("hash", tq.files_of))
    rig.runner.cards = meanwhile("cards", rig.runner.cards)
    rig.runner.scan = meanwhile("scan", rig.runner.scan)
    rig.st.jobs.start = meanwhile("start", rig.st.jobs.start)
    rig.drive(lambda: rig.result("a") == "done")
    assert set(done) == {"hash", "cards", "scan", "start"}


def test_making_a_queue_or_a_state_writes_nothing_and_starts_no_thread(tmp_path, monkeypatch):
    monkeypatch.setenv("RULZLLM_APP_DIR", str(tmp_path / "app"))
    threads = threading.active_count()
    st = state.AppState()
    assert st.runner is None and st.queue.peek()["entries"] == [] and st.queue.seen() is None
    runner = tq.QueueRunner(st, st.queue)
    assert runner.busy_text() == ""
    assert threading.active_count() == threads and not (tmp_path / "app").exists()


def test_add_refuses_what_start_would_refuse(rig):
    rig.add("run-a")
    with pytest.raises(tq.QueueError, match="The name Run-A is already used. The next free name is Run-A-2."):
        rig.queue.add(rig.raw("Run-A"), "Run-A", rig.root, rig.app)
    (rig.root / "old").mkdir(parents=True)
    (rig.root / "old" / "config.yaml").write_text("x", encoding="utf-8")
    with pytest.raises(tq.QueueError, match="old-2"):
        rig.add("old")
    raw = rig.raw("b")
    with pytest.raises(tq.QueueError, match="letters, digits"):
        rig.queue.add(raw, "b/../c", rig.root, rig.app)
    raw["lora"]["rank"] = -1
    with pytest.raises(tq.QueueError, match="The settings are not accepted: "):
        rig.queue.add(raw, "b", rig.root, rig.app)
    with pytest.raises(tq.QueueError, match="nope.jsonl is not there."):
        rig.add("b", sources=[{"path": str(rig.tmp / "nope.jsonl"), "kind": "auto"}])
    assert [e["name"] for e in rig.queue.peek()["entries"]] == ["run-a"]


def test_the_run_under_way_cannot_be_removed_or_changed(rig):
    a, b = rig.add("a"), rig.add("b")
    assert rig.queue.begin(a["id"])
    for call in (rig.queue.remove, rig.queue.release, rig.queue.start_anyway, rig.queue.accept_files,
                 lambda id: rig.queue.rename(id, "c")):
        with pytest.raises(tq.QueueError, match="a is running. Use Stop to end it."):
            call(a["id"])
        with pytest.raises(tq.QueueError, match="not in the queue any more") if call != rig.queue.remove \
                else threading.Lock():
            call("gone")
    assert not rig.queue.move(a["id"], 1)
    assert rig.queue.begin(b["id"]) is None  # one at a time


# ---------------------------------------------------------------------------------------------------- exactly once

def test_three_runs_start_once_each_and_in_order(rig):
    for n in ("a", "b", "c"):
        rig.add(n)
    rig.runner.tick()
    assert rig.by() == "restart"  # an app that starts with runs in its queue asks first
    rig.quiet()
    rig.queue.resume()
    rig.drive(lambda: not rig.queue.peek()["entries"])
    assert rig.starts() == ["a", "b", "c"]
    assert [r["result"] for r in rig.queue.peek()["recent"]] == ["done"] * 3
    assert [r["name"] for r in rig.queue.peek()["recent"]] == ["c", "b", "a"]
    rig.quiet()


@pytest.mark.parametrize("mode", ["wait", "silent"])
def test_the_app_dies_right_after_it_made_the_process(rig, mode):
    """The job record has no pid then: only the process itself, its lock and its status say that the run started."""
    rig.modes("quick", a=mode)
    rig.add("a")
    rig.add("b")
    proc = rig.other_app("after_popen")
    assert proc.first == "owner" and proc.wait(90) == 9
    assert rig.entry("a")["state"] == "starting" and rig.st.jobs.record()["pid"] is None
    assert not rig.st.jobs.is_running()  # what a queue that trusts the record would go by
    trainer = poll(lambda: tq.find_trainer(rig.root / "a"))
    if mode == "wait":
        poll(lambda: (jobs.read_status(rig.root / "a") or {}).get("state") == "training")
    rig.runner.tick()
    assert rig.by() == "restart"
    rig.queue.resume()
    rig.drive(lambda: rig.state_of("a") == "running")
    assert rig.entry("a")["started"]["pid"] == trainer["pid"]
    poll(lambda: rig.starts() == ["a"])
    rig.runner.scan = tq.outside_run  # the real one sees it too
    for _ in range(25):
        rig.tick(4.0)
    assert rig.state_of("a") == "running" and rig.starts() == ["a"]
    assert rig.text() == "Waiting for the training run a to end."
    if mode == "wait":
        rig.queue.mark_go_on(rig.root / "a")
        jobs.request_stop(rig.root / "a")
    else:
        (rig.app / "release").touch()
    rig.drive(lambda: rig.result("b") == "done")
    assert rig.result("a") == ("stopped" if mode == "wait" else "done")
    assert rig.starts() == ["a", "b"]


def test_a_run_that_ended_while_no_app_ran_is_finished_not_repeated(rig):
    rig.add("a")
    assert rig.other_app("after_popen").wait(90) == 9
    poll(lambda: (jobs.read_status(rig.root / "a") or {}).get("state") == "done")
    poll(lambda: tq.find_trainer(rig.root / "a") is None)
    rig.go()
    rig.drive(lambda: rig.result("a") == "done")
    rig.quiet()
    assert rig.starts() == ["a"]


def test_the_app_dies_after_the_mark_and_before_the_folder(rig):
    rig.add("a")
    assert rig.other_app("after_mark").wait(90) == 9
    assert rig.state_of("a") == "starting" and not (rig.root / "a").exists()
    rig.runner.tick()
    assert rig.state_of("a") == "waiting" and rig.by() == "restart"
    rig.quiet()
    rig.queue.resume()
    rig.drive(lambda: rig.result("a") == "done")
    rig.quiet()
    assert rig.starts() == ["a"]


def test_a_folder_that_says_nothing_is_held_and_left_alone(rig):
    entry = rig.add("a")
    rig.add("b")
    assert rig.other_app("before_popen").wait(90) == 9
    before = {p.name: p.read_bytes() for p in (rig.root / "a").iterdir()}
    assert "config.yaml" in before
    rig.go()
    rig.drive(lambda: rig.result("b") == "done")  # the ones behind it go on
    a = rig.entry("a")
    assert a["state"] == "held" and a["held"]["why"] == "unclear" and a["held"]["text"] == tq.UNCLEAR_TEXT
    assert {p.name: p.read_bytes() for p in (rig.root / "a").iterdir()} == before
    rig.queue.release(entry["id"])  # looking again changes nothing while the folder is there
    rig.drive(lambda: rig.state_of("a") == "held")
    assert rig.entry("a")["held"]["why"] == "name_taken" and rig.starts() == ["b"]
    rig.queue.rename(entry["id"], "a-2")
    rig.drive(lambda: rig.result("a-2") == "done")
    assert rig.starts() == ["b", "a-2"]
    text = (rig.root / "a-2" / "config.yaml").read_text(encoding="utf-8")
    assert text == runconfig.to_yaml(rig.raw("a-2"))


def test_a_start_the_queue_file_missed_is_settled_not_repeated(rig, monkeypatch):
    rig.modes("wait")
    rig.add("a")
    rig.go()
    real = jobs._write_record

    def full(path, rec):
        if path.name == tq.QUEUE_FILE and any(e["state"] == "running" for e in rec["entries"]):
            raise OSError(28, "No space left on device")
        real(path, rec)

    with monkeypatch.context() as m:
        m.setattr(jobs, "_write_record", full)
        rig.drive(lambda: rig.starts() == ["a"])
        for _ in range(10):
            rig.tick(4.0)
        assert rig.state_of("a") == "starting" and "could not be saved" in rig.text()
    rig.drive(lambda: rig.state_of("a") == "running")
    assert rig.starts() == ["a"]


def test_no_start_when_the_mark_cannot_be_saved(rig, monkeypatch):
    rig.add("a")
    rig.go()
    real = jobs._write_record

    def full(path, rec):
        if path.name == tq.QUEUE_FILE:
            raise OSError(28, "No space left on device")
        real(path, rec)

    with monkeypatch.context() as m:
        m.setattr(jobs, "_write_record", full)
        rig.quiet()
        assert "could not be saved" in rig.text() and not (rig.root / "a").exists()
    rig.drive(lambda: rig.result("a") == "done")
    assert rig.starts() == ["a"]


def test_two_runners_one_owner(rig):
    rig.modes("wait")
    rig.add("a")
    rig.add("b")
    second = rig.new_runner(rig.state())
    rig.go()
    rig.drive(lambda: rig.state_of("a") == "running")
    for _ in range(20):
        second.tick()
        rig.tick(4.0)
    assert not second.view["owner"] and second.view["waiting_for"] == tq.OTHER_COPY_TEXT
    assert second.busy_text() == "" and rig.runner.busy_text() == "The run queue (1 run waiting)"
    rig.runner.close()
    assert rig.runner.busy_text() == ""
    rig.clock.t += 11
    second.tick()
    assert second.view["owner"] and rig.by() == "restart" and rig.state_of("a") == "running"
    jobs.request_stop(rig.root / "a")
    rig.runner = second
    rig.st = second.st
    rig.drive(lambda: rig.result("a") == "stopped")
    assert rig.starts() == ["a"] and rig.by() == "restart"


def test_real_copies_of_the_app_start_each_run_once(rig):
    """Two processes run the queue. The owner is killed in the middle of a run; the other takes over."""
    rig.modes("quick", b="wait")
    for n in ("a", "b", "c", "d"):
        rig.add(n)
    first = rig.other_app()
    second = rig.other_app()
    assert (first.first, second.first) == ("owner", "second")
    rig.queue.resume()
    poll(lambda: rig.state_of("b") == "running", 90)
    first.kill()
    first.wait(10)
    poll(lambda: rig.by() == "restart", 90)
    poll(lambda: rig.starts() == ["a", "b"])
    assert rig.state_of("b") == "running"
    rig.queue.mark_go_on(rig.root / "b")
    rig.queue.resume()
    jobs.request_stop(rig.root / "b")
    poll(lambda: not rig.queue.peek()["entries"], 90)
    second.kill()
    second.wait(10)
    assert rig.starts() == ["a", "b", "c", "d"]
    assert [r["result"] for r in rig.queue.peek()["recent"]] == ["done", "done", "stopped", "done"]


@pytest.mark.parametrize("what", ["pause", "remove", "move", "rename"])
def test_a_change_made_while_the_files_are_read_counts(rig, monkeypatch, what):
    a = rig.add("a")
    rig.add("b")
    rig.go()
    rig.runner.scan = lambda roots: None
    real, calls = tq.files_of, []

    def slow(cfg, cwd=None):
        if not calls:
            calls.append(1)
            {"pause": rig.queue.pause, "remove": lambda: rig.queue.remove(a["id"]),
             "move": lambda: rig.queue.move(a["id"], 1), "rename": lambda: rig.queue.rename(a["id"], "z")}[what]()
        return real(cfg, cwd)

    monkeypatch.setattr(tq, "files_of", slow)
    checked = rig.entry("a")
    if what == "pause":
        rig.quiet()
        assert calls and rig.queue.begin(a["id"], checked) is None
        return
    rig.drive(lambda: not rig.queue.peek()["entries"])
    assert rig.starts() == {"remove": ["b"], "move": ["b", "a"], "rename": ["z", "b"]}[what]


def test_files_accepted_while_the_old_ones_are_compared_are_not_held(rig, monkeypatch):
    a = rig.add("a")
    rig.go()
    rig.data.write_text(rig.data.read_text(encoding="utf-8") * 2, encoding="utf-8")
    real, calls = tq.files_of, []

    def slow(cfg, cwd=None):
        found = real(cfg, cwd)
        if not calls:
            calls.append(1)
            rig.queue.accept_files(a["id"], rig.app)
        return found

    monkeypatch.setattr(tq, "files_of", slow)
    rig.tick()
    assert calls and rig.state_of("a") == "waiting"
    rig.drive(lambda: rig.result("a") == "done")


def test_begin_looks_again(rig):
    a, b = rig.add("a"), rig.add("b")
    seen = rig.entry("a")
    assert rig.queue.begin(b["id"]) is None and rig.queue.begin("gone") is None
    rig.data.write_text(rig.data.read_text(encoding="utf-8") * 2, encoding="utf-8")
    rig.queue.accept_files(a["id"])
    assert rig.queue.begin(a["id"], seen) is None  # not the files that were checked
    rig.queue.pause()
    assert rig.queue.begin(a["id"]) is None
    rig.queue.resume()
    got = rig.queue.begin(a["id"], rig.entry("a"))
    assert got["state"] == "starting" and rig.state_of("a") == "starting"


# ---------------------------------------------------------------------------------------------------- gates

@pytest.mark.parametrize("which,text", [("jobs", "Waiting for the training run other to end."),
                                        ("fit", "Waiting for the fit check to end."),
                                        ("export", "Waiting for the export to end."),
                                        ("taskscores", "Waiting for Task scores to end.")])
def test_it_waits_for_the_apps_own_jobs(rig, which, text):
    rig.add("a")
    rig.go()
    job = getattr(rig.st, which)
    stop = rig.tmp / "stop"
    code = f"import os, time\nwhile not os.path.exists({str(stop)!r}): time.sleep(0.05)"
    rec_cmd, job.command = job.command, lambda *a, **k: [sys.executable, "-c", code]
    job._launch(rig.root / "other", "x: 1", check_taken=False)
    rig.tick()
    assert rig.text() == text and rig.starts() == []
    for _ in range(10):
        rig.tick(4.0)
        assert rig.text() == text and not rig.runner.view["room"]
    stop.touch()
    poll(lambda: not job.is_running())
    job.command = rec_cmd
    rig.queue.mark_go_on(rig.root / "other")  # (that stand-in training run ends without a status)
    if which == "jobs":
        rig.drive(lambda: rig.by() == "killed")
        rig.queue.resume()
    rig.drive(lambda: rig.result("a") == "done")


def test_the_scan_finds_trainers_of_any_install(rig):
    procs = []

    def run(module, *args):
        procs.append(subprocess.Popen([sys.executable, "-m", f"rulzllm.{module}", *args], cwd=str(rig.app)))
        return procs[-1]

    def seen():
        return tq.outside_run([rig.root])

    def end(p):
        p.kill()
        p.wait(10)
        poll(lambda: seen() is None)  # (in a Windows venv the process has a child of its own, which ends with it)

    tag = str(rig.tmp)  # (the fixture's scan is limited to command lines that name this folder)
    rig.modes("silent")
    try:
        assert seen() is None
        run("train", tag, "--check")
        run("prepare", tag)
        poll(lambda: len(list(tq.psutil.process_iter(["pid"]))) >= 2)
        assert seen() is None
        p = run("train", str(rig.tmp / "x.yaml"), "--job-dir", str(rig.tmp / "far" / "run-x"))
        assert poll(seen) == "run-x"  # nothing on disk yet
        assert not (rig.tmp / "far").exists()
        assert tq.find_trainer(rig.tmp / "far" / "run-x")["pid"] in (p.pid, *(c.pid for c in psutil.Process(p.pid)
                                                                             .children()))
        assert tq.find_trainer(rig.tmp / "far" / "run-y") is None
        end(p)
        p = run("train", str(rig.tmp / "x.yaml"), "--fit-check")
        assert poll(seen) == "a fit check"
        end(p)
        p = run("helper", str(rig.tmp / "far" / "run-z"), "--device", "cuda:1")
        assert poll(seen) == "helper of run-z"
        end(p)
        p = run("taskscores", str(rig.tmp / "far" / "run-z"), "--model", "m")
        assert poll(seen) == "Task scores of run-z"
        end(p)
    finally:
        for p in procs:
            p.kill()
            p.wait(10)


@pytest.mark.parametrize("line,module", [
    (["python", "-m", "rulzllm.train", "c.yaml"], "rulzllm.train"),
    (["python", "-u", "-X", "utf8", "-m", "rulzllm.export", "d"], "rulzllm.export"),
    (["python", "-um", "rulzllm.helper", "d"], "rulzllm.helper"),
    (["python", "-c", "x", "-m", "rulzllm.train"], ""), (["python", "tool.py", "-m", "rulzllm.train"], ""),
    (["python", "-m"], ""), (["python"], ""), ([], ""),
])
def test_reading_a_command_line(line, module):
    assert tq._module_of(line)[0] == module


def test_a_held_run_lock_in_the_output_folder_counts(rig):
    folder = rig.root / "by-hand"
    StatusWriter(folder, "by-hand", 10, vram=lambda: None).set_state("training")
    assert tq.outside_run([rig.root]) is None  # interrupted long ago
    with RunLock(folder):
        assert tq.outside_run([rig.root, rig.root]) == "by-hand"
    assert tq.outside_run([rig.root]) is None


def test_it_waits_for_outside_runs_and_when_it_cannot_tell(rig, monkeypatch):
    rig.add("a")
    rig.go()
    rig.outside = "run-x"
    rig.quiet()
    assert rig.text() == "Waiting for a run started outside this app (run-x)."
    rig.runner.scan = tq.outside_run
    monkeypatch.setattr(tq, "psutil", None)
    rig.quiet()
    assert rig.text().startswith("Waiting: it cannot be told whether a run started outside this app uses the cards")
    monkeypatch.undo()
    monkeypatch.setenv("RULZLLM_APP_DIR", str(rig.tmp))
    rig.runner.scan = lambda roots: None
    rig.drive(lambda: rig.result("a") == "done")


def test_task_scores_and_a_queue_start_keep_each_other_out(rig):
    rig.add("a")
    rig.go()
    ts = rig.st.taskscores
    ts.command = lambda *a, **k: [sys.executable, "-c", "pass"]
    refused = []
    real = rig.st.jobs.start

    def start(*a, **k):
        with pytest.raises(jobs.JobBusy):
            ts.start(rig.root / "a" / "taskscores" / "t", run_dir="r", adapter="a", model="m")
        refused.append(1)
        return real(*a, **k)

    rig.st.jobs.start = start
    with ts._start_lock():  # Task scores is being started this moment
        rig.quiet()
        assert rig.text() == "Waiting for Task scores to end." and rig.state_of("a") == "waiting"
    rig.drive(lambda: rig.result("a") == "done")
    assert refused == [1]


def test_room_needed(rig):
    cards = [card(0), card(1, gb=24.0)]

    def needed(cards=cards, **form):
        return tq.room_needed(runconfig.rcfg.from_dict(rig.raw("a", **form)), cards)

    from rulzllm import fitplan

    plain = needed(vram_limit_gb=None)
    assert plain == {0: pytest.approx(13.47, abs=0.3)}  # the estimate
    assert needed(vram_limit_gb=9.0) == {0: pytest.approx(9.0 + fitplan.CONTEXT_GB)}  # the run's own limit
    assert needed(base_format="bf16", vram_limit_gb=None) == {0: pytest.approx(0.9 * 15.9)}  # 90% of the card
    two = needed(gpu_mode="two_copies", gpu_second=1, vram_limit_gb=None)
    assert two == {0: plain[0], 1: plain[0]}
    split = needed(gpu_mode="split", gpu_second=1, vram_limit_gb=None)
    assert set(split) == {0, 1} and all(0 < v < 13.4 for v in split.values())
    helper = needed(gpu_mode="train_helper", gpu_second=1, vram_limit_gb=None)
    assert helper[0] == plain[0] and helper[1] != plain[0] and 0 < helper[1] < 0.9 * 24  # the helper's own need
    assert needed(cards=[card(1)]) == {}  # card 0 is not there: room_problem says so
    broken = rig.tmp / "broken"
    broken.mkdir()
    assert needed(model_path=str(broken)) == {0: pytest.approx(0.9 * 15.9)}  # no estimate
    assert needed(model_path=str(broken), vram_limit_gb=8.0) == {0: pytest.approx(8.2)}


def test_what_was_free_at_the_last_start_is_enough(rig):
    cards = [card(0), card(1, gb=24.0)]
    full = 0.9 * 15.9

    def needed(last, **form):
        cfg = runconfig.rcfg.from_dict(rig.raw("a", **{"base_format": "bf16", "vram_limit_gb": None, **form}))
        return tq.room_needed(cfg, cards, None, last)

    assert needed({}) == {0: pytest.approx(full)}  # no start recorded yet
    assert needed({0: 13.9}) == {0: pytest.approx(13.4)}
    assert needed({0: 15.5}) == {0: pytest.approx(full)}  # the smallest decides
    assert needed({1: 3.0}) == {0: pytest.approx(full)}  # another card
    assert needed({0: 0.2}) == {0: 0.0}


def test_the_free_memory_is_noted_at_a_start(rig):
    q, now = rig.queue, time.time() + 600  # (ahead of the clock: a slow test machine is never too late)
    assert q.last_free([card(0)]) == {}
    q.note_start(now, lambda: [card(0, free=13.9), card(1, free=13.0)])
    assert q.last_free([card(0), card(1)]) == {0: 13.9, 1: 13.0}
    assert tq.TrainQueue().last_free([card(0)]) == {0: 13.9}  # it outlives the app
    assert q.last_free([card(0, gb=24.0), card(1)]) == {1: 13.0}  # another card has that number now
    q.note_start(now, lambda: [])  # nvidia-smi said nothing
    q.note_start(time.time() - 60, lambda: [card(0, free=1.0)])  # it answered when the trainer was loading already
    q.note_start(now, lambda: 1 / 0)
    q.note_start(now, lambda: [card(0, free=11.0), card(1, free=12.5)])  # another program has a model on card 0
    assert q.last_free([card(0), card(1)]) == {0: 13.9, 1: 12.5}
    assert q.last_free([card(0)]) == {0: 13.9}
    assert not q.path.exists()  # in a file of its own: someone who never used the queue has none
    (rig.tmp / tq.CARDS_FILE).write_text('{"cards": {"0": 5, "x": {"free_gb": 1}}}', encoding="utf-8")
    assert q.last_free([card(0)]) == {}


def test_every_training_start_of_the_app_notes_the_cards(rig, monkeypatch):
    monkeypatch.setattr(state, "detect_gpus", lambda: [card(0, free=13.9)])
    monkeypatch.setattr(tq, "NOTE_START_SECONDS", 1e9)  # (a slow test machine)
    st = state.AppState()
    st.jobs.cwd = rig.app
    with pytest.raises(jobs.JobError):
        st.jobs.start(rig.root / "bad name?", "x: 1")
    (rig.root / "taken").mkdir(parents=True)
    (rig.root / "taken" / "config.yaml").write_text("x: 1", encoding="utf-8")
    with pytest.raises(jobs.JobTaken):
        st.jobs.start(rig.root / "taken", "x: 1")
    assert not (rig.tmp / tq.CARDS_FILE).exists()  # refused: no start
    st.jobs.start(rig.root / "a", "x: 1")
    poll(lambda: st.queue.last_free([card(0)]) == {0: 13.9})
    poll(lambda: "exit_code" in st.jobs.record())
    monkeypatch.setattr(state, "detect_gpus", lambda: [card(0, free=12.0)])
    st.jobs.resume(rig.root / "a")
    poll(lambda: st.queue.last_free([card(0)]) == {0: 12.0})
    poll(lambda: "exit_code" in st.jobs.record())


def test_a_steady_desktop_does_not_block_the_next_run_and_a_loaded_model_does(rig):
    form = {"base_format": "bf16", "vram_limit_gb": None}  # 90% of the card: 14.3 GiB
    a = rig.add("a", **form)
    rig.add("b", **form)
    rig.st.jobs.on_start = lambda rec: rig.queue.note_start(time.time() + 600, lambda: rig.cards)
    rig.go()
    rig.cards = [card(0, free=13.9)]  # the desktop has 2 GiB
    rig.quiet()
    assert "13.9 GiB free, about 14.3 GiB needed" in rig.text()
    rig.queue.start_anyway(a["id"])
    rig.drive(lambda: rig.result("a") == "done")
    rig.cards = [card(0, free=4.0)]
    rig.quiet()
    assert "4.0 GiB free, about 13.4 GiB needed" in rig.text() and rig.starts() == ["a"]
    rig.cards = [card(0, free=13.7)]
    rig.drive(lambda: rig.result("b") == "done")


def test_start_anyway_beside_a_loaded_model_counts_for_that_run_only(rig):
    form = {"base_format": "bf16", "vram_limit_gb": None}
    a = rig.add("a", **form)
    rig.add("b", **form)
    rig.st.jobs.on_start = lambda rec: rig.queue.note_start(time.time() + 600, lambda: rig.cards)
    rig.go()
    rig.cards = [card(0, free=3.0)]
    rig.quiet()
    rig.queue.start_anyway(a["id"])
    rig.drive(lambda: rig.result("a") == "done")
    rig.quiet()
    assert "3.0 GiB free, about 14.3 GiB needed" in rig.text() and rig.starts() == ["a"]


def test_a_model_that_could_not_be_read_is_tried_again_later(rig, monkeypatch):
    folder = rig.tmp / "app" / "model-b"
    folder.mkdir()
    cfg = runconfig.rcfg.from_dict(rig.raw("a", model_path="model-b", vram_limit_gb=None))
    now = [1000.0]
    monkeypatch.setattr(tq.time, "monotonic", lambda: now[0])
    assert tq.room_needed(cfg, [card(0)], rig.app)[0] == pytest.approx(0.9 * 15.9)
    (folder / "config.json").write_bytes((rig.model / "config.json").read_bytes())
    now[0] += 599
    assert tq.room_needed(cfg, [card(0)], rig.app)[0] == pytest.approx(0.9 * 15.9)
    now[0] += 1  # (the relative folder belongs to the trainer's working folder)
    assert tq.room_needed(cfg, [card(0)], rig.app)[0] == pytest.approx(13.47, abs=0.3)


def test_the_memory_must_be_free_at_two_looks_in_a_row(rig):
    rig.add("a")
    rig.go()
    looks = []
    frees = iter([4.1, 15.5, 4.1, 15.5, 15.5, 15.5])

    def cards():
        looks.append(rig.clock.t)
        return [card(0, free=next(frees))]

    rig.runner.cards = cards
    rig.tick()
    assert rig.text() == ("Waiting for memory on GPU 0: 4.1 GiB free, about 13.5 GiB needed. Another program is using "
                          "it.") and rig.runner.view["room"]
    rig.tick(14.0)
    assert len(looks) == 1  # not before 15 s
    rig.tick(1.0)
    assert len(looks) == 2 and rig.text() == "Checking the free memory of the cards." and not rig.runner.view["room"]
    rig.tick(15.0)  # another program had only swapped its model
    assert "4.1 GiB free" in rig.text()
    rig.tick(15.0)
    assert rig.starts() == [] and rig.state_of("a") == "waiting"
    rig.tick(15.0)
    assert rig.state_of("a") == "running" and len(looks) == 5
    rig.drive(lambda: rig.result("a") == "done")


@pytest.mark.parametrize("cards", [[], [card(1)]])
def test_a_card_nvidia_smi_does_not_show(rig, cards):
    a = rig.add("a")
    rig.go()
    rig.cards = cards
    rig.quiet()
    assert rig.text() == "Waiting: nvidia-smi does not show GPU 0." and rig.runner.view["room"]
    rig.queue.start_anyway(a["id"])
    rig.outside = "run-x"  # anyway means the memory only
    rig.quiet()
    rig.outside = None
    rig.data.write_text(rig.data.read_text(encoding="utf-8") * 2, encoding="utf-8")  # nor the files
    rig.drive(lambda: rig.state_of("a") == "held")
    rig.queue.accept_files(a["id"])
    rig.drive(lambda: rig.result("a") == "done")


def test_the_default_cards_are_nvidia_smis_and_none_means_wait(rig, monkeypatch):
    runner = rig.new_runner(cards=None)
    assert runner.cards() == []  # CUDA_VISIBLE_DEVICES=-1
    monkeypatch.setattr(state, "detect_gpus", lambda: [card(3)])
    assert runner.cards() == [card(3)]


def test_no_torch_in_the_webui_process(rig):
    code = ("import json, sys\nfrom rulzllm import config as rcfg\nfrom rulzllm.webui import state, train_queue as tq\n"
            "cfg = rcfg.from_dict(json.loads(sys.argv[1]))\nassert tq.files_of(cfg)[0]['files']\n"
            "assert tq.room_needed(cfg, [{'index': i, 'name': 'c', 'gb': 15.9, 'free_gb': 15.9} for i in (0, 1)])\n"
            "tq.outside_run([])\nassert 'torch' not in sys.modules and 'transformers' not in sys.modules\n")
    subprocess.run([sys.executable, "-c", code, json.dumps(rig.raw("a", gpu_mode="split", gpu_second=1))], cwd=str(APP),
                   check=True, timeout=120)


# ---------------------------------------------------------------------------------------------------- the data files

def held(rig, name, why, text):
    rig.drive(lambda: rig.state_of(name) == "held")
    assert rig.entry(name)["held"]["why"] == why
    assert rig.entry(name)["held"]["text"] == text
    assert rig.starts() == []


def test_changed_files_hold_the_run_until_they_are_accepted(rig):
    a = rig.add("a")
    rig.go()
    rig.data.write_text(rig.data.read_text(encoding="utf-8") * 2, encoding="utf-8")
    held(rig, "a", "files_changed", "A data file changed since you queued this run: train.jsonl.")
    rig.queue.release(a["id"])  # looked at again, and still changed
    held(rig, "a", "files_changed", "A data file changed since you queued this run: train.jsonl.")
    rig.add("b")
    rig.drive(lambda: rig.result("b") == "done")  # it goes ahead of the held one
    rig.queue.accept_files(a["id"], rig.app)
    rig.drive(lambda: rig.result("a") == "done")
    assert rig.starts() == ["b", "a"]


def test_a_file_with_another_date_and_the_same_content_starts(rig):
    rig.add("a")
    os.utime(rig.data, ns=(1, 10 ** 18))
    rig.runner.tick()  # (paused; the note is shown all the same)
    assert rig.runner.view["looks_changed"] == {rig.entry("a")["id"]}
    rig.queue.resume()
    rig.drive(lambda: rig.result("a") == "done")


def test_a_missing_file_holds_and_check_again_goes_on(rig):
    a = rig.add("a")
    rig.go()
    content = rig.data.read_bytes()
    rig.data.unlink()
    held(rig, "a", "files_missing", "train.jsonl is not there.")
    rig.data.write_bytes(content)
    rig.queue.release(a["id"])
    rig.drive(lambda: rig.result("a") == "done")


def test_a_text_folder_with_a_new_file(rig):
    texts = rig.tmp / "texts"
    texts.mkdir()
    (texts / "one.txt").write_text("one", encoding="utf-8")
    rig.add("a", sources=[{"path": str(texts), "kind": "auto"}])
    files = rig.entry("a")["files"]
    assert not tq.looks_changed(files)
    (texts / "two.md").write_text("two", encoding="utf-8")
    assert tq.looks_changed(files)
    rig.go()
    held(rig, "a", "files_changed", "A data file changed since you queued this run: texts/two.md.")


def test_a_pairs_file_beside_the_data(rig):
    rig.add("a")
    (rig.data.parent / "pairs.jsonl").write_text("{}\n", encoding="utf-8")
    assert tq.looks_changed(rig.entry("a")["files"])
    rig.go()
    held(rig, "a", "files_changed", "A data file changed since you queued this run: pairs.jsonl.")


def test_probes_and_pairs_files_count_and_relative_paths_belong_to_the_trainer(rig):
    (rig.app / "probes.jsonl").write_text('{"id": "p", "prompt": "x"}\n', encoding="utf-8")
    (rig.app / "pref.jsonl").write_text("{}\n", encoding="utf-8")
    a = rig.add("a", eval_probes="probes.jsonl", eval_pairs=["pref.jsonl"])
    assert [(f["role"], Path(f["read"]).name) for f in a["files"]] == [
        ("data", "train.jsonl"), ("probes", "probes.jsonl"), ("pairs", "pref.jsonl")]
    assert Path(a["files"][1]["read"]) == (rig.app / "probes.jsonl").resolve()
    rig.go()
    (rig.app / "pref.jsonl").write_text("{ }\n", encoding="utf-8")
    held(rig, "a", "files_changed", "A data file changed since you queued this run: pref.jsonl.")
    rig.queue.accept_files(a["id"], rig.app)
    (rig.app / "probes.jsonl").unlink()
    held(rig, "a", "files_missing", "probes.jsonl is not there.")


def test_a_file_that_is_still_being_written_is_waited_for(rig, monkeypatch):
    from rulzllm.data import cache

    rig.add("a")
    rig.go()
    real, writing = cache.source_files, [True]

    def growing(path, *a, **k):
        found = real(path, *a, **k)
        if writing[0]:
            with open(path, "a", encoding="utf-8") as f:
                f.write("\n")
        return found

    monkeypatch.setattr(cache, "source_files", growing)
    content = rig.data.read_bytes()
    rig.quiet(5)
    assert rig.text() == "Waiting: train.jsonl is still being written." and rig.state_of("a") == "waiting"
    writing[0] = False
    rig.data.write_bytes(content)
    rig.drive(lambda: rig.result("a") == "done")


def test_a_file_changed_while_it_waits_for_room_is_seen(rig):
    rig.add("a")
    rig.go()
    rig.cards = [card(0, free=1.0)]
    rig.tick()
    rig.tick(15)
    assert rig.runner.view["room"]
    rig.data.write_text(rig.data.read_text(encoding="utf-8") * 2, encoding="utf-8")
    rig.cards = [card(0)]
    held(rig, "a", "files_changed", "A data file changed since you queued this run: train.jsonl.")


def test_what_changes_during_the_last_look_at_the_cards_is_seen(rig):
    """nvidia-smi can take seconds: the files and the other jobs are looked at once more after it."""
    rig.add("a")
    rig.add("b")
    rig.go()
    looks = []

    def cards():
        looks.append(1)
        if len(looks) == 2:
            rig.data.write_text(rig.data.read_text(encoding="utf-8") * 2, encoding="utf-8")
        if len(looks) == 4:
            rig.outside = "run-x"
        return [card(0)]

    rig.runner.cards = cards
    held(rig, "a", "files_changed", "A data file changed since you queued this run: train.jsonl.")
    assert len(looks) == 2
    b = rig.entry("b")["id"]
    held(rig, "b", "files_changed", "A data file changed since you queued this run: train.jsonl.")
    rig.queue.accept_files(b, rig.app)
    rig.drive(lambda: len(looks) == 4)
    rig.quiet(3)
    assert rig.text() == "Waiting for a run started outside this app (run-x)."
    rig.outside = None
    rig.drive(lambda: rig.result("b") == "done")


def test_the_files_are_hashed_once_while_it_waits_for_room(rig, monkeypatch):
    rig.add("a")
    rig.go()
    real, n = tq.files_of, []
    monkeypatch.setattr(tq, "files_of", lambda *a: n.append(1) or real(*a))
    rig.cards = [card(0, free=1.0)]
    rig.quiet()
    rig.cards = [card(0)]
    rig.drive(lambda: rig.result("a") == "done")
    assert n == [1]


def test_the_detected_kind_alone_is_no_change(rig, monkeypatch):
    from rulzllm.data import cache

    rig.add("a")
    rig.go()
    real = cache.source_files
    monkeypatch.setattr(cache, "source_files", lambda *a, **k: {**real(*a, **k), "kind": "something new"})
    rig.drive(lambda: rig.result("a") == "done")


# ---------------------------------------------------------------------------------------------------- how a run ended

@pytest.mark.parametrize("state_,code,fields,result,by", [
    ("done", 0, {}, "done", None),
    ("done", 0, {"early_stopped": {"step": 5, "planned_steps": 10, "patience": 2}}, "done", None),
    ("done", 0, {"export_error": "disk full"}, "done", None),
    ("done", None, {}, "done", None),  # the app that started it is gone, and the exit code with it
    ("failed", 1, {}, "failed", None),
    (None, 1, {}, "failed", None),
    ("stopped", 0, {}, "stopped", "stop"),
    ("training", -9, {"forced": True}, "stopped", "stop"),
    ("training", 1, {}, "killed", "killed"),
    ("exporting", None, {}, "killed", "killed"),
    (None, None, {}, "failed", None),  # refused at its start, while no app was there to note the exit code
    (None, -9, {}, "killed", "killed"),
])
def test_how_a_run_ended_decides_what_is_next(rig, state_, code, fields, result, by):
    rig.add("a")
    rig.add("b")
    rig.go()
    rig.outside = "x"  # (the next run must not start in this test)
    rig.end_run("a", state_, code, **fields)
    rig.tick()
    if code is None:
        assert rig.state_of("a") == "running"  # the exit code gets a moment
        rig.tick(5)
    assert rig.result("a") == result and rig.by() == by and rig.entry("a") is None
    data = rig.queue.peek()
    assert data["fails"] == (1 if result == "failed" else 0)
    text = data["recent"][0]["text"]
    assert text == {("failed", "failed"): "why it failed", (None, "failed"): "the reason"}.get((state_, result), "")
    if by:
        assert data["paused"]["text"] == {"stop": "Paused because you stopped a.", "killed": "Paused because a ended "
                                          "without a message (closed from outside, or a crash)."}[by]


def test_three_failures_in_a_row_pause(rig):
    for i in range(8):
        rig.add(f"r{i}")
    rig.go()
    rig.outside = "x"

    def end(name, state_):
        rig.end_run(name, state_, 0 if state_ == "done" else 1)
        rig.tick()
        return rig.queue.peek()["fails"]

    assert [end("r0", "failed"), end("r1", "failed"), end("r2", "done")] == [1, 2, 0]
    assert [end("r3", "failed"), end("r4", "failed")] == [1, 2] and rig.by() is None
    rig.end_run("by-hand", "failed", 1, start=False)
    rig.tick()
    assert rig.queue.peek()["fails"] == 2 and rig.by() is None  # not a queued run
    assert end("r5", "failed") == 3 and rig.by() == "failures"
    assert rig.queue.peek()["paused"]["text"] == tq.PAUSE_TEXTS["failures"]
    rig.queue.resume()
    assert rig.queue.peek()["fails"] == 0 and end("r6", "failed") == 1 and rig.by() is None


def test_failed_runs_go_on_for_real(rig):
    rig.modes("quick", a="fail", b="refuse")
    for n in ("a", "b", "c"):
        rig.add(n)
    rig.go()
    rig.drive(lambda: rig.result("c") == "done")
    assert [(r["result"], r["text"]) for r in rig.queue.peek()["recent"]] == [
        ("done", ""), ("failed", "the data cannot be read"), ("failed", "CUDA out of memory")]


@pytest.mark.parametrize("go_on", [False, True])
@pytest.mark.parametrize("queued", [False, True])
def test_stop_pauses_unless_the_user_said_go_on(rig, go_on, queued):
    rig.modes("quick", a="wait")
    if queued:
        rig.add("a")
    rig.add("b")
    rig.go()
    if queued:
        rig.drive(lambda: rig.state_of("a") == "running")
    else:
        rig.st.jobs.start(rig.root / "a", "x: 1")
    poll(lambda: (jobs.read_status(rig.root / "a") or {}).get("state") == "training")
    rig.tick()
    if go_on:
        rig.queue.mark_go_on(rig.root / "a")
    jobs.request_stop(rig.root / "a")
    if go_on:
        rig.drive(lambda: rig.result("b") == "done")
        assert rig.queue.peek()["go_on"] is None
    else:
        rig.drive(lambda: rig.by() == "stop")
        rig.quiet()
        assert rig.queue.peek()["paused"]["text"] == "Paused because you stopped a."
        assert rig.starts() == ["a"]


def test_a_manual_run_stopped_during_a_long_look_is_not_missed(rig):
    """The runner never saw it running: it was busy with the data files the whole time."""
    rig.add("b")
    rig.go()
    rig.end_run("by-hand", "stopped", 0, start=False)
    rig.tick()
    assert rig.by() == "stop"
    rig.queue.resume()
    rig.drive(lambda: rig.result("b") == "done")  # once is enough


@pytest.mark.parametrize("reopened", [False, True])
@pytest.mark.parametrize("queued", [False, True])
def test_continue_works_after_a_stopped_run(rig, queued, reopened):
    """The job record names the stopped run until the next start: its stop pauses the queue once, not at every look."""
    rig.modes("quick", a="wait")
    if queued:
        rig.add("a")
    rig.add("b")
    rig.go()
    if queued:
        rig.drive(lambda: rig.state_of("a") == "running")
    else:
        rig.st.jobs.start(rig.root / "a", "x: 1")
    poll(lambda: (jobs.read_status(rig.root / "a") or {}).get("state") == "training")
    rig.tick()
    jobs.request_stop(rig.root / "a")
    rig.drive(lambda: rig.by() == "stop")
    if reopened:
        rig.restart()
        rig.runner.tick()
        assert rig.by() == "stop"
    rig.queue.resume()
    rig.drive(lambda: rig.result("b") == "done")
    assert rig.by() is None and rig.starts() == ["a", "b"]


@pytest.mark.parametrize("state_,code,fields", [("stopped", 0, {}), ("training", -9, {"forced": True}),
                                                ("stopped", None, {}), ("training", None, {})])
def test_an_old_stopped_run_does_not_pause_a_new_queue(rig, state_, code, fields):
    rig.end_run("by-hand", state_, code, start=False, **fields)
    rig.runner.tick()
    rig.add("b")
    rig.drive(lambda: rig.result("b") == "done")
    assert rig.by() is None


@pytest.mark.parametrize("state_", ["stopped", "training"])
def test_a_queued_run_that_ended_while_no_app_ran_does_not_pause_what_is_added_now(rig, state_):
    """Nobody noted its exit code and nobody will: it is settled at the first look, before the user can add a run."""
    rig.add("a")
    rig.go()
    rig.outside = "x"
    rig.end_run("a", state_, None)
    rig.restart()
    rig.runner.tick()
    assert rig.result("a") == {"stopped": "stopped", "training": "killed"}[state_]
    rig.add("b")
    rig.outside = None
    rig.drive(lambda: rig.result("b") == "done")
    assert rig.by() is None


@pytest.mark.parametrize("queued", [False, True])
def test_continue_while_the_stopped_run_still_saves_counts(rig, queued):
    """Stop can take minutes (the step, the checkpoint). Continue pressed meanwhile is the answer to that stop; a stop
    after it is a new one."""
    for name in ("a", "b", "c")[not queued:]:
        rig.add(name)
    rig.go()
    rig.outside = "x"

    def ends(name, stopped_at, queued):
        folder = rig.end_run(name, "stopped", 0, start=queued)
        at = rig.queue.peek()["resumed"] + stopped_at
        os.utime(jobs.request_stop(folder), (at, at))
        rig.tick()

    rig.queue.pause("stop", name="a")
    rig.queue.resume()
    ends("a", -30.0, queued)
    assert rig.by() is None
    ends("b", 30.0, True)
    assert rig.by() == "stop"


def test_a_refused_resume_is_no_stop(rig):
    rig.add("b")
    rig.go()
    rig.outside = "x"
    folder = rig.end_run("by-hand", "stopped", 0, start=False, record=False)
    jobs._write_record(rig.st.jobs.record_path, {"pid": 2 ** 22 + 1, "job_dir": str(folder), "mode": "resume",
                                                 "started": time.time() + 5, "create_time": 1.0, "exit_code": 1})
    rig.tick()
    assert rig.by() is None


def test_a_stop_with_nothing_left_in_the_queue_pauses_nothing(rig):
    rig.runner.tick()
    rig.end_run("by-hand", "stopped", 0, start=False)
    rig.tick()
    assert rig.by() is None and not rig.queue.path.exists()  # someone who never used the queue


def test_a_pause_at_the_click_holds_though_the_status_says_done(rig):
    rig.modes("quick", a="slow_end")
    rig.add("a")
    rig.add("b")
    rig.go()
    rig.drive(lambda: rig.state_of("a") == "running")
    poll(lambda: (jobs.read_status(rig.root / "a") or {}).get("state") == "done")
    rig.queue.pause("stop", name="a")
    jobs.request_stop(rig.root / "a")
    (rig.app / "release").touch()
    rig.drive(lambda: rig.result("a") == "done")
    rig.quiet()
    assert rig.by() == "stop" and rig.starts() == ["a"]


def test_done_is_not_ended(rig):
    rig.modes("quick", a="slow_end")
    rig.add("a")
    rig.add("b")
    rig.go()
    rig.drive(lambda: rig.state_of("a") == "running")
    poll(lambda: (jobs.read_status(rig.root / "a") or {}).get("state") == "done")
    for _ in range(25):
        rig.tick(4.0)
    assert rig.starts() == ["a"] and rig.text() == "Waiting for the training run a to end."
    (rig.app / "release").touch()
    rig.drive(lambda: rig.result("b") == "done")


def test_a_start_that_is_refused(rig, monkeypatch):
    rig.add("a")
    rig.add("b")
    rig.go()
    real = rig.st.jobs.start

    def refuse(error):
        def start(*a, **k):
            raise error
        rig.st.jobs.start = start

    refuse(jobs.JobBusy("someone was faster"))
    rig.quiet()
    assert rig.state_of("a") == "waiting" and rig.by() is None
    refuse(NotADirectoryError(20, "Not a directory"))
    rig.drive(lambda: rig.by() == "error")
    assert rig.state_of("a") == "waiting"
    assert rig.queue.peek()["paused"]["text"].startswith("Paused: a could not be started: ")
    assert "Not a directory" in rig.queue.peek()["paused"]["text"]
    rig.queue.resume()
    refuse(jobs.JobTaken("taken"))
    rig.drive(lambda: rig.state_of("a") == "held")
    assert rig.entry("a")["held"] == {**rig.entry("a")["held"], "why": "name_taken",
                                      "text": "The folder a already holds a run."}
    rig.st.jobs.start = real
    rig.drive(lambda: rig.result("b") == "done")
    assert rig.starts() == ["b"]


def test_an_output_folder_that_cannot_be_made(rig):
    (rig.tmp / "file").write_text("x", encoding="utf-8")
    rig.queue.add(rig.raw("a"), "a", rig.tmp / "file", rig.app)
    rig.go()
    rig.drive(lambda: rig.by() == "error")
    assert rig.state_of("a") == "waiting" and rig.starts() == []


def test_settings_a_new_version_refuses(rig):
    rig.add("a")
    data = json.loads(rig.queue.path.read_text(encoding="utf-8"))
    data["entries"][0]["config"]["lora"]["rank"] = -1
    rig.queue.path.write_text(json.dumps(data), encoding="utf-8")
    rig.go()
    rig.drive(lambda: rig.state_of("a") == "held")
    held_ = rig.entry("a")["held"]
    assert held_["why"] == "config" and held_["text"].startswith("The settings are not accepted: ")


def test_a_folder_that_appeared_meanwhile(rig):
    rig.add("a")
    rig.go()
    (rig.root / "a").mkdir(parents=True)
    (rig.root / "a" / "config.yaml").write_text("mine", encoding="utf-8")
    held(rig, "a", "name_taken", "The folder a already holds a run.")
    assert (rig.root / "a" / "config.yaml").read_text(encoding="utf-8") == "mine"


def test_every_restart_pauses_also_with_a_run_going(rig):
    rig.modes("wait")
    rig.add("a")
    b = rig.add("b")
    rig.go()
    rig.drive(lambda: rig.state_of("a") == "running")
    rig.queue.start_anyway(b["id"])
    rig.queue.mark_go_on(rig.root / "a")
    rig.restart()
    rig.runner.tick()
    data = rig.queue.peek()
    assert data["paused"]["by"] == "restart" and data["go_on"] is None and not rig.entry("b")["anyway"]
    assert rig.state_of("a") == "running"  # followed on
    rig.queue.resume()
    jobs.request_stop(rig.root / "a")
    rig.drive(lambda: rig.result("a") == "stopped")
    assert rig.by() == "stop"
    rig.restart()
    rig.runner.tick()
    assert rig.by() == "stop"  # the first reason stays


def test_a_restart_with_an_empty_queue_or_only_a_run_going_does_not_pause(rig):
    rig.runner.tick()
    assert rig.by() is None
    rig.modes("wait")
    rig.add("a")
    rig.drive(lambda: rig.state_of("a") == "running")
    rig.restart()
    rig.runner.tick()
    assert rig.by() is None and rig.state_of("a") == "running"


def test_the_monitor_follows_the_queue_unless_the_user_looks_elsewhere(rig):
    for n in ("a", "b", "c"):
        rig.add(n)
    rig.go()
    rig.drive(lambda: rig.result("a") == "done")
    assert rig.st.monitor_job == str(rig.root / "a")
    rig.drive(lambda: rig.result("b") == "done")
    assert rig.st.monitor_job == str(rig.root / "b")
    rig.st.monitor_job = str(rig.root / "a")
    rig.drive(lambda: rig.result("c") == "done")
    assert rig.st.monitor_job == str(rig.root / "a")


def test_an_error_is_shown_and_the_queue_goes_on_after_it(rig, caplog):
    rig.add("a")
    rig.go()
    real = rig.runner.cards

    def broken():
        raise RuntimeError("odd")

    rig.runner.cards = broken
    rig.quiet()
    assert rig.text() == "The queue had a problem: odd"
    assert sum("odd" in r.message for r in caplog.records) == 1
    rig.runner.cards = real
    rig.drive(lambda: rig.result("a") == "done")


# ---------------------------------------------------------------------------------------------------- awake, the thread

@pytest.fixture
def awake(monkeypatch):
    """The state Windows would be in, and the threads that asked."""
    calls = []

    def api(flags):
        calls.append((bool(flags & keepawake.ES_SYSTEM_REQUIRED), threading.get_ident()))
        return 1

    monkeypatch.setattr(keepawake, "_load_api", lambda: api)
    monkeypatch.delenv(keepawake.ENV, raising=False)

    class Awake:
        def __bool__(self):
            return bool(calls) and calls[-1][0]
        threads = property(lambda self: {t for _, t in calls})

    return Awake()


def test_the_pc_stays_awake_between_two_runs(rig, awake):
    rig.add("a")
    rig.runner.tick()
    assert not awake  # paused
    rig.queue.resume()
    rig.cards = [card(0, free=1.0)]
    rig.tick()
    assert awake
    for _ in range(58):
        rig.tick(60)
    assert awake
    for _ in range(3):
        rig.tick(60)
    assert not awake  # an hour of waiting for room
    rig.outside = "run-x"
    rig.tick()
    rig.tick()
    assert awake  # a run that ends counts afresh
    rig.st.settings.keep_awake = "off"
    rig.tick()
    assert not awake
    rig.st.settings.keep_awake = "on"
    rig.tick()
    assert awake
    rig.queue.pause()
    rig.tick()
    assert not awake
    rig.queue.resume()
    rig.outside, rig.cards = None, [card(0)]
    rig.modes("wait")
    rig.drive(lambda: rig.state_of("a") == "running")
    rig.tick()
    assert awake  # until the trainer asks for itself
    rig.tick(120)
    assert not awake
    rig.runner.close()
    assert not awake


def test_the_thread_runs_the_queue_and_ends(rig, awake):
    rig.runner.interval, rig.runner.clock = 0.05, time.time
    rig.runner.start()
    rig.runner.start()
    poll(lambda: rig.runner.view["owner"])
    a = rig.add("a")
    rig.queue.start_anyway(a["id"])
    poll(lambda: rig.result("a") == "done")
    assert rig.starts() == ["a"]
    rig.cards = []
    rig.add("b")
    poll(lambda: rig.runner.view["room"] and rig.runner.busy_text() == "The run queue (1 run waiting)")
    thread = rig.runner._thread
    assert awake and awake.threads == {thread.ident} and thread.daemon
    rig.runner.close()
    poll(lambda: not thread.is_alive())
    assert not awake and awake.threads == {thread.ident}
    assert not rig.runner.view["owner"]
    rig.new_runner().tick()
    assert rig.runners[-1].view["owner"]  # the lock was given back


def test_closing_stops_a_start_that_is_being_prepared(rig):
    rig.add("a")
    rig.go()
    real = rig.runner._start

    def start(entry):
        rig.runner._closing.set()
        real(entry)

    rig.runner._start = start
    rig.quiet()
    assert rig.state_of("a") == "waiting" and rig.runner._closing.is_set()
