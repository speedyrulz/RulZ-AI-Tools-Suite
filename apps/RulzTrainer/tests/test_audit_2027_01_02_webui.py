"""The webui group of the audit of 2027-01-02: the run queue, the rented instance's own stop, what is unreadable read as
empty, messages about a paused queue, and a start that is refused or half done."""
import json
import re
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
from PIL import Image

pytest.importorskip("nicegui")
REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "scripts" / "vast"))

import rulz_fleet  # noqa: E402
import webui  # noqa: E402
from rulztrainer import hfzip, jobs_train, loratest, machine, notify, train_queue  # noqa: E402
from rulztrainer.config import TrainConfig  # noqa: E402


def entry_config(job, *paths, **cfg):
    return TrainConfig(job_name=job, datasets=[{"path": str(p)} for p in paths], **cfg).to_dict()


@pytest.fixture
def queue(tmp_path, monkeypatch):
    q = train_queue.TrainQueue(tmp_path / "output" / "_queue.json")
    q.path.parent.mkdir()
    monkeypatch.setattr(webui, "QUEUE", q)
    return q


def damage(path: Path) -> None:
    path.write_text(path.read_text(encoding="utf-8")[:-20], encoding="utf-8")


def lock_file(monkeypatch, path: Path) -> None:
    """Another program holds this file: every read of it is refused."""
    real = Path.read_text
    monkeypatch.setattr(train_queue.time, "sleep", lambda s: None)

    def read_text(self, *a, **k):
        if self == path:
            raise PermissionError(13, "held by another program")
        return real(self, *a, **k)

    monkeypatch.setattr(Path, "read_text", read_text)


# ---------------------------------------------------------------- the rented instance stops itself (WJ-1)

def failing_stop(tmp_path, answers):
    calls = []
    a = machine.AutoStop(tmp_path / "_autostop.json", grace=10, stop=lambda: (calls.append(1), answers.pop(0))[1])
    a.arm(running=True)
    a.tick(False, 0, now=0)
    return a, calls


def test_a_stop_that_failed_is_tried_again_until_it_works(tmp_path):
    a, calls = failing_stop(tmp_path, [(False, "timed out"), (False, "timed out"), (True, "sent")])
    assert a.tick(False, 0, now=11)[0] is False
    assert a.armed and a.seconds_left(11) == 60
    assert a.tick(False, 0, now=70) is None and calls == [1]  # not at every look
    assert a.tick(False, 0, now=71)[0] is False
    assert a.tick(False, 0, now=190) is None
    assert a.tick(False, 0, now=191) == (True, "sent")
    assert len(calls) == 3 and not a.armed and not machine.AutoStop(a.path).armed


def test_while_a_failed_stop_is_tried_again_the_file_stays_off(tmp_path, monkeypatch):
    """A stop whose answer was lost may have worked: the instance must not stop again right after its next start."""
    a, _ = failing_stop(tmp_path, [(False, "timed out")])
    a.tick(False, 0, now=11)
    monkeypatch.setattr(machine, "booted", lambda: 1.0)  # its next start
    assert a.armed and not machine.AutoStop(a.path).armed


def test_switching_off_or_a_new_run_ends_the_tries(tmp_path):
    a, calls = failing_stop(tmp_path, [(False, "timed out"), (False, "timed out")])
    a.tick(False, 0, now=11)
    a.tick(True, 0, now=20)  # a run was started by hand: after it the whole grace time, and armed on disk again
    assert machine.AutoStop(a.path).armed
    a.tick(False, 0, now=30)
    assert a.seconds_left(30) == 10
    assert a.tick(False, 0, now=40)[0] is False
    a.disarm("switched off by Kill")
    assert a.tick(False, 0, now=9999) is None and len(calls) == 2 and not a.armed


def test_switching_off_while_the_stop_is_sent_is_kept(tmp_path):
    a = machine.AutoStop(tmp_path / "_autostop.json", grace=0, stop=lambda: (a.disarm(), (False, "timed out"))[1])
    a.arm(running=True)
    a.tick(False, 0, now=0)
    a.tick(False, 0, now=1)
    assert not a.armed


def test_a_failed_stop_is_told_once(tmp_path, monkeypatch):
    a, _ = failing_stop(tmp_path, [(False, "Could not stop instance 7: timed out")] * 3)
    a.grace, a.state["idle_since"] = 0, 1.0
    sent = []
    monkeypatch.setattr(webui, "AUTOSTOP", a)
    monkeypatch.setattr(webui, "_running", lambda: False)
    monkeypatch.setattr(webui, "_queue_waiting", lambda: 0)
    monkeypatch.setattr(webui, "lt_live_test", lambda: None)
    monkeypatch.setattr(webui.scoreruns, "holder", lambda root: None)
    monkeypatch.setattr(webui, "notify_post", lambda e, **k: sent.append(e))
    assert webui.autostop_tick()[0] is False
    a.retry_at = 0.0
    assert webui.autostop_tick()[0] is False
    assert [e["kind"] for e in sent] == ["autostop_failed"]
    title, text = notify.message(sent[0])
    assert "instance 7: timed out" in text and "billing" in text
    assert "autostop_failed" in notify.DEFAULT_EVENTS


# ---------------------------------------------------------------- the queue pauses itself (WJ-2)

@pytest.fixture
def ticking(tmp_path, monkeypatch, queue):
    sent = []
    monkeypatch.setattr(webui, "notify_post", lambda e, **k: sent.append(e))
    monkeypatch.setattr(webui, "reattach_job", lambda: None)
    monkeypatch.setattr(webui, "_running", lambda: False)
    monkeypatch.setattr(webui, "lt_live_test", lambda *a, **k: None)
    monkeypatch.setattr(webui, "sf_holder_text", lambda *a, **k: None)
    monkeypatch.setattr(webui, "auto_tests_waiting", lambda: [])
    monkeypatch.setattr(webui, "slow_notify", lambda: None)
    monkeypatch.setitem(webui._queue_empty, "was", None)
    monkeypatch.setattr(webui.JOB, "watched", {"pid": None, "job_dir": None})
    return sent


def test_a_queued_run_that_cannot_start_is_told_once(ticking, queue, monkeypatch):
    monkeypatch.setattr(webui, "start_training", lambda cfg, defer=False: "Not started: transformer_file not found: "
                                                                          "'/home/me/secret/model.safetensors'")
    queue.add(entry_config("second"))
    queue.add(entry_config("third"))
    for _ in range(5):
        webui.queue_tick()
    assert [e["kind"] for e in ticking] == ["queue_paused"]
    title, text = notify.message(ticking[0])
    assert title == "Queue paused" and "second" in text and "transformer_file not found" in text
    assert "2 runs" in text and "/home/me" not in text


def test_a_paused_queue_is_a_choice_of_a_channel():
    assert notify.LOCAL_KINDS["queue_paused"] == "The queue paused: a run could not start"
    assert "queue_paused" in notify.DEFAULT_EVENTS


# ---------------------------------------------------------------- a started run leaves the queue (WJ-5)

def full_disk_once(monkeypatch, q):
    real, left = q._write, [1]

    def write(data):
        if left:
            left.pop()
            raise OSError(28, "No space left on device")
        real(data)

    monkeypatch.setattr(q, "_write", write)


def test_a_started_run_is_not_started_again_when_the_queue_file_could_not_be_written(queue, monkeypatch):
    queue.add({"job_name": "r"})
    queue.add({"job_name": "s"})
    full_disk_once(monkeypatch, queue)
    started = []

    def start(config):
        started.append(config["job_name"])
        return True, "Started"

    with pytest.raises(OSError):
        queue.advance(False, start)
    assert [e["job"] for e in queue.snapshot()["waiting"]] == ["s"]
    assert queue.advance(True, start) is None  # the run goes: the file is put right meanwhile
    fresh = train_queue.TrainQueue(queue.path).snapshot()
    assert [e["job"] for e in fresh["waiting"]] == ["s"] and fresh["recent"][0]["job"] == "r"
    queue.advance(False, start)
    assert started == ["r", "s"]
    assert [e["job"] for e in queue.snapshot()["recent"]] == ["s", "r"]


# ---------------------------------------------------------------- a damaged or held queue file (silent-9)

def test_the_queue_says_when_its_file_is_held(queue, monkeypatch):
    queue.add(entry_config("w"))
    assert queue.problem() == ""
    lock_file(monkeypatch, queue.path)
    assert "_queue.json" in queue.problem() and "cannot be read" in queue.problem()


def test_the_queue_says_where_a_damaged_file_went_until_it_is_put_away(queue):
    queue.add(entry_config("w"))
    damage(queue.path)
    assert "damaged" in queue.problem()  # (a run goes: no tick has moved it aside yet)
    queue.advance(False, lambda c: (True, "Started"))
    kept = queue.moved_aside
    assert kept.name in queue.problem()
    assert kept.name in train_queue.TrainQueue(queue.path).problem()  # a restarted WebUI, or moved by another program
    kept.unlink()
    assert queue.problem() == ""


def test_the_monitor_shows_the_queues_problem():
    src = Path(webui.__file__).read_text(encoding="utf-8")
    body = src[src.index("def queue_draw("):src.index("def autostop_draw(")]
    assert "QUEUE.problem()" in body


# ---------------------------------------------------------------- deletes ask a queue they can read (silent-1, silent-2)

@pytest.fixture
def dataset(tmp_path, monkeypatch, queue):
    root = tmp_path / "datasets"
    ds = root / "alice"
    ds.mkdir(parents=True)
    (ds / "a.png").write_bytes(b"x")
    fleet = rulz_fleet.Fleet(tmp_path / "fleet")
    monkeypatch.setattr(webui, "fleet", lambda: fleet)
    monkeypatch.setattr(webui, "vastui", SimpleNamespace(SERVICES=SimpleNamespace(manager=None)))
    monkeypatch.setattr(webui, "_running_run_paths", lambda: None)
    monkeypatch.setattr(webui, "hf_fetching", lambda root=None: set())
    monkeypatch.setattr(hfzip, "PASSWORDS", tmp_path / "home" / "zip_passwords.json")
    return SimpleNamespace(root=root, path=ds, fleet=fleet)


@pytest.mark.parametrize("how", ["damaged", "held"])
def test_a_dataset_is_kept_while_the_run_queue_cannot_be_read(dataset, queue, monkeypatch, how):
    assert webui.dataset_delete_refusal(dataset.path, dataset.root) is None
    queue.add(entry_config("w", dataset.path))
    damage(queue.path) if how == "damaged" else lock_file(monkeypatch, queue.path)
    assert "queue cannot be read" in webui.dataset_delete_refusal(dataset.path, dataset.root)


@pytest.mark.parametrize("how", ["damaged", "held"])
def test_names_in_use_are_refused_to_a_caller_that_moves_files(queue, monkeypatch, how):
    queue.add(entry_config("w"))
    monkeypatch.setattr(webui, "_running", lambda: False)
    assert webui.busy_job_names(strict=True) == {"w"}
    damage(queue.path) if how == "damaged" else lock_file(monkeypatch, queue.path)
    assert webui.busy_job_names() == set()  # (a free name to suggest: nothing is deleted on it)
    with pytest.raises(ValueError, match="queue cannot be read"):
        webui.busy_job_names(strict=True)


def test_trim_checkpoints_asks_strictly():
    src = Path(webui.__file__).read_text(encoding="utf-8")
    calls = re.findall(r"trim\.trim_checkpoints,.*", src)
    assert len(calls) == 2 and not any("busy_job_names()" in c for c in calls)


def test_a_dataset_is_kept_while_the_fleets_state_cannot_be_read(dataset):
    with dataset.fleet.edit() as st:
        st["queue"]["waiting"].append({"id": "1", "job": "fleet_run", "push": [str(dataset.path)]})
    assert "fleet_run" in webui.dataset_delete_refusal(dataset.path, dataset.root)
    for p in (dataset.fleet.state_file, dataset.fleet.bak_file):
        p.write_text('{"queue": {"wai', encoding="utf-8")
    assert "cannot be read" in webui.dataset_delete_refusal(dataset.path, dataset.root)
    with pytest.raises(ValueError):
        webui.delete_dataset(dataset.path, dataset.root)
    assert dataset.path.is_dir()


def test_a_dataset_is_kept_while_the_sends_cannot_be_read(dataset, monkeypatch):
    def broken():
        raise RuntimeError("sends.json cannot be read")

    webui.vastui.SERVICES.manager = SimpleNamespace(_all=broken)
    assert "sends.json cannot be read" in webui.dataset_delete_refusal(dataset.path, dataset.root)


# ---------------------------------------------------------------- a damaged list of zip datasets (silent-14)

def test_a_dataset_is_kept_while_the_list_of_zip_datasets_cannot_be_read(dataset):
    f = dataset.root / hfzip.SOURCES_FILE
    f.write_text(json.dumps({"version": 1, "sources": {"alice": {"repo_type": "dataset", "repo_id": "o/r",
                                                                 "path": "z.zip"}}}), encoding="utf-8")
    assert "use Forget" in webui.dataset_delete_refusal(dataset.path, dataset.root)
    damage(f)
    why = webui.dataset_delete_refusal(dataset.path, dataset.root)
    assert hfzip.SOURCES_FILE in why and "cannot be read" in why


# ---------------------------------------------------------------- the PC stays on when vast.ai work is unknown (silent-11)

def test_the_after_queue_action_waits_while_the_fleet_cannot_be_read(dataset, monkeypatch):
    monkeypatch.setattr(webui, "_running", lambda: False)
    monkeypatch.setattr(webui, "lt_live_test", lambda *a: None)
    monkeypatch.setattr(webui.scoreruns, "holder", lambda root: None)
    monkeypatch.setattr(webui, "auto_tests_waiting", lambda: [])
    monkeypatch.setattr(webui, "_RENDER_HELPERS", None)
    assert webui.after_queue_blockers() == []
    with dataset.fleet.edit() as st:
        st["queue"]["paused"] = False
    for p in (dataset.fleet.state_file, dataset.fleet.bak_file):
        p.write_text('{"queue": {"wai', encoding="utf-8")
    assert webui.after_queue_blockers() == ["the work on vast.ai cannot be read"]
    webui.fleet = lambda: (_ for _ in ()).throw(RuntimeError("no Fleet"))  # (monkeypatch puts it back)
    assert webui.after_queue_blockers() == []


def test_the_after_queue_action_waits_while_the_sends_cannot_be_read(dataset, monkeypatch):
    def broken(active=False):
        raise RuntimeError("sends.json cannot be read")

    webui.vastui.SERVICES.manager = SimpleNamespace(sends=broken)
    assert "the work on vast.ai cannot be read" in webui.after_queue_blockers()


# ---------------------------------------------------------------- starting a run (WJ-3, WJ-4)

@pytest.fixture
def starting(tmp_path, monkeypatch, queue):
    procs = []

    class Proc:
        def __init__(self, cmd, **k):
            self.pid, self.code = 4242, None
            procs.append(self)

        def poll(self):
            return self.code

    monkeypatch.setattr(webui, "subprocess", SimpleNamespace(**{k: getattr(subprocess, k) for k in dir(subprocess)
                                                               if not k.startswith("__")} | {"Popen": Proc}))
    monkeypatch.setattr(webui, "start_refusal", lambda *a, **k: None)
    monkeypatch.setattr(webui, "gpu_busy_warnings", lambda *a, **k: [])
    monkeypatch.setattr(webui, "_record_job", lambda *a: None)
    for name, value in (("proc", None), ("adopted", None), ("job_dir", None), ("killed_pids", set())):
        monkeypatch.setattr(webui.JOB, name, value)
    return procs


def test_a_new_run_with_a_killed_runs_pid_was_not_killed(tmp_path, starting):
    webui.JOB.killed_pids.add(4242)
    done = webui._start_run_checked(TrainConfig(job_name="two", output_dir=str(tmp_path / "out")), queued=True)
    assert done["ok"] and webui.JOB.proc.pid == 4242
    assert 4242 not in webui.JOB.killed_pids


@pytest.mark.parametrize("held", ["train.log", "console.log", "status.json"])
def test_a_refused_resume_leaves_the_folder_as_it_was(tmp_path, monkeypatch, starting, held):
    d = tmp_path / "out" / "res"
    (d / "state_000100").mkdir(parents=True)
    TrainConfig(job_name="res", output_dir=str(tmp_path / "out"), steps=1000).save(d / "config.yaml")
    for name in ("train.log", "console.log", "status.json", webui.oom_recovery.LEDGER):
        (d / name).write_text("{}", encoding="utf-8")
    before = {p.name: p.read_bytes() for p in d.iterdir() if p.is_file()}
    real = Path.rename

    def rename(self, target):
        if self.name == held:
            raise PermissionError(13, "held")
        return real(self, target)

    monkeypatch.setattr(Path, "rename", rename)
    cfg = TrainConfig(job_name="res", output_dir=str(tmp_path / "out"), steps=5000, resume_state=str(d / "state_000100"))
    done = webui._start_run_checked(cfg, queued=True)
    assert not done["ok"] and held in done["message"] and not starting
    assert {p.name: p.read_bytes() for p in d.iterdir() if p.is_file()} == before


@pytest.mark.parametrize("keep", [webui.keep_earlier_logs, jobs_train.keep_earlier_logs])
def test_keep_earlier_logs_undoes_its_renames(tmp_path, monkeypatch, keep):
    for name in ("train.log", "console.log"):
        (tmp_path / name).write_text(name, encoding="utf-8")
    real = Path.rename
    monkeypatch.setattr(Path, "rename", lambda self, t: (_ for _ in ()).throw(PermissionError(13, "held"))
                        if self.name == "console.log" else real(self, t))
    assert "console.log could not be kept" in keep(tmp_path)
    assert sorted(p.name for p in tmp_path.iterdir()) == ["console.log", "train.log"]


# ---------------------------------------------------------------- the intruder tool's start (WJ-6)

def test_an_intruder_run_whose_pid_cannot_be_written_does_not_keep_running(tmp_path, monkeypatch):
    (tmp_path / "run.json").write_text("{}", encoding="utf-8")
    procs, real = [], subprocess.Popen

    def popen(*a, **k):
        procs.append(real(*a, **k))
        return procs[-1]

    def held(*a, **k):
        raise PermissionError(13, "run.json held")

    monkeypatch.setattr(subprocess, "Popen", popen)
    monkeypatch.setattr(loratest, "write_json", held)
    try:
        with pytest.raises(OSError):
            webui.it_launch(tmp_path, [sys.executable, "-S", "-c", "import time; time.sleep(60)"])
        assert procs[0].poll() is not None
    finally:
        procs[0].kill()


# ---------------------------------------------------------------- captions with nothing in them (silent-13)

def caption_warnings(ds, **cfg):
    return [w for w in webui.start_warnings(TrainConfig(job_name="n", datasets=[{"path": str(ds)}], **cfg))
            if "have no caption" in w or "cannot be read" in w]


@pytest.fixture
def captioned(tmp_path):
    for n, text in (("a", ""), ("b", " \n"), ("c", "a red hat")):
        Image.new("RGB", (64, 64)).save(tmp_path / f"{n}.png")
        (tmp_path / f"{n}.txt").write_text(text, encoding="utf-8")
    return tmp_path


def test_a_blank_caption_file_is_no_caption(captioned):
    assert caption_warnings(captioned) == ["2 of 3 images have no caption: they train on an empty prompt."]
    assert caption_warnings(captioned, trigger_word="ohwx") == [
        "2 of 3 images have no caption: they train on the trigger word alone."]


def test_a_caption_file_that_cannot_be_read_is_told(captioned, monkeypatch):
    real = webui.read_caption_text

    def read(path):
        if Path(path).name == "c.txt":
            raise PermissionError(13, "held")
        return real(path)

    monkeypatch.setattr(webui, "read_caption_text", read)
    (captioned / "a.txt").unlink()
    (captioned / "b.txt").unlink()
    told = caption_warnings(captioned, trigger_word="ohwx")
    assert any("1 of 3 caption files cannot be read" in w and "c.txt" in w for w in told)


# ---------------------------------------------------------------- what a run says of itself (silent-3, training_notice)

def test_the_monitors_warnings_of_a_run():
    assert webui.run_notices({}) == {"side": "", "training": ""}
    got = webui.run_notices({"side_job_error": "The save at step 500: OSError: [Errno 28] No space left on device",
                             "training_notice": "background_loss_weight has no effect."})
    assert "The save at step 500" in got["side"] and "train.log" in got["side"]
    assert got["training"] == "background_loss_weight has no effect."
