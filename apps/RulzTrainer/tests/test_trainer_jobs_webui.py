"""The WebUI and the workflow's training (rulztrainer/jobs_train.py, jobs_common.py): an open WebUI picks up a run the
job command started (reattach_job, through .webui_job.json), leaves a workflow's run alone when it runs out of memory
(recover_after_oom), and the job command's copies of WebUI and loratest functions (the command cannot import either)
answer as the originals do."""
import json
import shutil
import subprocess
import sys
import time
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
psutil = pytest.importorskip("psutil")

import webui  # noqa: E402
from rulztrainer import jobs_common as jc  # noqa: E402
from rulztrainer import jobs_train as jt  # noqa: E402
from rulztrainer import loratest  # noqa: E402
from rulztrainer import rulz_job as rj  # noqa: E402

needs_windows = pytest.mark.skipif(sys.platform != "win32", reason="the job command runs on Windows only")


def sleeper():
    return subprocess.Popen([sys.executable, "-c", "import time; time.sleep(30)"])


@needs_windows
def test_an_open_webui_picks_up_the_run_the_command_started(tmp_path, monkeypatch):
    monkeypatch.setattr(jc, "ROOT", tmp_path)
    monkeypatch.setattr(webui, "JOB_FILE", tmp_path / ".webui_job.json")
    monkeypatch.setattr(webui, "_proc", None)
    monkeypatch.setattr(webui, "_adopted", None)
    run = tmp_path / "output" / "mira_v1"
    run.mkdir(parents=True)
    p = sleeper()
    try:
        jc.record_run(rj.program(p.pid), run)
        assert jc.webui_run()["pid"] == p.pid
        assert webui.reattach_job() is True and webui._adopted.pid == p.pid and webui._running()
    finally:
        p.kill()
        p.wait()
    assert jc.webui_run() is None  # gone: no reason to wait any more


def test_a_record_of_another_program_is_no_run(tmp_path, monkeypatch):
    monkeypatch.setattr(jc, "ROOT", tmp_path)
    p = sleeper()
    try:
        created = psutil.Process(p.pid).create_time()
        for data in ({"pid": p.pid, "create_time": created - 30, "job_dir": "x"}, {"pid": p.pid, "create_time": None},
                     {"pid": "x"}, []):
            (tmp_path / ".webui_job.json").write_text(json.dumps(data), encoding="utf-8")
            assert jc.webui_run() is None, data
        (tmp_path / ".webui_job.json").write_text(json.dumps({"pid": p.pid, "create_time": created}), encoding="utf-8")
        assert jc.webui_run() is not None
    finally:
        p.kill()
        p.wait()


@pytest.fixture
def ui(tmp_path, monkeypatch):
    from rulztrainer.train_queue import TrainQueue

    monkeypatch.setattr(webui, "JOB_FILE", tmp_path / "job.json")
    monkeypatch.setattr(webui, "QUEUE", TrainQueue(tmp_path / "queue.json"))
    monkeypatch.setattr(webui, "_watched", {})
    monkeypatch.setattr(webui, "_killed_pids", set())
    monkeypatch.setattr(webui, "_adopted", None)
    started = []
    monkeypatch.setattr(webui, "_start_training", lambda cfg, recovery_note=None: started.append(cfg) or "started")
    return started


def test_out_of_memory_in_a_workflow_run_is_left_to_the_workflow(ui, tmp_path):
    from rulztrainer import oom_recovery
    from rulztrainer.config import TrainConfig

    cfg = TrainConfig(job_name="flow", output_dir=str(tmp_path / "out"), dataset_dir=str(tmp_path))
    job = cfg.job_dir()
    job.mkdir(parents=True)
    cfg.save(job / "config.yaml")
    state = job / "state_000250"
    state.mkdir()
    (state / "train_state.pt").write_bytes(b"x")
    (state / "lora.safetensors").write_bytes(b"x")
    error = "torch.OutOfMemoryError: CUDA out of memory. Tried to allocate 2.00 GiB"
    (job / "status.json").write_text(json.dumps({"stage": "error", "error": error, "done": True, "step": 300,
                                                 "states": [str(state)]}), encoding="utf-8")
    (job / "console.log").write_text(error + "\n", encoding="utf-8")
    (job / "train.log").write_text("", encoding="utf-8")
    (job / jt.KEY_FILE).write_text("rulz-flow-0123456789abcdef", encoding="utf-8")
    note = webui.recover_after_oom(job, returncode=1)
    assert ui == [] and oom_recovery.read_tries(job) == []
    assert "left alone because a workflow runs it" in note
    assert "A workflow runs it, so it is not retried here" in (job / "train.log").read_text(encoding="utf-8")
    assert "started again" not in note and "carried on from" not in note  # (the queue reads those as a restart)
    (job / jt.KEY_FILE).unlink()
    assert webui.recover_after_oom(job, returncode=1) is not None and len(ui) == 1  # the user's own run: as before


def test_keep_earlier_logs_is_the_webuis(tmp_path):
    for name in ("a", "b"):
        d = tmp_path / name
        d.mkdir()
        for f in ("train.log", "console.log", "status.json", "train_segment1.log"):
            (d / f).write_text(f, encoding="utf-8")
    assert webui.keep_earlier_logs(tmp_path / "a") == jt.keep_earlier_logs(tmp_path / "b") is None
    assert sorted(p.name for p in (tmp_path / "a").iterdir()) == sorted(p.name for p in (tmp_path / "b").iterdir())


def test_the_lora_test_states_are_loratests(tmp_path):
    p = sleeper()
    try:
        created = psutil.Process(p.pid).create_time()
        cases = [({"state": "done"}, None), ({"state": "queued", "pid": None}, 5), ({"state": "queued", "pid": None}, 500),
                 ({"state": "queued", "pid": None}, None), ({"state": "rendering", "pid": p.pid}, 1),
                 ({"state": "rendering", "pid": p.pid, "pid_created": created - 20}, 1),
                 ({"state": "scoring", "pid": p.pid, "pid_created": created}, 1), ({"state": "loading", "pid": 4_000_000}, 1),
                 ({}, None), ({"state": "stopped", "pid": p.pid}, 1)]
        for status, age in cases:
            assert jc.state_of_test(status, age) == loratest.effective_state(status, age), status
        assert jc.FINAL_STATES == loratest.FINAL_STATES and jc.QUEUED_START_GAP == loratest.QUEUED_START_GAP
        for states in (["done", "failed"], ["done", "rendering"], ["queued"], []):
            root = tmp_path / "-".join(states or ["none"])
            root.mkdir()
            for n, state in enumerate(states):
                d = root / f"t20261220-10000{n}-abcd"
                d.mkdir()
                (d / "status.json").write_text(json.dumps({"state": state, "pid": p.pid if state != "queued" else None}),
                                               encoding="utf-8")
            assert jc.live_test(root) == webui.lt_live_test(root), states
        assert jc.live_test(tmp_path / "done-rendering") == "t20261220-100001-abcd"
    finally:
        p.kill()
        p.wait()


def test_the_cards_a_config_holds_are_the_webuis():
    from rulztrainer.config import TrainConfig

    for over in ({}, {"multi_gpu": "data_parallel"}, {"probe_async": True}, {"probe_async": True, "probe_device": "cuda:2"},
                 {"text_encoder_device": "cuda:1"}, {"multi_gpu": "model_split", "split_plan": "cuda:0=0-25;cuda:1=26-41"},
                 {"device": "cuda:1", "body_device": "cuda:1"}):
        d = {**TrainConfig().to_dict(), **over}
        mine = jt.cards_named(d) | ({jt._cuda(d["body_device"])} if jt._cuda(d["body_device"]).startswith("cuda") else set())
        assert mine == set(webui.lt_job_gpus(d)), over


def test_the_command_waits_no_longer_than_it_must(tmp_path, monkeypatch):
    """Waiting: the user's runs in an unpaused queue are a reason to wait until nothing has run or started for QUIET
    seconds; then they are not."""
    monkeypatch.setattr(jc, "ROOT", tmp_path)
    monkeypatch.setattr(jc, "QUIET", 0.5)
    (tmp_path / "output").mkdir()
    (tmp_path / "output" / "_queue.json").write_text(json.dumps({"waiting": [{"id": "q1", "job": "a"}]}), encoding="utf-8")
    w = jc.Waiting(jc.queue())
    assert "queue" in w.reason()
    time.sleep(0.6)
    assert w.reason() is None
    shutil.rmtree(tmp_path / "output")


def test_a_record_or_status_that_cannot_be_read_counts_as_running(tmp_path, monkeypatch):
    """Only a missing file means none. One that is there and cannot be read counts as a run or test that goes on: a
    locked one whatever its age (.webui_job.json is written once, when the run starts), a torn one while it is fresh;
    one left torn long ago is none, as the WebUI has it."""
    import os

    monkeypatch.setattr(jc, "ROOT", tmp_path)
    assert jc.look_json(tmp_path / "missing.json") is None and jc.webui_run() is None
    jc.job_file().write_text('{"pid": 12', encoding="utf-8")  # (torn)
    assert jc.webui_run() == {"unreadable": True}
    old = time.time() - 3600
    os.utime(jc.job_file(), (old, old))
    assert jc.webui_run() is None
    test = jc.tests_root() / "t20261220-1"
    test.mkdir(parents=True)
    (test / "status.json").write_text('{"state": "rend', encoding="utf-8")
    assert jc.live_test() == "t20261220-1"
    assert jc.live_test(mine="t20261220-1") is None
    os.utime(test / "status.json", (old, old))
    assert jc.live_test() is None
    if sys.platform == "win32":  # a file locked by its writer: an OSError other than "not found"
        import msvcrt

        (test / "status.json").write_text(json.dumps({"state": "done"}), encoding="utf-8")
        jc.job_file().write_text(json.dumps({"pid": 4_000_000, "create_time": 1.0, "job_dir": "x"}), encoding="utf-8")
        for path in (test / "status.json", jc.job_file()):
            os.utime(path, (old, old))
        with open(test / "status.json", "r+b") as f, open(jc.job_file(), "r+b") as g:
            msvcrt.locking(f.fileno(), msvcrt.LK_NBLCK, 1)
            msvcrt.locking(g.fileno(), msvcrt.LK_NBLCK, 1)
            try:
                assert jc.look_json(test / "status.json", tries=2) is jc.UNREADABLE
                assert jc.live_test() == "t20261220-1"  # (an hour old, and locked: not known to have ended)
                assert jc.webui_run() == {"unreadable": True}
            finally:
                f.seek(0)
                msvcrt.locking(f.fileno(), msvcrt.LK_UNLCK, 1)
                g.seek(0)
                msvcrt.locking(g.fileno(), msvcrt.LK_UNLCK, 1)
        assert jc.live_test() is None and jc.webui_run() is None


class _Job:
    """What take_card uses of rulz_job's Job."""

    def __init__(self):
        self.waits, self.notes = [], []

    def wait(self, seconds):
        self.waits.append(seconds)

    def check_stop(self):
        pass

    def note(self, message, level):
        self.notes.append((level, message))


def test_a_start_needs_two_clear_looks_a_second_apart(tmp_path, monkeypatch):
    monkeypatch.setattr(jc, "ROOT", tmp_path)
    (tmp_path / "output").mkdir()
    looks = iter([None, "Waiting for the training run that goes in the Trainer to end.", None, None])
    seen = []

    def reason(self):
        seen.append("look")
        return next(looks)

    monkeypatch.setattr(jc.Waiting, "reason", reason)
    job = _Job()
    assert jc.take_card(job, lambda q: seen.append("start") or "started") == "started"
    assert seen == ["look"] * 4 + ["start"]
    assert job.waits == [jc.CLEAR, jc.LOOK, jc.CLEAR], job.waits
    assert job.notes == [("waiting", "Waiting for the training run that goes in the Trainer to end.")]


@needs_windows
def test_a_run_found_running_is_recorded_under_the_queue_lock(tmp_path, monkeypatch):
    monkeypatch.setattr(jc, "ROOT", tmp_path)
    (tmp_path / "output").mkdir()
    q = jc.queue()
    monkeypatch.setattr(jc, "queue", lambda: q)
    held = []
    monkeypatch.setattr(jc, "webui_run", lambda: held.append(("look", q.lock.depth)))
    monkeypatch.setattr(jc, "record_run", lambda p, run_dir: held.append(("record", q.lock.depth)))

    class Long:
        def started(self, *p):
            pass

    class Job:
        long = Long()
        settings = {}

    jt.Train(Job()).adopt(tmp_path / "output" / "mira_v1", [object()])
    assert held == [("look", 1), ("record", 1)] and q.lock.depth == 0


def test_the_check_says_no_exception_text():
    from rulztrainer import jobs_data

    for note, said in (
        ("The face check was skipped: the face model could not be loaded (gaierror: [Errno 11001] getaddrinfo "
         "failed (host))", "The face check was skipped: the face model could not be loaded."),
        ("The pose model could not be loaded, so framing is judged from the faces alone (FileNotFoundError: [Errno 2] "
         "No such file or directory: 'models\\\\pose (copy).onnx').",
         "The pose model could not be loaded, so framing is judged from the faces alone."),
        ("The near-identical photo check was skipped: the copy detector could not be loaded (RuntimeError: one\ntwo "
         "(three)).", "The near-identical photo check was skipped: the copy detector could not be loaded."),
        ("A sentence without an exception.", "A sentence without an exception."),
        ("Something odd (half", "A part of the check could not run; the log says why."),
    ):
        assert jobs_data.plain(note) == said, note


def test_a_value_that_is_no_config_gives_a_fixed_sentence(tmp_path, capsys):
    with pytest.raises(rj.JobError) as e:
        jt.build({"config": {"value": {"no_such_setting": 1}}, "trigger": "mira"}, str(tmp_path), "mira_v1")
    assert e.value.code == "bad-request"
    assert e.value.message == "The training settings are not a config of this Trainer; the log says which setting."
    assert "no_such_setting" in capsys.readouterr().err


def test_the_stop_line_is_the_trainers():
    """jobs_train.stop_seen reads the line the trainer writes when it ends for a STOP; the pretend trainer writes it
    itself, so this ties the two to trainer.py."""
    source = (Path(__file__).resolve().parents[1] / "rulztrainer" / "trainer.py").read_text(encoding="utf-8")
    assert 'log.info("Stop requested at step %d", step)' in source
    fake = (Path(__file__).resolve().parent / "trainer_jobs" / "fake_app" / "rulztrainer" / "train.py").read_text(
        encoding="utf-8")
    assert 'trainlog(f"Stop requested at step {step}")' in fake


def test_only_numbered_states_are_states(tmp_path):
    for name in ("state_000002", "state_000010", "state_000010_copy", "state_old", "state_99x"):
        (tmp_path / name).mkdir()
        (tmp_path / name / "train_state.pt").write_bytes(b"x")
        (tmp_path / name / "lora.safetensors").write_bytes(b"x")
    assert jt.newest_state(tmp_path).name == "state_000010"
    (tmp_path / "train.log").write_text("Stop requested at step 4\nmore\nStop requested at step 9\n", encoding="utf-8")
    assert jt.stop_seen(tmp_path) == 9
    (tmp_path / "train.log").write_text("stopping at step 3\n", encoding="utf-8")
    assert jt.stop_seen(tmp_path) is None


def _held_queue(tmp_path, monkeypatch, times):
    from rulztrainer import train_queue

    monkeypatch.setattr(jc, "ROOT", tmp_path)
    (tmp_path / "output").mkdir()
    for name in ("webui_run", "live_test"):
        monkeypatch.setattr(jc, name, lambda **k: None)
    monkeypatch.setattr(jc, "scoring", lambda: False)
    left, real = [times], train_queue.read_object

    def read(path):
        if left[0] > 0:
            left[0] -= 1
            raise PermissionError(13, "held", str(path))
        return real(path)

    monkeypatch.setattr(train_queue, "read_object", read)
    return _Job()


def test_a_queue_file_that_is_held_for_a_moment_does_not_end_the_wait(tmp_path, monkeypatch):
    job = _held_queue(tmp_path, monkeypatch, 3)
    assert jc.take_card(job, lambda q: "started") == "started"
    assert job.waits == [jc.LOOK] * 3 + [jc.CLEAR]  # (a look that saw nothing is no clear look)


def test_a_queue_file_that_stays_held_ends_the_step_so_that_it_can_be_tried_again(tmp_path, monkeypatch):
    job = _held_queue(tmp_path, monkeypatch, 10 ** 6)
    with pytest.raises(jc.rj.JobError, match="cannot be read") as e:
        jc.take_card(job, lambda q: "started")
    assert e.value.retry and len(job.waits) == jc.LOCK_TRIES - 1


def test_the_wait_leaves_a_damaged_queue_file_where_it_is(tmp_path, monkeypatch):
    job = _held_queue(tmp_path, monkeypatch, 0)
    (tmp_path / "output" / "_queue.json").write_text("{broken", encoding="utf-8")
    assert jc.take_card(job, lambda q: "started") == "started"
    assert (tmp_path / "output" / "_queue.json").read_text(encoding="utf-8") == "{broken"
