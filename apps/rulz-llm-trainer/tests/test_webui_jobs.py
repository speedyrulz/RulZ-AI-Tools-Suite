"""The WebUI's job manager: start, stop, resume, the record that survives a restart, one GPU job at a time."""
import json
import os
import sys
import threading
import time
from pathlib import Path

import pytest

from rulzllm.webui import jobs

FAKE = str(Path(__file__).with_name("webui_fake_trainer.py"))


def train_cmd(mode):
    return lambda cfg, job_dir, resume=False: [sys.executable, FAKE, str(job_dir), mode, "resume" if resume else "start"]


def tool_cmd(mode):
    return lambda cfg, work_dir, **kw: [sys.executable, FAKE, str(work_dir), mode]


def manager(folder, mode):
    return jobs.JobManager(folder=folder, command=train_cmd(mode), cwd=folder)


def wait_for(fn, seconds=20.0):
    end = time.time() + seconds
    while time.time() < end:
        if fn():
            return True
        time.sleep(0.05)
    return False


def test_start_runs_the_trainer_and_writes_config_and_record(tmp_path):
    m = manager(tmp_path, "quick")
    job_dir = tmp_path / "out" / "run1"
    rec = m.start(job_dir, "name: x\r\nmodel: {}\r\n")
    assert wait_for(lambda: not m.is_running())
    assert (job_dir / "config.yaml").read_bytes() == b"name: x\nmodel: {}\n"
    assert jobs.read_status(job_dir)["state"] == "done"
    saved = json.loads((tmp_path / jobs.JOB_FILE).read_text())
    assert saved["job_dir"] == str(job_dir) == rec["job_dir"]
    assert m.current_job_dir() == job_dir
    assert (job_dir / "console.log").exists()  # the process console; train.log is the trainer's own file
    assert wait_for(lambda: (m.record() or {}).get("exit_code") == 0)  # the watcher noted the exit code
    assert m.last_exit() == {"job_dir": str(job_dir), "exit_code": 0, "mode": "start"}


def test_refuses_a_second_job_and_a_used_folder_then_stop_and_resume(tmp_path):
    m = manager(tmp_path, "wait")
    first = tmp_path / "a"
    m.start(first, "x: 1")
    try:
        assert wait_for(lambda: jobs.read_status(first) is not None)
        with pytest.raises(jobs.JobError, match="already running"):
            m.start(tmp_path / "b", "x: 1")
        assert m.request_stop()
        assert (first / "STOP").exists()
        assert wait_for(lambda: not m.is_running())
        assert jobs.read_status(first)["state"] == "stopped"
        assert jobs.list_checkpoints(first) == [4]
        with pytest.raises(jobs.JobError, match="already holds a run"):
            m.start(first, "x: 1")
        # resume: the same folder again, STOP cleared, the log continues, the status goes on from the checkpoint
        before = (first / "console.log").read_bytes()
        m.resume(first)
        assert wait_for(lambda: (jobs.read_status(first) or {}).get("state") == "training"
                        and (jobs.read_status(first) or {}).get("resumed_from") == 4)
        assert not (first / "STOP").exists()
        log = (first / "console.log").read_text(encoding="utf-8")
        assert log.startswith(before.decode("utf-8")) and "--- resume" in log and "resumed from the checkpoint" in log
        assert (m.record() or {}).get("mode") == "resume"
        assert m.request_stop()
        assert wait_for(lambda: not m.is_running())
        assert jobs.read_status(first)["step"] == 8
    finally:
        jobs.request_stop(first)


def test_resume_needs_a_run_folder_and_a_free_gpu(tmp_path):
    m = manager(tmp_path, "wait")
    with pytest.raises(jobs.JobError, match="no config.yaml"):
        m.resume(tmp_path / "nothing")
    m.start(tmp_path / "a", "x: 1")
    try:
        (tmp_path / "b").mkdir()
        (tmp_path / "b" / "config.yaml").write_text("x: 1", encoding="utf-8")
        with pytest.raises(jobs.JobError, match="already running"):
            m.resume(tmp_path / "b")
    finally:
        jobs.request_stop(tmp_path / "a")
        wait_for(lambda: not m.is_running())


def test_a_refused_resume_is_visible_through_the_exit_code_and_the_log(tmp_path):
    m = manager(tmp_path, "wait")
    run_dir = tmp_path / "a"
    m.start(run_dir, "x: 1")
    assert wait_for(lambda: jobs.read_status(run_dir) is not None)
    m.request_stop()
    assert wait_for(lambda: not m.is_running())
    refuse = jobs.JobManager(folder=tmp_path, command=train_cmd("refuse"), cwd=tmp_path)
    refuse.resume(run_dir)
    assert wait_for(lambda: not refuse.is_running())
    assert wait_for(lambda: refuse.last_exit() is not None)
    last = refuse.last_exit()
    assert last["exit_code"] == 1 and last["mode"] == "resume"
    from rulzllm.webui.monitor_page import error_messages

    msgs = error_messages(jobs.read_status(run_dir), last, jobs.tail_lines(run_dir / "console.log"))
    assert len(msgs) == 1 and "The resume ended with exit code 1" in msgs[0]
    assert "data fingerprint changed" in msgs[0]


def test_the_record_survives_a_restart_and_is_found_again_with_psutil(tmp_path, monkeypatch):
    m = manager(tmp_path, "wait")
    run_dir = tmp_path / "a"
    m.start(run_dir, "x: 1")
    try:
        assert wait_for(lambda: jobs.read_status(run_dir) is not None)
        again = manager(tmp_path, "wait")  # a restarted WebUI: no child process object, only the record
        assert again._proc is None

        def no_kill(*a, **k):
            raise AssertionError("os.kill must never be used to look at a process (it terminates it on Windows)")

        monkeypatch.setattr(os, "kill", no_kill)
        assert again.is_running()
        assert again.current_job_dir() == run_dir
        # a recycled process id (same pid, other create time) is not the trainer
        rec = again.record()
        assert not jobs.process_alive(rec["pid"], rec["create_time"] - 1000)
        assert again.request_stop()
        assert wait_for(lambda: not again.is_running())
    finally:
        monkeypatch.undo()
        jobs.request_stop(run_dir)


def test_process_alive_handles_bad_ids():
    assert not jobs.process_alive(0) and not jobs.process_alive(-5) and not jobs.process_alive("x")
    assert jobs.process_alive(os.getpid())


def test_start_lock_is_an_os_lock_held_by_another_thread_and_never_taken_over(tmp_path):
    m = manager(tmp_path, "quick")
    lock = tmp_path / jobs.LOCK_FILE
    held, release = threading.Event(), threading.Event()

    def hold():
        with m._start_lock():  # another WebUI in the middle of a start (a thread stands in for it)
            held.set()
            release.wait(30)

    t = threading.Thread(target=hold)
    t.start()
    try:
        assert held.wait(10)
        with pytest.raises(jobs.JobError, match="Another WebUI"):
            m.start(tmp_path / "a", "x: 1")
        # the lock is the GPU lock: a fit check and an export wait for it too, a CPU check does not
        fit = jobs.FitCheckJob(folder=tmp_path, command=tool_cmd("fit"), cwd=tmp_path)
        with pytest.raises(jobs.JobError, match="Another WebUI"):
            fit.start(tmp_path / "_checks" / "fit-1", "x: 1")
        prep = jobs.DataCheckJob(folder=tmp_path, command=tool_cmd("report"), cwd=tmp_path)
        prep.start(tmp_path / "_checks" / "data-1", "x: 1")
        assert wait_for(lambda: not prep.is_running())
    finally:
        release.set()
        t.join(10)
    m.start(tmp_path / "a", "x: 1")  # released: it starts
    assert wait_for(lambda: not m.is_running())
    assert lock.exists()  # never deleted


def test_a_lock_file_with_old_content_is_no_lock(tmp_path):
    """No stale-lock takeover exists any more: content (a dead or reused pid, anything) never blocks, and never counts."""
    (tmp_path / jobs.LOCK_FILE).write_text(str(os.getpid()), encoding="ascii")  # this very pid, but nobody holds the lock
    m = manager(tmp_path, "quick")
    m.start(tmp_path / "a", "x: 1")
    assert wait_for(lambda: not m.is_running())
    assert (tmp_path / jobs.LOCK_FILE).exists()


def test_start_lock_is_held_by_another_process(tmp_path):
    import subprocess

    code = ("import sys, time\nfrom pathlib import Path\nfrom rulzllm.webui import jobs\n"
            "m = jobs.JobManager(folder=Path(sys.argv[1]))\n"
            "with m._start_lock():\n    print('held', flush=True)\n    time.sleep(60)\n")
    app = Path(__file__).resolve().parents[1]
    proc = subprocess.Popen([sys.executable, "-c", code, str(tmp_path)], cwd=str(app), stdout=subprocess.PIPE, text=True)
    try:
        assert proc.stdout.readline().strip() == "held"
        with pytest.raises(jobs.JobError, match="Another WebUI"):
            manager(tmp_path, "quick").start(tmp_path / "a", "x: 1")
    finally:
        proc.kill()
        proc.wait(10)
    # the process died: the operating system dropped its lock, nothing is taken over
    end = time.time() + 15
    while True:
        try:
            manager(tmp_path, "quick").start(tmp_path / "a", "x: 1")
            break
        except jobs.JobError:
            assert time.time() < end, "the dead process's lock was never released"
            time.sleep(0.2)


def test_a_record_that_cannot_be_written_never_leaves_an_untracked_process(tmp_path, monkeypatch):
    m = jobs.JobManager(folder=tmp_path, command=lambda c, j, **k: [sys.executable, "-c", "import time; time.sleep(60)"],
                        cwd=tmp_path)
    spawned = []
    real_popen = jobs._popen
    monkeypatch.setattr(jobs, "_popen", lambda *a, **k: spawned.append(real_popen(*a, **k)) or spawned[-1])
    real_write = jobs._write_record
    calls = []

    def flaky(path, rec):
        calls.append(rec.get("pid"))
        if rec.get("pid"):  # the record with the pid fails (the "starting" one before it went through)
            raise OSError("disk full")
        real_write(path, rec)

    monkeypatch.setattr(jobs, "_write_record", flaky)
    with pytest.raises(jobs.JobError, match="could not be recorded"):
        m.start(tmp_path / "a", "x: 1")
    assert len(spawned) == 1 and wait_for(lambda: spawned[0].poll() is not None, 15)  # the child was stopped
    assert not m.is_running()
    # and when the first ("starting") record cannot be written, nothing is spawned at all
    spawned.clear()
    monkeypatch.setattr(jobs, "_write_record", lambda p, r: (_ for _ in ()).throw(OSError("read-only")))
    with pytest.raises(jobs.JobError, match="nothing was started"):
        m.start(tmp_path / "b", "x: 1")
    assert spawned == []


def test_process_alive_with_access_denied_or_a_changed_create_time_is_not_ours(monkeypatch):
    class Denied:
        def __init__(self, pid):
            pass

        def status(self):
            raise jobs.psutil.AccessDenied(1)

        def create_time(self):  # (Windows reads this first: status() is slow there and zombies do not exist)
            raise jobs.psutil.AccessDenied(1)

        def is_running(self):
            raise jobs.psutil.AccessDenied(1)

    monkeypatch.setattr(jobs.psutil, "Process", Denied)
    assert jobs.process_alive(os.getpid(), 123.0) is False and jobs.process_alive(os.getpid()) is False
    monkeypatch.undo()
    ct = jobs._create_time(os.getpid())
    assert jobs.process_alive(os.getpid(), ct) is True
    assert jobs.process_alive(os.getpid(), ct - 500) is False  # a reused pid

    class NoTime:
        def __init__(self, pid):
            pass

        def status(self):
            return "running"

        def create_time(self):
            raise jobs.psutil.AccessDenied(1)

    monkeypatch.setattr(jobs.psutil, "Process", NoTime)
    assert jobs.process_alive(os.getpid(), 1.0) is False


def test_a_record_without_a_create_time_is_not_a_running_job(tmp_path):
    m = manager(tmp_path, "quick")
    (tmp_path / jobs.JOB_FILE).write_text(json.dumps({"pid": os.getpid(), "job_dir": str(tmp_path / "x"),
                                                       "started": 1.0, "create_time": None}), encoding="utf-8")
    assert not m.is_running()  # this pid is alive, but nothing proves it is the trainer
    rec = {"pid": os.getpid(), "job_dir": str(tmp_path / "x"), "started": 1.0, "create_time": jobs._create_time(os.getpid())}
    (tmp_path / jobs.JOB_FILE).write_text(json.dumps(rec), encoding="utf-8")
    assert m.is_running()


def test_an_exited_child_does_not_hide_another_webuis_running_job(tmp_path):
    m = manager(tmp_path, "quick")
    m.start(tmp_path / "a", "x: 1")
    assert wait_for(lambda: m._proc is not None and m._proc.poll() is not None)
    other = manager(tmp_path, "wait")  # another WebUI starts a job and writes the record over ours
    # (a stand-in process: this test process itself, recorded with its real create time)
    rec = {"pid": os.getpid(), "job_dir": str(tmp_path / "theirs"), "started": time.time() + 1,
           "create_time": jobs._create_time(os.getpid()), "mode": "start"}
    jobs._write_record(tmp_path / jobs.JOB_FILE, rec)
    assert m._proc is not None and m._proc.poll() is not None  # ours has exited ...
    assert m.is_running()  # ... but the record names a live job
    assert other.is_running()


def test_a_finished_jobs_watcher_leaves_a_newer_record_alone(tmp_path):
    m = jobs.JobManager(folder=tmp_path, command=lambda c, j, **k: [sys.executable, "-c", "import time; time.sleep(2)"],
                        cwd=tmp_path)
    m.start(tmp_path / "a", "x: 1")
    newer = {"pid": os.getpid(), "job_dir": str(tmp_path / "b"), "started": time.time() + 5,
             "create_time": jobs._create_time(os.getpid()), "mode": "start"}
    jobs._write_record(tmp_path / jobs.JOB_FILE, newer)  # a later job's record replaces ours
    assert wait_for(lambda: m._proc is None or m._proc.poll() is not None)
    time.sleep(1.0)  # the watcher thread has had its chance
    assert json.loads((tmp_path / jobs.JOB_FILE).read_text()) == newer


def test_record_writes_from_many_threads_are_atomic_and_leave_no_temp_files(tmp_path):
    path = tmp_path / jobs.JOB_FILE
    errors = []

    def writer(n):
        try:
            for i in range(40):
                jobs._write_record(path, {"pid": n, "job_dir": "x", "i": i, "pad": "y" * 500})
                assert isinstance(jobs.read_json(path), dict) or not path.exists()
        except Exception as e:  # noqa: BLE001
            errors.append(e)

    threads = [threading.Thread(target=writer, args=(n,)) for n in range(8)]
    [t.start() for t in threads]
    [t.join(60) for t in threads]
    assert not errors, errors[:2]
    assert jobs.read_json(path)["job_dir"] == "x"
    assert [p.name for p in tmp_path.iterdir()] == [jobs.JOB_FILE]  # no .tmp left behind


def test_record_write_retries_a_busy_target(tmp_path, monkeypatch):
    path = tmp_path / jobs.JOB_FILE
    real = os.replace
    n = {"calls": 0}

    def busy(a, b):
        n["calls"] += 1
        if n["calls"] < 3:
            raise PermissionError("WinError 5: held by a reader")
        return real(a, b)

    monkeypatch.setattr(jobs.os, "replace", busy)
    jobs._write_record(path, {"pid": 1, "job_dir": "x"})
    assert n["calls"] == 3 and jobs.read_json(path)["pid"] == 1


def test_refuses_a_bad_name(tmp_path):
    with pytest.raises(jobs.JobError):
        manager(tmp_path, "quick").start(tmp_path / "bad name!", "x: 1")


def test_one_gpu_job_at_a_time_but_cpu_checks_run_beside_training(tmp_path):
    train = jobs.JobManager(folder=tmp_path, command=train_cmd("wait"), cwd=tmp_path)
    fit = jobs.FitCheckJob(folder=tmp_path, command=tool_cmd("fit"), cwd=tmp_path)
    export = jobs.ExportJob(folder=tmp_path, command=tool_cmd("export"), cwd=tmp_path)
    prep = jobs.DataCheckJob(folder=tmp_path, command=tool_cmd("report"), cwd=tmp_path)
    plan = jobs.FitPlanJob(folder=tmp_path, command=tool_cmd("plan"), cwd=tmp_path)
    jobs.link_jobs(train, fit, export)
    run_dir = tmp_path / "run"
    train.start(run_dir, "x: 1")
    try:
        assert wait_for(lambda: jobs.read_status(run_dir) is not None)
        with pytest.raises(jobs.JobError, match="training job is running"):
            fit.start(tmp_path / "_checks" / "fit-1", "x: 1")
        (run_dir / "checkpoints" / "step-4").mkdir(parents=True, exist_ok=True)
        (run_dir / "checkpoints" / "step-4" / "trainer_state.json").write_text("{}", encoding="utf-8")
        with pytest.raises(jobs.JobError, match="training job is running"):
            export.start(tmp_path / "e1", run_dir=run_dir, step=4)
        # the data check and the fit plan are CPU jobs: allowed while training runs
        prep.start(tmp_path / "_checks" / "data-1", "x: 1")
        plan.start(tmp_path / "_checks" / "plan-1", "x: 1")
        assert wait_for(lambda: not prep.is_running() and not plan.is_running())
        assert prep.result()["total"]["read"] == 10
        assert plan.result()["per_format"]["int8"]["fits_one_card"] is True  # no plan.json: the JSON among the log lines
        # a second data check while one runs is refused; a finished one is not
        assert jobs.read_status(run_dir)["state"] == "training"
    finally:
        jobs.request_stop(run_dir)
        wait_for(lambda: not train.is_running())
    # nothing runs: a fit check starts, and while it runs neither training nor an export may start
    slow = jobs.FitCheckJob(folder=tmp_path, command=lambda c, w, **kw: [sys.executable, "-c", "import time; time.sleep(3)"],
                            cwd=tmp_path)
    jobs.link_jobs(train, slow, export)
    slow.start(tmp_path / "_checks" / "fit-2", "x: 1")
    try:
        with pytest.raises(jobs.JobError, match="fit check job is running"):
            train.start(tmp_path / "run2", "x: 1")
        with pytest.raises(jobs.JobError, match="fit check job is running"):
            export.start(tmp_path / "e2", run_dir=run_dir, step=4)
        with pytest.raises(jobs.JobError, match="already running"):
            slow.start(tmp_path / "_checks" / "fit-3", "x: 1")
    finally:
        wait_for(lambda: not slow.is_running(), 10)


def test_each_kind_has_its_own_record_and_the_tool_results_are_read(tmp_path):
    fit = jobs.FitCheckJob(folder=tmp_path, command=tool_cmd("fit"), cwd=tmp_path)
    work = jobs.check_dir(tmp_path / "out", "fit", "20260101-000000")
    fit.start(work, "x: 1")
    assert wait_for(lambda: not fit.is_running())
    assert fit.result()["peak_gb"] == 12.63 and (tmp_path / ".webui_fit_job.json").exists()
    assert not (tmp_path / jobs.JOB_FILE).exists()
    assert work == tmp_path / "out" / "_checks" / "fit-20260101-000000"
    assert (work / "config.yaml").read_text() == "x: 1"


def test_export_job_needs_a_complete_checkpoint_and_names_a_fresh_folder(tmp_path):
    run_dir = tmp_path / "run"
    (run_dir / "checkpoints" / "step-5").mkdir(parents=True)
    export = jobs.ExportJob(folder=tmp_path, command=tool_cmd("export"), cwd=tmp_path)
    with pytest.raises(jobs.JobError, match="no complete checkpoint"):
        export.start(jobs.export_dir(run_dir, 5), run_dir=run_dir, step=5)  # trainer_state.json missing
    (run_dir / "checkpoints" / "step-5" / "trainer_state.json").write_text("{}", encoding="utf-8")
    out = jobs.export_dir(run_dir, 5, "20260101-000000")
    assert out == run_dir / "exports" / "step-5-20260101-000000"
    export.start(out, run_dir=run_dir, step=5, check=True)
    assert wait_for(lambda: not export.is_running())
    entries = jobs.list_exports(run_dir)
    assert len(entries) == 1 and entries[0]["peft"].endswith("peft") and entries[0]["gguf"][0].endswith(".gguf")
    assert entries[0]["check"]["passed"] is True


def test_commands_match_the_trainers_command_lines():
    py = sys.executable
    assert jobs.train_command("c.yaml", "j") == [py, "-m", "rulzllm.train", "c.yaml", "--job-dir", "j"]
    assert jobs.train_command("c.yaml", "j", resume=True)[-1] == "--resume"
    assert jobs.prepare_command("c.yaml", "r.json") == [py, "-m", "rulzllm.prepare", "c.yaml", "--out", "r.json"]
    assert jobs.fit_check_command("c.yaml", "f.json") == [py, "-m", "rulzllm.train", "c.yaml", "--fit-check", "--out",
                                                          "f.json"]
    assert jobs.fitplan_command("c.yaml") == [py, "-m", "rulzllm.fitplan", "c.yaml"]
    assert jobs.fitplan_command("c.yaml", "p.json") == [py, "-m", "rulzllm.fitplan", "c.yaml", "--out", "p.json"]
    assert jobs.export_command("run", 7, "out") == [py, "-m", "rulzllm.export", "run", "--step", "7", "--gguf", "--out", "out"]
    assert jobs.export_command("run", 7, "out", check=True) == [py, "-m", "rulzllm.export", "run", "--step", "7",
                                                                "--gguf", "--check", "--out", "out"]


def test_states_follow_the_trainers_status_module():
    from rulzllm import status

    assert set(status.STATES) == set(jobs.ACTIVE_STATES) | set(jobs.FINAL_STATES)
    assert tuple(status.FINAL_STATES) == jobs.FINAL_STATES
    from rulzllm.webui.frame import STATUS

    for s in status.STATES:  # every state has a word and an icon
        word, icon, tone = STATUS[s]
        assert word and icon and tone in ("ok", "warn", "danger", "info")


def test_display_state():
    d = jobs.display_state
    assert d(None, False) == "none" and d(None, True) == "starting"
    assert d({"state": "training"}, True) == "training"
    assert d({"state": "training"}, False) == "interrupted"
    assert d({"state": "done"}, False) == "done"
    # a resume just started: the status file still says "stopped" from the earlier process
    assert d({"state": "stopped", "updated": 100.0}, True, started=200.0) == "starting"
    assert d({"state": "stopped", "updated": 300.0}, True, started=200.0) == "stopped"


def test_list_runs_skips_checks_hidden_and_folders_without_status(tmp_path):
    for name, state in (("b", "done"), ("a", "training")):
        (tmp_path / name).mkdir()
        (tmp_path / name / "status.json").write_text(json.dumps({"state": state, "step": 1, "steps": 5,
                                                                 "updated": 10.0 if name == "a" else 20.0}))
    (tmp_path / "_checks" / "data-1").mkdir(parents=True)
    (tmp_path / "_checks" / "status.json").write_text("{}")
    (tmp_path / ".hidden").mkdir()
    (tmp_path / "empty").mkdir()
    (tmp_path / "broken").mkdir()
    (tmp_path / "broken" / "status.json").write_text("{not json")
    assert [r["name"] for r in jobs.list_runs(tmp_path)] == ["b", "a"]


def test_parse_json_output():
    assert jobs.parse_json_output('{"a": 1}') == {"a": 1}
    assert jobs.parse_json_output('INFO x\n{"a": 1, "b": {"c": 2}}\n') == {"a": 1, "b": {"c": 2}}
    assert jobs.parse_json_output('{"a": 1}\nlater line\n{"b": 2}') == {"b": 2}
    assert jobs.parse_json_output("no json here") is None and jobs.parse_json_output("") is None


def test_names_and_paths():
    assert jobs.safe_job_name("my run (1)!") == "my-run-1" and jobs.safe_job_name("///") == "run"
    assert jobs.job_name_error("ok-name_1.2") is None and jobs.job_name_error(".bad")
    assert jobs.safe_relative("exports/step-1/peft") and not jobs.safe_relative("../x")
    assert not jobs.safe_relative("//server/share") and not jobs.safe_relative("C:/x") and not jobs.safe_relative("a/CON")


def test_free_names(tmp_path):
    assert jobs.suggest_free_name(tmp_path, "run") == "run"
    (tmp_path / "run").mkdir()
    (tmp_path / "run" / "f").write_text("x")
    assert jobs.suggest_free_name(tmp_path, "run") == "run-2"
    (tmp_path / "run-2").mkdir()
    (tmp_path / "run-2" / "f").write_text("x")
    assert jobs.suggest_free_name(tmp_path, "run-2") == "run-3"


# ---------------------------------------------------------------------------------------------- what the run queue uses

def test_busy_and_taken_are_job_errors_of_their_own_with_the_same_texts(tmp_path):
    m = manager(tmp_path, "wait")
    fit = jobs.FitCheckJob(folder=tmp_path, command=tool_cmd("fit"), cwd=tmp_path)
    fit.siblings = [m]
    assert issubclass(jobs.JobBusy, jobs.JobError) and issubclass(jobs.JobTaken, jobs.JobError)
    with m._start_lock():
        with pytest.raises(jobs.JobBusy, match="Another WebUI is starting a training job right now."):
            m.start(tmp_path / "a", "x: 1")
    m.start(tmp_path / "a", "x: 1")
    try:
        with pytest.raises(jobs.JobBusy, match="A training job is already running. Wait for it to end"):
            m.start(tmp_path / "b", "x: 1")
        with pytest.raises(jobs.JobBusy, match="A training job is running. .* one job at a time uses the GPU."):
            fit.start(tmp_path / "_checks" / "fit-1", "x: 1")
    finally:
        jobs.request_stop(tmp_path / "a")
    assert wait_for(lambda: not m.is_running())
    with pytest.raises(jobs.JobTaken, match=r"already holds a run \(it is not empty\). Use another run name."):
        m.start(tmp_path / "a", "x: 1")


def test_reserved_keeps_a_kind_of_job_out_while_it_is_held(tmp_path):
    ts = jobs.TaskScoresJob(folder=tmp_path, command=tool_cmd("wait"), cwd=tmp_path)
    args = {"run_dir": "r", "adapter": "a", "model": "m"}
    train = manager(tmp_path, "quick")
    with ts.reserved():
        with pytest.raises(jobs.JobBusy):
            ts.start(tmp_path / "ts", **args)
        train.start(tmp_path / "a", "x: 1")  # another lock: this is how the queue starts a run
    assert not (tmp_path / "ts").exists()
    ts.start(tmp_path / "ts", **args)
    try:
        with pytest.raises(jobs.JobBusy, match="A task scores job is running."), ts.reserved():
            raise AssertionError("not while one runs")
    finally:
        jobs.request_stop(tmp_path / "ts")
    assert wait_for(lambda: not ts.is_running() and not train.is_running())
    with pytest.raises(KeyError), ts.reserved():
        raise KeyError
    with ts.reserved():  # given back after an error
        pass


def test_a_listener_hears_of_each_start_and_cannot_break_it(tmp_path):
    m = manager(tmp_path, "quick")
    heard = []

    def listen(rec):
        heard.append(rec["job_dir"])
        raise RuntimeError("odd")

    m.on_start = listen
    assert m.start(tmp_path / "a", "x: 1")["pid"]
    assert wait_for(lambda: not m.is_running())
    with pytest.raises(jobs.JobTaken):
        m.start(tmp_path / "a", "x: 1")
    assert heard == [str(tmp_path / "a")]


def test_a_free_name_steps_over_the_names_that_are_spoken_for(tmp_path):
    assert jobs.suggest_free_name(tmp_path, "run-a", {"run-b"}) == "run-a"
    assert jobs.suggest_free_name(tmp_path, "Run-A", {"run-a"}) == "Run-A-2"
    assert jobs.suggest_free_name(tmp_path, "run-a", ["RUN-A", "run-a-2"]) == "run-a-3"
    assert jobs.suggest_free_name(tmp_path, "run-a-2", {"run-a", "run-a-2"}) == "run-a-3"
    (tmp_path / "run-a").mkdir()
    (tmp_path / "run-a" / "config.yaml").write_text("x", encoding="utf-8")
    assert jobs.suggest_free_name(tmp_path, "run-a", {"run-a-2"}) == "run-a-3"  # a folder and a queued run together
    assert jobs.suggest_free_name(tmp_path, "run-a-2", {"run-a-2"}) == "run-a-3"
    assert jobs.suggest_free_name(tmp_path, "run-20261222", {"run-20261222"}) == "run-20261222-2"
