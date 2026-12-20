"""Force stop for the helper jobs (fit check, export): the process and its children end now, the record says so."""
import json
import subprocess
import sys
import time
from pathlib import Path

import psutil
import pytest

from rulzllm.webui import jobs

# a job that starts a sleeping grandchild (its pid goes into <work dir>/grandchild.pid) and sleeps itself
PARENT = """
import subprocess, sys, time
from pathlib import Path
work = Path(sys.argv[1])
work.mkdir(parents=True, exist_ok=True)
child = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(300)"])
(work / "grandchild.pid.tmp").write_text(str(child.pid))
(work / "grandchild.pid.tmp").replace(work / "grandchild.pid")
time.sleep(300)
"""


@pytest.fixture
def script(tmp_path):
    path = tmp_path / "parent_job.py"
    path.write_text(PARENT, encoding="utf-8")
    return path


def wait_for(fn, seconds=20.0):
    end = time.time() + seconds
    while time.time() < end:
        if fn():
            return True
        time.sleep(0.05)
    return False


def fit_job(tmp_path, script):
    return jobs.FitCheckJob(folder=tmp_path, cwd=tmp_path,
                            command=lambda cfg, work_dir, out: [sys.executable, str(script), str(work_dir)])


def grandchild_pid(work: Path) -> int:
    assert wait_for(lambda: (work / "grandchild.pid").is_file())
    return int((work / "grandchild.pid").read_text())


def gone(pid: int) -> bool:
    return not jobs.process_alive(pid)


@pytest.fixture
def reaper():
    """Kills whatever a test leaves running."""
    procs: list = []
    yield procs
    for p in procs:
        try:
            jobs._kill_tree(p) if isinstance(p, subprocess.Popen) else None
        except Exception:  # noqa: BLE001
            pass


def test_force_stop_ends_own_child_and_grandchild(tmp_path, script):
    m = fit_job(tmp_path, script)
    work = tmp_path / "out" / "fit-1"
    rec = m.start(work, "name: x\n")
    gpid = grandchild_pid(work)
    assert m.is_running() and jobs.process_alive(gpid)
    assert m.force_stop() is True
    assert not m.is_running()
    assert wait_for(lambda: gone(gpid)), "the grandchild survived"
    assert gone(rec["pid"])
    saved = m.record()
    assert saved["forced"] is True and "exit_code" in saved and "ended" in saved
    last = m.last_exit()
    assert last is not None and last["forced"] is True and last["exit_code"] == saved["exit_code"]
    assert m.force_stop() is False  # nothing runs now


def test_force_stop_without_a_job_returns_false(tmp_path, script):
    m = fit_job(tmp_path, script)
    assert m.force_stop() is False
    m.start(tmp_path / "w", "x: 1\n")
    assert m.force_stop() is True
    assert m.force_stop() is False


def test_the_forced_mark_survives_the_watcher_writing_its_exit_code(tmp_path, script):
    m = fit_job(tmp_path, script)
    rec = m.start(tmp_path / "w", "x: 1\n")
    proc = m._proc
    assert m.force_stop() is True
    assert wait_for(lambda: proc.poll() is not None)
    time.sleep(0.5)  # the real watcher thread has written by now
    assert m.record()["forced"] is True
    m._watch(proc, rec)  # and once more, as a late watcher would
    saved = m.record()
    assert saved["forced"] is True and saved["exit_code"] == proc.returncode


def test_ordinary_exit_has_no_forced_mark(tmp_path):
    quick = tmp_path / "quick.py"
    quick.write_text("pass\n", encoding="utf-8")
    m = jobs.FitCheckJob(folder=tmp_path, cwd=tmp_path,
                         command=lambda cfg, work_dir, out: [sys.executable, str(quick)])
    m.start(tmp_path / "w", "x: 1\n")
    assert wait_for(lambda: (m.record() or {}).get("exit_code") == 0)
    assert "forced" not in m.record()
    assert not m.last_exit().get("forced")
    assert m.force_stop() is False


def test_force_stop_ends_a_job_another_webui_started(tmp_path, script, reaper):
    work = tmp_path / "out" / "fit-2"
    proc = subprocess.Popen([sys.executable, str(script), str(work)], cwd=str(tmp_path))
    reaper.append(proc)
    gpid = grandchild_pid(work)
    ct = psutil.Process(proc.pid).create_time()
    jobs._write_record(tmp_path / jobs.FitCheckJob.record_name,
                       {"pid": proc.pid, "job_dir": str(work), "started": time.time(), "create_time": ct,
                        "mode": "start"})
    fresh = fit_job(tmp_path, script)  # a restarted WebUI: it has no Popen, only the record
    assert fresh._proc is None and fresh.is_running()
    assert fresh.force_stop() is True
    assert wait_for(lambda: proc.poll() is not None)
    assert wait_for(lambda: gone(gpid)), "the grandchild survived"
    saved = fresh.record()
    assert saved["forced"] is True and "exit_code" in saved and "ended" in saved
    assert not fresh.is_running()
    assert fresh.last_exit()["forced"] is True
    assert fresh.force_stop() is False


def test_force_stop_never_kills_a_reused_pid(tmp_path, script, reaper):
    work = tmp_path / "out" / "fit-3"
    proc = subprocess.Popen([sys.executable, str(script), str(work)], cwd=str(tmp_path))
    reaper.append(proc)
    gpid = grandchild_pid(work)
    ct = psutil.Process(proc.pid).create_time()
    path = tmp_path / jobs.FitCheckJob.record_name
    jobs._write_record(path, {"pid": proc.pid, "job_dir": str(work), "started": time.time(),
                              "create_time": ct - 5000.0, "mode": "start"})  # a different process had this pid
    fresh = fit_job(tmp_path, script)
    assert fresh.force_stop() is False
    assert proc.poll() is None and jobs.process_alive(gpid)  # nothing was killed
    assert "forced" not in json.loads(path.read_text())
    # no create time in the record: it cannot be told from a reused pid either
    jobs._write_record(path, {"pid": proc.pid, "job_dir": str(work), "started": time.time(), "create_time": None,
                              "mode": "start"})
    assert fresh.force_stop() is False
    assert proc.poll() is None


def test_force_stop_that_cannot_end_the_process_raises_and_leaves_no_forced_mark(tmp_path, script, monkeypatch):
    m = fit_job(tmp_path, script)
    m.start(tmp_path / "w", "x: 1\n")
    real = jobs._kill_tree
    monkeypatch.setattr(jobs, "_kill_tree", lambda proc: None)  # access denied: nothing ended
    monkeypatch.setattr(jobs.psutil.Process, "kill", lambda self: None)  # the children cannot be killed either
    monkeypatch.setattr(jobs.psutil, "wait_procs", lambda procs, timeout=None: ([], list(procs)))
    with pytest.raises(jobs.JobError):
        m.force_stop()
    assert m.is_running()
    assert "forced" not in m.record()
    monkeypatch.undo()
    monkeypatch.setattr(jobs, "_kill_tree", real)
    assert m.force_stop() is True


def test_force_stop_is_on_every_helper_job(tmp_path):
    for cls in (jobs.FitCheckJob, jobs.ExportJob, jobs.DataCheckJob, jobs.FitPlanJob, jobs.TaskScoresJob, jobs.JobManager):
        assert callable(getattr(cls(folder=tmp_path), "force_stop"))
        assert cls(folder=tmp_path).force_stop() is False


@pytest.mark.skipif(sys.platform != "win32", reason="psutil's status() is only slow (and zombies only absent) on Windows")
def test_process_alive_does_not_call_the_slow_status_on_windows(tmp_path, script, monkeypatch, reaper):
    proc = subprocess.Popen([sys.executable, str(script), str(tmp_path / "w")], cwd=str(tmp_path))
    reaper.append(proc)

    def boom(self):
        raise AssertionError("psutil.Process.status() walks the whole process table on Windows (about 12 ms)")

    monkeypatch.setattr(psutil.Process, "status", boom)
    ct = psutil.Process(proc.pid).create_time()
    assert jobs.process_alive(proc.pid, ct) is True
    assert jobs.process_alive(proc.pid, ct - 5000.0) is False
    monkeypatch.undo()
    grandchild_pid(tmp_path / "w")
    jobs._kill_tree(proc)


@pytest.mark.skipif(sys.platform != "win32", reason="Windows reuses pids at once; elsewhere 2 s of slack is kept")
def test_force_stop_never_kills_a_pid_reused_within_two_seconds(tmp_path, script, reaper):
    """process_alive allows 2 s of create-time slack ("is it alive"); killing needs the exact recorded create time."""
    work = tmp_path / "out" / "fit-4"
    proc = subprocess.Popen([sys.executable, str(script), str(work)], cwd=str(tmp_path))
    reaper.append(proc)
    gpid = grandchild_pid(work)
    ct = psutil.Process(proc.pid).create_time()
    path = tmp_path / jobs.FitCheckJob.record_name
    jobs._write_record(path, {"pid": proc.pid, "job_dir": str(work), "started": time.time(),
                              "create_time": ct - 0.5, "mode": "start"})  # another process had this pid a moment ago
    assert fit_job(tmp_path, script).force_stop() is False
    assert proc.poll() is None and jobs.process_alive(gpid)


def test_force_stop_raises_when_a_child_survives(tmp_path, script, monkeypatch):
    m = fit_job(tmp_path, script)
    work = tmp_path / "w"
    m.start(work, "x: 1\n")
    grandchild_pid(work)
    monkeypatch.setattr(jobs.psutil, "wait_procs", lambda procs, timeout=None: ([], list(procs)))  # a child would not die
    with pytest.raises(jobs.JobError):
        m.force_stop()
    assert "forced" not in m.record()
