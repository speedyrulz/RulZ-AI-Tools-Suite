import json
import sys
import time
from pathlib import Path

import pytest

from rulzmusic.webui import jobs

FAKE = str(Path(__file__).with_name("fake_trainer.py"))


def manager(folder, mode):
    return jobs.JobManager(folder=folder, command=lambda cfg, job_dir: [sys.executable, FAKE, str(job_dir), mode],
                           cwd=folder)


def wait_for(fn, seconds=15.0):
    end = time.time() + seconds
    while time.time() < end:
        if fn():
            return True
        time.sleep(0.05)
    return False


def test_start_runs_the_trainer_and_writes_config_and_record(tmp_path):
    m = manager(tmp_path, "quick")
    job_dir = tmp_path / "out" / "run1"
    rec = m.start(job_dir, "family: acestep15\r\nname: x\r\n")
    assert wait_for(lambda: not m.is_running())
    assert (job_dir / "config.yaml").read_bytes() == b"family: acestep15\nname: x\n"
    assert jobs.read_status(job_dir)["state"] == "done"
    assert json.loads((tmp_path / jobs.JOB_FILE).read_text())["job_dir"] == str(job_dir) == rec["job_dir"]
    assert m.current_job_dir() == job_dir
    assert (job_dir / "train.log").exists()


def test_refuses_a_second_job_and_a_used_folder(tmp_path):
    m = manager(tmp_path, "wait")
    first = tmp_path / "a"
    m.start(first, "x: 1")
    try:
        assert wait_for(lambda: jobs.read_status(first) is not None)
        with pytest.raises(jobs.JobError, match="already running"):
            m.start(tmp_path / "b", "x: 1")
        assert m.request_stop()
        assert wait_for(lambda: not m.is_running())
        assert jobs.read_status(first)["state"] == "stopped"
        with pytest.raises(jobs.JobError, match="already holds a run"):
            m.start(first, "x: 1")
    finally:
        jobs.request_stop(first)


def test_refuses_a_bad_name(tmp_path):
    with pytest.raises(jobs.JobError):
        manager(tmp_path, "quick").start(tmp_path / "bad name!", "x: 1")


def test_reattach_after_restart_and_stop_file(tmp_path):
    first = manager(tmp_path, "wait")
    job_dir = tmp_path / "r"
    first.start(job_dir, "x: 1")
    try:
        assert wait_for(lambda: jobs.read_status(job_dir) is not None)
        second = manager(tmp_path, "wait")  # a restarted WebUI: no Popen object, only .webui_job.json
        assert second.is_running()
        assert second.request_stop()
        assert (job_dir / "STOP").exists()
        assert wait_for(lambda: not second.is_running())
        assert not second.request_stop()
    finally:
        jobs.request_stop(job_dir)


def test_a_reused_process_id_is_not_the_trainer(tmp_path):
    rec = {"pid": jobs.os.getpid(), "job_dir": str(tmp_path / "j"), "started": time.time(), "create_time": 12345.0}
    (tmp_path / jobs.JOB_FILE).write_text(json.dumps(rec))
    assert not manager(tmp_path, "quick").is_running()
    rec["create_time"] = jobs._create_time(jobs.os.getpid())
    (tmp_path / jobs.JOB_FILE).write_text(json.dumps(rec))
    assert manager(tmp_path, "quick").is_running()


def test_read_status_tolerates_missing_and_half_written_files(tmp_path):
    assert jobs.read_status(tmp_path) is None
    (tmp_path / "status.json").write_text('{"state": "trai', encoding="utf-8")
    assert jobs.read_status(tmp_path) is None
    (tmp_path / "status.json").write_text("[1, 2]", encoding="utf-8")
    assert jobs.read_status(tmp_path) is None
    (tmp_path / "status.json").write_text('{"state": "training", "future_key": 1}', encoding="utf-8")
    assert jobs.read_status(tmp_path)["state"] == "training"
    (tmp_path / jobs.JOB_FILE).write_text("{not json")
    assert manager(tmp_path, "quick").record() is None


def test_list_runs_newest_first_and_skips_folders_without_status(tmp_path):
    for name, updated in (("old", 10.0), ("new", 99.0)):
        d = tmp_path / name
        d.mkdir()
        (d / "status.json").write_text(json.dumps({"state": "done", "step": 5, "steps": 5, "updated": updated}))
    (tmp_path / "nostatus").mkdir()
    (tmp_path / ".hidden").mkdir()
    assert [r["name"] for r in jobs.list_runs(tmp_path)] == ["new", "old"]
    assert jobs.list_runs(tmp_path / "missing") == []


def test_names(tmp_path):
    assert jobs.safe_job_name(" My Style: v2! ") == "My-Style-v2"
    assert jobs.safe_job_name("???") == "run"
    assert jobs.job_name_error("ok-name_1.2") is None
    assert jobs.job_name_error("../x") and jobs.job_name_error("") and jobs.job_name_error("-x")
    (tmp_path / "a").mkdir()
    (tmp_path / "a" / "status.json").write_text("{}")
    assert jobs.suggest_free_name(tmp_path, "free") == "free"
    assert jobs.suggest_free_name(tmp_path, "a") == "a-2"
    (tmp_path / "a-2").mkdir()
    (tmp_path / "a-2" / "status.json").write_text("{}")
    assert jobs.suggest_free_name(tmp_path, "a") == "a-3"
    assert jobs.suggest_free_name(tmp_path, "a-2") == "a-3"


def test_display_state_and_tail(tmp_path):
    assert jobs.display_state({"state": "training"}, True) == "training"
    assert jobs.display_state({"state": "training"}, False) == "interrupted"
    assert jobs.display_state({"state": "done"}, False) == "done"
    assert jobs.display_state(None, True) == "starting"
    assert jobs.display_state(None, False) == "none"
    log = tmp_path / "log.txt"
    log.write_bytes("\r\n".join(f"line {i}" for i in range(500)).encode())
    tail = jobs.tail_lines(log, 200)
    assert tail.split("\n")[0] == "line 300" and tail.endswith("line 499") and "\r" not in tail
    assert jobs.tail_lines(tmp_path / "none.txt") == ""


def test_encode_job_runs_and_reports_the_log(tmp_path):
    script = tmp_path / "enc.py"
    script.write_text("print('encoding 1/1')\n", encoding="utf-8")
    enc = jobs.EncodeJob(command=lambda cfg: [sys.executable, str(script)], cwd=tmp_path)
    enc.start(tmp_path / "c.yaml", tmp_path / "enc.log")
    assert wait_for(lambda: not enc.is_running())
    assert enc.returncode == 0 and "encoding 1/1" in enc.tail()
