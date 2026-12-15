"""Job notes for the launcher (rulzllm/jobnotes.py, docs/job-notes-contract.md): a training run this WebUI watched end
leaves one note (done or failed by its status.json); stopped, forced, short and helper jobs leave none."""
import json
import sys
import time
import types
from pathlib import Path

import pytest

import rulz_events
from rulzllm import jobnotes as J
from rulzllm.webui import jobs

# a fake trainer: writes status.json with the state given (when it is not "-"), then exits with the code given
TRAINER = """
import json, sys, time
from pathlib import Path
job, state, code = Path(sys.argv[1]), sys.argv[2], int(sys.argv[3])
job.mkdir(parents=True, exist_ok=True)
if state != "-":
    (job / "status.json").write_text(json.dumps({"state": state, "updated": time.time() + 1, "error": "CUDA out of memory C:\\\\x"}))
sys.exit(code)
"""


@pytest.fixture
def events(tmp_path, monkeypatch):
    folder = tmp_path / "launcher-events"
    folder.mkdir()
    monkeypatch.setenv("RULZ_EVENTS_DIR", str(folder))
    return folder


@pytest.fixture
def later(monkeypatch):
    """The notes' clock runs 15 minutes ahead, so a run that took a moment counts as one that took a while."""
    real = time.time
    monkeypatch.setattr(J, "time", types.SimpleNamespace(time=lambda: real() + 900))


def notes(folder):
    return sorted((json.loads(p.read_text(encoding="utf-8")) for p in folder.glob("*.json")), key=lambda n: n["at"])


def trainer(tmp_path, state, code=0):
    script = tmp_path / "fake_trainer.py"
    script.write_text(TRAINER, encoding="utf-8")
    return jobs.JobManager(folder=tmp_path, cwd=tmp_path,
                           command=lambda cfg, job_dir, resume=False: [sys.executable, str(script), str(job_dir), state, str(code)])


def run_to_the_end(m, tmp_path, name="run-a"):
    rec = m.start(tmp_path / "out" / name, "model: x\n")
    end = time.time() + 30
    while time.time() < end and "exit_code" not in (m.record() or {}):
        time.sleep(0.05)
    assert "exit_code" in m.record()
    time.sleep(0.2)  # the watcher's note comes just after its record write
    return rec


def test_a_done_run_leaves_a_done_note_once(tmp_path, events, later):
    run_to_the_end(trainer(tmp_path, "done"), tmp_path)
    [note] = notes(events)
    assert (note["app"], note["result"], note["title"], note["where"]) == ("llm-trainer", "done", "run-a", "pc")
    assert 890 < note["seconds"] < 960 and "done" not in note and "failed" not in note
    assert str(tmp_path) not in json.dumps(note)  # a name, never a path


def test_a_failed_run_leaves_a_failed_note_without_the_error(tmp_path, events, later):
    run_to_the_end(trainer(tmp_path, "failed", 1), tmp_path)
    [note] = notes(events)
    assert note["result"] == "failed" and "CUDA" not in json.dumps(note)


def test_a_process_that_died_leaves_a_failed_note_and_one_that_exited_cleanly_nothing(tmp_path, events, later):
    run_to_the_end(trainer(tmp_path, "training", 3), tmp_path, "died")  # an active state with no process behind it
    run_to_the_end(trainer(tmp_path, "-", 4), tmp_path, "no-status")
    assert [n["result"] for n in notes(events)] == ["failed", "failed"]
    run_to_the_end(trainer(tmp_path, "-", 0), tmp_path, "quiet")
    assert len(notes(events)) == 2


def test_a_stopped_run_leaves_nothing(tmp_path, events, later):
    run_to_the_end(trainer(tmp_path, "stopped"), tmp_path)
    assert notes(events) == []


def test_a_short_run_leaves_nothing(tmp_path, events):
    run_to_the_end(trainer(tmp_path, "done"), tmp_path)  # it ended a moment after it started
    assert notes(events) == []


def test_a_forced_run_leaves_nothing(tmp_path, events, later):
    m = jobs.JobManager(folder=tmp_path, cwd=tmp_path,
                        command=lambda cfg, job_dir, resume=False: [sys.executable, "-c", "import time; time.sleep(300)"])
    m.start(tmp_path / "out" / "run-f", "model: x\n")
    assert m.force_stop() is True
    end = time.time() + 30
    while time.time() < end and "exit_code" not in (m.record() or {}):
        time.sleep(0.05)
    time.sleep(0.5)
    assert m.record()["forced"] is True and notes(events) == []


def test_a_resumed_run_with_the_old_final_status_is_told_by_its_exit_code(tmp_path, events, later):
    started = time.time()
    old = {"state": "done", "updated": started - 100}
    assert J.outcome(old, 1, False, started) == "failed"  # the resume failed before it wrote anything
    assert J.outcome(old, 0, False, started) is None
    assert J.outcome({"state": "done", "updated": started + 5}, 0, False, started) == "done"
    assert J.outcome({"state": "done", "updated": started + 5}, 0, True, started) is None  # forced
    assert J.outcome(None, None, False, started) is None


def test_a_helper_job_leaves_nothing(tmp_path, events, later):
    script = tmp_path / "fake_trainer.py"
    script.write_text(TRAINER, encoding="utf-8")
    m = jobs.FitCheckJob(folder=tmp_path, cwd=tmp_path,
                         command=lambda cfg, work_dir, out: [sys.executable, str(script), str(work_dir), "failed", "1"])
    m.start(tmp_path / "out" / "fit-1", "x: 1\n", out=tmp_path / "fit.json")
    end = time.time() + 30
    while time.time() < end and "exit_code" not in (m.record() or {}):
        time.sleep(0.05)
    time.sleep(0.2)
    assert notes(events) == []


def test_without_the_launcher_folder_nothing_is_written(tmp_path, monkeypatch, later):
    gone = tmp_path / "no-such-folder"
    monkeypatch.setenv("RULZ_EVENTS_DIR", str(gone))
    run_to_the_end(trainer(tmp_path, "done"), tmp_path)
    assert not gone.exists()
    monkeypatch.setenv("RULZ_EVENTS_DIR", "")
    run_to_the_end(trainer(tmp_path, "done"), tmp_path, "run-b")


def test_a_broken_note_writer_does_not_touch_the_job(tmp_path, events, later, monkeypatch):
    monkeypatch.setattr(rulz_events, "post_job_note", lambda *a, **k: (_ for _ in ()).throw(RuntimeError("x")))
    m = trainer(tmp_path, "done")
    run_to_the_end(m, tmp_path)
    assert m.record()["exit_code"] == 0  # the record was written all the same


def test_two_watchers_of_one_run_give_one_key(tmp_path, events):
    t0 = time.time() - 5000
    rec = {"pid": 5, "started": t0}
    job = tmp_path / "job"
    assert J.post_training_end(job, rec, 0, {"state": "done", "updated": t0 + 800}, now=t0 + 900)
    assert J.post_training_end(job, rec, 0, {"state": "done", "updated": t0 + 800}, now=t0 + 901)
    keys = {n["key"] for n in notes(events)}
    assert len(keys) == 1  # the launcher drops the second of the same key
    assert J.post_training_end(job, {"pid": 5, "started": t0 + 1000}, 0, {"state": "done", "updated": t0 + 1800},
                               now=t0 + 1900)
    assert len({n["key"] for n in notes(events)}) == 2  # a resume of the folder is another end
