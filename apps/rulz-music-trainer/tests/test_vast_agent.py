"""The instance-side agent (scripts/vast/rulz_agent.py): busy(), the state mapping, start (refusals, dry run, the entry
id, the job record), stop, the empty queue, the snapshot's shape, files kinds and path checks, update against a local
git repository, the portal entry, the no-psutil fallbacks, and the agent as it is piped (no script folder). All on a
temporary install with fake processes: no instance, no ssh, no GPU."""
import base64
import contextlib
import io
import json
import os
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import pytest

APP = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(APP / "scripts" / "vast"))
sys.path.insert(0, str(APP))

import music_identity as ident  # noqa: E402
import rulz_agent as agent  # noqa: E402

watch = agent.embedded_watch()
FAKE = APP / "tests" / "fake_trainer.py"
PYTHON = sys.executable

# the keys RulZ AI Trainer's agent puts in a snapshot (what its Fleet reads), taken from its source when it is here
RT_SNAPSHOT_KEYS = {"root", "webui_running", "gpus", "disk_free_gb", "disk_total_gb", "datasets", "dataset_marks",
                    "job_running", "queue", "trainer", "booted", "now", "jobs", "tests_running", "watchdog", "autostop"}
RT_JOB_KEYS = {"job", "running", "step", "total", "avg_loss", "elapsed", "run_id", "state", "modified"}

@pytest.fixture(autouse=True)
def _restore_import_state():
    """agent.main() puts the install folder (a temporary one here, with a fake rulzmusic package) at the front of
    sys.path, and code it runs may import `rulzmusic` from there: put sys.path and the rulzmusic modules back after
    each test, so that the test files that run later still import the real package."""
    path = list(sys.path)
    saved = {n: m for n, m in sys.modules.items() if n == "rulzmusic" or n.startswith("rulzmusic.")}
    yield
    sys.path[:] = path
    for n in [n for n in sys.modules if n == "rulzmusic" or n.startswith("rulzmusic.")]:
        del sys.modules[n]
    sys.modules.update(saved)



@pytest.fixture
def install(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    (tmp_path / "output").mkdir()
    monkeypatch.setattr(agent, "webui_running", lambda: True)
    monkeypatch.setattr(agent, "supervisorctl", lambda: None)
    return tmp_path


def agent_run(*args):
    out, err = io.StringIO(), io.StringIO()
    with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
        code = agent.main(list(args))
    text = out.getvalue().strip()
    try:
        data = json.loads(text) if text else None
    except ValueError:
        data = text
    return code, data, err.getvalue()


def sleeper():
    return subprocess.Popen([PYTHON, "-c", "import time; time.sleep(120)"])


def write_run(root, job, state="training", **extra):
    d = root / "output" / job
    d.mkdir(parents=True, exist_ok=True)
    status = {"version": 1, "job": job, "state": state, "step": 3, "steps": 10, "loss": 0.9, "avg_loss": 0.9,
              "lr": 1e-4, "losses": [[1, 1.0], [2, 0.95], [3, 0.9]], "samples": [], "checkpoints": [], "exports": {},
              "started": 1000.0, "updated": 1090.0, "eta_seconds": 5, "peak_vram_gb": 1.5, "error": None}
    status.update(extra)
    (d / "status.json").write_text(json.dumps(status), encoding="utf-8")
    return d


def record(root, name, pid, job_dir=None, create_time=None):
    (root / name).write_text(json.dumps({"pid": pid, "job_dir": str(job_dir or ""), "started": 1.0,
                                         "create_time": create_time}), encoding="utf-8")


def make_dataset(root, name="ds"):
    d = root / "datasets" / name
    d.mkdir(parents=True)
    (d / "a.wav").write_bytes(b"w" * 20)
    (d / "a.caption.txt").write_text("a song", encoding="utf-8")
    return d


def config_text(job="run1", dataset="datasets/ds", **kw):
    cfg = {"family": "acestep15", "dataset": dataset, "output_dir": f"output/{job}", "name": job,
           "model": {"variant": "base"}, "train": {"steps": 10}}
    cfg.update(kw)
    return json.dumps(cfg)


FACTS = {"ok": True, "job": "run1", "family": "acestep15", "name": "run1", "steps": 10, "dataset": "datasets/ds",
         "output_dir": "output/run1", "files": 1, "arch": "acestep15-base"}


@pytest.fixture
def fake_start(install, monkeypatch):
    """A start that checks with a canned answer and runs tests/fake_trainer.py (waits for STOP) as the trainer."""
    make_dataset(install)
    monkeypatch.setattr(agent, "venv_python", lambda: Path(PYTHON))
    monkeypatch.setattr(agent, "run_check", lambda config: dict(FACTS, job=json.loads(config)["name"],
                                                                 output_dir=json.loads(config)["output_dir"]))
    monkeypatch.setattr(agent, "trainer_command", lambda job: [PYTHON, str(FAKE), f"output/{job}", "wait"])
    monkeypatch.setattr(agent, "START_SETTLE", 0.3)
    started = []

    def send(job="run1", entry="e1", *flags, text=None):
        monkeypatch.setattr(agent, "SENT_CONFIG", base64.b64encode((text or config_text(job)).encode()).decode())
        return agent_run("start", *(["--entry", entry] if entry else []), *flags)

    yield send
    for item in agent.busy()["what"]:  # nothing may outlive a test
        try:
            agent.live_process(item["pid"]).kill()
        except Exception:  # noqa: BLE001
            pass
    del started


# ---------------------------------------------------------------- busy() and the state mapping


def test_busy_names_every_kind_of_job_by_its_record_and_ignores_dead_pids(install):
    assert agent.busy() == {"busy": False, "what": []}
    procs = [sleeper() for _ in range(4)]
    try:
        for (kind, name), proc in zip(watch.RECORDS, procs):
            assert not agent.busy()["busy"] or kind != "training"
            record(install, name, proc.pid, install / "output" / "x")
            what = agent.busy()["what"]
            assert any(w["kind"] == kind and w["pid"] == proc.pid for w in what), (kind, what)
        assert len(agent.busy()["what"]) == 4
    finally:
        for p in procs:
            p.kill()
            p.wait()
    assert agent.busy()["busy"] is False  # all four are gone
    record(install, ".webui_job.json", 999999999)
    assert agent.busy()["busy"] is False


def test_busy_checks_the_create_time_like_jobs_py(install):
    proc = sleeper()
    try:
        import psutil

        created = psutil.Process(proc.pid).create_time()
        record(install, ".webui_job.json", proc.pid, create_time=created + 1.5)  # within 2 s
        assert agent.busy()["busy"] is True
        record(install, ".webui_job.json", proc.pid, create_time=created + 30)  # a reused pid
        assert agent.busy()["busy"] is False
    finally:
        proc.kill()
        proc.wait()


def test_busy_counts_a_race_run_whose_runner_is_gone_and_the_start_lock_of_another_process(install):
    race = install / "output" / "race1"
    race.mkdir()
    proc = sleeper()
    try:
        (race / "race.json").write_text(json.dumps({"runs": [{"state": "running", "pid": proc.pid, "job_dir": str(race / "a")},
                                                              {"state": "done", "pid": os.getpid()}]}), encoding="utf-8")
        record(install, ".webui_race_job.json", 999999999, race)  # the runner died, its trainer did not
        what = agent.busy()["what"]
        assert [w["kind"] for w in what] == ["race-run"] and what[0]["job_dir"] == str(race / "a")
        (install / ".webui_job.lock").write_text(str(proc.pid), encoding="ascii")
        assert {w["kind"] for w in agent.busy()["what"]} == {"race-run", "lock"}
        (install / ".webui_job.lock").write_text(str(os.getpid()), encoding="ascii")  # our own: never busy
        assert {w["kind"] for w in agent.busy()["what"]} == {"race-run"}
        (install / ".webui_job.lock").write_text("999999999", encoding="ascii")  # a dead holder
        assert {w["kind"] for w in agent.busy()["what"]} == {"race-run"}
        (install / ".webui_job.lock").write_text("", encoding="ascii")  # no pid yet: trusted for 30 s
        assert "lock" in {w["kind"] for w in agent.busy()["what"]}
        old = time.time() - 120
        os.utime(install / ".webui_job.lock", (old, old))
        assert "lock" not in {w["kind"] for w in agent.busy()["what"]}
    finally:
        proc.kill()
        proc.wait()


@pytest.mark.parametrize("mt_state, error, expected", [
    ("done", None, "done"), ("failed", "boom", "error"), ("failed", None, "error"), ("stopped", None, "ended"),
    ("training", None, "ended"), ("encoding", None, "ended"), ("sampling", None, "ended"), ("starting", None, "ended"),
    ("exporting", None, "ended"), ("done", "stale error text", "done")])
def test_state_mapping_without_a_live_process(install, mt_state, error, expected):
    d = write_run(install, "j", mt_state, error=error)
    assert agent.job_state(json.loads((d / "status.json").read_text()), False) == expected
    code, lines, _ = agent_run("jobs", "--all")
    assert lines[0]["state"] == expected and lines[0]["running"] is False
    assert agent_run("record", "j")[1]["state"] == expected and agent_run("poll", "j")[1]["state"] == expected


def test_a_job_is_running_exactly_when_busy_names_its_folder(install):
    d = write_run(install, "j", "training")
    other = write_run(install, "k", "training")
    proc = sleeper()
    try:
        record(install, ".webui_job.json", proc.pid, d)
        lines = {x["job"]: x for x in agent_run("jobs", "--all")[1]}
        assert lines["j"]["state"] == "running" and lines["j"]["running"] is True
        assert lines["k"]["state"] == "ended"  # a state in progress with no process behind it
        snap = agent_run("snapshot")[1]
        assert snap["job_running"] is True and snap["busy"]["busy"] is True and snap["job"]["job"] == "j"
        # a preparation or an encode keeps the machine busy but is not a job of output/
        record(install, ".webui_job.json", 999999999, d)
        record(install, ".webui_prep_job.json", proc.pid, install / "output" / "_prepare" / "p")
        snap = agent_run("snapshot")[1]
        assert snap["job_running"] is False and snap["busy"]["busy"] is True
        assert {x["job"]: x["state"] for x in snap["jobs"]} == {"j": "ended", "k": "ended"}
        assert other.is_dir()
    finally:
        proc.kill()
        proc.wait()


# ---------------------------------------------------------------- the snapshot's shape


def test_snapshot_has_rts_keys_the_busy_field_and_the_job_numbers(install):
    code, snap, _ = agent_run("snapshot")
    assert code == 0 and RT_SNAPSHOT_KEYS <= set(snap) and "busy" in snap
    assert snap["queue"] == {"paused": False, "waiting": [], "recent": []} and snap["tests_running"] == 0
    assert snap["trainer"]["venv"] is False and snap["trainer"]["provisioned"] is False
    d = write_run(install, "j", "done", run_id="a" * 32, exports={"lora": "j.safetensors"},
                  probe_summary=[{"step": 5, "drift": 0.1}, {"step": 10, "drift": 0.2}], scores=[{"x": 1}],
                  checkpoints=["checkpoints/checkpoint-000005"])
    (d / "remote_entry.json").write_text(json.dumps({"entry": "e7", "started": 1.0}), encoding="utf-8")
    record(install, ".webui_job.json", 999999999, d)  # the last job the WebUI started
    code, snap, _ = agent_run("snapshot")
    assert RT_SNAPSHOT_KEYS | {"job", "series"} <= set(snap)
    line = snap["jobs"][0]
    assert RT_JOB_KEYS <= set(line) and line["run_id"] == "a" * 32 and line["entry"] == "e7"
    assert line["state"] == "done" and line["total"] == 10 and line["step"] == 3 and line["elapsed"] == 90.0
    job = snap["job"]
    assert job["job"] == "j" and job["run_id"] == "a" * 32 and job["entry"] == "e7" and job["running"] is False
    assert job["total"] == 10 and job["eta"] == 5 and job["stage"] == "done" and job["done"] is True
    assert job["saved_count"] == 1 and job["probes_count"] == 2 and job["last_probe"]["step"] == 10
    assert "losses" not in job and "scores" not in job and "probe_summary" not in job  # series are summed up
    assert snap["series"]["losses"] == [[1, 1.0], [2, 0.95], [3, 0.9]]
    assert [r["step"] for r in snap["series"]["probes"]] == [5, 10]  # the score summaries


def test_the_loss_series_is_thinned_with_the_last_point_kept(install):
    d = write_run(install, "j", losses=[[i, 1 / i] for i in range(1, 1001)])
    record(install, ".webui_job.json", 999999999, d)
    series = agent_run("snapshot")[1]["series"]["losses"]
    assert 100 <= len(series) <= 160 and series[-1][0] == 1000 and series[0][0] <= 7


def test_job_record_and_poll_carry_entry_and_run_id_and_a_missing_job_is_refused(install):
    d = write_run(install, "j", "failed", error="boom", run_id="b" * 32)
    (d / "remote_entry.json").write_text(json.dumps({"entry": "e9", "started": 2.0}), encoding="utf-8")
    code, rec, _ = agent_run("record", "j")
    assert rec["entry"] == "e9" and rec["run_id"] == "b" * 32 and rec["state"] == "error"
    assert rec["status"]["error"] == "boom" and rec["losses"] and rec["config"] == {}
    (d / "run_config.json").write_text(json.dumps({"name": "n", "family": "acestep15"}), encoding="utf-8")
    assert agent_run("record", "j")[1]["config"]["name"] == "n"
    assert agent_run("job", "j")[1]["entry"] == "e9"
    assert agent_run("poll", "j")[1]["error"] == "boom"
    (d / "train.log").write_text("one\ntwo\nthree\n", encoding="utf-8")
    assert agent_run("log", "j", "-n", "2")[1] == "two\nthree"
    assert agent_run("job", "nope")[0] == 1
    assert agent_run("job", "..")[0] == 1 and agent_run("job", "a/b")[0] == 1


# ---------------------------------------------------------------- start


def test_dry_run_checks_everything_and_starts_nothing(fake_start, install):
    code, plan, _ = fake_start("run1", "", "--dry-run")
    assert code == 0 and plan["dry_run"] is True and plan["job"] == "run1" and plan["arch"] == "acestep15-base"
    assert plan["steps"] == 10 and plan["datasets"] == ["datasets/ds"] and plan["job_running"] is False
    assert not (install / "output" / "run1").exists() and not (install / ".webui_job.json").exists()
    assert not (install / ".webui_job.lock").exists()
    (install / "output" / "run1").mkdir()
    (install / "output" / "run1" / "old.txt").write_text("x", encoding="utf-8")
    code, _, err = fake_start("run1", "", "--dry-run")
    assert code == 1 and "already exists" in err  # the words RT's Fleet matches on
    assert fake_start("run1", "e5", "--dry-run")[0] == 1


def test_a_start_writes_the_entry_first_then_the_trainer_and_the_webuis_own_record(fake_start, install, monkeypatch):
    seen = {}
    real = agent.spawn_trainer

    def spy(command, log_path, env):
        seen["marker"] = json.loads((install / "output" / "run1" / "remote_entry.json").read_text())
        seen["env"] = env
        return real(command, log_path, env)

    monkeypatch.setattr(agent, "spawn_trainer", spy)
    code, reply, err = fake_start("run1", "e1")
    assert code == 0, err
    assert reply["state"] == "running" and reply["job"] == "run1" and reply["id"] == "e1" and reply["entry"] == "e1"
    assert set(seen["marker"]) == {"entry", "started"} and seen["marker"]["entry"] == "e1"  # on disk before the spawn
    assert seen["env"]["HF_HOME"] == ident.HF_HOME and seen["env"]["PYTHONUNBUFFERED"] == "1"
    job = install / "output" / "run1"
    assert (job / "config.yaml").read_text(encoding="utf-8") == config_text("run1")
    assert (job / "train.log").is_file()
    rec = json.loads((install / ".webui_job.json").read_text(encoding="utf-8"))  # exactly MT's jobs.py shape
    assert set(rec) == {"pid", "job_dir", "started", "create_time"} and Path(rec["job_dir"]) == job.absolute()
    assert rec["pid"] == reply["pid"] and isinstance(rec["started"], float)
    assert not (install / ".webui_job.lock").exists()  # the start lock is not kept
    deadline = time.time() + 20
    while time.time() < deadline and not (job / "status.json").is_file():
        time.sleep(0.1)
    snap = agent_run("snapshot")[1]
    assert snap["job_running"] is True and snap["jobs"][0]["entry"] == "e1" and snap["jobs"][0]["state"] == "running"
    assert snap["job"]["entry"] == "e1" and snap["busy"]["what"][0]["kind"] == "training"


def test_a_start_is_refused_while_anything_runs_a_folder_is_taken_or_the_entry_has_a_job(fake_start, install):
    assert fake_start("run1", "e1")[0] == 0
    code, _, err = fake_start("run2", "e2")
    assert code == 1 and "training is running" in err and not (install / "output" / "run2").exists()
    assert agent_run("stop")[0] == 0
    deadline = time.time() + 20
    while time.time() < deadline and agent.busy()["busy"]:
        time.sleep(0.1)
    assert agent.busy()["busy"] is False
    code, _, err = fake_start("run1", "e3")  # the folder holds the earlier run
    assert code == 1 and "already exists" in err
    code, _, err = fake_start("run2", "e1")  # the entry already has a run here: a retry whose reply was lost
    assert code == 1 and "Entry e1 already has a run here" in err and "run1" in err
    assert not (install / "output" / "run2").exists()
    code, reply, _ = fake_start("run2", "e2")
    assert code == 0 and reply["job"] == "run2"


@pytest.mark.parametrize("name", [".webui_prep_job.json", ".webui_encode_job.json", ".webui_race_job.json"])
def test_each_kind_of_job_blocks_a_start(fake_start, install, name):
    proc = sleeper()
    try:
        record(install, name, proc.pid, install / "output" / "p")
        code, _, err = fake_start("run1", "e1")
        assert code == 1 and "running here" in err and not (install / "output" / "run1").exists()
        assert not (install / ".webui_job.lock").exists()  # refused: the lock is let go
    finally:
        proc.kill()
        proc.wait()


def test_a_start_lock_held_by_another_process_blocks_and_a_stale_one_is_taken_over(fake_start, install):
    proc = sleeper()
    try:
        (install / ".webui_job.lock").write_text(str(proc.pid), encoding="ascii")
        code, _, err = fake_start("run1", "e1")
        assert code == 1 and "start lock" in err or "running here" in err
        assert (install / ".webui_job.lock").exists()  # not ours: left alone
    finally:
        proc.kill()
        proc.wait()
    (install / ".webui_job.lock").write_text("999999999", encoding="ascii")
    code, reply, err = fake_start("run1", "e1")
    assert code == 0, err


def test_a_start_that_cannot_spawn_leaves_nothing_that_refuses_the_retry(fake_start, install, monkeypatch):
    def broken(command, log_path, env):
        raise OSError("no such file")

    real = agent.spawn_trainer
    monkeypatch.setattr(agent, "spawn_trainer", broken)
    code, _, err = fake_start("run1", "e1")
    assert code == 1 and "Could not start the trainer" in err
    assert not (install / "output" / "run1").exists() and not (install / ".webui_job.json").exists()
    monkeypatch.setattr(agent, "spawn_trainer", real)
    assert fake_start("run1", "e1")[0] == 0  # the same entry and name, now fine


def test_a_trainer_that_dies_at_once_is_a_failed_start(fake_start, install, monkeypatch):
    monkeypatch.setattr(agent, "trainer_command", lambda job: [PYTHON, "-c", "import sys; print('bad'); sys.exit(3)"])
    code, reply, _ = fake_start("run1", "e1")
    assert code == 1 and reply["state"] == "failed" and "bad" in reply["log"]


def test_start_needs_an_entry_a_config_and_refuses_rt_options(fake_start, install, monkeypatch):
    assert "--entry" in fake_start("run1", "")[2]
    assert fake_start("run1", "bad id")[0] == 1
    for flag in (("--preset", "x"), ("--set", "a=1"), ("--race-rows", "a"), ("--overwrite",)):
        assert fake_start("run1", "e1", *flag)[0] == 1
    assert not (install / "output" / "run1").exists()
    code, _, err = fake_start("other", "e1", "--job", "run1", text=config_text("other"))  # --job must match the config
    assert code == 1 and "does not match" in err
    monkeypatch.setattr(agent, "SENT_CONFIG", "")
    assert "needs the run's config" in agent_run("start", "--entry", "e1")[2]
    assert fake_start("run1", "e1", "--resume-queue")[0] == 0  # accepted and ignored


def test_no_venv_is_not_installed_and_the_trainers_own_refusals_keep_their_words(install, monkeypatch):
    monkeypatch.setattr(agent, "SENT_CONFIG", base64.b64encode(config_text().encode()).decode())
    code, _, err = agent_run("start", "--entry", "e1", "--dry-run")
    assert code == 1 and "not installed" in err
    assert not (install / "output" / "run1").exists()
    monkeypatch.setattr(agent, "venv_python", lambda: Path(PYTHON))
    monkeypatch.setenv("PYTHONPATH", str(APP))
    code, _, err = agent_run("start", "--entry", "e1", "--dry-run")  # the real check: no dataset folder here
    assert code == 1 and "Dataset folder not found" in err


def test_the_real_check_runs_the_trainers_cli_in_the_venvs_python(install, monkeypatch):
    make_dataset(install)
    monkeypatch.setattr(agent, "venv_python", lambda: Path(PYTHON))
    monkeypatch.setenv("PYTHONPATH", str(APP))
    monkeypatch.setattr(agent, "SENT_CONFIG", base64.b64encode(config_text("run7").encode()).decode())
    code, plan, err = agent_run("start", "--dry-run")
    assert code == 0, err
    assert plan["job"] == "run7" and plan["steps"] == 10 and plan["arch"] == "acestep15-base" and plan["dry_run"]
    assert sorted(p.name for p in (install / "output").iterdir()) == []  # the check created nothing
    sa3 = config_text("run8", family="stableaudio3", model={"variant": "small-music-base"})
    monkeypatch.setattr(agent, "SENT_CONFIG", base64.b64encode(sa3.encode()).decode())
    code, _, err = agent_run("start", "--dry-run")
    assert code == 1 and "licence" in err.lower() or "license" in err.lower()


# ---------------------------------------------------------------- stop and the queue


def test_stop_asks_politely_or_kills_and_refuses_when_nothing_runs_or_another_job_runs(fake_start, install):
    assert agent_run("stop")[0] == 1
    assert fake_start("run1", "e1")[0] == 0
    code, _, err = agent_run("stop", "--job", "other")
    assert code == 1 and "not the running job" in err and not (install / "output" / "run1" / "STOP").exists()
    code, reply, _ = agent_run("stop", "--job", "run1")
    assert code == 0 and reply["state"] == "stopping" and (install / "output" / "run1" / "STOP").is_file()
    deadline = time.time() + 20
    while time.time() < deadline and agent.busy()["busy"]:
        time.sleep(0.1)
    assert agent.busy()["busy"] is False
    assert agent_run("snapshot")[1]["jobs"][0]["state"] == "ended"  # MT "stopped" is "ended"
    (install / "output" / "run1" / "STOP").unlink()
    assert fake_start("run2", "e2")[0] == 0
    code, reply, _ = agent_run("stop", "--kill")
    assert code == 0 and reply["state"] == "killed"
    deadline = time.time() + 20
    while time.time() < deadline and agent.busy()["busy"]:
        time.sleep(0.1)
    assert agent.busy()["busy"] is False


def test_a_started_run_is_listed_before_its_status_exists(install):
    d = install / "output" / "run9"
    d.mkdir()
    (d / "remote_entry.json").write_text(json.dumps({"entry": "e9", "started": 1.0}), encoding="utf-8")
    line = agent_run("snapshot")[1]["jobs"][0]
    assert line["job"] == "run9" and line["entry"] == "e9" and line["state"] == "ended" and line["run_id"] is None


def test_the_queue_is_always_empty(install):
    for action in ("show", "pause", "resume"):
        code, data, _ = agent_run("queue", action)
        assert code == 0 and data == {"paused": False, "waiting": [], "recent": []}
    assert agent_run("queue", "remove", "abc")[0] == 1
    assert agent_run("queue")[1]["waiting"] == []


# ---------------------------------------------------------------- files


def make_finished_run(root, job="j", name="n"):
    d = write_run(root, job, "done", exports={"lora": f"{name}.safetensors", "peft_folder": f"{name}_peft"})
    files = {"config.yaml": "c", "run_config.json": json.dumps({"name": name}), "train.log": "log",
             "remote_entry.json": "{}", "checkpoints/probes_state.json": "{}",
             "checkpoints/checkpoint-000005/state.json": "{}", "checkpoints/checkpoint-000005/lora.bin": "l",
             "checkpoints/checkpoint-000010/state.json": "{}", "samples/step-000005/a.wav": "w",
             "samples/step-000010/a.wav": "w", f"{name}.safetensors": "s", f"{name}_sa3.safetensors": "s",
             f"{name}.NOTICE.txt": "n", f"{name}.LICENSE.md": "l", f"{name}_peft/adapter_config.json": "{}",
             f"{name}_peft/adapter.safetensors": "a", "other.txt": "o", ".hidden": "h", "x.part": "p",
             "state_1/s.bin": "keep me in the tree"}
    for rel, text in files.items():
        p = d / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(text, encoding="utf-8")
    return d


def listed(*args):
    code, data, _ = agent_run("files", *args)
    assert code == 0
    return {f["path"] for f in data["files"]}, data


def test_files_kinds_are_what_the_fleets_download_kinds_name(install):
    make_finished_run(install)
    logs, data = listed("j")
    assert logs == {"j/status.json", "j/config.yaml", "j/run_config.json", "j/train.log", "j/checkpoints/probes_state.json"}
    assert data["base"] == str((install / "output").resolve()) and all({"path", "size", "mtime"} == set(f) for f in data["files"])
    assert listed("j", "--what", "samples")[0] == {"j/samples/step-000005/a.wav", "j/samples/step-000010/a.wav"}
    assert listed("j", "--what", "samples", "--step", "10")[0] == {"j/samples/step-000010/a.wav"}
    assert listed("j", "--what", "exports")[0] == {"j/n.safetensors", "j/n_sa3.safetensors", "j/n.NOTICE.txt",
                                                   "j/n.LICENSE.md", "j/n_peft/adapter_config.json",
                                                   "j/n_peft/adapter.safetensors"}
    cps = listed("j", "--what", "checkpoints")[0]
    assert cps == {"j/checkpoints/checkpoint-000005/state.json", "j/checkpoints/checkpoint-000005/lora.bin",
                   "j/checkpoints/checkpoint-000010/state.json"}
    assert listed("j", "--what", "checkpoints", "--step", "5")[0] == {"j/checkpoints/checkpoint-000005/state.json",
                                                                      "j/checkpoints/checkpoint-000005/lora.bin"}
    both = listed("j", "--what", "logs", "--what", "samples")[0]
    assert "j/train.log" in both and "j/samples/step-000005/a.wav" in both and "j/n.safetensors" not in both
    everything = listed("j", "--what", "all")[0]
    assert "j/n.safetensors" in everything and "j/other.txt" not in everything


def test_the_tree_is_every_visible_file_and_cannot_be_mixed(install):
    make_finished_run(install)
    tree, _ = listed("j", "--what", "tree")
    assert "j/other.txt" in tree and "j/checkpoints/checkpoint-000010/state.json" in tree
    assert "j/state_1/s.bin" not in tree  # RT's rule stays: state_* folders are left out
    assert "j/checkpoints/checkpoint-000005/lora.bin" in tree  # MT's checkpoints are in the tree
    assert "j/.hidden" not in tree and "j/x.part" not in tree
    assert agent_run("files", "j", "--what", "tree", "--what", "logs")[0] == 1


@pytest.mark.skipif(sys.platform == "win32", reason="symbolic links need a privilege on Windows")
def test_a_link_that_leads_out_of_the_run_is_never_listed(install):
    d = make_finished_run(install)
    secret = install / "secret.txt"
    secret.write_text("s", encoding="utf-8")
    (d / "samples" / "leak.wav").symlink_to(secret)
    (d / "checkpoints" / "probes_state.json").unlink()
    (d / "checkpoints" / "probes_state.json").symlink_to(secret)
    assert not any("leak" in p or "probes_state" in p for p in listed("j", "--what", "samples", "--what", "logs")[0])
    assert not any("leak" in p for p in listed("j", "--what", "tree")[0])


def test_exports_named_by_status_json_are_listed_only_when_they_stay_inside_the_run(install):
    d = write_run(install, "j", "done", exports={"lora": "../../outside.safetensors", "a": "/etc/passwd", "b": "c:\\x",
                                                 "c": "ok.safetensors"})
    (d / "ok.safetensors").write_text("x", encoding="utf-8")
    (install / "outside.safetensors").write_text("x", encoding="utf-8")
    assert listed("j", "--what", "exports")[0] == {"j/ok.safetensors"}


# ---------------------------------------------------------------- update (a real local git repository)


def git(cwd, *args):
    env = dict(os.environ, GIT_AUTHOR_NAME="t", GIT_AUTHOR_EMAIL="t@t", GIT_COMMITTER_NAME="t", GIT_COMMITTER_EMAIL="t@t")
    return subprocess.run(["git", *args], cwd=str(cwd), env=env, capture_output=True, text=True, check=True).stdout.strip()


def make_origin(root, prefix="", branch="app/music-trainer"):
    origin = root / "origin"
    origin.mkdir()
    git(origin, "init", "-q", "-b", branch)
    app = origin / prefix if prefix else origin
    (app / "rulzmusic").mkdir(parents=True)
    (app / "rulzmusic" / "__init__.py").write_text('__version__ = "1.0.0"\n', encoding="utf-8")
    (app / "requirements.txt").write_text("torch>=2.9\nnumpy\n", encoding="utf-8")
    git(origin, "add", "-A")
    git(origin, "commit", "-q", "-m", "one")
    return origin


def advance(origin, prefix="", version="1.1.0", requirements=None):
    app = origin / prefix if prefix else origin
    (app / "rulzmusic" / "__init__.py").write_text(f'__version__ = "{version}"\n', encoding="utf-8")
    if requirements is not None:
        (app / "requirements.txt").write_text(requirements, encoding="utf-8")
    git(origin, "add", "-A")
    git(origin, "commit", "-q", "-m", "two")


@pytest.mark.parametrize("prefix", ["", "apps/rulz-music-trainer"])
def test_update_checks_and_updates_the_checkout_even_when_the_app_is_a_subfolder_of_it(tmp_path, monkeypatch, prefix):
    origin = make_origin(tmp_path, prefix)
    clone = tmp_path / "clone"
    git(tmp_path, "clone", "-q", str(origin), str(clone))
    app = clone / prefix if prefix else clone
    (app / "output").mkdir()
    monkeypatch.chdir(app)
    monkeypatch.setattr(agent, "webui_running", lambda: True)
    monkeypatch.setattr(agent, "supervisorctl", lambda: None)
    code, plan, err = agent_run("update", "--check")
    assert code == 0, err
    assert plan["up_to_date"] is True and plan["behind"] == 0 and plan["prefix"] == (prefix + "/" if prefix else "")
    assert plan["current"]["version"] == "1.0.0" and plan["latest"]["version"] == "1.0.0" and plan["busy"]["busy"] is False
    advance(origin, prefix, "1.1.0")
    code, plan, _ = agent_run("update", "--check")
    assert plan["behind"] == 1 and plan["latest"]["version"] == "1.1.0" and plan["installs"] is False
    assert plan["branch"] == "app/music-trainer"
    code, rec, err = agent_run("update")
    assert code == 0, err
    assert rec["state"] == "done" and rec["restarted"] is False and "supervisorctl" in rec["note"]
    assert (app / "rulzmusic" / "__init__.py").read_text(encoding="utf-8") == '__version__ = "1.1.0"\n'
    assert agent_run("update")[1]["state"] == "current"
    advance(origin, prefix, "1.2.0", "torch>=2.10\nnumpy\nmutagen\n")  # requirements changed: they are installed again
    assert agent_run("update", "--check")[1]["installs"] is True
    code, _, err = agent_run("update")
    assert code == 1  # no venv here: the install is not finished, said so, nothing half done
    assert "venv" in json.loads((app / "output" / "_update.json").read_text())["error"]


def test_update_refuses_while_a_job_runs_when_files_changed_and_outside_any_checkout(tmp_path, monkeypatch):
    origin = make_origin(tmp_path)
    clone = tmp_path / "clone"
    git(tmp_path, "clone", "-q", str(origin), str(clone))
    (clone / "output").mkdir()
    monkeypatch.chdir(clone)
    monkeypatch.setattr(agent, "webui_running", lambda: True)
    monkeypatch.setattr(agent, "supervisorctl", lambda: None)
    advance(origin)
    proc = sleeper()
    try:
        record(clone, ".webui_job.json", proc.pid, clone / "output" / "j")
        (clone / "output" / "j").mkdir()
        code, _, err = agent_run("update")
        assert code == 1 and "an update changes the code under it" in err
    finally:
        proc.kill()
        proc.wait()
    (clone / ".webui_job.json").unlink()
    (clone / "rulzmusic" / "__init__.py").write_text("# edited here\n", encoding="utf-8")
    code, _, err = agent_run("update")
    assert code == 1 and "changed here" in err
    assert agent_run("update", "--discard")[0] == 0
    bare = tmp_path / "plain"
    bare.mkdir()
    monkeypatch.chdir(bare)
    code, _, err = agent_run("update", "--check")
    assert code == 1 and "no git checkout" in err and not (bare / ".git").exists()  # nothing is ever initialised


def test_requirements_without_torch_lines(tmp_path):
    req = tmp_path / "requirements.txt"
    req.write_text("torch>=2.9\nTorchaudio\nnumpy\n# torch is a comment word\n  torchvision\nsafetensors>=0.6\n", encoding="utf-8")
    assert agent.requirements_without_torch(req) == ["numpy", "# torch is a comment word", "safetensors>=0.6"]


# ---------------------------------------------------------------- webui, identity, fallbacks, the piped agent


def test_the_portal_entry_is_ours_and_never_rts():
    yaml = pytest.importorskip("yaml")
    text = yaml.safe_dump({"applications": {"Instance Portal": {"external_port": 1111},
                                            "RulzTrainer": {"external_port": 7870, "name": "RulzTrainer"},
                                            "RulzMusic": {"external_port": 17999, "open_path": "/x", "name": "RulzMusic"}}})
    assert agent.portal_entry(text) == (17999, "/x")
    only_rt = yaml.safe_dump({"applications": {"RulzTrainer": {"external_port": 7870, "name": "RulzTrainer"}}})
    assert agent.portal_entry(only_rt) == (ident.PORT, "/")
    config = f"localhost:7870:17870:/:RulzTrainer|localhost:7881:17880:/music:{ident.PORTAL_NAME}"
    assert agent.portal_entry("", config) == (7881, "/music")
    assert agent.portal_entry("", "localhost:7870:17870:/:RulzTrainer") == (ident.PORT, "/")
    assert agent.PORTAL_PORT == ident.PORT


def test_the_agents_names_come_from_the_identity():
    assert agent.WEBUI_SERVICE == ident.SERVICE and agent.WATCH_PROGRAM_NAME == ident.WATCH_SERVICE
    assert agent.WATCH_CONF.name == f"{ident.WATCH_SERVICE}.conf"
    assert [Path(t).name for _, t, _ in agent.SUPERVISOR_FILES] == [f"{ident.SERVICE}-webui.sh", f"{ident.SERVICE}.conf"]
    src = (APP / "scripts" / "vast" / "rulz_agent.py").read_text(encoding="utf-8")
    assert src.count('SENT_CONFIG = ""') == 1  # the slot rulz_remote.py replaces: once, the assignment itself
    assert src.splitlines()[0].startswith("# Copied from rulztrainer 4.12.1 ")
    assert src.splitlines()[1].startswith("# Adapted for RulZ Music Trainer: ")
    assert all(ord(c) < 128 for c in src)  # ASCII, as piped
    body = "\n".join(line for line in src.splitlines()[2:]  # past the two header lines (they name the source)
                     if "MT: RT-side" not in line)  # review F2b: RulZ AI Trainer's run beside ours, read only
    for banned in ("rulztrainer.", "RulzTrainer", "test-start", "_queue.json", "TrainQueue"):
        assert banned not in body, banned


def test_proc_stat_and_pid_alive_without_psutil_read_proc(tmp_path, monkeypatch):
    proc = tmp_path / "proc"
    (proc / "42").mkdir(parents=True)
    (proc / "43").mkdir()
    (proc / "stat").write_text("cpu 1 2 3\nbtime 1000\n", encoding="utf-8")
    # field 20 after the ")" is the start time in ticks; the command name may hold spaces and brackets
    stat = "42 (my (odd) job) {state} " + " ".join(["0"] * 18) + " 500 0 0\n"
    (proc / "42" / "stat").write_text(stat.format(state="S"), encoding="utf-8")
    (proc / "43" / "stat").write_text(stat.format(state="Z").replace("42", "43", 1), encoding="utf-8")
    monkeypatch.setattr(watch, "clk_tck", lambda: 100)
    assert watch.proc_stat(42, str(proc)) == ("S", 1005.0)
    assert watch.proc_stat(99, str(proc)) is None and watch.proc_stat("x", str(proc)) is None
    monkeypatch.setitem(sys.modules, "psutil", None)  # import psutil now raises ImportError
    assert watch.pid_alive(42, None, 1.0, str(proc)) is True
    assert watch.pid_alive(42, 1005.9, 1.0, str(proc)) is True  # within 2 s
    assert watch.pid_alive(42, 1100.0, 1.0, str(proc)) is False  # another process with that pid
    assert watch.pid_alive(43, None, 1.0, str(proc)) is False  # a finished job nobody reaped: not running
    assert watch.pid_alive(99, None, 1.0, str(proc)) is False
    stub = agent.live_process(os.getpid())
    assert stub is not None and hasattr(stub, "terminate") and stub.children(recursive=True) == []
    assert agent.live_process(999999999) is None
    assert list(agent.process_cmdlines()) is not None


@pytest.mark.skipif(os.name != "nt", reason="the Windows path of pid_alive")
def test_pid_alive_never_sends_ctrl_c_on_windows(tmp_path, monkeypatch):
    """CI 2026-11-30: os.kill(pid, 0) is CTRL_C_EVENT on Windows and interrupted the whole pytest run."""
    def no_kill(*a, **k):
        raise AssertionError("os.kill called on Windows")

    monkeypatch.setitem(sys.modules, "psutil", None)
    monkeypatch.setattr(os, "kill", no_kill)
    none = str(tmp_path / "no-proc")
    assert watch.pid_alive(os.getpid(), None, 1.0, none) is True
    assert watch.pid_alive(999999999, None, 1.0, none) is False


def test_the_agent_as_it_is_piped_finds_its_identity_in_the_install_and_says_when_it_is_not_one(tmp_path):
    source = (APP / "scripts" / "vast" / "rulz_agent.py").read_bytes()
    install = tmp_path / "install"
    (install / "scripts" / "vast").mkdir(parents=True)
    (install / "output").mkdir()
    shutil.copy(APP / "scripts" / "vast" / "music_identity.py", install / "scripts" / "vast" / "music_identity.py")
    env = {k: v for k, v in os.environ.items() if k != "PYTHONPATH"}
    done = subprocess.run([PYTHON, "-", "queue"], input=source, cwd=str(install), capture_output=True, env=env, timeout=120)
    assert done.returncode == 0, done.stderr.decode()
    assert json.loads(done.stdout) == {"paused": False, "waiting": [], "recent": []}
    done = subprocess.run([PYTHON, "-", "queue"], input=source, cwd=str(tmp_path), capture_output=True, env=env, timeout=120)
    assert done.returncode != 0 and b"not a RulZ Music Trainer install" in done.stderr


def test_the_scripts_of_the_install_use_the_identitys_names_and_are_clean(tmp_path):
    folder = APP / "scripts" / "vast"
    texts = {n: (folder / n).read_bytes() for n in ("provision_music.sh", "rulzmusic-webui.sh", "rulzmusic.conf",
                                                    "create_template_music.sh")}
    for name, data in texts.items():
        assert b"\r" not in data, f"{name} has CR line endings (it runs in Linux)"
        assert b"rulztrainer" not in data.lower() and b"RulzTrainer" not in data, name
        assert b"provision.sh" not in data, name  # RulZ AI Trainer's own script name
    provision, webui, conf, template = (texts[n].decode() for n in texts)
    assert f"/workspace/{Path(ident.REMOTE_DIR).name}" == ident.REMOTE_DIR
    assert 'DIR="${WORKSPACE}/' + Path(ident.REMOTE_DIR).name + '"' in provision
    assert f'SERVICE="{ident.SERVICE}"' in provision and f"[program:{ident.SERVICE}]" in conf
    assert f"/opt/supervisor-scripts/{ident.SERVICE}-webui.sh" in conf
    assert f'"{ident.PORTAL_NAME}"' in webui and f"--port \"${{RULZMUSIC_PORT:-{ident.PORTAL_INTERNAL_PORT}}}\"" in webui
    assert "--host 127.0.0.1" in webui and "--open" not in webui and "VAST_INSTANCE=1" in webui
    assert f'HF_HOME="${{WORKSPACE:-/workspace}}/{Path(ident.HF_HOME).name}"' in webui
    assert ident.HF_HOME == "/workspace/.hf_home"
    for var in ("RULZMUSIC_REPO", "RULZMUSIC_BRANCH", "RULZMUSIC_SUBDIR"):
        assert var in provision
    assert ident.REPO in provision and f"app/music-trainer" in provision and ident.BRANCH == "app/music-trainer"
    assert ident.PROVISION_SCRIPT in template and f"localhost:{ident.PORT}:{ident.PORTAL_INTERNAL_PORT}:/:{ident.PORTAL_NAME}" in template
    assert f"-e OPEN_BUTTON_PORT={ident.PORT}" in template
    for text in (provision, template):  # no env name that RulZ AI Trainer's recognition would take for its own
        assert not re.search(r"\bRULZ_[A-Z_]+=", text) and "-e RULZ_" not in text
    order = [provision.index(x) for x in ("git clone", "-m venv", "pip install", "import torch", "touch \"${DIR}/.provisioned\"")]
    assert order == sorted(order)  # the mark comes last, after the import check
    assert provision.rstrip().splitlines()[-2].startswith('touch "${DIR}/.provisioned"')
    assert "verb=(create template)" in template and 'cmd=(vastai "${verb[@]}"' in template
    # 0.9.0: the tag goes in separately (vast.ai joins image and tag: a tag in both made every start fail with
    # "invalid reference format")
    assert '--image "$IMAGE" --image_tag "$IMAGE_TAG"' in template
    assert 'IMAGE="${IMAGE:-vastai/pytorch}"' in template
    tail = template.split("cmd=(")[1].split(")\n", 1)[1]
    assert tail.strip() == "printf '%q ' \"${cmd[@]}\"; echo"  # prints, never runs it


def _real_bash() -> str | None:
    """A bash that runs scripts here. On Windows the bash on PATH may be System32's WSL launcher (CI 2026-11-30: it
    printed "install a distro" and failed), so Git's bash is looked for instead; None when there is no usable one."""
    found = shutil.which("bash")
    if os.name != "nt":
        return found
    if found and "system32" not in found.lower() and "windowsapps" not in found.lower():
        return found
    git = shutil.which("git")
    candidates = [Path(git).resolve().parents[1] / "bin" / "bash.exe"] if git else []
    candidates.append(Path(os.environ.get("ProgramFiles", r"C:\Program Files")) / "Git" / "bin" / "bash.exe")
    return next((str(c) for c in candidates if c.is_file()), None)


BASH = _real_bash()


@pytest.mark.skipif(BASH is None, reason="needs bash (not the WSL launcher)")
def test_the_scripts_parse_and_the_template_command_is_only_printed(tmp_path):
    folder = APP / "scripts" / "vast"
    for name in ("provision_music.sh", "rulzmusic-webui.sh", "create_template_music.sh"):
        done = subprocess.run([BASH, "-n", str(folder / name)], capture_output=True)
        assert done.returncode == 0, (name, done.stderr)
    fake_bin = tmp_path / "bin"
    fake_bin.mkdir()
    marker = tmp_path / "ran"
    (fake_bin / "vastai").write_text(f"#!/bin/sh\necho ran > {marker.as_posix()}\n", encoding="utf-8", newline="\n")
    os.chmod(fake_bin / "vastai", 0o755)
    done = subprocess.run([BASH, str(folder / "create_template_music.sh")], capture_output=True, text=True,
                          env=dict(os.environ, PATH=str(fake_bin) + os.pathsep + os.environ["PATH"]))
    assert done.returncode == 0 and done.stdout.startswith("vastai create template")
    assert not marker.exists() and ident.PROVISION_SCRIPT in done.stdout


# ---------------------------------------------------------------- review fixes: a RulZ AI Trainer run beside us, arriving


def test_busy_sees_a_rulz_trainer_run_on_the_same_instance(install, tmp_path, monkeypatch):  # review F2b
    rt = tmp_path / "RulzTrainer"
    monkeypatch.setattr(watch, "RT_ROOT", rt)
    assert agent.busy()["busy"] is False  # no RulZ AI Trainer install: nothing
    rt.mkdir()
    assert agent.busy()["busy"] is False  # an install with no files: nothing
    (rt / ".webui_job.json").write_text("not json", encoding="utf-8")
    assert agent.busy()["busy"] is False  # unreadable: nothing
    proc = sleeper()
    try:
        import psutil

        created = psutil.Process(proc.pid).create_time()
        record(rt, ".webui_job.json", proc.pid, create_time=created)
        what = agent.busy()["what"]
        assert [w["kind"] for w in what] == ["rulz-trainer"] and what[0]["pid"] == proc.pid
        record(rt, ".webui_job.json", proc.pid, create_time=created + 30)  # a reused pid is not RT's run
        assert agent.busy()["busy"] is False
    finally:
        proc.kill()
        proc.wait()
    (rt / "output").mkdir()
    (rt / "output" / "_queue.json").write_text(json.dumps({"paused": False, "waiting": [{"id": "a"}]}),
                                               encoding="utf-8")
    monkeypatch.setattr(watch, "rt_webui_running", lambda root: False)
    assert agent.busy()["busy"] is False  # waiting runs, but no WebUI there to start them
    monkeypatch.setattr(watch, "rt_webui_running", lambda root: True)
    assert [w["kind"] for w in agent.busy()["what"]] == ["rulz-trainer-queue"]
    (rt / "output" / "_queue.json").write_text(json.dumps({"waiting": []}), encoding="utf-8")
    assert agent.busy()["busy"] is False


@pytest.mark.parametrize("args, where, running", [
    (["webui.py", "--port", "7870"], "rt", True), (["-m", "webui", "--port", "7870"], "rt", True),
    (["-m", "webui", "--port", "7871"], "mt", False), (["-m", "webuix"], "rt", False), (["-c", "webui"], "rt", False)])
def test_a_rulz_trainer_webui_is_seen_however_it_was_started(tmp_path, monkeypatch, args, where, running):
    """Its run_webui.sh runs `python -m webui`, the instance's service `python webui.py`; this app's own WebUI has the
    same command line in another folder."""
    import psutil

    for name in ("rt", "mt"):
        (tmp_path / name).mkdir()
    proc = SimpleNamespace(info={"cmdline": ["/opt/venv/bin/python", *args]}, cwd=lambda: str(tmp_path / where))
    monkeypatch.setattr(psutil, "process_iter", lambda attrs=None: iter([SimpleNamespace(info={"cmdline": None}), proc]))
    assert watch.rt_webui_running(tmp_path / "rt") is running


def test_the_snapshot_says_whether_files_are_arriving_and_busy_does_not(install, monkeypatch):  # review F1
    monkeypatch.setattr(watch, "provisioning", lambda root, now: False)
    agent_run("snapshot")
    code, out, _ = agent_run("snapshot")
    snap = out
    assert code == 0 and snap["arriving"] is False
    sent = install / "models" / "sent" / "0123456789ab"
    sent.mkdir(parents=True)
    (sent / "big.safetensors.part").write_bytes(b"x" * 10)  # an upload going on
    code, out, _ = agent_run("snapshot")
    snap = out
    assert snap["arriving"] is True and snap["busy"]["busy"] is False  # a send's own upload never blocks its start
    old = time.time() - 3600
    os.utime(sent / "big.safetensors.part", (old, old))
    for p in (sent, sent.parent):
        os.utime(p, (old, old))
    assert watch.arriving_now(install, now=time.time() + 3600) is False


# ---------------------------------------------------------------- races (0.9.0): start --race, snapshot races, stop --race

RACE_BASE = {"family": "acestep15", "dataset": "datasets/ds", "output_dir": "output/r1", "name": "r1",
             "model": {"variant": "base", "rank": 8, "alpha": 16.0}, "train": {"steps": 10, "lr": 1e-4},
             "probes": {"seeds": 1, "held_out": []}}
RUNS = ["r1-lr-0p0001", "r1-lr-0p0002"]


def race_request(name="r1", runs=None, **race):
    return json.dumps({"config": dict(RACE_BASE, name=name, output_dir=f"output/{name}"),
                       "race": dict({"name": name, "setting": "lr", "values": ["1e-4", "2e-4"]}, **race),
                       "runs": RUNS if runs is None else runs})


@pytest.fixture
def race_start(install, monkeypatch):
    """start --race with the real helper (`-m rulzmusic.race --make`) and the real runner, whose trainer is tests/
    fake_trainer.py (RULZ_RACE_TRAINER): "wait" runs until their folder gets a STOP."""
    make_dataset(install)
    monkeypatch.setattr(agent, "venv_python", lambda: Path(PYTHON))
    checked = []

    def check(config):  # the trainer's own --check, canned (it imports torch); what it was given is kept
        cfg = json.loads(config)
        checked.append(cfg)
        return dict(FACTS, job=cfg["name"], output_dir=cfg["output_dir"])

    monkeypatch.setattr(agent, "run_check", check)
    monkeypatch.setattr(agent, "START_SETTLE", 0.3)
    monkeypatch.setenv("PYTHONPATH", str(APP))
    monkeypatch.setenv(agent_trainer_env(), json.dumps([PYTHON, str(FAKE), "{job_dir}", "wait"]))

    def send(entry="e1", text=None, *flags):
        monkeypatch.setattr(agent, "SENT_CONFIG", base64.b64encode((text or race_request()).encode()).decode())
        return agent_run("start", *(["--entry", entry] if entry else []), "--race", *flags)

    send.checked = checked
    yield send
    for item in agent.busy()["what"]:  # nothing may outlive a test
        try:
            agent.live_process(item["pid"]).kill()
        except Exception:  # noqa: BLE001
            pass
    time.sleep(0.2)


def agent_trainer_env():
    from rulzmusic import race

    return race.TRAINER_ENV


def wait_for(fn, seconds=30.0):
    end = time.time() + seconds
    while time.time() < end:
        if fn():
            return True
        time.sleep(0.1)
    return False


def snapshot_race(name="r1"):
    return next((r for r in agent_run("snapshot")[1]["races"] if r["name"] == name), None)


def test_start_race_writes_the_entry_first_makes_the_names_and_records_the_runner(race_start, install, monkeypatch):
    seen = {}
    real = agent.spawn_trainer

    def spy(command, log_path, env):
        seen["marker"] = json.loads((install / "output" / "r1" / "remote_entry.json").read_text(encoding="utf-8"))
        seen["race_json"] = (install / "output" / "r1" / "race.json").is_file()
        seen["command"] = command
        return real(command, log_path, env)

    monkeypatch.setattr(agent, "spawn_trainer", spy)
    code, reply, err = race_start("e1")
    assert code == 0, err
    assert reply["race"] == "r1" and reply["runs"] == RUNS and isinstance(reply["pid"], int) and set(reply) == {
        "race", "runs", "pid"}
    assert seen["marker"]["entry"] == "e1" and seen["race_json"] is True  # on disk before the runner starts
    assert seen["command"][1:] == ["-m", "rulzmusic.race", "output/r1"]  # a list: no shell string with config values
    rec = json.loads((install / ".webui_race_job.json").read_text(encoding="utf-8"))  # jobs.RaceJob's record shape
    assert set(rec) == {"pid", "job_dir", "started", "create_time"} and rec["pid"] == reply["pid"]
    assert Path(rec["job_dir"]) == (install / "output" / "r1").absolute()
    assert not (install / ".webui_job.lock").exists()
    race = json.loads((install / "output" / "r1" / "race.json").read_text(encoding="utf-8"))
    assert race["setting"] == "lr" and [r["name"] for r in race["runs"]] == RUNS
    for name, lr in zip(RUNS, (1e-4, 2e-4)):  # one folder per value, each with its config
        text = (install / "output" / name / "config.yaml").read_text(encoding="utf-8")
        assert f"name: {name}" in text and f"lr: {lr}" in text
    assert wait_for(lambda: (snapshot_race() or {}).get("current") == RUNS[0])
    assert wait_for((install / "output" / RUNS[0] / "status.json").is_file)  # (its trainer is up: now it is a job)
    row = snapshot_race()
    assert row["state"] == "running" and row["entry"] == "e1" and [r["name"] for r in row["runs"]] == RUNS
    assert {r["name"]: r["state"] for r in row["runs"]} == {RUNS[0]: "running", RUNS[1]: "pending"}
    snap = agent_run("snapshot")[1]
    assert snap["busy"]["busy"] is True and any(j["job"] == RUNS[0] and j["state"] == "running" for j in snap["jobs"])
    assert "r1" not in [j["job"] for j in snap["jobs"]]  # the race folder is a race, not a job


def test_start_race_is_refused_while_busy_or_started_before_and_leaves_nothing(race_start, install):
    assert race_start("e1")[0] == 0
    code, reply, err = race_start("e2", race_request("r2", runs=["r2-lr-0p0001", "r2-lr-0p0002"]))
    assert code == 1 and "is running here" in err and reply["error"].startswith("race")
    assert not (install / "output" / "r2").exists() and not (install / "output" / "r2-lr-0p0001").exists()
    assert agent_run("stop", "--race", "r1")[0] == 0
    assert wait_for(lambda: not agent.busy()["busy"])
    code, reply, err = race_start("e1", race_request("r3", runs=["r3-lr-0p0001", "r3-lr-0p0002"]))  # same entry, again
    assert code == 1 and "Entry e1 already has a run here" in reply["error"] and "r1" in reply["error"]
    assert not (install / "output" / "r3").exists()
    assert not (install / ".webui_job.lock").exists()


def test_start_race_refuses_when_the_names_differ_and_writes_nothing(race_start, install):
    before = {p.name for p in (install / "output").iterdir()}
    code, reply, err = race_start("e1", race_request(runs=["r1-lr-0p0001", "something-else"]))
    assert code == 1 and "[refused]" in err and "nothing was started" in reply["error"] and "r1-lr-0p0002" in reply["error"]
    assert {p.name for p in (install / "output").iterdir()} == before  # no race folder, no run folder, no marker
    assert not (install / ".webui_race_job.json").exists() and not agent.busy()["busy"]
    taken = install / "output" / "r1-lr-0p0002"
    taken.mkdir()
    (taken / "old.txt").write_text("x", encoding="utf-8")  # a name taken on the instance: refused as well
    code, reply, _ = race_start("e1")
    assert code == 1 and "already in use" in reply["error"] and not (install / "output" / "r1").exists()


def test_start_race_needs_an_entry_and_a_readable_request(race_start, install, monkeypatch):
    assert race_start("", race_request())[0] == 1
    for text in ("not json", "[]", json.dumps({"config": {}}), json.dumps({"config": {}, "race": {"name": "a b",
                 "setting": "lr", "values": []}, "runs": ["x"]}), race_request(runs=[])):
        code, reply, _ = race_start("e1", text)
        assert code == 1 and reply["error"], text
    code, _, err = race_start("e1", None, "--preset", "x")
    assert code == 1 and "--preset is not supported with --race" in err
    assert not (install / "output" / "r1").exists()
    monkeypatch.setattr(agent, "SENT_CONFIG", "")  # no slot: the request comes on stdin
    monkeypatch.setattr(sys, "stdin", io.StringIO(race_request()))
    code, reply, err = agent_run("start", "--entry", "e7", "--race")
    assert code == 0, err
    assert reply["race"] == "r1"


def test_start_race_without_the_install_says_not_installed(install, monkeypatch):
    monkeypatch.setattr(agent, "venv_python", lambda: install / "venv" / "bin" / "python")
    monkeypatch.setattr(agent, "SENT_CONFIG", base64.b64encode(race_request().encode()).decode())
    code, reply, err = agent_run("start", "--entry", "e1", "--race")
    assert code == 1 and "not installed" in reply["error"] and not (install / "output" / "r1").exists()


def test_a_start_that_cannot_spawn_leaves_nothing_that_refuses_the_retry(race_start, install, monkeypatch):
    def broken(command, log_path, env):
        raise OSError("no such program")

    monkeypatch.setattr(agent, "spawn_trainer", broken)
    code, reply, _ = race_start("e1")
    assert code == 1 and "Could not start the race" in reply["error"]
    assert not any((install / "output" / n).exists() for n in ["r1", *RUNS])
    monkeypatch.undo()
    assert not (install / ".webui_race_job.json").exists()


def test_stop_race_writes_stop_in_the_race_folder_and_the_race_ends_stopped(race_start, install):
    assert race_start("e1")[0] == 0
    assert wait_for(lambda: (snapshot_race() or {}).get("current") == RUNS[0])
    code, reply, err = agent_run("stop", "--race", "r1")
    assert code == 0, err
    assert reply == {"stopped": "r1"} and (install / "output" / "r1" / "STOP").is_file()
    assert wait_for(lambda: not agent.busy()["busy"])
    assert wait_for(lambda: (snapshot_race() or {}).get("state") == "ended")
    row = snapshot_race()
    assert {r["name"]: r["state"] for r in row["runs"]} == {RUNS[0]: "stopped", RUNS[1]: "stopped"}
    assert row["current"] is None
    code, _, err = agent_run("stop", "--race", "r1")  # over: nothing to stop
    assert code == 1 and "is not running" in err


def test_stop_race_refuses_names_that_are_not_races(install):
    write_run(install, "single")
    (install / "output" / "plain").mkdir()
    for name, needle in [("single", "not a race"), ("plain", "not a race"), ("missing", "not a race"),
                         ("..", "Not a race name"), ("../output", "Not a race name"), ("a/b", "Not a race name"),
                         ("", None)]:
        code, reply, err = agent_run("stop", "--race", name)
        if needle is None:  # an empty name is the plain stop: no job runs
            assert code == 1 and "No job running" in err
            continue
        assert code == 1 and needle in err, name
    assert not list((install / "output").rglob("STOP"))


def make_static_race(root, name="r1", state="done", run_states=("done", "done"), entry="e1"):
    d = root / "output" / name
    d.mkdir(parents=True)
    runs = [{"name": f"{name}-{i}", "value": i, "job_dir": str(root / "output" / f"{name}-{i}"), "state": s,
             "pid": None, "create_time": None} for i, s in enumerate(run_states)]
    (d / "race.json").write_text(json.dumps({"version": 1, "name": name, "setting": "lr", "values": [1, 2],
                                             "runs": runs, "state": state}), encoding="utf-8")
    (d / "status.json").write_text(json.dumps({"state": "done" if state == "done" else state, "step": 2, "steps": 2}),
                                   encoding="utf-8")
    (d / "race.log").write_text("log", encoding="utf-8")
    if entry:
        (d / "remote_entry.json").write_text(json.dumps({"entry": entry, "started": 1.0}), encoding="utf-8")
    for r in runs:
        write_run(root, r["name"], "done" if r["state"] == "done" else "stopped")
    return d


@pytest.mark.parametrize("raw, run_states, expected", [("done", ("done", "done"), "done"),
                                                       ("failed", ("failed", "failed"), "error"),
                                                       ("stopped", ("done", "stopped"), "ended"),
                                                       ("running", ("done", "pending"), "ended"),  # nothing alive behind it
                                                       ("pending", ("pending", "pending"), "ended")])
def test_the_snapshots_races_map_race_json_to_the_job_words(install, raw, run_states, expected):
    make_static_race(install, state=raw, run_states=run_states)
    snap = agent_run("snapshot")[1]
    assert [r["name"] for r in snap["races"]] == ["r1"]
    row = snap["races"][0]
    assert row["state"] == expected and row["entry"] == "e1" and row["current"] is None
    assert [r["state"] for r in row["runs"]] == list(run_states) and [r["name"] for r in row["runs"]] == ["r1-0", "r1-1"]
    assert {j["job"] for j in snap["jobs"]} == {"r1-0", "r1-1"}  # its runs are ordinary jobs, the race folder is not
    assert snap["races"] and not any(j["job"] == "r1" for j in agent_run("jobs")[1])


def test_the_snapshot_skips_a_folder_that_is_not_a_race(install):
    write_run(install, "single")
    (install / "output" / "broken").mkdir()
    (install / "output" / "broken" / "race.json").write_text("{half", encoding="utf-8")
    assert agent_run("snapshot")[1]["races"] == []


def test_a_race_folder_lists_race_json_and_status_json_only(install):
    d = make_static_race(install)
    (d / "STOP").write_text("", encoding="utf-8")
    (d / ".hidden").write_text("h", encoding="utf-8")
    for what in (["logs"], ["all"], ["tree"], ["samples"], ["exports"], ["checkpoints"]):
        args = ["files", "r1"]
        for w in what:
            args += ["--what", w]
        code, data, _ = agent_run(*args)
        assert code == 0 and {f["path"] for f in data["files"]} == {"r1/race.json", "r1/status.json"}, what
        assert data["base"] == str((install / "output").resolve())
    assert {f["path"].split("/")[0] for f in listed("r1-0")[1]["files"]} == {"r1-0"}  # a run lists as itself


def test_start_race_runs_the_trainers_check_on_the_base_config_first_and_a_refusal_stops_it(race_start, install, monkeypatch):
    text = json.dumps(dict(json.loads(race_request()), config=dict(RACE_BASE, race={"name": "r1"})))
    assert race_start("e1", text)[0] == 0
    assert len(race_start.checked) == 1 and "race" not in race_start.checked[0]  # the base config, as a single run's
    assert race_start.checked[0]["output_dir"] == "output/r1"
    assert agent_run("stop", "--race", "r1")[0] == 0
    assert wait_for(lambda: not agent.busy()["busy"])

    def refuse(config):
        raise agent.Refused("Dataset folder not found: datasets/ds")

    monkeypatch.setattr(agent, "run_check", refuse)
    code, reply, err = race_start("e2", race_request("r2", runs=["r2-lr-0p0001", "r2-lr-0p0002"]))
    assert code == 1 and reply["error"] == "Dataset folder not found: datasets/ds"  # the Fleet matches on these words
    assert not (install / "output" / "r2").exists() and not (install / "output" / "r2-lr-0p0001").exists()


def test_start_race_dry_run_checks_everything_and_starts_nothing(race_start, install):
    before = {p.name for p in (install / "output").iterdir()}
    code, plan, err = race_start("", None, "--dry-run")  # a dry run needs no entry
    assert code == 0, err
    assert plan["dry_run"] is True and plan["race"] == "r1" and plan["runs"] == RUNS and plan["job_running"] is False
    assert plan["arch"] == "acestep15-base" and plan["steps"] == 10 and plan["datasets"] == ["datasets/ds"]
    assert {p.name for p in (install / "output").iterdir()} == before and not (install / ".webui_race_job.json").exists()
    assert not (install / ".webui_job.lock").exists()
    code, reply, err = race_start("e1", race_request(runs=["r1-lr-0p0001", "other"]), "--dry-run")
    assert code == 1 and "nothing was started" in reply["error"]
    taken = install / "output" / "r1-lr-0p0002"
    taken.mkdir()
    (taken / "old.txt").write_text("x", encoding="utf-8")
    code, reply, _ = race_start("e1", None, "--dry-run")
    assert code == 1 and "already in use" in reply["error"]
    taken.joinpath("old.txt").unlink()
    taken.rmdir()
    assert race_start("e1")[0] == 0
    assert race_start("e1", None, "--dry-run")[0] == 1  # the entry has its race now
    code, plan, _ = race_start("e9", race_request("r4", runs=["r4-lr-0p0001", "r4-lr-0p0002"]), "--dry-run")
    assert code == 0 and plan["job_running"] is True  # a dry run says what runs here, as a single run's does


def test_files_of_a_race_whose_runner_died_at_once_are_listed_without_a_status_json(install):
    d = install / "output" / "r1"
    d.mkdir()
    (d / "race.json").write_text(json.dumps({"runs": [], "state": "failed"}), encoding="utf-8")
    code, data, _ = agent_run("files", "r1", "--what", "all")
    assert code == 0 and {f["path"] for f in data["files"]} == {"r1/race.json"}
