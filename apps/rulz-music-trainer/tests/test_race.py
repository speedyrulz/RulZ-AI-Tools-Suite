"""Races: value parsing, the run configs, the runner (with the fake trainer), RaceJob and active_run."""
import json
import subprocess
import sys
import threading
import time
from pathlib import Path

import psutil
import pytest
import yaml

from rulzmusic import race
from rulzmusic.webui import jobs, state

APP = Path(__file__).resolve().parents[1]
FAKE = str(Path(__file__).with_name("fake_trainer.py"))
FAILING = [sys.executable, "-c", "import sys; sys.exit(3)"]


def wait_for(fn, seconds=20.0):
    end = time.time() + seconds
    while time.time() < end:
        if fn():
            return True
        time.sleep(0.05)
    return False


@pytest.fixture(autouse=True)
def fixed_held_out(monkeypatch):
    from rulzmusic import probes

    monkeypatch.setattr(probes, "held_out_songs", lambda dataset, config_value=None, exclude=None: ["b.wav", "a.wav"][::-1])


def base_config(root, **over):
    cfg = {"family": "acestep15", "dataset": str(root / "ds"), "output_dir": str(root / "my-race"), "name": "my-race",
           "model": {"variant": "base", "rank": 8, "alpha": 16.0, "max_seconds": 30.0},
           "train": {"steps": 100, "lr": 1e-4, "timestep_mode": "reference"},
           "samples": {"every": 25}, "probes": {"seeds": 2, "held_out": None, "scores": ["clap"]}}
    cfg.update(over)
    return cfg


def make(tmp_path, setting="lr", values=("1e-4", "2e-4"), name="my-race", **over):
    return race.make_race(tmp_path, name, setting, list(race.parse_values(setting, ",".join(values))),
                          base_config(tmp_path, **over))


def trainer_for(modes, default="quick"):
    """A runner command: the fake trainer, in the mode `modes` gives for the run's folder name."""
    def command(config, job_dir):
        mode = modes.get(Path(job_dir).name, default)
        if mode == "fail":
            return FAILING
        return [sys.executable, FAKE, str(job_dir), mode]
    return command


# ---------------------------------------------------------------------------------------------------- parsing

def test_parse_values():
    assert race.parse_values("rank", "4, 8,16") == [4, 8, 16]
    assert race.parse_values("lr", "1e-4; 2e-4\n5e-5") == [1e-4, 2e-4, 5e-5]
    assert race.parse_values("max_seconds", "20, 30.5") == [20.0, 30.5]
    assert race.parse_values("timestep_mode", "Uniform, reference") == ["uniform", "reference"]
    assert race.parse_values("steps", "100,200,300,400") == [100, 200, 300, 400]


@pytest.mark.parametrize("setting,text,message", [
    ("rank", "8", "2 to 4"),
    ("rank", "4,8,16,32,64", "2 to 4"),
    ("rank", "8, 8", "twice"),
    ("rank", "8, 8.5", "whole number"),
    ("rank", "8, many", "not a number"),
    ("lr", "1e-4, 0", "above 0"),
    ("lr", "1e-4, -1", "above 0"),
    ("lr", "1e-4, nan", "usable"),
    ("timestep_mode", "reference, sideways", "timestep mode"),
    ("nothing", "1,2", "Unknown"),
])
def test_parse_values_errors(setting, text, message):
    with pytest.raises(ValueError, match=message):
        race.parse_values(setting, text)


def test_every_setting_has_label_type_note():
    for entry in race.RACE_SETTINGS.values():
        assert set(entry) == {"label", "type", "note"}
    assert "alpha" in race.RACE_SETTINGS["rank"]["note"].lower()


# ---------------------------------------------------------------------------------------------------- make_race

def test_make_race_writes_folders_and_configs(tmp_path):
    folder = make(tmp_path, "lr", ("1e-4", "2e-4"))
    assert folder == tmp_path / "my-race"
    data = race.read_race(folder)
    assert data["setting"] == "lr" and data["values"] == [1e-4, 2e-4] and data["state"] == "pending"
    assert [r["name"] for r in data["runs"]] == ["my-race-lr-0p0001", "my-race-lr-0p0002"]
    for run, value in zip(data["runs"], (1e-4, 2e-4)):
        run_dir = tmp_path / run["name"]
        assert run["job_dir"] == str(run_dir) and run["state"] == "pending" and run["pid"] is None
        cfg = yaml.safe_load((run_dir / "config.yaml").read_text(encoding="utf-8"))
        assert cfg["train"]["lr"] == value
        assert cfg["output_dir"] == str(run_dir) and cfg["name"] == run["name"]
        assert cfg["model"]["rank"] == 8 and cfg["train"]["steps"] == 100


def test_rank_race_keeps_the_alpha_ratio(tmp_path):
    folder = make(tmp_path, "rank", ("4", "16"))
    runs = race.read_race(folder)["runs"]
    cfgs = [yaml.safe_load((Path(r["job_dir"]) / "config.yaml").read_text(encoding="utf-8")) for r in runs]
    assert [(c["model"]["rank"], c["model"]["alpha"]) for c in cfgs] == [(4, 8), (16, 32)]
    assert race.read_race(folder)["base"]["model"]["rank"] == 8  # the base is untouched


@pytest.mark.parametrize("setting,values,path", [
    ("max_seconds", ("20", "40"), ("model", "max_seconds")),
    ("timestep_mode", ("uniform", "logit_normal"), ("train", "timestep_mode")),
    ("steps", ("50", "150"), ("train", "steps")),
])
def test_other_settings_land_in_their_config_path(tmp_path, setting, values, path):
    folder = make(tmp_path, setting, values)
    data = race.read_race(folder)
    for run, value in zip(data["runs"], data["values"]):
        cfg = yaml.safe_load((Path(run["job_dir"]) / "config.yaml").read_text(encoding="utf-8"))
        assert cfg[path[0]][path[1]] == value


def test_held_out_list_is_fixed_into_every_run(tmp_path):
    folder = make(tmp_path)
    data = race.read_race(folder)
    assert data["base"]["probes"]["held_out"] == ["a.wav", "b.wav"]
    for run in data["runs"]:
        cfg = yaml.safe_load((Path(run["job_dir"]) / "config.yaml").read_text(encoding="utf-8"))
        assert cfg["probes"]["held_out"] == ["a.wav", "b.wav"]
        assert cfg["probes"]["seeds"] == 2


def test_make_race_refuses_without_probes(tmp_path):
    cfg = base_config(tmp_path)
    del cfg["probes"]
    with pytest.raises(ValueError, match="Probes and scores"):
        race.make_race(tmp_path, "my-race", "lr", [1e-4, 2e-4], cfg)
    assert not (tmp_path / "my-race").exists()


def test_make_race_refuses_taken_names(tmp_path):
    make(tmp_path)
    with pytest.raises(ValueError, match="already in use"):
        make(tmp_path)  # the race folder
    (tmp_path / "other-lr-0p0001").mkdir()
    (tmp_path / "other-lr-0p0001" / "x").write_text("x")
    with pytest.raises(ValueError, match="already in use"):
        make(tmp_path, name="other")  # a run folder
    assert not (tmp_path / "other").exists()


def test_make_race_refuses_bad_input(tmp_path):
    with pytest.raises(ValueError):
        race.make_race(tmp_path, "bad name!", "lr", [1e-4, 2e-4], base_config(tmp_path))
    with pytest.raises(ValueError, match="2 to 4"):
        race.make_race(tmp_path, "r", "lr", [1e-4], base_config(tmp_path))
    with pytest.raises(ValueError, match="twice"):
        race.make_race(tmp_path, "r", "lr", [1e-4, 1e-4], base_config(tmp_path))


def test_run_names_are_unique_and_safe(tmp_path):
    long = "x" * 60
    folder = race.make_race(tmp_path, long, "timestep_mode", ["uniform", "reference"], base_config(tmp_path))
    names = [r["name"] for r in race.read_race(folder)["runs"]]
    assert len(set(names)) == 2 and all(len(n) <= 64 and jobs.job_name_error(n) is None for n in names)
    assert "." not in "".join(names)


# ---------------------------------------------------------------------------------------------------- the runner

def states(folder):
    return [r["state"] for r in race.read_race(folder)["runs"]]


def test_runner_runs_in_order_and_writes_states(tmp_path):
    folder = make(tmp_path, "lr", ("1e-4", "2e-4", "3e-4"))
    order = []

    def command(config, job_dir):
        order.append(Path(job_dir).name)
        return [sys.executable, FAKE, str(job_dir), "quick"]

    assert race.run_race(folder, command=command, poll=0.05, cwd=tmp_path) == "done"
    assert order == [r["name"] for r in race.read_race(folder)["runs"]]
    data = race.read_race(folder)
    assert data["state"] == "done" and states(folder) == ["done"] * 3
    assert all(r["pid"] is None for r in data["runs"])
    for r in data["runs"]:
        assert jobs.read_status(r["job_dir"])["state"] == "done"
        assert (Path(r["job_dir"]) / jobs.LOG_FILE).exists()
    status = jobs.read_status(folder)
    assert status["state"] == "done" and status["step"] == 3 and status["steps"] == 3


def test_runner_stores_pid_and_status_while_a_run_goes(tmp_path):
    folder = make(tmp_path)
    first = race.read_race(folder)["runs"][0]["name"]
    command = trainer_for({first: "wait"})
    result = []
    t = threading.Thread(target=lambda: result.append(race.run_race(folder, command=command, poll=0.05, cwd=tmp_path)))
    t.start()
    try:
        assert wait_for(lambda: states(folder)[0] == "running")
        run = race.read_race(folder)["runs"][0]
        assert run["pid"] and jobs.process_alive(run["pid"], run["create_time"])
        assert wait_for(lambda: (jobs.read_status(folder) or {}).get("current") == first)
        status = jobs.read_status(folder)
        assert status["state"] == "training" and status["step"] == 0 and status["steps"] == 2
        assert race.read_race(folder)["state"] == "running"
    finally:
        (folder / "STOP").write_bytes(b"")
        t.join(30)
    assert result == ["stopped"]


def test_stop_during_a_run_ends_it_and_the_rest(tmp_path):
    folder = make(tmp_path, "lr", ("1e-4", "2e-4", "3e-4"))
    first = race.read_race(folder)["runs"][0]
    started = []

    def command(config, job_dir):
        started.append(Path(job_dir).name)
        return [sys.executable, FAKE, str(job_dir), "wait"]

    result = []
    t = threading.Thread(target=lambda: result.append(race.run_race(folder, command=command, poll=0.05, cwd=tmp_path)))
    t.start()
    assert wait_for(lambda: jobs.read_status(first["job_dir"]) is not None)
    (folder / "STOP").write_bytes(b"")
    t.join(30)
    assert not t.is_alive()
    assert result == ["stopped"]
    assert started == [first["name"]]  # the others never started
    assert states(folder) == ["stopped"] * 3 and race.read_race(folder)["state"] == "stopped"
    assert (Path(first["job_dir"]) / "STOP").exists()
    assert jobs.read_status(first["job_dir"])["state"] == "stopped"
    assert jobs.read_status(folder)["state"] == "stopped"


def test_stop_before_the_first_run_starts_nothing(tmp_path):
    folder = make(tmp_path)
    (folder / "STOP").write_bytes(b"")

    def command(config, job_dir):
        raise AssertionError("no run may start")

    assert race.run_race(folder, command=command, poll=0.05, cwd=tmp_path) == "stopped"
    assert states(folder) == ["stopped", "stopped"]


def test_a_failed_run_does_not_end_the_race(tmp_path):
    folder = make(tmp_path, "lr", ("1e-4", "2e-4", "3e-4"))
    names = [r["name"] for r in race.read_race(folder)["runs"]]
    command = trainer_for({names[0]: "fail"})
    assert race.run_race(folder, command=command, poll=0.05, cwd=tmp_path) == "done"
    assert states(folder) == ["failed", "done", "done"]
    assert race.read_race(folder)["state"] == "done"


def test_every_run_failing_fails_the_race(tmp_path):
    folder = make(tmp_path)
    assert race.run_race(folder, command=trainer_for({}, default="fail"), poll=0.05, cwd=tmp_path) == "failed"
    assert states(folder) == ["failed", "failed"]
    assert race.read_race(folder)["state"] == "failed"
    assert jobs.read_status(folder)["state"] == "failed"


def test_a_trainer_that_reports_failed_is_a_failed_run(tmp_path):
    folder = make(tmp_path)
    run_dirs = [Path(r["job_dir"]) for r in race.read_race(folder)["runs"]]

    def command(config, job_dir):
        code = ("import json,sys,pathlib;"
                "pathlib.Path(sys.argv[1], 'status.json').write_text(json.dumps({'state': 'failed'}))")
        if Path(job_dir) == run_dirs[0]:
            return [sys.executable, "-c", code, str(job_dir)]
        return [sys.executable, FAKE, str(job_dir), "quick"]

    race.run_race(folder, command=command, poll=0.05, cwd=tmp_path)
    assert states(folder) == ["failed", "done"]


def test_runner_command_line_and_env_override(tmp_path, monkeypatch):
    folder = make(tmp_path)
    template = [sys.executable, FAKE, "{job_dir}", "quick"]
    env = {race.TRAINER_ENV: json.dumps(template)}
    proc = subprocess.run([sys.executable, "-m", "rulzmusic.race", str(folder)], cwd=APP, capture_output=True,
                          text=True, env={**__import__("os").environ, **env}, timeout=120)
    assert proc.returncode == 0, proc.stderr
    assert json.loads(proc.stdout.strip().splitlines()[-1])["state"] == "done"
    assert states(folder) == ["done", "done"]


def test_default_command_is_the_trainer(tmp_path):
    cfg, job_dir = tmp_path / "c.yaml", tmp_path / "r"
    cmd = race._command_builder(None)(cfg, job_dir)
    assert cmd == jobs.trainer_command(cfg, job_dir)


# ---------------------------------------------------------------------------------------------------- RaceJob

def fake_race_job(tmp_path, mode="quick", modes=None):
    env = {race.TRAINER_ENV: json.dumps([sys.executable, FAKE, "{job_dir}", mode])}
    return jobs.RaceJob(folder=tmp_path / "app", cwd=APP, env=env)


def test_race_job_runs_the_race(tmp_path):
    folder = make(tmp_path)
    job = fake_race_job(tmp_path)
    rec = job.start(folder)
    assert rec["job_dir"] == str(folder) and job.current_job_dir() == folder
    assert wait_for(lambda: not job.is_running())
    assert race.read_race(folder)["state"] == "done"
    assert (folder / jobs.RACE_LOG_FILE).exists()
    assert job.current_run_dir() == Path(race.read_race(folder)["runs"][-1]["job_dir"])


def test_race_job_refuses_while_anything_runs(tmp_path):
    folder = make(tmp_path)
    other = jobs.JobManager(folder=tmp_path / "app", cwd=tmp_path,
                            command=lambda cfg, jd: [sys.executable, FAKE, str(jd), "wait"])
    job = fake_race_job(tmp_path, "wait")
    job.siblings, other.siblings = [other], [job]
    other.start(tmp_path / "plain", "x: 1")
    try:
        with pytest.raises(jobs.JobError, match="training job is running"):
            job.start(folder)
    finally:
        jobs.request_stop(tmp_path / "plain")
        assert wait_for(lambda: not other.is_running())
    job.start(folder)
    try:
        with pytest.raises(jobs.JobError, match="race job is already running"):
            job.start(folder)
        with pytest.raises(jobs.JobError, match="race job is running"):
            other.start(tmp_path / "plain2", "x: 1")
        assert job.request_stop()
        assert (folder / "STOP").exists()
        assert wait_for(lambda: not job.is_running())
        assert race.read_race(folder)["state"] == "stopped"
        assert not job.request_stop()
    finally:
        (folder / "STOP").write_bytes(b"")
        wait_for(lambda: not job.is_running())


def test_race_job_needs_a_race_and_clears_a_stale_stop(tmp_path):
    job = fake_race_job(tmp_path)
    with pytest.raises(jobs.JobError, match="race.json"):
        job.start(tmp_path / "nothing")
    folder = make(tmp_path)
    (folder / "STOP").write_bytes(b"")  # left by an earlier stop
    job.start(folder)
    assert wait_for(lambda: not job.is_running())
    assert states(folder) == ["done", "done"]


def test_is_running_counts_a_live_child_when_the_runner_is_gone(tmp_path):
    folder = make(tmp_path)
    child = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(60)"])
    try:
        data = race.read_race(folder)
        data["state"] = "running"
        data["runs"][0].update(state="running", pid=child.pid, create_time=psutil.Process(child.pid).create_time())
        race.write_race(folder, data)
        app = tmp_path / "app"
        app.mkdir()
        (app / jobs.RACE_RECORD_FILE).write_text(json.dumps(
            {"pid": 0, "job_dir": str(folder), "started": time.time(), "create_time": None}))
        job = jobs.RaceJob(folder=app, cwd=APP)
        assert job.is_running()
        assert job.current_run_dir() == Path(data["runs"][0]["job_dir"])
        other = jobs.JobManager(folder=app, cwd=tmp_path)
        other.siblings = [job]
        with pytest.raises(jobs.JobError, match="race job is running"):
            other.start(tmp_path / "plain", "x: 1")
        assert job.request_stop()
        assert (folder / "STOP").exists() and (Path(data["runs"][0]["job_dir"]) / "STOP").exists()
        child.kill()
        child.wait()
        assert not job.is_running()
    finally:
        child.kill()


def test_a_reused_child_pid_is_not_the_trainer(tmp_path):
    folder = make(tmp_path)
    data = race.read_race(folder)
    data["runs"][0].update(state="running", pid=jobs.os.getpid(), create_time=12345.0)
    race.write_race(folder, data)
    app = tmp_path / "app"
    app.mkdir()
    (app / jobs.RACE_RECORD_FILE).write_text(json.dumps({"pid": 0, "job_dir": str(folder), "started": 1.0}))
    assert not jobs.RaceJob(folder=app, cwd=APP).is_running()


def test_list_runs_skips_races_and_list_races_finds_them(tmp_path):
    folder = make(tmp_path)
    for r in race.read_race(folder)["runs"]:
        (Path(r["job_dir"]) / "status.json").write_text(json.dumps({"state": "done", "step": 1, "steps": 1}))
    (folder / "status.json").write_text(json.dumps({"state": "done", "step": 2, "steps": 2}))
    runs = jobs.list_runs(tmp_path)
    assert sorted(r["name"] for r in runs) == sorted(r["name"] for r in race.read_race(folder)["runs"])
    races = jobs.list_races(tmp_path)
    assert [r["name"] for r in races] == ["my-race"]
    assert races[0]["setting"] == "lr" and len(races[0]["runs"]) == 2 and races[0]["state"] == "pending"
    assert jobs.list_races(tmp_path / "missing") == []


# ---------------------------------------------------------------------------------------------------- active_run

@pytest.fixture
def st(tmp_path, monkeypatch):
    app = tmp_path / "app"
    app.mkdir()
    monkeypatch.setenv("RULZMUSIC_APP_DIR", str(app))
    s = state.reset()
    s.jobs = jobs.JobManager(folder=app, cwd=APP)
    s.prep = jobs.PrepJob(folder=app, cwd=APP)
    s.race = jobs.RaceJob(folder=app, cwd=APP)
    s.link_jobs()
    return s


def test_state_wires_the_race_into_the_siblings(st):
    assert st.race in st.jobs.siblings and st.race in st.prep.siblings
    assert set(st.race.siblings) == {st.jobs, st.prep, st.encoder, st.tryit}  # every GPU job waits for the others


def test_active_run_with_nothing(st):
    assert state.active_run(st) == (None, False)


def test_active_run_follows_a_training_job(st, tmp_path):
    (st.jobs.folder / jobs.JOB_FILE).write_text(json.dumps(
        {"pid": 0, "job_dir": str(tmp_path / "solo"), "started": 10.0, "create_time": None}))
    assert state.active_run(st) == (tmp_path / "solo", False)


def test_active_run_follows_the_races_current_run_and_the_newer_record_wins(st, tmp_path):
    folder = make(tmp_path)
    data = race.read_race(folder)
    data["runs"][0]["state"] = "done"
    race.write_race(folder, data)
    (st.race.folder / jobs.RACE_RECORD_FILE).write_text(json.dumps(
        {"pid": 0, "job_dir": str(folder), "started": 100.0, "create_time": None}))
    assert state.active_run(st) == (Path(data["runs"][0]["job_dir"]), False)
    (st.jobs.folder / jobs.JOB_FILE).write_text(json.dumps(
        {"pid": 0, "job_dir": str(tmp_path / "older"), "started": 50.0, "create_time": None}))
    assert state.active_run(st)[0] == Path(data["runs"][0]["job_dir"])  # the race started later
    (st.jobs.folder / jobs.JOB_FILE).write_text(json.dumps(
        {"pid": 0, "job_dir": str(tmp_path / "newer"), "started": 150.0, "create_time": None}))
    assert state.active_run(st) == (tmp_path / "newer", False)


def test_active_run_reports_a_running_race(st, tmp_path):
    folder = make(tmp_path)
    child = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(60)"])
    try:
        data = race.read_race(folder)
        data["runs"][1].update(state="running", pid=child.pid, create_time=psutil.Process(child.pid).create_time())
        race.write_race(folder, data)
        (st.race.folder / jobs.RACE_RECORD_FILE).write_text(json.dumps(
            {"pid": 0, "job_dir": str(folder), "started": time.time(), "create_time": None}))
        assert state.active_run(st) == (Path(data["runs"][1]["job_dir"]), True)
    finally:
        child.kill()


# ---------------------------------------------------------------------------------------------------- runner failure

def test_runner_failure_ends_the_child_before_marking_failed(tmp_path, monkeypatch):
    folder = make(tmp_path)
    procs = []
    real_popen = jobs._popen

    def popen(*a, **k):
        procs.append(real_popen(*a, **k))
        return procs[-1]

    real_write = race.write_race
    calls = {"failed_once": False}

    def flaky_write(f, data):
        if not calls["failed_once"] and any(r.get("pid") for r in data["runs"]):
            calls["failed_once"] = True
            raise OSError("disk full")
        real_write(f, data)

    monkeypatch.setattr(jobs, "_popen", popen)
    monkeypatch.setattr(race, "write_race", flaky_write)
    assert race.run_race(folder, command=trainer_for({}, default="wait"), poll=0.05, cwd=tmp_path) == "failed"
    assert procs and procs[0].poll() is not None  # the trainer was ended
    data = race.read_race(folder)
    assert data["runs"][0]["state"] == "failed" and data["runs"][0]["pid"] is None
    assert data["state"] == "failed"


def test_runner_failure_with_an_unstoppable_child_keeps_the_row_running(tmp_path, monkeypatch):
    folder = make(tmp_path)

    class Stuck:
        pid = jobs.os.getpid()

        def poll(self):
            return None

        def terminate(self):
            pass

        def kill(self):
            pass

    real_write = race.write_race
    calls = {"n": 0}

    def flaky_write(f, data):
        if any(r.get("pid") for r in data["runs"]):
            calls["n"] += 1
            if calls["n"] == 1:
                raise OSError("disk full")
        real_write(f, data)

    monkeypatch.setattr(jobs, "_popen", lambda *a, **k: Stuck())
    monkeypatch.setattr(race, "write_race", flaky_write)
    monkeypatch.setattr(race, "TERMINATE_WAIT", 0.1)
    monkeypatch.setattr(race, "KILL_WAIT", 0.1)
    assert race.run_race(folder, command=trainer_for({}), poll=0.05, cwd=tmp_path) == "failed"
    run = race.read_race(folder)["runs"][0]
    assert run["state"] == "running" and run["pid"] == jobs.os.getpid()


# ---------------------------------------------------------------------------------------------------- GPU exclusion

def test_encoder_and_other_jobs_refuse_each_other(st, tmp_path):
    enc = st.encoder
    enc.command = lambda config: [sys.executable, "-c", "import time; time.sleep(30)"]
    enc.start(tmp_path / "c.yaml", tmp_path / "e.log")
    try:
        with pytest.raises(jobs.JobError, match="encode job is running"):
            st.race.start(make(tmp_path))
        with pytest.raises(jobs.JobError, match="encode job is running"):
            st.jobs.start(tmp_path / "plain", "x: 1")
        with pytest.raises(jobs.JobError, match="encode job is running"):
            st.prep.start(tmp_path / "prep", tmp_path)
    finally:
        enc.cancel()
        wait_for(lambda: not enc.is_running())
    # and the reverse: a live race child blocks the encoder
    folder = make(tmp_path, name="second")
    child = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(60)"])
    try:
        data = race.read_race(folder)
        data["runs"][0].update(state="running", pid=child.pid, create_time=psutil.Process(child.pid).create_time())
        race.write_race(folder, data)
        (st.race.folder / jobs.RACE_RECORD_FILE).write_text(json.dumps(
            {"pid": 0, "job_dir": str(folder), "started": time.time(), "create_time": None}))
        with pytest.raises(jobs.JobError, match="race job is running"):
            enc.start(tmp_path / "c.yaml", tmp_path / "e.log")
    finally:
        child.kill()


def test_a_long_race_name_is_shortened_before_the_value(tmp_path):
    from rulzmusic import race as _race
    long = "a-very-long-race-name-for-testing-the-truncation-rule-xyz"
    names = _race._run_names(tmp_path, long, "adapter", _race.parse_values("adapter", "lora, lokr@1e-3, lokr@2e-3"))
    assert [n.rsplit("-adapter-", 1)[1] for n in names] == ["lora", "lokr-0p001", "lokr-0p002"]
    assert all(len(n) <= 64 for n in names) and len(set(names)) == 3
