"""scripts/demo_runs.py serve keeps every changing route of the new UI inside its folder (DIR): the draft, the config
files, the classic page's settings, Start (a fake: no trainer), Add to queue, Run again, Queue again, the model link's
Check (no network), the Civitai token, adding a dataset folder, Stop and Kill.

The test starts the demo's API in-process on a temporary DIR, calls each of those routes once (each must have worked
and left its file in DIR), plus a Load and a Save of files outside DIR (refused) and the notifications' test message
(sent nowhere), and checks that nothing outside DIR was created or changed: the app folder's configs/ (all of it),
output/ (its entries, its run folders' files one level down, the queue file and its lock), the classic page's state,
the draft, the job file, the settings file, the dataset list, the linked models folder, the real Civitai token file and
everything in its folder (existence, size and change time only: never their content), the app folder's own entries
and the temporary folder around DIR. No real process is started, signalled or killed: Popen, os.kill and
webui._kill_tree are replaced, and a saved pid is adopted only at its recorded create time (a stub psutil.Process)."""
import os
import subprocess
import sys
from pathlib import Path

import pytest
import yaml
from fastapi import FastAPI
from fastapi.testclient import TestClient

APP = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(APP))
sys.path.insert(0, str(APP / "scripts"))

import demo_runs  # noqa: E402
import webui  # noqa: E402
import rulztrainer.quant  # noqa: E402,F401  (PyTorch loads Triton with it, whose first import starts a process of its own)

from rulztrainer.app import api, jobs, security  # noqa: E402
from rulztrainer.config import TrainConfig  # noqa: E402

BASE = "http://127.0.0.1:7870"
HERE = ("127.0.0.1", 50000)
LINK = "https://civitai.com/models/101055?modelVersionId=128078"
SECRET = "Zq9DemoSentinelTok3n_ABCDEFG"
# the real places, worked out from constants that no patch touches (before make_hooks repoints anything)
REAL_ROOT = Path(webui.__file__).resolve().parent
REAL_TOKEN = Path.home() / ".rulztrainer" / "civitai_token.json"
REAL_PULLS = webui.lt_pulls_root()  # the real Fleet downloads folder (None when rulz_remote cannot load)
REAL_HISTORY = webui.history.history_dir()  # the real history folder (release 4d: the experiment choices file)


PICTURES = {".png", ".jpg", ".jpeg", ".webp", ".gif", ".mp4", ".webm"}
KEEP = {"status.json", "train.log", "STOP", "config.yaml"}  # (a run folder's files always looked at)
MANY = 200  # pictures in one run folder past which they are left out (the files in KEEP never are)


def stamp(path: Path):
    try:
        st = path.stat()
    except OSError:
        return None
    return (st.st_size if path.is_file() else "dir", st.st_mtime_ns)


def entries(folder: Path, skip: set[str] = frozenset()) -> dict:
    try:
        return {p.name: stamp(p) for p in folder.iterdir() if p.name not in skip and p.is_file()} | \
            {p.name + "/": "dir" for p in folder.iterdir() if p.name not in skip and p.is_dir()}
    except OSError:
        return {}


def walk(folder: Path) -> dict:
    """Every file and folder under `folder` (relative path -> size and change time); stat only, never content."""
    out = {}
    try:
        for dirpath, dirnames, filenames in os.walk(folder):
            here = Path(dirpath)
            for n in dirnames + filenames:
                out[str((here / n).relative_to(folder))] = stamp(here / n)
    except OSError:
        pass
    return out


def run_folders(output: Path) -> dict:
    """output/'s folders one level deep: each folder's files (size and change time). A folder with more than MANY
    pictures leaves its pictures out; status.json, train.log, STOP and config.yaml are always in."""
    out = {}
    try:
        folders = [p for p in output.iterdir() if p.is_dir()]
    except OSError:
        return out
    for f in folders:
        try:
            files = [p for p in f.iterdir() if p.is_file()]
        except OSError:
            continue
        many = sum(p.suffix.lower() in PICTURES for p in files) > MANY
        out[f.name] = {p.name: stamp(p) for p in files
                       if p.name in KEEP or not (many and p.suffix.lower() in PICTURES)}
    return out


def fleet_tests(pulls) -> dict:
    """The Fleet downloads folder: its entries, each instance folder's entries and its _tests/ tree (stat only)."""
    if pulls is None:
        return {}
    pulls = Path(pulls)
    out = {"*": entries(pulls)}
    try:
        insts = [p for p in pulls.iterdir() if p.is_dir() and p.name.isdigit()]
    except OSError:
        insts = []
    for p in insts:
        out[p.name] = entries(p)
        out[p.name + "/_tests/**"] = walk(p / "_tests")
    return out


def snapshot(tmp: Path, demo: Path, app: Path = REAL_ROOT, token: Path = REAL_TOKEN, pulls=REAL_PULLS) -> dict:
    """What must not change: (exists, size, change time) of each place outside DIR; never a file's content. `app`,
    `token` and `pulls` are the real app folder, Civitai token file and Fleet downloads folder (a test of this function
    passes a made-up tree)."""
    out = {"app:output/_tests/**": walk(app / "output" / "_tests"), "fleet": fleet_tests(pulls)}
    for rel in ("configs", "output", ".webui_form.json", ".webui_draft.json", ".webui_job.json", ".rulz_settings.json",
                "output/_queue.json", "output/_queue.lock", "output/_autostop.json", "datasets",
                "datasets/.rulz_datasets.json", "models/linked", "models/linked/links.json"):
        out[f"app:{rel}"] = stamp(app / rel)
    out["app:configs/**"] = walk(app / "configs")
    out["app:output/*"] = entries(app / "output")
    out["app:output/*/*"] = run_folders(app / "output")
    out["app:*"] = {k: v for k, v in entries(app).items() if not k.endswith("/")}  # (the app folder's files)
    out["app:*/"] = sorted(k for k in entries(app) if k.endswith("/"))
    out["token"] = stamp(token)
    out["token folder"] = stamp(token.parent)
    out["token folder/**"] = walk(token.parent)
    out["tmp"] = entries(tmp, skip={demo.name})
    if app == REAL_ROOT:  # the real history folder's shared files (never their content)
        for rel in ("_experiments.json", "_experiments.lock", "_votes.json"):
            out[f"history:{rel}"] = stamp(REAL_HISTORY / rel)
        out["history:_experiments.unreadable-*"] = sorted(p.name for p in REAL_HISTORY.glob("_experiments.unreadable-*"))
    return out


def test_the_snapshot_sees_a_change_inside_a_subfolder(tmp_path):
    """snapshot() on a made-up app folder and home: a file changed one level down in output/, in a subfolder of
    configs/ and in the token's folder each changes the snapshot; a picture in a run folder with many is left out."""
    app, home = tmp_path / "app", tmp_path / "home" / ".rulztrainer"
    pulls = tmp_path / "pulls"
    run = app / "output" / "run1"
    (app / "configs" / "sub").mkdir(parents=True)
    run.mkdir(parents=True)
    (home / "cache").mkdir(parents=True)
    (app / "output" / "_tests" / "t1" / "images").mkdir(parents=True)
    (pulls / "42" / "_tests" / "t2").mkdir(parents=True)
    files = [run / "status.json", app / "configs" / "sub" / "x.yaml", home / "cache" / "a.json",
             app / "output" / "_tests" / "t1" / "images" / "a.png", pulls / "42" / "_tests" / "t2" / "status.json",
             pulls / "42" / "job.safetensors"]
    for f in files:
        f.write_text("1", encoding="utf-8")
    demo = tmp_path / "demo"
    demo.mkdir()

    def snap():
        return snapshot(tmp_path, demo, app=app, token=home / "civitai_token.json", pulls=pulls)

    base = snap()
    for f in files:
        f.write_text("12", encoding="utf-8")  # (another size: seen whatever the clock's resolution)
        assert snap() != base, f
        f.write_text("1", encoding="utf-8")
        base = snap()
    for i in range(MANY + 1):
        (run / f"s{i}.png").write_bytes(b"x")
    many = snap()
    assert "s0.png" not in many["app:output/*/*"]["run1"] and "status.json" in many["app:output/*/*"]["run1"]


@pytest.fixture
def no_processes(monkeypatch):
    """No real process is started, signalled or killed by anything this test calls."""
    calls = []

    def popen(*a, **k):
        calls.append(("Popen", a))
        raise AssertionError("the demo started a process")

    def kill(*a, **k):
        calls.append(("kill", a))
        raise AssertionError("the demo signalled a process")

    monkeypatch.setattr(subprocess, "Popen", popen)
    monkeypatch.setattr(os, "kill", kill)
    monkeypatch.setattr(webui, "_kill_tree", lambda proc: calls.append(("kill_tree", getattr(proc, "pid", None))))
    return calls


class FakeProc:
    """The demo's live run for Stop and Kill: a process that 'runs' (never a real one)."""
    pid = 999_999_999

    def poll(self):
        return None


def test_every_changing_route_stays_inside_the_demo_folder(tmp_path, monkeypatch, no_processes):
    for k, v in demo_runs.env_for(tmp_path / "demo").items():
        monkeypatch.setenv(k, v)
    monkeypatch.delenv("CIVITAI_TOKEN", raising=False)
    demo = (tmp_path / "demo").resolve()
    # a config file outside DIR (next to it): a Load would append to it, a Save with replace would write over it
    outside = tmp_path / "outside.yaml"
    old = TrainConfig(job_name="outside").to_dict()
    for k in list(old)[-2:]:
        old.pop(k)
    outside.write_text(yaml.safe_dump(old, sort_keys=False), encoding="utf-8")
    outside_bytes = outside.read_bytes()
    before = snapshot(tmp_path, demo)
    monkeypatch.chdir(tmp_path)  # (put back afterwards; make_hooks moves to DIR)

    info = demo_runs.build(demo)
    hooks = demo_runs.make_hooks(demo, info, patch=monkeypatch)
    assert Path.cwd().resolve() == demo and webui.QUEUE.path == demo / "output" / "_queue.json"
    assert jobs.JOB.job_file == demo / "job.json" and hooks.job is jobs.JOB
    app = FastAPI()
    ui = api.mount(app, hooks, dist_dir=tmp_path / "dist", names=set())
    client = TestClient(app, base_url=BASE, client=HERE, raise_server_exceptions=False)
    token = {security.TOKEN_HEADER: ui.tokens.issue()}

    def call(method, path, body=None, ok=(200,), **kw):
        r = client.request(method, "/api/v1" + path, json=body, headers=token, **kw)
        assert r.status_code in ok, (method, path, r.status_code, r.text)
        return r

    def ident() -> dict:
        d = ui.draft()
        return {"id": d.id, "rev": d.rev}

    def patch(changes):
        r = call("PATCH", "/draft", {**ident(), "set": changes})
        assert r.json()["skipped"] == [], r.text
        return r.json()

    # a dataset in DIR, so the draft can name one
    data = demo / "dataset_a"
    data.mkdir()
    for i in range(3):
        demo_runs.picture(data / f"p{i}.png", i)
        (data / f"p{i}.txt").write_text("a photo of demo", encoding="utf-8")

    # ---- the draft and the config files
    patch({"job_name": "iso_one", "datasets": [{"path": str(data)}]})
    size = (demo / "configs" / "demo.yaml").stat().st_size
    out = call("POST", "/draft/load", {**ident(), "path": "configs/demo.yaml"}).json()
    assert out["loaded"]["appended"] and (demo / "configs" / "demo.yaml").stat().st_size > size  # (appended in DIR)
    text = yaml.safe_dump(TrainConfig(job_name="iso_upload").to_dict(), sort_keys=False)
    call("POST", "/draft/load", {**ident(), "name": "up.yaml", "text": text})
    out = call("POST", "/draft/save", {**ident(), "path": ""}).json()
    assert out["path"] == "configs/iso_upload.yaml" and (demo / "configs" / "iso_upload.yaml").is_file()
    call("POST", "/draft/reset", ident())
    call("POST", "/draft/undo", ident())
    assert ui.draft().whole_state()["form"]["job_name"] == "iso_upload"
    assert "configs/demo.yaml" in call("GET", "/train/options").json()["configs"]
    assert call("POST", "/recipes", {**ident(), "name": "Iso"}).json()["recipe"]["id"] == "iso" and (demo / "home" / "recipes" / "iso.yaml").is_file()  # noqa: E501 (a recipe stays in DIR)

    # ---- a Load or Save of a file outside DIR: refused, nothing read or written
    for path in (str(outside), "../outside.yaml", str(tmp_path / "new_outside.yaml"), "../new_outside.yaml"):
        rev = ui.draft().rev
        r = call("POST", "/draft/load", {**ident(), "path": path}, ok=(400,))
        assert r.json()["error"] == "bad_request" and r.json()["message"] == demo_runs.DEMO_OUTSIDE, r.text
        r = call("POST", "/draft/save", {**ident(), "path": path, "replace": True}, ok=(400,))
        assert r.json()["error"] == "bad_request" and r.json()["message"] == demo_runs.DEMO_OUTSIDE, r.text
        assert ui.draft().rev == rev
    assert outside.read_bytes() == outside_bytes and not (tmp_path / "new_outside.yaml").exists()

    # ---- the classic page's settings, each way
    call("POST", "/draft/to-classic", ident())
    assert (demo / "classic_form.json").is_file()
    call("POST", "/draft/from-classic", ident())

    # ---- a dataset folder added to the list
    out = call("POST", "/train/datasets", {"path": str(data)}).json()
    assert (demo / "datasets" / ".rulz_datasets.json").is_file()
    assert any(Path(d["path"]).resolve() == data for d in out["datasets"])

    # ---- Start and Add to queue: once as the page would (whatever the checks say), once past them
    patch({"job_name": "iso_start", "datasets": [{"path": str(data)}]})
    call("POST", "/draft/start", ident(), ok=(200, 409))
    call("POST", "/draft/queue", ident(), ok=(200, 409))
    real_blocking = hooks.blocking
    hooks.blocking = lambda cfg: {"start": [], "queue": [], "warnings": []}
    patch({"job_name": "iso_started"})
    out = call("POST", "/draft/start", ident()).json()
    assert out["started"] is True and "demo" in out["message"]
    assert (demo / "output" / "iso_started" / "config.yaml").is_file()
    started = TrainConfig.load_report(demo / "output" / "iso_started" / "config.yaml")[0]
    assert started.job_name == "iso_started" and Path(started.output_dir).resolve() == demo / "output"
    patch({"job_name": "iso_queued"})
    out = call("POST", "/draft/queue", ident()).json()
    assert out["queued"] is True
    queued = [e for e in webui.QUEUE.snapshot()["waiting"] if e["job"] == "iso_queued"]
    assert len(queued) == 1 and Path(queued[0]["config"]["output_dir"]).resolve() == demo / "output"
    # release 3b: a run set (Start and Add to queue with several seeds, the estimates) stays in DIR too
    patch({"job_name": "iso_set"})
    call("PATCH", "/draft", {**ident(), "set": {"run_as_mode": "seeds", "run_as_seeds": "1-2"}})
    out = call("POST", "/draft/queue", ident()).json()
    assert out["queued"] is True and len(out["entries"]) == 2
    waiting = [e for e in webui.QUEUE.snapshot()["waiting"] if e["job"].startswith("iso_set_s")]
    assert len(waiting) == 2 and all(Path(e["config"]["output_dir"]).resolve() == demo / "output" for e in waiting)
    patch({"job_name": "iso_set_start"})
    out = call("POST", "/draft/start", ident()).json()
    assert out["started"] is True and len(out["queued"]) == 1
    assert (demo / "output" / "iso_set_start_s1" / "config.yaml").is_file()
    real_gpu_stats, hooks.gpu_stats = hooks.gpu_stats, lambda: []  # (the estimates read no real GPU here)
    call("GET", "/draft/estimates")
    hooks.gpu_stats = real_gpu_stats
    call("PATCH", "/draft", {**ident(), "set": {"run_as_mode": "one", "run_as_seeds": ""}})
    hooks.blocking = real_blocking

    # ---- from an old run
    rid = info["runs"]["finished"]["id"]
    out = call("POST", f"/runs/{rid}/to-draft", {**ident(), "mode": "again"}).json()
    assert out["draft"]["values"]["job_name"]
    n = len(webui.QUEUE.snapshot()["waiting"])
    out = call("POST", "/runs/queue-again", {"ids": [rid], "seeds": "1-2", "experiment": ""}).json()
    assert out["queued"] >= 1 and len(webui.QUEUE.snapshot()["waiting"]) == n + out["queued"]

    # ---- the model link's Check (no network) and the Civitai token
    patch({"transformer_link": LINK})
    out = call("POST", "/draft/check-link", ident()).json()
    assert out["ok"] is True, out["text"]
    assert out["applied"] is True and out["link"].startswith("https://civitai.com/api/download/models/128078")
    call("PUT", "/train/civitai-token", {"token": SECRET})
    assert (demo / "home" / "civitai_token.json").is_file()
    assert call("GET", "/train/civitai-token").json()["from"] == "saved"
    call("DELETE", "/train/civitai-token")
    assert not (demo / "home" / "civitai_token.json").exists()

    # ---- the notifications' test message: sent nowhere (the demo's notifier records it)
    channel = {"id": "c1", "kind": "ntfy", "url": "https://ntfy.invalid/demo-topic", "enabled": True}
    out = call("POST", "/settings/notify/test", {"channel": channel}).json()
    assert out == {"ok": True, "error": ""}
    assert [c["url"] for c in hooks.notifier().sent] == [channel["url"]]
    assert isinstance(hooks.notifier(), demo_runs.DemoNotifier)

    # ---- Stop and Kill on the demo's live run (a fake process in a DIR job folder)
    live = demo / "output" / "stopped-run"
    jobs.JOB.proc, jobs.JOB.job_dir = FakeProc(), live
    live_id = info["runs"]["stopped"]["id"]
    call("POST", f"/runs/{live_id}/stop")
    assert (live / "STOP").is_file()
    call("POST", f"/runs/{live_id}/kill")
    assert ("kill_tree", FakeProc.pid) in no_processes
    jobs.JOB.proc = None

    assert [c for c in no_processes if c[0] != "kill_tree"] == []
    assert snapshot(tmp_path, demo) == before
    stray = tmp_path / "stray.txt"  # (the snapshot does see a file made outside DIR)
    stray.write_text("x", encoding="utf-8")
    assert snapshot(tmp_path, demo) != before
    stray.unlink()


def demo_server(tmp_path, monkeypatch, build: bool = True, before_hooks=None):
    """The demo's API on tmp_path/demo, everything make_hooks changes put back by monkeypatch: (demo, info, hooks,
    ui, call). before_hooks(demo, info) runs between the build and make_hooks."""
    for k, v in demo_runs.env_for(tmp_path / "demo").items():
        monkeypatch.setenv(k, v)
    monkeypatch.delenv("CIVITAI_TOKEN", raising=False)
    monkeypatch.chdir(tmp_path)
    demo = (tmp_path / "demo").resolve()
    info = demo_runs.build(demo) if build else None
    if before_hooks is not None:
        before_hooks(demo, info)
    hooks = demo_runs.make_hooks(demo, info, patch=monkeypatch)
    app = FastAPI()
    ui = api.mount(app, hooks, dist_dir=tmp_path / "dist", names=set())
    client = TestClient(app, base_url=BASE, client=HERE, raise_server_exceptions=False)
    token = {security.TOKEN_HEADER: ui.tokens.issue()}

    def call(method, path, body=None, ok=(200,)):
        r = client.request(method, "/api/v1" + path, json=body, headers=token)
        assert r.status_code in ok, (method, path, r.status_code, r.text)
        return r

    return demo, info, hooks, ui, call


def test_make_hooks_puts_its_environment_through_the_patcher(tmp_path, monkeypatch):
    """The variables make_hooks sets (env_for) go through `patch`: a recording patcher sees every one of them."""
    seen = {}

    class Recorder(demo_runs.Patcher):
        @staticmethod
        def setenv(name, value):
            seen[name] = value
            monkeypatch.setenv(name, value)

        @staticmethod
        def setattr(target, name, value):
            monkeypatch.setattr(target, name, value)

        @staticmethod
        def delenv(name, raising=True):
            monkeypatch.delenv(name, raising=raising)

        @staticmethod
        def chdir(path):
            monkeypatch.chdir(path)

    monkeypatch.chdir(tmp_path)
    demo_runs.make_hooks(tmp_path / "demo", None, patch=Recorder())
    assert seen == demo_runs.env_for(tmp_path / "demo")


def test_without_the_guard_load_and_save_go_where_the_path_says(tmp_path, monkeypatch):
    """Hooks.config_path_guard None (the classic page and the real new UI): a Load and a Save of a file outside the
    folder work as before (here: tmp_path, next to the demo folder; nothing real is touched)."""
    demo, _, hooks, ui, call = demo_server(tmp_path, monkeypatch, build=False)
    hooks.config_path_guard = None
    outside = tmp_path / "outside.yaml"
    outside.write_text(yaml.safe_dump(TrainConfig(job_name="outside_load").to_dict(), sort_keys=False),
                       encoding="utf-8")

    def ident() -> dict:
        d = ui.draft()
        return {"id": d.id, "rev": d.rev}

    call("POST", "/draft/load", {**ident(), "path": str(outside)})
    assert ui.draft().whole_state()["form"]["job_name"] == "outside_load"
    call("POST", "/draft/save", {**ident(), "path": "../saved_outside.yaml"})
    assert TrainConfig.load_report(tmp_path / "saved_outside.yaml")[0].job_name == "outside_load"


class StubProcess:
    """psutil.Process for a saved pid: started at `started` (never a real process)."""
    started = 0.0

    def __init__(self, pid):
        self.pid = pid

    def create_time(self):
        return self.started

    def is_running(self):
        return True

    def status(self):
        return "running"


@pytest.mark.parametrize("started, adopted", [(2_000.0, False), (1_000.4, True)])
def test_a_saved_pid_is_adopted_only_at_its_create_time(tmp_path, monkeypatch, no_processes, started, adopted):
    """DIR/job.json names pid 4242 started at 1000.0, in the stopped run's folder. A process with that pid started at
    another time is another process (the pid was reused): it is not adopted, and Stop and Kill do nothing to it. One
    started within 1 s is adopted."""
    import json

    import psutil

    def record(demo, info):
        live = demo / "output" / "stopped-run"
        assert live.is_dir()
        (demo / "job.json").write_text(json.dumps({"pid": 4242, "create_time": 1_000.0, "job_dir": str(live)}),
                                       encoding="utf-8")

    monkeypatch.setattr(StubProcess, "started", started)
    monkeypatch.setattr(psutil, "Process", StubProcess)
    demo, info, hooks, ui, call = demo_server(tmp_path, monkeypatch, before_hooks=record)
    live = demo / "output" / "stopped-run"
    if adopted:
        assert isinstance(jobs.JOB.adopted, StubProcess) and jobs.JOB.adopted.pid == 4242
        assert jobs.JOB.job_dir == live
        return
    assert jobs.JOB.adopted is None and jobs.JOB.proc is None
    assert demo_runs.adopt_saved_job(jobs.JOB, {"pid": 4242, "job_dir": str(live)}) is None  # (no create time)
    assert jobs.JOB.adopted is None
    no_processes.clear()
    stop_before = stamp(live / "STOP")
    rid = info["runs"]["stopped"]["id"]
    for what in ("stop", "kill"):
        call("POST", f"/runs/{rid}/{what}", ok=(409,))
    assert no_processes == [] and stamp(live / "STOP") == stop_before


def test_test_loras_routes_stay_inside_the_demo_folder(tmp_path, monkeypatch, no_processes):
    """Release 4c on the demo: the tester's functions are rooted in DIR (the install folder DIR, the Fleet downloads
    DIR/fleet, instance 4242 answered by DemoRemote, the copies by DemoRR, the model cleanup lock in DIR/output), and
    webui's own defaults (lt_root, lt_pulls_root, the fleet, lt_remote_instances, lt_launch) are never called: they are
    replaced by raisers here. Every 4c route is called once; nothing outside DIR changes and no process starts."""
    import json
    import time as _time

    from rulztrainer import modelstore

    before = snapshot(tmp_path, (tmp_path / "demo").resolve())
    demo, info, hooks, ui, call = demo_server(tmp_path, monkeypatch)
    assert modelstore.LOCK_FILE == demo / "output" / "_model_cleanup.lock"

    def raiser(*a, **k):
        raise AssertionError("a real tester default was called")

    for name in ("lt_root", "lt_pulls_root", "fleet", "lt_remote_instances", "lt_launch"):
        monkeypatch.setattr(webui, name, raiser)
    # the probe presets file and a record's job folder are the demo's: the real app folder is never read
    assert Path(webui.PROBE_PRESETS_FILE).is_relative_to(demo)

    class NoRealRoot:
        def __truediv__(self, other):
            raise AssertionError(f"the real app folder was used for {other!r}")

        __rtruediv__ = __truediv__

        def __fspath__(self):
            raise AssertionError("the real app folder was used")

    monkeypatch.setattr(webui, "ROOT", NoRealRoot())
    t = info["tests"]
    # (the demo's queued test would count as live for 120 s: aged, so a Start goes through to the fake launch)
    old = _time.time() - 3600
    os.utime(demo / "output" / "_tests" / t["queued"] / "status.json", (old, old))
    a, b, v = info["runs"]["finished"]["id"], info["runs"]["finished_b"]["id"], info["runs"]["vast"]["id"]
    opts = call("GET", f"/tests/options?runs={a},{b},{v}&steps={a}:250").json()
    assert opts["runs"][0]["default"].endswith("finished-elena_000200.safetensors")
    remote = call("GET", f"/tests/options?runs={a},{v}&target=4242").json()
    assert remote["runs"][1]["ok"] and remote["runs"][0]["reason"] == "Not on instance 4242."
    draft = {"target": "pc", "name": "Iso test", "picks": [{"key": opts["runs"][0]["default"]}],
             "prompts": [{"text": "a portrait", "kind": "face"}], "seeds": [1], "strengths": [1.0],
             "devices": ["cuda:0"]}
    assert call("POST", "/tests/check", {"draft": draft}).json()["ok"] is True
    out = call("POST", "/tests", {"draft": draft, "start_key": "iso-start-1", "confirm": True}).json()
    new = demo / "output" / "_tests" / out["test_id"]
    assert json.loads((new / "status.json").read_text(encoding="utf-8"))["error"] == demo_runs.DEMO_NO_TESTER
    rdraft = {**draft, "target": "4242", "picks": [{"key": "job:vast-run::vast-run.safetensors"}]}
    r = call("POST", "/tests", {"draft": rdraft, "start_key": "iso-start-2", "confirm": True}, ok=(409,))
    assert "Demo instance" in r.json()["message"]
    listed = call("GET", "/tests").json()["tests"]
    assert {x["id"] for x in listed} >= {t["done"], t["instance"], out["test_id"]}
    call("GET", f"/tests/pc/{t['done']}")
    call("GET", f"/tests/4242/{t['instance']}")
    call("POST", f"/tests/pc/{t['running']}/stop", {"confirm": True})
    assert (demo / "output" / "_tests" / t["running"] / "STOP").is_file()
    call("POST", f"/tests/4242/{t['instance']}/stop", {"confirm": True}, ok=(409,))
    call("GET", f"/tests/pc/{t['done']}/file/grid")
    # the strength of a pick, remembered for the info card in DIR/output/_tests/picks.json
    assert call("POST", f"/tests/pc/{t['done']}/pick/c1", {"strength": 1.0}).json()["remembered"] is True
    assert (demo / "output" / "_tests" / "picks.json").is_file()
    # Pick: the instance file copied into DIR/fleet by the demo's copy, then served and offered to ComfyUI
    job = call("POST", f"/tests/4242/{t['instance']}/pick/c1/download", {"confirm": True}).json()
    for _ in range(200):
        job = call("GET", f"/tests/downloads/{job['id']}").json()
        if job["state"] != "running":
            break
        _time.sleep(0.02)
    assert job["state"] == "done", job
    assert (demo / "fleet" / "4242" / "vast-run" / "vast-run_000200.safetensors").is_file()
    call("GET", job["fetched"]["download"].removeprefix("/api/v1"))
    call("POST", job["fetched"]["comfyui"].removeprefix("/api/v1"), {}, ok=(409,))  # (no ComfyUI folder set)
    # blind compare of two columns: the vote lands in DIR/history
    s = call("POST", f"/tests/pc/{t['done']}/blind", {"x": {"contestant": "c1", "strength": 0.8},
                                                      "y": {"contestant": "c2", "strength": 1.0}}).json()
    call("POST", f"/compare/blind/{s['session']}/vote", {"pair": s["pair"]["id"], "choice": "x"})
    assert (demo / "history" / "_votes.json").is_file()
    assert no_processes == []
    assert snapshot(tmp_path, demo) == before


def test_compare_extras_routes_stay_inside_the_demo_folder(tmp_path, monkeypatch, no_processes):
    """Release 4d slice 1 on the demo: the settings that differ, the experiment (two arms x three seeds), its saved
    choices (DIR/history/_experiments.json), Average now and post-hoc EMA (files in the demo runs' folders) and the
    probe-selected soup run (the fake start, the demo queue). Every 4d route is called once with webui.ROOT replaced by
    a raiser; nothing outside DIR changes and no process starts."""
    import time as _time

    before = snapshot(tmp_path, (tmp_path / "demo").resolve())
    demo, info, hooks, ui, call = demo_server(tmp_path, monkeypatch)

    class NoRealRoot:
        def __truediv__(self, other):
            raise AssertionError(f"the real app folder was used for {other!r}")

        __rtruediv__ = __truediv__

        def __fspath__(self):
            raise AssertionError("the real app folder was used")

    monkeypatch.setattr(webui, "ROOT", NoRealRoot())
    arms = info["experiment"]["arms"]
    a16, a32 = arms["rank 16"], arms["rank 32"]
    name = info["experiment"]["name"]

    def folder(rid):
        return ui.resolver.resolve(rid).disk_folder()

    def wait(jid):
        for _ in range(600):
            job = call("GET", f"/compare/average/jobs/{jid}").json()["job"]
            if job["state"] != "running":
                return job
            _time.sleep(0.02)
        raise AssertionError("the averaging job did not end")

    assert call("GET", f"/compare/settings?runs={a16[0]},{a32[0]}").json()["rows"]
    exps = call("GET", "/experiments").json()["experiments"]
    assert any(e["name"] == name for e in exps)
    assert call("GET", f"/experiments/report?name={name}").json()["rows"]
    call("PUT", "/experiments/choices", {"name": name, "metric": "face", "start": "half", "how": "mean",
                                         "baseline_arm": "rank 16"})
    assert (demo / "history" / "_experiments.json").is_file()
    opts = call("GET", f"/compare/average/options?runs={a16[0]},{a32[0]}").json()["runs"]
    keys = [f"{a16[0]}::{folder(a16[0]).name}.safetensors", f"{a32[0]}::{folder(a32[0]).name}.safetensors"]
    assert all(k in {f["key"] for r in opts for f in r["files"]} for k in keys)
    job = call("POST", "/compare/soup", {"files": keys, "rank": 4, "confirm": True}, ok=(202,)).json()["job"]
    assert wait(job["id"])["state"] == "done"
    assert (folder(a16[0]) / f"{folder(a16[0]).name}_soup_plain.safetensors").is_file()
    job = call("POST", f"/runs/{a16[1]}/ema", {"files": "checkpoints", "confirm": True}, ok=(202,)).json()["job"]
    assert wait(job["id"])["state"] == "done"
    call("GET", "/compare/average/jobs")
    soup_keys = [f"{rid}::{folder(rid).name}.safetensors" for rid in a16]
    # (the demo's queued LoRA test would count as live for 120 s: aged, so Start's checks let the soup run through)
    old = _time.time() - 3600
    os.utime(demo / "output" / "_tests" / info["tests"]["queued"] / "status.json", (old, old))
    check = call("POST", "/compare/soup-run/check", {"files": soup_keys, "rank": 16}).json()
    assert check["refusal"] is None and check["start"] == [] and check["queue"] == [], check
    out = call("POST", "/compare/soup-run", {"files": soup_keys, "rank": 16, "start": "now",
                                             "start_key": "iso-soup-1", "confirm": True}).json()
    assert out["started"] and (demo / "output" / out["job"] / "config.yaml").is_file()
    out = call("POST", "/compare/soup-run", {"files": soup_keys, "rank": 16, "start": "queue",
                                             "start_key": "iso-soup-2", "confirm": True}).json()
    assert out["entry"].startswith("queue:")
    assert no_processes == []
    assert snapshot(tmp_path, demo) == before


def test_card_upload_and_score_folders_stay_inside_the_demo_and_off_the_network(tmp_path, monkeypatch, no_processes):
    """Release 4d slice 2 on the demo: the model card (written into a demo run's card/ folder), the upload's plan and
    upload (the demo's fake hub: calls recorded, nothing sent), Score sample folders (check, start through the demo's
    launch, list, one run, its workbook, stop). The network is closed (socket connect and name lookups raise), the
    real hub client and saved token are raisers, huggingface_hub's offline switch is on, webui.ROOT is a raiser;
    nothing outside DIR changes and no process starts."""
    import socket

    from huggingface_hub import constants as hf_constants

    from rulztrainer import modelcard

    def no_net(*a, **k):
        raise AssertionError("the demo reached for the network")

    real_connect = socket.socket.connect

    def loopback_only(self, address):  # (asyncio's own socketpair on Windows connects to 127.0.0.1)
        if not (isinstance(address, tuple) and address[0] in ("127.0.0.1", "::1")):
            no_net()
        return real_connect(self, address)

    monkeypatch.setattr(socket, "getaddrinfo", no_net)
    monkeypatch.setattr(socket.socket, "connect", loopback_only)
    monkeypatch.setattr(socket, "create_connection", no_net)
    before = snapshot(tmp_path, (tmp_path / "demo").resolve())
    demo, info, hooks, ui, call = demo_server(tmp_path, monkeypatch)
    assert os.environ["HF_HUB_OFFLINE"] == "1" and hf_constants.HF_HUB_OFFLINE is True
    for raiser in (modelcard.HfApi, modelcard.hub_token):
        with pytest.raises(RuntimeError):
            raiser()

    class NoRealRoot:
        def __truediv__(self, other):
            raise AssertionError(f"the real app folder was used for {other!r}")

        __rtruediv__ = __truediv__

        def __fspath__(self):
            raise AssertionError("the real app folder was used")

    monkeypatch.setattr(webui, "ROOT", NoRealRoot())
    rid = info["card_run"]
    got = call("GET", f"/runs/{rid}/card").json()
    assert got["saved_login"] is False
    body = {"file": got["file"], "title": "Kiwi", "repo_file": "kiwi.safetensors", "trigger_word": "kiwitok",
            "license_id": "apache-2.0", "images": [got["pictures"][0]["key"]], "confirm": True}
    card = call("POST", f"/runs/{rid}/card", body).json()
    assert (ui.resolver.resolve(rid).disk_folder() / "card" / "README.md").is_file()
    call("GET", f"/runs/{rid}/card/files/README.md")
    plan = call("POST", f"/runs/{rid}/card/upload/plan", {"repo_id": "kiwi/new", "private": True,
                                                          "token": "typed-token-123"}).json()
    job = call("POST", f"/runs/{rid}/card/upload", {"repo_id": "kiwi/new", "private": True, "token": "typed-token-123",
                                                    "manifest_hash": plan["manifest_hash"], "upload_key": "iso-up-1",
                                                    "confirm": True}, ok=(202,)).json()["job"]
    import time as _time

    for _ in range(500):
        view = call("GET", f"/runs/{rid}/card/upload/jobs/{job['id']}").json()["job"]
        if view["state"] != "uploading":
            break
        _time.sleep(0.02)
    assert view["outcome"] == "done", view
    # plan, the route's check, upload_card's check, create (exist_ok=False), the read-back of its visibility, commit
    assert [c[0] for c in hooks.demo_hub.calls] == ["repo_info", "repo_info", "repo_info", "create_repo",
                                                    "repo_info", "create_commit"]
    assert card["manifest_hash"]
    # Score sample folders
    chk = call("POST", "/compare/score-folders/check", {"runs": [rid]}).json()
    assert chk["ok"] is True, chk
    sid = call("POST", "/compare/score-folders", {"runs": [rid], "start_key": "iso-score-1",
                                                  "confirm": True}).json()["id"]
    assert (demo / "output" / "_compare" / sid / "run.json").is_file()
    assert sid in [r["id"] for r in call("GET", "/compare/score-folders").json()["runs"]]
    done = call("GET", f"/compare/score-folders/{info['score_run']}").json()
    assert done["state"] == "done" and call("GET", done["workbook"][len("/api/v1"):]).content[:2] == b"PK"
    call("POST", f"/compare/score-folders/{sid}/stop", {"confirm": True}, ok=(409,))  # (the demo run has ended)
    assert no_processes == []
    assert snapshot(tmp_path, demo) == before


# ---------------------------------------------------------------- phase 6: the vast.ai pages on the demo's fakes

REAL_VAST = Path.home() / ".rulz_vast"  # (rulz_remote.STATE without RULZ_VAST_HOME)
REAL_MACHINES = Path(os.environ.get("APPDATA") or Path.home() / "AppData" / "Roaming") / "RulZ AI Tools Suite" / \
    "vast-machines.json"


def vast_places() -> dict:
    """The real vast.ai state of this PC (stat only, never content): the Market's, the sends', the Fleet's and the
    ledger's files, and the shared machine list."""
    out = {f"vast:{rel}": stamp(REAL_VAST / rel) for rel in (
        "rentals.json", "market.json", "sends.json", "app_rent_keys.json", "app_send_keys.json", "ledger.jsonl",
        "instance_actions.jsonl", "rent.lock", "relay_cache")}
    # (the Fleet's own state and snapshots are left out: a WebUI running on this PC rewrites them every poll, and
    # every Fleet, Market, SendManager and Ledger the test makes is checked to live in DIR instead)
    out["vast:fleet/runs/*"] = sorted(entries(REAL_VAST / "fleet" / "runs"))
    out["machines"] = stamp(REAL_MACHINES)
    return out


def get_routes(app_router) -> list[str]:
    """Every GET path of the API (an included router's routes, walked)."""
    out = []

    def walk_routes(routes):
        for r in routes:
            inner = getattr(r, "original_router", None)
            if inner is not None:
                walk_routes(inner.routes)
            elif "GET" in (getattr(r, "methods", None) or ()):
                out.append(r.path)

    walk_routes(app_router.routes)
    return out


def test_phase6_vast_pages_answer_on_the_demo_inside_its_folder_and_off_the_network(tmp_path, monkeypatch,
                                                                                    no_processes):
    """Phase 6 on the demo (make_hooks(..., fleet=True), as serve): every GET route of the vast.ai, send and Fleet
    pages answers 200; a destroy (check, then confirm), a rent, a rent whose answer is lost (pending, then found), a
    send to an instance and a send that rents all work on the fakes and move on with DemoWorld.tick(). The network is
    closed (only loopback), no process starts, and nothing outside DIR changes: the app folder, the real vast.ai
    state (~/.rulz_vast) and the real shared machine list included."""
    import socket

    def no_net(*a, **k):
        raise AssertionError("the demo reached for the network")

    real_connect = socket.socket.connect

    def loopback_only(self, address):
        if not (isinstance(address, tuple) and address[0] in ("127.0.0.1", "::1")):
            no_net()
        return real_connect(self, address)

    monkeypatch.setattr(socket, "getaddrinfo", no_net)
    monkeypatch.setattr(socket.socket, "connect", loopback_only)
    monkeypatch.setattr(socket, "create_connection", no_net)
    demo = (tmp_path / "demo").resolve()
    before, vast_before = snapshot(tmp_path, demo), vast_places()
    import rulz_fleet
    import rulz_market
    import rulz_send

    from rulztrainer import ledger

    homes: list = []
    for cls in (rulz_fleet.Fleet, rulz_market.Market, rulz_send.SendManager, ledger.Ledger):
        def spy(self, *a, _real=cls.__init__, **k):
            _real(self, *a, **k)
            homes.append((type(self).__name__, Path(self.home).resolve()))

        monkeypatch.setattr(cls, "__init__", spy)
    for k, v in demo_runs.env_for(demo).items():
        monkeypatch.setenv(k, v)
    monkeypatch.delenv("CIVITAI_TOKEN", raising=False)
    monkeypatch.chdir(tmp_path)
    info = demo_runs.build(demo)
    hooks = demo_runs.make_hooks(demo, info, patch=monkeypatch, fleet=True)
    world = hooks.demo_world
    assert str(world.fleet.home).startswith(str(demo)) and str(world.manager.home).startswith(str(demo))
    assert str(world.market.home).startswith(str(demo)) and str(world.watch.ledger.path).startswith(str(demo))
    app = FastAPI()
    ui = api.mount(app, hooks, dist_dir=tmp_path / "dist", names=set())
    client = TestClient(app, base_url=BASE, client=HERE, raise_server_exceptions=False)
    token = {security.TOKEN_HEADER: ui.tokens.issue()}

    def call(method, path, body=None, ok=(200,)):
        r = client.request(method, "/api/v1" + path, json=body, headers=token)
        assert r.status_code in ok, (method, path, r.status_code, r.text)
        return r

    world.tick()
    # ---- every GET of the phase 6 pages (the ones with an id in the path are called with the demo's own ids)
    ids = {"{key}": f"{demo_runs.DEMO_FLEET_LIVE}-{demo_runs.DEMO_REMOTE_RUN_ID}"}
    paths = [p[len("/api/v1"):] for p in get_routes(app.router)
             if p.startswith(("/api/v1/vast", "/api/v1/sends", "/api/v1/fleet"))]
    skipped = []
    assert {"/vast/account", "/vast/instances", "/vast/machines", "/vast/filters", "/vast/spend", "/sends",
            "/sends/targets", "/fleet/queue", "/fleet/render", "/fleet/downloads", "/fleet/watches", "/fleet/events",
            "/fleet/runs"} <= set(paths), paths
    for p in paths:
        if "{" in p and not all(part in ids or "{" not in part for part in p.split("/")):
            skipped.append(p)  # (a job, a send or a report: called below once one exists)
            continue
        for k, v in ids.items():
            p = p.replace(k, v)
        call("GET", p)
    acct = call("GET", "/vast/account").json()
    assert acct["credit"] and acct["alerts"]
    spend = call("GET", "/vast/spend").json()
    assert spend["instances"] and spend["billed"], spend
    machines = call("GET", "/vast/machines").json()
    assert len(machines["favorites"]) == 2 and len(machines["ignored"]) == 1
    rows = {r["id"]: r for r in call("GET", "/vast/instances").json()["instances"]}
    assert {4242, 5150, 7070} <= set(rows), rows
    offers = call("POST", "/vast/offers", {"mode": "all"}).json()
    got = [o["id"] for o in offers["offers"]]
    assert 9_000_105 not in got and offers["hidden"] >= 1 and offers["offers"][0]["favorite"] is True, offers
    assert sorted(skipped) == ["/fleet/jobs/{jid}", "/fleet/runs/{key}/report/{kind}", "/sends/{sid}"], skipped
    fit = call("POST", "/vast/offers", {"mode": "fit"}).json()  # (the draft decides; a Krea 2 LoRA: needs known)
    assert fit["mode"] == "fit" and fit["needs"] is not None, fit
    assert call("GET", "/fleet/render").json()["gpus"]
    # ---- the relay's run pages for the live remote run, and the seeded Fleet after a look
    live_id = info["fleet"]["live"]
    for tail in ("", "/status", "/log", "/pictures", "/saved", "/config"):
        call("GET", f"/runs/{live_id}{tail}")
    world.fleet.drain()
    st = call("GET", f"/runs/{live_id}/status").json()
    assert st["remote"]["connection"] == "live" and st["remote"]["summary"]["losses"], st["remote"]
    assert [e["id"] for e in call("GET", "/fleet/queue").json()["waiting"]] == ["fq-demo-1"]
    old = call("GET", f"/runs/{info['fleet']['old']}/status").json()
    assert old["remote"]["capability"] == "old" and old["remote"]["summary"]["probes"], old["remote"]
    # ---- a past run: download now (a job), then remove it with its downloaded files (inside DIR)
    key = info["vast"]["removable"]
    folder = demo / "fleet" / "5150" / "old-done"
    assert folder.is_dir()
    jid = call("POST", f"/fleet/runs/{key}/download", {"kinds": ["logs"], "start_key": "iso-dl-1"},
               ok=(200, 409)).json().get("job")
    if jid:
        call("GET", f"/fleet/jobs/{jid}")
    call("GET", f"/fleet/runs/{key}/report/image", ok=(404,))
    import time as _time

    for _ in range(500):  # (the download job above, if any, must end first)
        if not world.fleet.downloading(key) and (not jid or call("GET", f"/fleet/jobs/{jid}").json()["state"]
                                                 != "going"):
            break
        world.fleet.drain()
        _time.sleep(0.02)
    plan = call("POST", "/fleet/runs/remove-plan", {"keys": [key]}).json()
    assert plan["runs"][0]["skip"] == "" and plan["total_mb"] > 0, plan
    gone = call("POST", "/fleet/runs/remove", {"keys": [key], "confirm": True, "plan_hash": plan["plan_hash"],
                                                "start_key": "iso-rm-1"}).json()
    assert [r["key"] for r in gone["removed"]] == [key] and not folder.exists(), gone
    # ---- destroy the spare instance: its check warns (its run's files are not downloaded), then it goes
    chk = call("POST", "/vast/instances/7070/destroy/check").json()
    codes = [w["code"] for w in chk["warnings"]]
    assert "not_downloaded" in codes and chk["confirm"], chk
    out = call("POST", "/vast/instances/7070/destroy", {"confirm": chk["confirm"], "start_key": "iso-destroy-1",
                                                        "acknowledged": codes, "typed": "7070"}).json()
    assert out["ok"] is True and 7070 not in world.opener.state["instances"]
    # ---- rent an offer (rented at once), then the one whose answer is lost (pending, then settled)
    def rent_body(key, offer):
        pv = call("POST", "/vast/rent/preview", {"offer_id": offer}).json()
        assert pv["can_rent"] is True, pv
        return {"confirm": True, "start_key": key, "offer_id": offer, "price": pv["price_per_hour"],
                "template": "builtin", "disk_gb": pv["disk_gb"]}

    rent = call("POST", "/vast/rent", rent_body("iso-rent-1", 9_000_101)).json()
    assert rent["state"] == "rented", rent
    new_iid = rent["rental"]["id"]
    assert new_iid in world.opener.state["instances"]
    lost = call("POST", "/vast/rent", rent_body("iso-rent-2", 9_000_001), ok=(202,)).json()
    assert lost["state"] == "pending", lost
    found = call("POST", f"/vast/rent/intents/{lost['label']}/check").json()
    assert found["found"] is True, found
    # ---- a send to the new instance, from the settings draft (a dataset in DIR)
    data = demo / "dataset_send"
    data.mkdir()
    for i in range(3):
        demo_runs.picture(data / f"p{i}.png", i)
        (data / f"p{i}.txt").write_text("a photo of demo", encoding="utf-8")
    d = ui.draft()
    r = call("PATCH", "/draft", {"id": d.id, "rev": d.rev, "set": {"job_name": "iso_send",
                                                                    "datasets": [{"path": str(data)}]}}).json()
    assert r["skipped"] == [], r
    world.tick()
    d = ui.draft()
    pre = call("POST", "/sends/preview", {"id": d.id, "rev": d.rev, "target": {"kind": "instance",
                                                                               "id": new_iid}}).json()
    sent = call("POST", "/sends", {"confirm": True, "start_key": "iso-send-1", "preview": pre["preview"],
                                   "uploads_hash": pre["uploads_hash"], "confirm_uploads": True,
                                   "target": {"kind": "instance", "id": new_iid}, "after": "leave"},
                ok=(200, 202)).json()
    sid = sent["send"]["id"]
    for _ in range(12):
        world.tick()
        view = call("GET", f"/sends/{sid}").json()["send"]
        if view.get("state") in ("running", "done", "failed"):
            break
    assert view["state"] == "running", (view.get("error"), [(x["key"], x["state"], x["text"]) for x in view.get("steps")][6:])
    # ---- a send that rents (rent-from-send)
    d = ui.draft()
    call("PATCH", "/draft", {"id": d.id, "rev": d.rev, "set": {"job_name": "iso_send_rent"}})
    d = ui.draft()
    pre = call("POST", "/sends/preview", {"id": d.id, "rev": d.rev, "target": {"kind": "rent",
                                                                               "offer_id": 9_000_106}}).json()
    sent = call("POST", "/sends/rent", {"confirm": True, "start_key": "iso-send-2", "preview": pre["preview"],
                                        "uploads_hash": pre["uploads_hash"], "confirm_uploads": True,
                                        "target": {"kind": "rent", "offer_id": 9_000_106}, "price": 2.10},
                ok=(200, 202)).json()
    rid = sent["send"]["id"]
    for _ in range(12):
        world.tick()
        view = call("GET", f"/sends/{rid}").json()["send"]
        if view.get("state") in ("running", "done", "failed"):
            break
    assert view["state"] == "running" and view["rented"], (view.get("error"), view.get("state"))
    assert call("GET", "/sends").json()["sends"] and call("GET", f"/sends/{sid}").json()["send"]["run_id"]
    assert no_processes == []
    assert world.opener.calls and all(c[1].startswith("/api/") for c in world.opener.calls)
    assert {h[0] for h in homes} >= {"DemoFleet", "Market", "SendManager", "Ledger"}, homes
    assert all(h[1].is_relative_to(demo) for h in homes), homes
    assert snapshot(tmp_path, demo) == before
    vast_after = vast_places()
    assert vast_after == vast_before, {k: (vast_before[k], vast_after[k]) for k in vast_before
                                       if vast_before[k] != vast_after[k]}


def test_a_run_dispatched_before_a_restart_of_the_demo_is_answered_not_a_key_error(tmp_path, monkeypatch, capfd):
    """Demo check: a queued run the Fleet sent to 7070 under an earlier demo server (its record says running there)
    is taken by the new server's fake 7070, so the Fleet's fill gets its record; a job the fake instance does not
    hold is refused as rulz_agent refuses it, never a KeyError on the instance's lane."""
    import demo_vast

    demo = (tmp_path / "demo").resolve()
    for k, v in demo_runs.env_for(demo).items():
        monkeypatch.setenv(k, v)
    monkeypatch.chdir(tmp_path)
    demo_runs.build(demo)
    world = demo_vast.DemoWorld(demo)
    key = "7070-remote-queued-1"
    world.fleet.save_run({"key": key, "instance": 7070, "job": "remote-queued", "run_id": "remote-queued-1",
                          "state": "running", "step": 12, "total": 300, "first_seen": 1.0, "fill": True})
    for _ in range(2):
        world.tick()
    assert "KeyError" not in capfd.readouterr().err
    assert world.fleet.load_run(key)["fill"] is False and "remote-queued" in world.machine("7070").jobs
    done = demo_vast.instance_remote(world, {"id": 7070}).agent("record", "no-such-job")
    assert done.returncode == 1 and b"[refused]" in done.stderr


def test_the_demo_has_its_own_google_drive(tmp_path):
    """Never this PC's Google sign-in, nor its list of the files in Google Drive."""
    fleet = demo_runs.demo_fleet(tmp_path)
    assert (fleet.drive.path, fleet.library.path) == (tmp_path / "vast" / "google_drive.json", tmp_path / "vast" / "drive_library.json")
    assert fleet.drive.status()["state"] == "off"
