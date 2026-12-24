"""rulztrainer/app/api.py: the new UI's pages under /app and the JSON API under /api/v1 (docs/new-ui-contract.md),
on a fresh FastAPI app with fake hooks and a temporary web/dist."""
import json
import os
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from rulztrainer.app import api, runs, security  # noqa: E402
from rulztrainer.app.jobs import JobState  # noqa: E402

BASE = "http://127.0.0.1:7870"
HERE = ("127.0.0.1", 50000)
INDEX = '<!doctype html><meta name="rulz-token" content="__RULZ_TOKEN__"><div id="root"></div>'
PLACES = ("train", "runs", "compare", "datasets", "gpus")


class Stop:
    armed = True

    def seconds_left(self):
        return 125.0


def make_dist(tmp_path) -> Path:
    dist = tmp_path / "dist"
    (dist / "assets").mkdir(parents=True)
    (dist / "index.html").write_text(INDEX, encoding="utf-8")
    (dist / "assets" / "index.js").write_text("console.log('rulz')", encoding="utf-8")
    (dist / "assets" / "index.css").write_text("body{}", encoding="utf-8")
    (dist / "mark.png").write_bytes(b"\x89PNG mark")
    (dist / "BUILD_STAMP").write_text("sha256:00", encoding="ascii")
    (tmp_path / "secret.txt").write_text("SECRET", encoding="utf-8")  # beside dist: never served
    return dist


@pytest.fixture
def world(tmp_path):
    job = JobState(job_file=tmp_path / "job.json")
    hooks = api.Hooks(version="4.71.3", job=job, history_root=lambda: tmp_path / "history",
                      queue_snapshot=lambda: {"waiting": [{"job": "a"}, {"job": "b"}], "paused": False},
                      autostop=lambda: Stop(),
                      disk_rows=lambda: [{"label": "runs", "free": 412.34, "total": 1863.0, "path": "C:\\out",
                                          "level": "ok", "used": 1.0},
                                         {"label": "models", "free": 40.0, "total": 500.0, "path": "D:\\m",
                                          "level": "warning", "used": 2.0}])
    app = FastAPI()

    @app.get("/")
    def classic():  # stands for the classic page: none of the new checks apply to it
        return {"classic": True}

    ui = api.mount(app, hooks, dist_dir=make_dist(tmp_path), names={"mypc"})
    client = TestClient(app, base_url=BASE, client=HERE)
    return SimpleNamespace(app=app, ui=ui, client=client, job=job, hooks=hooks, tmp=tmp_path)


def token_of(html: str) -> str:
    start = html.index('content="') + len('content="')
    return html[start:html.index('"', start)]


# ---------------------------------------------------------------- pages


def test_app_redirects_to_app_slash(world):
    r = world.client.get("/app", follow_redirects=False)
    assert r.status_code in (307, 308) and r.headers["location"] == "/app/"


def test_the_page_gets_a_fresh_token_on_every_load(world):
    a, b = world.client.get("/app/"), world.client.get("/app/")
    assert a.status_code == 200 and a.headers["cache-control"] == "no-store"
    assert a.headers["content-type"].startswith("text/html")
    ta, tb = token_of(a.text), token_of(b.text)
    assert "__RULZ_TOKEN__" not in a.text and ta != tb and len(ta) >= 43
    assert world.ui.tokens.check(ta) and world.ui.tokens.check(tb)


@pytest.mark.parametrize("path", [f"/app/{p}" for p in PLACES] + ["/app/runs/local:abc", "/app/index.html",
                                                                  "/app/no/such/page.png"])
def test_places_and_other_paths_serve_the_page(world, path):
    r = world.client.get(path)
    assert r.status_code == 200 and r.headers["cache-control"] == "no-store"
    assert 'name="rulz-token"' in r.text and "__RULZ_TOKEN__" not in r.text


def test_a_file_of_dist_is_served_as_itself(world):
    r = world.client.get("/app/mark.png")
    assert r.status_code == 200 and r.content == b"\x89PNG mark" and r.headers["content-type"] == "image/png"


def test_assets_come_from_dist_with_revalidation(world):
    r = world.client.get("/app/assets/index.js")
    assert r.status_code == 200 and r.text == "console.log('rulz')"
    assert r.headers["content-type"].startswith("text/javascript") and r.headers["cache-control"] == "no-cache"
    etag = r.headers["etag"]
    again = world.client.get("/app/assets/index.js", headers={"if-none-match": etag})
    assert again.status_code == 304 and again.content == b""
    assert world.client.get("/app/assets/index.css").headers["content-type"].startswith("text/css")
    assert world.client.get("/app/assets/missing.js").status_code == 404  # never the page for a missing asset


@pytest.mark.parametrize("path", ["/app/assets/%2e%2e/%2e%2e/secret.txt", "/app/assets/..%2f..%2fsecret.txt",
                                  "/app/assets/..%5c..%5csecret.txt", "/app/%2e%2e/secret.txt",
                                  "/app/..%2fsecret.txt", "/app/assets/%252e%252e%252fsecret.txt"])
def test_nothing_outside_dist_is_served(world, path):
    r = world.client.get(path)
    assert "SECRET" not in r.text and r.status_code in (200, 404)


def test_503_without_a_built_front_end(tmp_path):
    app = FastAPI()
    api.mount(app, api.Hooks(job=JobState(job_file=tmp_path / "j.json"), history_root=lambda: tmp_path),
              dist_dir=tmp_path / "missing", names=set())
    client = TestClient(app, base_url=BASE, client=HERE)
    for path in ("/app/", "/app/train"):
        r = client.get(path)
        assert r.status_code == 503 and r.headers["content-type"].startswith("text/plain")
        assert "\n" not in r.text.strip() and "classic" in r.text
    assert client.get("/app/assets/index.js").status_code == 404


# ---------------------------------------------------------------- Host and token


def test_a_foreign_host_is_refused_on_app_and_api_only(world, monkeypatch):
    evil = {"host": "evil.example:7870"}
    page = world.client.get("/app/", headers=evil)
    assert page.status_code == 403 and page.headers["content-type"].startswith("text/plain")
    assert "__RULZ_TOKEN__" not in page.text and 'rulz-token' not in page.text
    r = world.client.get("/api/v1/state", headers=evil)
    assert r.status_code == 403 and r.json()["error"] == "host"
    assert world.client.get("/app/assets/index.js", headers=evil).status_code == 403
    assert world.client.get("/", headers=evil).json() == {"classic": True}  # the classic routes: unchanged
    for host in ("localhost:7870", "mypc:7870", "mypc.local", "192.168.1.20:7870", "[::1]:7870"):
        assert world.client.get("/api/v1/state", headers={"host": host}).status_code == 200, host
    monkeypatch.setenv(security.ALLOWED_HOSTS_ENV, "trainer.home.arpa")
    assert world.client.get("/api/v1/state", headers={"host": "trainer.home.arpa:7870"}).status_code == 200


def test_on_a_vast_instance_any_host_is_answered(tmp_path):
    app = FastAPI()
    hooks = api.Hooks(job=JobState(job_file=tmp_path / "j.json"), history_root=lambda: tmp_path,
                      instance=lambda: {"id": 31337, "label": "C.31337"},
                      vast_account=lambda: {"account": {"credit": 9.0, "burn": {"per_hour": 1.0}}})
    api.mount(app, hooks, dist_dir=make_dist(tmp_path), names=set())
    client = TestClient(app, base_url=BASE, client=HERE)
    r = client.get("/api/v1/state", headers={"host": "31337-x.proxy.vast.ai"})
    assert r.status_code == 200 and r.json()["instance"] == {"id": 31337} and r.json()["credit"] is None


def test_non_get_requests_need_the_pages_token(world):
    for method in ("POST", "PUT", "PATCH", "DELETE"):
        r = world.client.request(method, "/api/v1/state")
        assert r.status_code == 401 and r.json()["error"] == "token", method
        r = world.client.request(method, "/api/v1/state", headers={security.TOKEN_HEADER: "wrong"})
        assert r.status_code == 401 and r.json()["error"] == "token", method
    token = token_of(world.client.get("/app/").text)
    r = world.client.post("/api/v1/state", headers={security.TOKEN_HEADER: token})
    assert r.status_code == 404 and r.json()["error"] == "not_found"  # past the token: no such route (yet)
    assert world.client.post("/api/v1/anything/at/all").status_code == 401
    assert world.client.get("/api/v1/state").status_code == 200  # GET needs none


def test_unknown_api_paths_answer_json(world):
    r = world.client.get("/api/v1/nope")
    assert r.status_code == 404 and r.json()["error"] == "not_found" and r.headers["cache-control"] == "no-store"


# ---------------------------------------------------------------- /api/v1/state


RUN_KEYS = {"id", "job", "state", "stage", "step", "total", "frac", "eta_seconds", "elapsed_seconds", "setup", "setup_frac",
            "activity"}


def test_state_has_every_field_when_idle(world):
    r = world.client.get("/api/v1/state")
    body = r.json()
    assert r.headers["cache-control"] == "no-store"
    assert set(body) == {"version", "local", "instance", "run", "queue", "autostop", "machine", "credit"}
    assert body["version"] == "4.71.3" and body["local"] is True and body["instance"] is None
    assert set(body["run"]) == RUN_KEYS
    assert body["run"] == {"id": None, "job": "", "state": "idle", "stage": None, "step": None, "total": None,
                           "frac": None, "eta_seconds": None, "elapsed_seconds": None, "setup": False,
                           "setup_frac": None, "activity": None}
    assert body["queue"] == {"waiting": 2, "paused": False}
    assert body["autostop"] == {"armed": True, "seconds_left": 125.0}
    assert body["machine"] == {"free_gb": 40.0, "level": "warning",
                               "rows": [{"label": "runs", "free": 412.3, "total": 1863.0, "path": "C:/out"},
                                        {"label": "models", "free": 40.0, "total": 500.0, "path": "D:/m"}]}
    assert body["credit"] is None


def test_state_local_is_false_through_a_proxy(world):
    assert world.client.get("/api/v1/state", headers={"x-forwarded-for": "100.64.0.2"}).json()["local"] is False


class LiveProc:
    pid = os.getpid()

    def poll(self):
        return None


def test_state_while_a_job_trains(world):
    d = world.tmp / "output" / "elena_v3"
    d.mkdir(parents=True)
    (d / "status.json").write_text(json.dumps({"step": 1200, "total": 3000, "stage": "training", "eta": 2650.4,
                                               "elapsed": 1290.2}), encoding="utf-8")
    world.job.job_dir, world.job.proc = d, LiveProc()
    seen = []
    world.hooks.job_cpu_percent = lambda: 41.0
    world.hooks.run_activity = lambda job_dir, st, now, cpu: seen.append((job_dir, cpu)) or {
        "since": 60.0, "frac": None, "quiet": 2.0, "stale": False, "text": "training 21 min", "line": "step 1200"}
    run = world.client.get("/api/v1/state").json()["run"]
    assert run == {"id": runs.local_id(d), "job": "elena_v3", "state": "running", "stage": "training", "step": 1200,
                   "total": 3000, "frac": 0.4, "eta_seconds": 2650, "elapsed_seconds": 1290, "setup": False,
                   "setup_frac": None,
                   "activity": {"text": "training 21 min", "line": "step 1200", "stale": False}}
    assert seen == [(d, 41.0)]
    # the elapsed time: from when the trainer says its training steps began (it keeps counting through a probe, where
    # the trainer's own `elapsed` stands still); a trainer that does not say gives its `elapsed`, as above
    import time as _time

    from rulztrainer.app import state as app_state

    (d / "status.json").write_text(json.dumps({"step": 1200, "total": 3000, "stage": "probe face seed 2/4",
                                               "elapsed": 1290.2, "train_started": _time.time() - 1500}),
                                   encoding="utf-8")
    assert 1499 <= world.client.get("/api/v1/state").json()["run"]["elapsed_seconds"] <= 1503
    assert app_state.elapsed_seconds({"train_started": 1000.0, "elapsed": 5.0}, 1600.0) == 600
    assert app_state.elapsed_seconds({"train_started": 2000.0}, 1990.0) == 0  # (the clock went back a little)
    assert app_state.elapsed_seconds({"train_started": 9e9, "elapsed": 5.0}, 1600.0) == 5  # (a wrong clock: not used)
    assert app_state.elapsed_seconds({"train_started": True, "elapsed": "x"}, 1600.0) is None
    assert app_state.elapsed_seconds({}, 1600.0) is None
    # a finished or failed launch's status is still on disk while the next launch loads: its time is not this one's
    assert app_state.elapsed_seconds({"train_started": 1000.0, "elapsed": 5.0, "done": True}, 1600.0) is None
    assert app_state.elapsed_seconds({"train_started": 1000.0, "error": "out of memory"}, 1600.0) is None
    # before step 1: the setup stage's own progress
    (d / "status.json").write_text(json.dumps({"step": 0, "total": 3000, "stage": "loading transformer"}),
                                   encoding="utf-8")
    world.hooks.run_activity = lambda *a: {"frac": 0.25, "stale": True, "text": "t", "line": "l"}
    run = world.client.get("/api/v1/state").json()["run"]
    assert run["setup"] is True and run["setup_frac"] == 0.25 and run["eta_seconds"] is None
    assert run["stage"] == "loading transformer" and run["activity"]["stale"] is True
    # ended: failed, finished, stopped (as the classic run strip says)
    world.job.proc = None
    for status, state in (({"error": "boom", "step": 5}, "failed"), ({"done": True, "step": 9}, "finished"),
                          ({"step": 5}, "stopped")):
        (d / "status.json").write_text(json.dumps(status), encoding="utf-8")
        run = world.client.get("/api/v1/state").json()["run"]
        assert run["state"] == state and run["job"] == "elena_v3" and run["activity"] is None
        assert run["total"] is None and run["frac"] is None


def test_credit_only_while_something_bills(world):
    acct = {"credit": 12.345, "hours_left": 40.53, "burn": {"per_hour": 0.31}}
    world.hooks.vast_account = lambda: {"account": acct, "alerts": []}
    assert world.client.get("/api/v1/state").json()["credit"] == {"dollars": 12.35, "hours_left": 40.5}
    world.hooks.vast_account = lambda: {"account": {**acct, "burn": {"per_hour": 0}}, "alerts": [{"id": 1}]}
    assert world.client.get("/api/v1/state").json()["credit"] is None  # an alert alone is not a bill
    world.hooks.vast_account = lambda: {"account": None, "error": "no key"}
    assert world.client.get("/api/v1/state").json()["credit"] is None


def test_a_broken_hook_leaves_its_part_unknown(world):
    def boom():
        raise RuntimeError("queue file locked")

    world.hooks.queue_snapshot = boom
    world.hooks.disk_rows = boom
    body = world.client.get("/api/v1/state").json()
    assert body["queue"] is None and body["machine"] is None and body["run"]["state"] == "idle"
    assert body["autostop"] == {"armed": True, "seconds_left": 125.0}  # the others still answer


def test_unknown_parts_are_null_objects_never_half_filled(world):
    """web/src/types.ts: queue.waiting, machine.level, a row's free and total, credit.dollars are never null inside
    an object that is there; when they are unknown the whole object is null."""
    world.hooks.queue_snapshot = lambda: None
    world.hooks.disk_rows = lambda: [{"label": "runs", "free": None, "total": 10.0, "level": "ok"},
                                     {"label": "x", "free": 5.0, "total": 10.0, "level": "odd"}]
    world.hooks.vast_account = lambda: {"account": {"credit": None, "burn": {"per_hour": 0.5}}}
    body = world.client.get("/api/v1/state").json()
    assert body["queue"] is None and body["machine"] is None and body["credit"] is None
    world.hooks.disk_rows = lambda: []
    assert world.client.get("/api/v1/state").json()["machine"] is None


# ---------------------------------------------------------------- runs and their files


def test_run_summary_and_unknown_runs(world):
    d = world.tmp / "output" / "elena"
    d.mkdir(parents=True)
    (d / "status.json").write_text(json.dumps({"step": 3, "total": 10, "done": True}), encoding="utf-8")
    world.job.job_dir = d
    rid = world.client.get("/api/v1/state").json()["run"]["id"]
    r = world.client.get(f"/api/v1/runs/{rid}")
    assert r.status_code == 200 and r.headers["cache-control"] == "no-store"
    assert r.json() == {"id": rid, "kind": "local", "job": "elena", "state": "finished", "step": 3, "total": 10,
                        "where": "this PC", "canonical": rid,  # (phase 2: every run answer names its canonical id)
                        "actions": {"again": False, "continue": False, "queue_again": False}}  # (stage 3c)
    for bad in ("local:" + "0" * 24, "history:nope", "fleet:nope", "nonsense"):
        r = world.client.get(f"/api/v1/runs/{bad}")
        assert r.status_code == 404 and r.json()["error"] == "run", bad


@pytest.mark.parametrize("tail", ["%2e%2e/secret.txt", "%2e%2e%2fsecret.txt", "..%2fsecret.txt",
                                  "..%5csecret.txt", "%2e%2e%5csecret.txt", "sub/%2e%2e/%2e%2e/secret.txt",
                                  "%2Fetc%2Fpasswd", "C:%2FWindows%2Fwin.ini", "C:secret.txt",
                                  "%252e%252e%252fsecret.txt", "status.json::$DATA", "NUL"])
def test_run_files_stay_inside_the_run(world, tail):
    run_dir = world.tmp / "output" / "job"
    (run_dir / "sub").mkdir(parents=True)
    (run_dir / "status.json").write_text('{"step": 1}', encoding="utf-8")
    (world.tmp / "output" / "secret.txt").write_text("SECRET", encoding="utf-8")  # where ../ would land
    world.job.job_dir = run_dir
    rid = runs.local_id(run_dir)
    ok = world.client.get(f"/api/v1/runs/{rid}/files/status.json")
    assert ok.status_code == 200 and ok.json() == {"step": 1}  # the same run serves its own file
    r = world.client.get(f"/api/v1/runs/{rid}/files/{tail}")
    assert r.status_code == 404 and "SECRET" not in r.text
    assert r.json()["error"] == "run"  # refused by the run (containment), not an unknown route


def test_run_files_never_render_as_pages(world):
    run_dir = world.tmp / "output" / "job"
    run_dir.mkdir(parents=True)
    (run_dir / "evil.html").write_text("<script>alert(1)</script>", encoding="utf-8")
    (run_dir / "a.png").write_bytes(b"png")
    world.job.job_dir = run_dir
    rid = runs.local_id(run_dir)
    r = world.client.get(f"/api/v1/runs/{rid}/files/evil.html")
    assert r.headers["content-type"] == "application/octet-stream"
    assert r.headers["content-disposition"].startswith("attachment")
    assert r.headers["x-content-type-options"] == "nosniff" and r.headers["cache-control"] == "no-store"
    png = world.client.get(f"/api/v1/runs/{rid}/files/a.png")
    assert png.headers["content-type"] == "image/png" and "attachment" not in png.headers.get("content-disposition",
                                                                                             "")


def test_fleet_runs_answer_a_summary_and_no_files(world):
    rec = {"key": "7-elena-1", "instance": 7, "job": "elena", "state": "done", "step": 9, "total": 9}
    world.ui.resolver.fleet = lambda: SimpleNamespace(load_run=lambda key: rec if key == rec["key"] else None)
    r = world.client.get("/api/v1/runs/fleet:7-elena-1")
    assert r.json() == {"id": "fleet:7-elena-1", "kind": "fleet", "job": "elena", "state": "finished", "step": 9,
                        "total": 9, "where": "vast.ai 7", "canonical": "fleet:7-elena-1",
                        "actions": {"again": False, "continue": False, "queue_again": False}}  # (stage 3c)
    r = world.client.get("/api/v1/runs/fleet:7-elena-1/files/status.json")
    assert r.status_code == 404 and r.json()["error"] == "run"


def test_a_running_fleet_run_is_on_vast_and_cannot_be_stopped_here(world):
    # The run page offers Stop and Kill only for a run whose place is this PC: a fleet run has no Previous Runs
    # record (no "source"), and must still say vast.ai, with its GPU when the fleet record has one.
    rec = {"key": "7-elena-1", "instance": 7, "job": "elena", "state": "running", "step": 3, "total": 9,
           "gpu": "RTX 5090"}
    world.ui.resolver.fleet = lambda: SimpleNamespace(load_run=lambda key: rec if key == rec["key"] else None)
    st = world.client.get("/api/v1/runs/fleet:7-elena-1/status").json()
    assert st["state"] == "running" and st["where"] == {"place": "vast.ai", "detail": "RTX 5090"}
    rec.pop("gpu")
    assert world.client.get("/api/v1/runs/fleet:7-elena-1/status").json()["where"] == {"place": "vast.ai",
                                                                                        "detail": ""}
    token = token_of(world.client.get("/app/").text)
    for what in ("stop", "kill"):  # (phase 6: refused by the fail-closed gate; a fleet run has fleet/stop instead)
        r = world.client.post(f"/api/v1/runs/fleet:7-elena-1/{what}", headers={security.TOKEN_HEADER: token})
        assert r.status_code == 404 and r.json()["error"] == "run", (what, r.status_code, r.text)


def test_mount_twice_is_refused(world):
    with pytest.raises(RuntimeError):
        api.mount(world.app, world.hooks, dist_dir=world.tmp / "dist")


# ---------------------------------------------------------------- the address itself (5.0.0)


def test_the_address_opens_the_new_ui(tmp_path):
    """/ opens the new UI; the classic page where the new one is not built. A Host it refuses gets neither."""
    def go(dist, host=None):
        app = FastAPI()
        api.mount(app, api.Hooks(version="v", job=JobState(job_file=tmp_path / "j.json"),
                                 history_root=lambda: tmp_path), dist_dir=dist, names=set(), classic="/classic")
        r = TestClient(app, base_url=BASE, client=HERE).get("/", headers={"host": host} if host else {},
                                                            follow_redirects=False)
        if r.status_code == 403:
            return 403
        assert r.status_code == 307 and "no-store" in r.headers["cache-control"]
        return r.headers["location"]

    dist = make_dist(tmp_path)
    assert go(dist) == "/app/"
    assert go(dist, "trainer.example.com") == 403
    assert go(tmp_path / "not-built") == "/classic"


def test_webui_serves_the_classic_page_at_classic():
    src = (ROOT / "webui.py").read_text(encoding="utf-8")
    assert '@ui.page("/classic"' in src and '@ui.page("/",' not in src and 'classic="/classic")' in src


# ---------------------------------------------------------------- on NiceGUI's own app


NICEGUI_SCRIPT = r'''
import json, sys
sys.path.insert(0, ROOT)
from pathlib import Path
from fastapi.testclient import TestClient
from nicegui import app, ui
from rulztrainer.app import api
from rulztrainer.app.jobs import JobState

@ui.page("/")
def index():
    ui.label("classic")

tmp = Path(TMP)
dist = tmp / "dist"
(dist / "assets").mkdir(parents=True)
(dist / "index.html").write_text('<meta name="rulz-token" content="__RULZ_TOKEN__">', encoding="utf-8")
(dist / "assets" / "index.js").write_text("x", encoding="utf-8")
api.mount(app, api.Hooks(version="v", job=JobState(job_file=tmp / "j.json"), history_root=lambda: tmp),
          dist_dir=dist, names=set())
c = TestClient(app, base_url="http://127.0.0.1:7870", client=("127.0.0.1", 50000))
out = {}
for path in ("/app/", "/app/train", "/app/assets/index.js", "/app/assets/nope.js", "/api/v1/state", "/api/v1/nope",
             "/api/v1/runs/history:nope"):
    r = c.get(path, follow_redirects=False)
    out[path] = [r.status_code, r.headers.get("content-type", ""), r.text[:200]]
r = c.post("/api/v1/state")
out["POST /api/v1/state"] = [r.status_code, r.headers.get("content-type", ""), r.text[:200]]
print("RESULT " + json.dumps(out))
'''


def test_nicegui_does_not_shadow_the_new_routes(tmp_path):
    """On NiceGUI's own app (its 404 page, its /_nicegui routes, a classic page at /), in a process of its own."""
    script = tmp_path / "run.py"
    script.write_text(f"ROOT = {str(ROOT)!r}\nTMP = {str(tmp_path)!r}\n" + NICEGUI_SCRIPT, encoding="utf-8")
    env = {**os.environ, "CUDA_VISIBLE_DEVICES": "-1"}
    done = subprocess.run([sys.executable, str(script)], cwd=str(tmp_path), capture_output=True, text=True,
                          timeout=300, env=env)
    line = next((x for x in done.stdout.splitlines() if x.startswith("RESULT ")), None)
    assert line, done.stdout[-2000:] + done.stderr[-2000:]
    out = json.loads(line[len("RESULT "):])
    assert out["/app/"][0] == 200 and 'content="' in out["/app/"][2] and "__RULZ_TOKEN__" not in out["/app/"][2]
    assert out["/app/train"][0] == 200 and out["/app/assets/index.js"][0] == 200
    assert out["/app/assets/nope.js"][0] == 404
    assert out["/api/v1/state"][0] == 200 and out["/api/v1/state"][2].startswith('{"version":"v"')
    for path in ("/api/v1/state", "/api/v1/nope", "/api/v1/runs/history:nope", "POST /api/v1/state"):
        status, ctype, text = out[path]
        assert ctype.startswith("application/json"), (path, ctype, text)  # ours, not NiceGUI's HTML 404 page
    assert out["/api/v1/nope"][0] == 404 and json.loads(out["/api/v1/nope"][2])["error"] == "not_found"
    assert out["/api/v1/runs/history:nope"][0] == 404 and out["POST /api/v1/state"][0] == 401
