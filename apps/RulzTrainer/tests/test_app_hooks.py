"""webui.new_ui_hooks(): the real hooks webui's __main__ block hands to rulztrainer.app.api.mount, read through the API
with webui's own objects (QUEUE, AUTOSTOP, the account watch, the history, the Fleet) pointed at temporary files; and
the __main__ block itself, run without a server (ui.run replaced), mounting the new UI on NiceGUI's app."""
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import webui  # noqa: E402
from rulztrainer import history, machine  # noqa: E402
from rulztrainer.app import api, runs  # noqa: E402
from rulztrainer.train_queue import TrainQueue  # noqa: E402

BASE = "http://127.0.0.1:7870"
RID = "elena-20261207-101010"


class Live:
    pid = os.getpid()

    def poll(self):
        return None


class FakeFleet:
    def load_run(self, key):
        if key == "31337-elena":
            return {"key": key, "instance": 31337, "job": "elena", "state": "running", "step": 5, "total": 900}
        return None


@pytest.fixture
def real(tmp_path, monkeypatch):
    out = tmp_path / "out"
    job_dir = out / "elena"
    job_dir.mkdir(parents=True)
    (job_dir / "status.json").write_text(json.dumps(
        {"stage": "caching latents", "step": 0, "total": 300, "stage_frac": 0.25, "stage_since": time.time() - 30,
         "run_id": RID}), encoding="utf-8")
    (job_dir / "train.log").write_bytes(b"caching 25%\n")
    hist = tmp_path / "hist"
    hist.mkdir()
    (hist / f"{RID}.json").write_text(json.dumps(
        {"version": 1, "id": RID, "job": "elena", "job_dir": str(job_dir), "state": "running", "step": 0,
         "total": 300, "started": time.time(), "identity": {}, "probes": {}}), encoding="utf-8")
    (tmp_path / "queue.json").write_text(json.dumps(
        {"waiting": [{"id": "a", "job": "one"}, {"id": "b", "job": "two"}], "paused": True}), encoding="utf-8")
    stop = machine.AutoStop(path=tmp_path / "autostop.json", stop=lambda *a, **k: (False, "test"))
    stop.arm()

    monkeypatch.setattr(webui, "VAST_INSTANCE", None)
    monkeypatch.setattr(webui, "QUEUE", TrainQueue(tmp_path / "queue.json"))
    monkeypatch.setattr(webui, "AUTOSTOP", stop)
    monkeypatch.setattr(webui, "load_form_state", lambda: {"form": {"output_dir": str(out)}})
    monkeypatch.setattr(history, "history_dir", lambda: hist)  # (the hooks leave history_root to mount's default)
    monkeypatch.setattr(webui, "_FLEET", FakeFleet())  # forwarded to rulztrainer.app.fleet's holder
    monkeypatch.setattr(webui, "_proc", Live())
    monkeypatch.setattr(webui, "_adopted", None)
    monkeypatch.setattr(webui, "_job_dir", job_dir)
    if webui.vastui is not None:
        monkeypatch.setattr(webui.vastui.WATCH, "data", {
            "account": {"credit": 12.3456, "hours_left": 40.54, "burn": {"per_hour": 0.31}}, "error": "",
            "at": time.time(), "key": True})
    app = FastAPI()
    api.mount(app, webui.new_ui_hooks(), dist_dir=tmp_path / "dist", names=set())
    return TestClient(app, base_url=BASE, client=("127.0.0.1", 50000)), job_dir


def test_the_real_hooks_fill_every_part_of_the_state(real):
    client, job_dir = real
    s = client.get("/api/v1/state").json()
    assert s["version"] == webui.__version__ and s["local"] is True and s["instance"] is None
    run = s["run"]
    # (the canonical id: this job has a record)
    assert run["id"] == f"history:{RID}" and run["job"] == "elena" and run["state"] == "running"
    assert (run["stage"], run["step"], run["total"], run["frac"]) == ("caching latents", 0, 300, 0.0)
    assert run["setup"] is True and run["setup_frac"] == 0.25 and run["eta_seconds"] is None
    assert run["activity"]["text"] and run["activity"]["line"] == "caching 25%" and run["activity"]["stale"] is False
    assert s["queue"] == {"waiting": 2, "paused": True}
    assert s["autostop"]["armed"] is True
    m = s["machine"]
    real_rows = machine.disks({"runs": job_dir.parent, "models": webui.ROOT / "models"})
    assert m["rows"] and [r["label"] for r in m["rows"]] == [r["label"] for r in real_rows]
    assert any("runs" in r["label"] for r in m["rows"])
    assert m["level"] in ("ok", "warning", "critical") and m["free_gb"] == min(r["free"] for r in m["rows"]) > 0
    assert all("\\" not in r["path"] for r in m["rows"])
    if webui.vastui is not None:
        assert s["credit"] == {"dollars": 12.35, "hours_left": 40.5}
    else:
        assert s["credit"] is None


def test_the_real_hooks_resolve_history_local_and_fleet_runs(real):
    client, job_dir = real
    h = client.get(f"/api/v1/runs/history:{RID}")
    assert h.status_code == 200 and h.json()["kind"] == "history" and h.json()["where"] == "this PC"
    f = client.get(f"/api/v1/runs/history:{RID}/files/train.log")  # webui.history_job_dir: status.json names the run
    assert f.status_code == 200 and f.text == "caching 25%\n"
    local = client.get(f"/api/v1/runs/{runs.local_id(job_dir)}")
    assert local.status_code == 200 and local.json()["state"] == "running"
    fl = client.get("/api/v1/runs/fleet:31337-elena")
    assert fl.status_code == 200 and fl.json()["where"] == "vast.ai 31337"
    assert client.get("/api/v1/runs/fleet:31337-elena/files/train.log").status_code == 404


def test_on_an_instance_there_is_no_fleet_and_no_credit(real, monkeypatch, tmp_path):
    monkeypatch.setattr(webui, "VAST_INSTANCE", {"id": 4242, "label": "C.4242", "can_stop": False, "ip": ""})
    app = FastAPI()
    api.mount(app, webui.new_ui_hooks(), dist_dir=tmp_path / "dist2", names=set())
    client = TestClient(app, base_url="http://12345-x.proxy.vast.ai", client=("10.0.0.9", 50000))
    s = client.get("/api/v1/state").json()  # (any host: instance mode)
    assert s["instance"] == {"id": 4242} and s["credit"] is None and s["local"] is False
    assert client.get("/api/v1/runs/fleet:31337-elena").status_code == 404


MAIN_SCRIPT = r'''
import json, os, runpy, socket, sys
sys.path.insert(0, ROOT)
os.environ.pop("RULZ_TAILSCALE", None)
from fastapi.testclient import TestClient
from nicegui import app, ui
calls = []
ui.run = lambda **kw: calls.append(sorted(kw))  # no server: the startup hooks (queue, fleet, vast.ai loops) never run
with socket.socket() as s:  # a port this system lets us use (Windows reserves ranges for Hyper-V)
    s.bind(("127.0.0.1", 0))
    port = s.getsockname()[1]
sys.argv = ["webui.py", "--port", str(port)]
runpy.run_path(os.path.join(ROOT, "webui.py"), run_name="__main__")
paths = [getattr(r, "path", "") for r in app.routes]
c = TestClient(app, base_url="http://127.0.0.1:7870", client=("127.0.0.1", 50000))
r = c.get("/api/v1/state")
page = c.get("/app/")
print("RESULT " + json.dumps({"calls": calls, "paths": paths, "state": [r.status_code, r.headers.get("content-type", ""), r.json().get("version")],
                              "page": page.status_code, "mounted": app.state.rulz_new_ui is not None}))
'''


def test_the_main_block_mounts_the_new_ui_on_nicegui(tmp_path):
    """webui.py's own __main__ block in a process of its own, with ui.run replaced: the new UI is mounted, with the
    real hooks, beside the classic page."""
    script = tmp_path / "main.py"
    script.write_text(f"ROOT = {str(ROOT)!r}\n" + MAIN_SCRIPT, encoding="utf-8")
    env = {k: v for k, v in os.environ.items() if k != "RULZ_TAILSCALE"}
    env["CUDA_VISIBLE_DEVICES"] = "-1"
    done = subprocess.run([sys.executable, str(script)], cwd=str(tmp_path), capture_output=True, text=True,
                          timeout=300, env=env)
    line = next((x for x in done.stdout.splitlines() if x.startswith("RESULT ")), None)
    assert line, done.stdout[-2000:] + done.stderr[-3000:]
    out = json.loads(line[len("RESULT "):])
    assert len(out["calls"]) == 1 and out["mounted"]
    # (the classic page, and the live route mount() adds to the app itself; the routers' routes do not show in
    # app.routes on every FastAPI version, so they are checked by asking them)
    assert "/" in out["paths"] and "/api/v1/live" in out["paths"]
    status, ctype, version = out["state"]
    assert status == 200 and ctype.startswith("application/json") and version == webui.__version__
    assert out["page"] in (200, 503)  # 503 until web/dist is built
