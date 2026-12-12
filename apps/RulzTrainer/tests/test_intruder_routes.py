"""Parity release, slice A: Intruder reduction on Compare's Test LoRAs (rulztrainer/app/intruderroutes.py). On the fake
runs of scripts/demo_runs.py in a temporary folder, through webui's own it_* functions (Hooks.classic), with the run
folder in DIR/output/_intruders, a fake intruder module (no file is scanned, no model loaded) and a launcher that starts
a sleeping stand-in process instead of the tool: the state and options, start with every classic refusal, the start
lock's one-run rule, a busy GPU, an output that already exists, the run found again after a reload, Stop, a failed
run's text without paths, the hand-off whose keys the tester's check takes, and the local-only rule. No GPU, no
network."""
import os
import subprocess
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

import demo_runs  # noqa: E402
import webui  # noqa: E402

from rulztrainer import intruders, loratest  # noqa: E402
from rulztrainer.app import api, intruderroutes, live, security  # noqa: E402

BASE = "http://127.0.0.1:7870"
HERE = ("127.0.0.1", 50000)
PROXIED = {"x-forwarded-for": "100.64.0.9"}
GPUS = [("cuda:0", "GPU 0: demo, 24 GB"), ("cuda:1", "GPU 1: demo, 24 GB")]


@pytest.fixture(autouse=True)
def isolated_home(tmp_path, monkeypatch):
    for k, v in demo_runs.env_for(tmp_path / "demo").items():
        monkeypatch.setenv(k, v)


class FakeTool:
    """rulztrainer.intruders as it_start uses it: check_file without reading the file (a name with "dora" is refused,
    one with "noconfig" has no run config), the real output_path and IntruderError."""

    IntruderError = intruders.IntruderError
    output_path = staticmethod(intruders.output_path)

    @staticmethod
    def check_file(path):
        name = Path(str(path)).name
        if "dora" in name:
            raise intruders.IntruderError(f"{path}: a DoRA file")
        return {"format": "kohya", "layers": 4, "ranks": [16],
                "run_config": None if "noconfig" in name else str(Path(path).with_name("config.yaml"))}


def make_world(tmp_path, monkeypatch, age_tests=True, classic=True, sub="demo"):
    root = tmp_path / sub
    info = demo_runs.build(root)
    hooks = demo_runs.make_hooks(root, info, patch=monkeypatch)
    procs, launches = [], []

    def launch(folder, cmd, base=None):
        """A stand-in for the tool: a sleeping process, noted in run.json as it_launch does."""
        launches.append(cmd)
        proc = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(120)"])
        procs.append(proc)
        meta = webui.lt_read_json(Path(folder) / "run.json") or {}
        meta.update(pid=proc.pid, pid_created=webui.it_pid_created(proc.pid))
        loratest.write_json(Path(folder) / "run.json", meta)
        return proc.pid

    monkeypatch.setattr(webui, "it_root", lambda: root / "output" / "_intruders")
    monkeypatch.setattr(webui, "it_launch", launch)
    monkeypatch.setattr(webui, "it_local_gpus", lambda: list(GPUS))
    monkeypatch.setattr(webui, "_it_mod", lambda: FakeTool)
    hooks.classic = (lambda name: getattr(webui, name, None)) if classic else None
    app = FastAPI()
    ui = api.mount(app, hooks, dist_dir=tmp_path / "dist", names=set(),
                   timing=live.Timing(hello_timeout=10.0, runs_every=0.05, queue_every=0.05, run_status_every=0.05,
                                      run_log_every=0.05, run_images_every=0.05, gpus_every=0.05, current_every=0.05,
                                      machine_every=0.5, ping_every=0.2))
    client = TestClient(app, base_url=BASE, client=HERE)
    w = SimpleNamespace(info=info, ui=ui, client=client, root=root, hooks=hooks, tmp=tmp_path, procs=procs,
                        launches=launches, head={security.TOKEN_HEADER: ui.tokens.issue()},
                        its=root / "output" / "_intruders")
    w.a = info["runs"]["finished"]["id"]
    if age_tests:  # the demo's queued LoRA test counts as live (and holds its GPU) for 120 s after the build
        old = time.time() - 3600
        for d in (root / "output" / "_tests").iterdir():
            if (d / "status.json").is_file():
                os.utime(d / "status.json", (old, old))
    return w


@pytest.fixture
def world(tmp_path, monkeypatch):
    w = make_world(tmp_path, monkeypatch)
    yield w
    for p in w.procs:
        if p.poll() is None:
            p.kill()
            p.wait(10)


def get(w, path, **params):
    return w.client.get("/api/v1" + path, params=params)


def post(w, path, body=None, headers=None):
    return w.client.post("/api/v1" + path, json=body if body is not None else {}, headers={**w.head, **(headers or {})})


def no_tmp(w, r):
    assert str(w.tmp) not in r.text and str(w.tmp).replace("\\", "/") not in r.text, r.text[:400]
    return r.json()


def first_file(w, run_id=None):
    s = get(w, "/intruders").json()
    rec = (run_id or w.a).split(":", 1)[1]  # (history:<record id>; its option is run:<record id>)
    row = next(r for r in s["runs"] if r["key"] == f"run:{rec}")
    return row, next(f for f in row["files"] if f["name"].endswith(".safetensors"))


def body(key, **over):
    b = {"confirm": True, "target": "pc", "file": key, "lambdas": "0.75, 0.5", "top_k": "10", "threshold": "0.5",
         "lowrank": True, "device": "cpu"}
    b.update(over)
    return b


def path_of(w, key):
    okey, _, name = key.rpartition("::")
    opt = next(o for o in w.hooks.tester.run_options() if o["key"] == okey)
    return next(f["path"] for f in opt["files"] if f["name"] == name)


# ---------------------------------------------------------------- state


def test_the_state_lists_the_testers_runs_devices_and_texts_without_paths(world):
    s = no_tmp(world, get(world, "/intruders"))
    assert s["available"] is True and s["local"] is True and s["target"] == "pc"
    assert s["explain"] == webui.IT_EXPLAIN and s["remote_hint"] == webui.IT_REMOTE_HINT
    assert s["defaults"] == {"lambdas": "0.75, 0.5", "top_k": "10", "threshold": "0.5", "lowrank": True,
                             "device": "cpu"}
    want = [o["key"] for o in world.hooks.tester.run_options() if not o["problem"] and o["files"]]
    assert [r["key"] for r in s["runs"]] == want and want
    for r in s["runs"]:
        assert all(f["key"] == f"{r['key']}::{f['name']}" for f in r["files"])
    assert s["devices"] == [{"id": "cpu", "label": "CPU (slow)", "busy": None},
                            {"id": "cuda:0", "label": GPUS[0][1], "busy": None},
                            {"id": "cuda:1", "label": GPUS[1][1], "busy": None}]
    assert s["live"] is None and s["run"] is None


def test_an_instance_target_offers_no_runs(world):
    s = get(world, "/intruders", target="4242").json()
    assert s["runs"] == [] and s["target"] == "4242" and s["devices"][0]["id"] == "cpu"


def test_the_keys_are_the_testers_own(world):
    t = get(world, "/tests/options", runs=world.a).json()
    _, f = first_file(world)
    assert f["key"] in {x["key"] for x in t["runs"][0]["files"]}


def test_a_gpu_a_lora_test_uses_is_busy_and_refused(tmp_path, monkeypatch):
    w = make_world(tmp_path, monkeypatch, age_tests=False)
    try:
        held = webui.it_held_gpus([g for g, _ in GPUS])
        assert held, "the demo's queued test should hold a GPU while it counts as live"
        gpu, why = next(iter(held.items()))
        s = get(w, "/intruders").json()
        assert next(d for d in s["devices"] if d["id"] == gpu)["busy"] == why
        _, f = first_file(w)
        r = post(w, "/intruders", body(f["key"], device=gpu))
        assert r.status_code == 409 and r.json()["message"] == f"Not started: {gpu} is busy ({why}). Pick another device."
        assert not w.launches
    finally:
        for p in w.procs:
            p.kill()


def test_without_the_classic_hook_it_is_not_available(tmp_path, monkeypatch):
    w = make_world(tmp_path, monkeypatch, classic=False)
    r = get(w, "/intruders")
    assert r.status_code == 503 and r.json()["message"] == intruderroutes.NOT_HERE


# ---------------------------------------------------------------- start, refusals


@pytest.mark.parametrize("over,text", [
    ({"lambdas": ""}, "Lambdas: write at least one number, for example 0.75, 0.5."),
    ({"lambdas": "0.5, x"}, "Lambdas: 'x' is not a number."),
    ({"lambdas": "1.0"}, "Lambdas: 1.0 is the original file itself. Use a number from 0 up to, not including, 1."),
    ({"lambdas": "1.5"}, "Lambdas: 1.5 is outside 0 up to, not including, 1."),
    ({"top_k": "two"}, "Top k: 'two' is not a whole number."),
    ({"top_k": "0"}, "Top k: at least 1."),
    ({"threshold": "0"}, "Threshold: a number above 0 and up to 1."),
    ({"target": "4242"}, webui.IT_REMOTE_HINT),
    ({"file": ""}, "Pick a run and a LoRA file first"),
    ({"device": "cuda:7"}, intruderroutes.BAD_DEVICE),
])
def test_start_refuses_as_the_classic_does(world, over, text):
    _, f = first_file(world)
    r = post(world, "/intruders", body(f["key"], **over))
    assert r.status_code == 409 and r.json() == {"error": "not_started", "message": text}
    assert not world.launches and not (world.its.exists() and any(world.its.iterdir()))


def test_start_refuses_an_unknown_file_key(world):
    r = post(world, "/intruders", body("run:nope::x.safetensors"))
    assert r.status_code == 409 and r.json()["message"] == intruderroutes.FILE_GONE


def test_start_needs_confirm(world):
    _, f = first_file(world)
    r = post(world, "/intruders", body(f["key"], confirm=None))
    assert r.status_code == 400


def test_start_runs_the_classic_command_and_the_run_is_found_after_a_reload(world):
    _, f = first_file(world)
    r = post(world, "/intruders", body(f["key"], lambdas="0.5 0.25", top_k="12", threshold="0.4", lowrank=False,
                                         device="cuda:1"))
    a = no_tmp(world, r)
    assert r.status_code == 200 and a["started"] is True and a["message"] == "Started."
    run = a["run"]
    assert run["active"] is True and run["can_stop"] is True and run["word"] == "Checking the file"
    assert run["file"] == f["name"] and run["lambdas"] == [0.5, 0.25] and run["device"] == "cuda:1"
    cmd = world.launches[0]
    assert cmd[1:4] == ["-m", "rulztrainer.intruders", str(path_of(world, f["key"]))]
    assert cmd[cmd.index("--lambda") + 1:cmd.index("--top-k")] == ["0.5", "0.25"]
    assert cmd[cmd.index("--top-k") + 1] == "12" and cmd[cmd.index("--threshold") + 1] == "0.4"
    assert "--no-lowrank" in cmd and cmd[cmd.index("--device") + 1] == "cuda:1"
    # a reload: the page knows no run id, the live run is shown
    s = get(world, "/intruders").json()
    assert s["live"] == run["id"] and s["run"]["id"] == run["id"]
    # the GPU it uses is busy for a LoRA test (lt_local_busy), and a second start is refused (one run at a time)
    assert webui.it_busy_gpus(["cuda:1"]) == {"cuda:1": "an intruder reduction run uses it"}
    r2 = post(world, "/intruders", body(f["key"], lambdas="0.3"))
    assert r2.status_code == 409 and r2.json()["message"].startswith("Not started: a run is still going (")
    assert len(world.launches) == 1


def test_the_tool_status_shows_progress(world):
    _, f = first_file(world)
    rid = post(world, "/intruders", body(f["key"])).json()["run"]["id"]
    loratest.write_json(world.its / rid / "status.json", {"state": "running", "layer": 3, "layers": 12,
                                                          "directions": 1, "current": "blocks.2.attn",
                                                          "eta_s": 125})
    v = get(world, f"/intruders/{rid}").json()
    assert v["word"] == "Finding intruders" and v["progress"] == 0.25 and v["eta"]
    assert v["line"] == "Layer 3 of 12: blocks.2.attn · 1 direction found so far"


def test_an_output_that_exists_is_never_replaced(world):
    _, f = first_file(world)
    out = intruders.output_path(path_of(world, f["key"]), 0.5)
    out.write_bytes(b"keep me")
    r = post(world, "/intruders", body(f["key"], lambdas="0.75, 0.5"))
    assert r.status_code == 409 and r.json()["message"] == \
        f"Not started: {out.name} already exists. Move or delete it, or use other lambdas."
    assert out.read_bytes() == b"keep me" and not world.launches


def test_a_refused_file_and_a_file_without_config(world, monkeypatch):
    _, f = first_file(world)
    monkeypatch.setattr(FakeTool, "check_file", staticmethod(
        lambda p: (_ for _ in ()).throw(intruders.IntruderError(f"{p}: a DoRA file"))))
    r = post(world, "/intruders", body(f["key"]))
    assert r.status_code == 409 and r.json()["message"].startswith("Not started: <path>")
    assert r.json()["message"].endswith("a DoRA file")
    no_tmp(world, r)
    monkeypatch.setattr(FakeTool, "check_file", staticmethod(lambda p: {"run_config": None}))
    r = post(world, "/intruders", body(f["key"]))
    assert r.json()["message"] == ("Not started: no config.yaml next to this file; the base model comes from the "
                                   "run's config.")


# ---------------------------------------------------------------- stop, failure


def test_stop_ends_the_run_with_the_classic_text(world):
    _, f = first_file(world)
    rid = post(world, "/intruders", body(f["key"])).json()["run"]["id"]
    r = post(world, f"/intruders/{rid}/stop", {"confirm": True})
    a = r.json()
    assert r.status_code == 200 and a["stopped"] is True and a["message"] == "Stopped. Nothing was saved."
    world.procs[0].wait(20)
    v = get(world, f"/intruders/{rid}").json()
    assert v["state"] == "stopped" and v["error"] == "Stopped. Nothing was saved." and v["active"] is False
    assert get(world, "/intruders").json()["live"] is None
    r = post(world, f"/intruders/{rid}/stop", {"confirm": True})
    assert r.status_code == 409 and r.json()["error"] == "not_stopped"


def test_a_failed_run_shows_its_error_and_log_without_paths(world):
    _, f = first_file(world)
    rid = post(world, "/intruders", body(f["key"])).json()["run"]["id"]
    world.procs[0].kill()
    world.procs[0].wait(20)
    d = world.its / rid
    loratest.write_json(d / "status.json", {"state": "failed", "error": f"could not read {d / 'x.safetensors'}"})
    (d / "log.txt").write_text(f"Traceback\n  File \"{d / 'a.py'}\", line 3\nOSError: boom\n", encoding="utf-8")
    r = get(world, "/intruders", reduction=rid)
    v = no_tmp(world, r)["run"]
    assert v["state"] == "failed" and v["word"] == "Failed"
    assert v["error"].startswith("could not read <path>") and "Last lines of the log:" in v["error"]
    assert "OSError: boom" in v["error"]


def test_paths_with_spaces_are_taken_out_whole(tmp_path, monkeypatch):
    w = make_world(tmp_path, monkeypatch, sub="Rulz AI Tools Suite")
    try:
        monkeypatch.setattr(webui, "ROOT", w.root)
        _, f = first_file(w)
        rid = post(w, "/intruders", body(f["key"])).json()["run"]["id"]
        w.procs[0].kill()
        w.procs[0].wait(20)
        d = w.its / rid
        src = path_of(w, f["key"])
        loratest.write_json(d / "status.json", {"state": "failed", "error": f"could not read {src}"})
        (d / "log.txt").write_text(
            f"Traceback (most recent call last):\n  File \"{w.root / 'rulztrainer' / 'intruders.py'}\", line 3\n"
            "  File \"C:\\Program Files\\Python 3.12\\Lib\\x.py\", line 9\n"
            f"OSError: [Errno 2] No such file or directory: '{d / 'status.json'}'\n", encoding="utf-8")
        r = get(w, "/intruders", reduction=rid)
        v = no_tmp(w, r)["run"]
        assert "Program Files" not in r.text and "Python 3.12" not in r.text and "AI Tools" not in r.text, r.text
        assert v["error"].startswith("could not read <path>") and "OSError: [Errno 2]" in v["error"]
    finally:
        for p in w.procs:
            p.kill()


def test_a_live_run_wins_over_the_remembered_one(world):
    _, f = first_file(world)
    old = finish(world, f["key"], lambdas=(0.3,))
    rid = post(world, "/intruders", body(f["key"])).json()["run"]["id"]
    s = get(world, "/intruders", reduction=old).json()
    assert s["live"] == rid and s["run"]["id"] == rid and s["run"]["active"] is True
    world.procs[-1].kill()
    world.procs[-1].wait(20)
    assert get(world, "/intruders", reduction=old).json()["run"]["id"] == old  # nothing live: the remembered run


def test_bad_run_ids_are_not_found(world):
    for rid in ("..", "x", "20261212-101010-../../etc", "20261212-101010-nope"):
        r = world.client.get(f"/api/v1/intruders/{rid}")
        assert r.status_code == 404, rid
    assert get(world, "/intruders", reduction="../x").json()["run"] is None


# ---------------------------------------------------------------- hand-off


def finish(w, key, lambdas=(0.75, 0.5)):
    rid = post(w, "/intruders", body(key, lambdas=", ".join(str(x) for x in lambdas))).json()["run"]["id"]
    w.procs[-1].kill()
    w.procs[-1].wait(20)
    src = path_of(w, key)
    outs = []
    for lam in lambdas:
        out = intruders.output_path(src, lam)
        out.write_bytes(Path(src).read_bytes())
        outs.append(str(out))
    loratest.write_json(w.its / rid / "status.json", {
        "state": "done", "report": {"layers": 4, "layers_with": 2, "directions": 3, "seconds": 75,
                                    "per_layer": {"blocks.0": 2, "blocks.1": 1}, "outs": outs}})
    return rid


def test_a_finished_run_shows_the_classic_result_lines(world):
    _, f = first_file(world)
    rid = finish(world, f["key"])
    v = no_tmp(world, get(world, f"/intruders/{rid}"))
    assert v["state"] == "done" and v["can_test"] is True and v["progress"] == 1.0
    stem = Path(f["name"]).stem
    assert v["done"] == ["Layers with intruders: 2 of 4", "Directions turned down: 3", "Most in: blocks.0 (2), blocks.1 (1)",
                         "Time taken: 1 min 15 s",
                         f"New files: {stem}_intruders-l0.75.safetensors, {stem}_intruders-l0.5.safetensors"]


def test_the_handoff_gives_the_testers_keys_and_the_check_takes_them(world):
    row, f = first_file(world)
    rid = finish(world, f["key"])
    h = no_tmp(world, get(world, f"/intruders/{rid}/handoff"))
    assert h["error"] is None and h["option"] == row["key"] and h["strengths"] == "1.0"
    stem = Path(f["name"]).stem
    assert [p["key"] for p in h["picks"]] == [f["key"], f"{row['key']}::{stem}_intruders-l0.75.safetensors",
                                              f"{row['key']}::{stem}_intruders-l0.5.safetensors"]
    assert h["picks"][0]["label"].endswith("· original") and "lambda 0.75" in h["picks"][1]["label"]
    assert [p["kind"] for p in h["prompts"]] == ["face", "body"]
    t = get(world, "/tests/options", runs=world.a).json()
    assert {p["key"] for p in h["picks"]} <= {x["key"] for x in t["runs"][0]["files"]}
    draft = {"target": "pc", "name": "Intruders", "picks": [{"key": p["key"]} for p in h["picks"]], "soups": [],
             "prompts": h["prompts"], "seeds": [1], "strengths": [1.0], "devices": ["cuda:0"]}
    c = post(world, "/tests/check", {"draft": draft})
    assert c.status_code == 200, c.text
    assert [p["key"] for p in c.json()["picks"]] == [p["key"] for p in h["picks"]]


def test_the_handoff_of_an_unfinished_or_vanished_run(world):
    _, f = first_file(world)
    rid = post(world, "/intruders", body(f["key"])).json()["run"]["id"]
    r = get(world, f"/intruders/{rid}/handoff")
    assert r.status_code == 409 and r.json()["error"] == "not_done"
    world.procs[0].kill()
    world.procs[0].wait(20)
    loratest.write_json(world.its / rid / "status.json", {"state": "done", "report": {"outs": []}})
    h = get(world, f"/intruders/{rid}/handoff").json()  # no new file in the run's folder
    assert h["error"] == "The new files are not in the run's folder, so the tester cannot list them." and not h["picks"]
    meta = webui.lt_read_json(world.its / rid / "run.json")
    meta["file"] = str(world.tmp / "gone.safetensors")
    loratest.write_json(world.its / rid / "run.json", meta)
    h = no_tmp(world, get(world, f"/intruders/{rid}/handoff"))
    assert h["error"] == intruderroutes.NOT_IN_TESTER


# ---------------------------------------------------------------- this PC only


def test_start_and_stop_are_this_pc_only(world):
    for method, path in (("POST", "/api/v1/intruders"), ("POST", "/api/v1/intruders/{rid}/stop")):
        assert (method, path) in security.LOCAL_ONLY_ROUTES
    _, f = first_file(world)
    r = post(world, "/intruders", body(f["key"]), headers=PROXIED)
    assert r.status_code == 403 and r.json()["error"] == "local_only" and not world.launches
    rid = post(world, "/intruders", body(f["key"])).json()["run"]["id"]
    r = post(world, f"/intruders/{rid}/stop", {"confirm": True}, headers=PROXIED)
    assert r.status_code == 403 and world.procs[0].poll() is None
    s = world.client.get("/api/v1/intruders", headers=PROXIED).json()
    assert s["local"] is False and s["run"]["id"] == rid  # (a phone sees the run, greyed)
