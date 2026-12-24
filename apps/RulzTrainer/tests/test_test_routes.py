"""Phase 4, release 4c: Test LoRAs on the new UI (rulztrainer/app/testroutes.py, webui.lt_api and the lt_* actions the
classic tab shares). On the fake runs and tests of scripts/demo_runs.py in a temporary folder: options, check, start
(This PC and an instance), the start key, the instance follower, the answers, a pulled test's data checked, Pick and its
download, blind compare of test columns (the very votes the classic tab writes), exports, and that the classic tab and
the routes go through the same functions with the same refusals. No GPU, no tester process, no instance contacted."""
import contextlib
import io
import json
import os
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

from rulztrainer import loratest, modelstore, votes  # noqa: E402
from rulztrainer.app import api, blind, blindpairs, live, security, testroutes  # noqa: E402

BASE = "http://127.0.0.1:7870"
HERE = ("127.0.0.1", 50000)


@pytest.fixture(autouse=True)
def isolated_home(tmp_path, monkeypatch):
    for k, v in demo_runs.env_for(tmp_path / "demo").items():
        monkeypatch.setenv(k, v)


def make_world(tmp_path, monkeypatch, tester=None, age_queued=True):
    root = tmp_path / "demo"
    info = demo_runs.build(root)
    hooks = demo_runs.make_hooks(root, info, patch=monkeypatch)
    if tester is not None:
        hooks.tester = tester(root)
    app = FastAPI()
    ui = api.mount(app, hooks, dist_dir=tmp_path / "dist", names=set(),
                   timing=live.Timing(hello_timeout=10.0, runs_every=0.05, queue_every=0.05, run_status_every=0.05,
                                      run_log_every=0.05, run_images_every=0.05, gpus_every=0.05, current_every=0.05,
                                      machine_every=0.5, ping_every=0.2))
    client = TestClient(app, base_url=BASE, client=HERE)
    w = SimpleNamespace(info=info, ui=ui, client=client, root=root, hooks=hooks, tmp=tmp_path,
                        head={security.TOKEN_HEADER: ui.tokens.issue()}, tests=info["tests"])
    w.a, w.b, w.v = (info["runs"][n]["id"] for n in ("finished", "finished_b", "vast"))
    if age_queued:  # the demo's queued test counts as live for 120 s after the build
        age(root / "output" / "_tests" / w.tests["queued"])
    return w


def age(test_dir: Path) -> None:
    old = time.time() - 3600
    os.utime(test_dir / "status.json", (old, old))


@pytest.fixture
def world(tmp_path, monkeypatch):
    return make_world(tmp_path, monkeypatch)


def get(w, path, **params):
    return w.client.get("/api/v1" + path, params=params)


def post(w, path, body=None):
    return w.client.post("/api/v1" + path, json=body if body is not None else {}, headers=w.head)


def no_tmp(w, r):
    assert str(w.tmp) not in r.text and str(w.tmp).replace("\\", "/") not in r.text, r.text[:400]
    return r.json()


def draft_of(w, keys=None, **over):
    if keys is None:
        o = get(w, "/tests/options", runs=f"{w.a},{w.b}").json()
        keys = [o["runs"][0]["default"], o["runs"][1]["default"]]
    d = {"target": "pc", "name": "A test", "picks": [{"key": k} for k in keys], "soups": [],
         "prompts": [{"text": "a portrait", "kind": "face"}], "seeds": [1, 2], "strengths": [0.8, 1.0],
         "devices": ["cuda:0"]}
    d.update(over)
    return d


def start(w, draft, key="start-key-0001"):
    return post(w, "/tests", {"draft": draft, "start_key": key, "confirm": True})


class Done:
    def __init__(self, out="", err="", code=0):
        self.stdout, self.stderr, self.returncode = out.encode(), err.encode(), code


class Remote:
    """An instance answered from a table: agent(...) and agent_json(...); a callable answer gets the args."""

    def __init__(self, answers, json_answers=None):
        self.answers, self.json, self.calls = answers, json_answers or {}, []

    def agent(self, *args, config=None, retry=True, timeout="auto"):
        self.calls.append((args, config, retry, timeout))
        got = self.answers[args[0]]
        return got(args, config) if callable(got) else got

    def agent_json(self, *args):
        self.calls.append((args, None, True, None))
        got = self.json[args[0]]
        return got(args) if callable(got) else got


def fake_tester(remote, rr=None):
    def make(root):
        root = Path(root)
        return webui.lt_api(base=root, pulls=lambda: root / "fleet", targets=lambda: [("4242", "Instance 4242")],
                            remote_of=lambda iid: remote, launch=demo_runs.demo_test_launch,
                            intruders=root / "output" / "_intruders", gpus=lambda: [("cuda:0", "GPU 0")],
                            history_root=lambda: root / "history", on_instance=lambda: False,
                            rr=rr or demo_runs.DemoRR)
    return make


# ---------------------------------------------------------------- the classic tab and the routes share one path


def tab_source() -> str:
    src = Path(webui.__file__).read_text(encoding="utf-8")
    return src[src.index("def build_loratest_tab"):src.index("\ndef ", src.index("def build_loratest_tab") + 10)]


def test_the_classic_tab_calls_the_shared_actions_and_not_the_old_ones():
    body = tab_source()
    for name in ("lt_form_spec(", "lt_start_local(", "lt_start_remote(", "lt_stop_test("):
        assert name in body, name
    for old in ("lt_start(", "lt_remote_start(", "lt_stop(", "lt_remote_stop("):
        assert old not in body, old


def test_the_routes_go_through_the_webui_functions(world, monkeypatch):
    seen = []
    for name in ("lt_form_spec", "lt_validate", "lt_start_local", "lt_start_remote", "lt_stop_test"):
        real = getattr(webui, name)

        def spy(*a, _real=real, _name=name, **k):
            seen.append(_name)
            return _real(*a, **k)

        monkeypatch.setattr(webui, name, spy)
    assert start(world, draft_of(world)).status_code == 200
    rd = draft_of(world, keys=["job:vast-run::vast-run.safetensors"], target="4242")
    assert start(world, rd, key="start-key-0002").status_code == 409  # (the demo instance refuses)
    post(world, f"/tests/pc/{world.tests['running']}/stop", {"confirm": True})
    assert seen.count("lt_form_spec") == 2 and "lt_validate" in seen and "lt_start_local" in seen
    assert "lt_start_remote" in seen and "lt_stop_test" in seen


def _inside_lock(value):
    """A replacement that answers `value` only while the start lock is held (inside lt_start), else nothing: the
    check before the start sees free GPUs, the start itself sees them busy (a job that started in between)."""
    return lambda *a, **k: value if webui._start_lock._is_owned() else {}


@pytest.mark.parametrize("case", ["live", "training", "intruder", "cleanup"])
def test_route_and_classic_start_refuse_alike(tmp_path, monkeypatch, case):
    w = make_world(tmp_path, monkeypatch, age_queued=case != "live")
    calls = []
    real = webui.lt_start_local

    def spy(spec, gpus, **k):
        got = real(spec, gpus, **k)
        calls.append((spec, list(gpus), k, got))
        return got

    monkeypatch.setattr(webui, "lt_start_local", spy)
    if case == "training":
        monkeypatch.setattr(webui, "lt_current_job_gpus", _inside_lock({"cuda:0": "the training job uses it"}))
    elif case == "intruder":
        monkeypatch.setattr(webui, "it_busy_gpus", _inside_lock({"cuda:0": "an intruder reduction run uses it"}))
    elif case == "cleanup":
        @contextlib.contextmanager
        def busy(**k):
            raise modelstore.CleanupBusy("Downloaded models are being deleted; try again in a moment.")
            yield

        monkeypatch.setattr(modelstore, "start_guard", busy)
    r = start(w, draft_of(w))
    assert r.status_code == 409, r.text
    assert len(calls) == 1
    spec, gpus, kw, (tid, msg) = calls[0]
    assert tid is None and r.json()["message"] == msg
    # the classic tab's call, the same function with the same spec: the same refusal
    again = real(spec, gpus, **kw)
    assert again == (None, msg)
    expect = {"live": "Not started: test t20261130-094000-9e9e is still running",
              "training": "Not started: cuda:0 is busy (the training job uses it)",
              "intruder": "Not started: cuda:0 is busy (an intruder reduction run uses it)",
              "cleanup": "Not started: Downloaded models are being deleted"}[case]
    assert msg.startswith(expect), msg


def test_a_gpu_held_before_the_start_is_left_out_as_the_classic_form_does(world, monkeypatch):
    monkeypatch.setattr(webui, "lt_current_job_gpus", lambda gpus: {"cuda:0": "the training job uses it"})
    out = post(world, "/tests/check", {"draft": draft_of(world)}).json()
    picks = [{"path": "x", "config": "y", "label": "l", "run_id": None}]
    classic = webui.lt_form_spec("n", picks, [{"text": "p", "kind": "face"}], "1", "1", [], [])
    assert out["ok"] is False and out["refusal"] == classic[1] == "Pick a GPU that no training job is using."


# ---------------------------------------------------------------- options


def test_options_list_the_compared_runs_files_with_a_default_at_the_step(world):
    r = get(world, "/tests/options", runs=f"{world.a},{world.b},{world.v}", steps=f"{world.a}:250,{world.b}:260")
    out = no_tmp(world, r)
    elena, mia, vast = out["runs"]
    assert elena["run_id"] == "finished-elena-20261129-100000" and elena["ok"]
    # (oldest first by change time; the demo writes them within one clock tick, so the order is not checked)
    assert sorted(f["label"] for f in elena["files"]) == ["000100", "000200", "000300", "best", "final"]
    assert elena["default"].endswith("::finished-elena_000200.safetensors")  # the newest save at or below 250
    assert mia["default"].endswith("::finished-mia_000250.safetensors")
    assert vast["ok"] is False and vast["reason"]  # its files are on the rental only
    assert all(":" in f["key"] and "/" not in f["key"].split("::")[1] for f in elena["files"])
    assert out["defaults"] == {"name": "LoRA test", "seeds": [1, 2], "strengths": [0.8, 1.0, 1.2],
                               "devices": ["cuda:0"]}
    assert out["targets"][0] == {"id": "pc", "label": "This PC"} and out["targets"][1]["id"] == "4242"
    assert out["gpus"] == [{"id": "cuda:0", "label": "GPU 0: demo, 24 GB", "busy": None}]
    assert out["presets"] and all({"key", "label", "kind", "text"} <= set(p) for p in out["presets"])
    assert any(o["label"] for o in out["others"])  # job folders of output/ that were not compared
    for bad in ({"target": "9999"}, {"target": "../x"}):
        assert get(world, "/tests/options", runs=world.a, **bad).status_code == 400
    assert get(world, "/tests/options", runs=",".join(f"x{i}" for i in range(13))).status_code == 400


def test_instance_options_map_only_runs_of_that_instance_it_still_has(world):
    out = no_tmp(world, get(world, "/tests/options", runs=f"{world.a},{world.v}", target="4242"))
    elena, vast = out["runs"]
    assert elena["ok"] is False and elena["reason"] == "Not on instance 4242."
    assert vast["ok"] and vast["run_id"] == "vast-4242-vast-run-20261129-180000" and vast["job"] == "vast-run"
    assert [f["key"] for f in vast["files"]] == ["job:vast-run::vast-run_000200.safetensors",
                                                 "job:vast-run::vast-run.safetensors"]
    assert out["others"] == [{"key": "job:other-run", "job": "other-run", "label": "other-run", "run_id": None,
                              "running": False, "reason": None, "files": None}]
    assert out["gpus"][0]["id"] == "cuda:0" and "RTX 5090" in out["gpus"][0]["label"]
    files = get(world, "/tests/options/files", target="4242", job="other-run").json()
    assert [f["label"] for f in files["files"]] == ["000200", "final"]
    assert get(world, "/tests/options/files", target="4242", job="../x").status_code == 400


def test_an_instance_that_does_not_answer_is_said_so(tmp_path, monkeypatch):
    def down(*a, **k):
        raise SystemExit("ssh: connect to host 10.0.0.1 port 22: Connection refused")

    remote = Remote({}, {"jobs": down, "status": down})
    w = make_world(tmp_path, monkeypatch, tester=fake_tester(remote))
    out = get(w, "/tests/options", runs=w.v, target="4242").json()
    assert out["contact"]["ok"] is False and "did not answer" in out["contact"]["error"]
    assert out["runs"][0]["reason"] == "Not on instance 4242."


@pytest.mark.parametrize("want, final, expect", [(250, 300, "s200"), (300, 300, "final"), (None, 300, "final"),
                                                 (50, 300, "final"), (50, None, "final"), (1000, None, "s300")])
def test_default_file_rule(want, final, expect):
    files = [{"key": "s100", "label": "000100", "step": 100}, {"key": "s200", "label": "000200", "step": 200},
             {"key": "s300", "label": "000300", "step": 300}, {"key": "final", "label": "final", "step": None},
             {"key": "best", "label": "best", "step": None}]
    assert testroutes.default_file(files, want, final) == expect
    assert testroutes.default_file([{"key": "b", "label": "best", "step": None}], 10, None) == "b"


# ---------------------------------------------------------------- check


def test_check_counts_estimates_names_the_driver_and_reads_no_renderer(world, monkeypatch):
    def boom(*a, **k):
        raise AssertionError("a renderer or scorer was made")

    for name in ("make_runner", "make_scorer", "make_job"):
        monkeypatch.setattr(loratest, name, boom)
    out = no_tmp(world, post(world, "/tests/check", {"draft": draft_of(world, seeds="1, 2 3")}))
    assert out["ok"] is True and out["refusal"] is None
    assert out["pictures"] == 2 * 2 * 1 * 3 and out["estimate"].startswith("12 pictures")
    assert out["driver"]["contestant"] == "c1" and out["driver"]["render"]["width"] == 1024
    assert [p["reason"] for p in out["picks"]] == [None, None]
    bad = post(world, "/tests/check", {"draft": draft_of(world, seeds="1, x")}).json()
    assert bad["ok"] is False and bad["refusal"] == "Seeds: 'x' is not a whole number"
    none = post(world, "/tests/check", {"draft": draft_of(world, prompts=[])}).json()
    assert none["refusal"] == "Add at least one prompt."
    soup = post(world, "/tests/check", {"draft": draft_of(world, soups=[[0]])}).json()
    assert soup["refusal"] == "Each soup needs two or more LoRAs."
    for broken in ({"picks": [{"key": "run:nope::x.safetensors"}]}, {"soups": [[0, 5]]}, {"devices": ["gpu0"]},
                   {"prompts": [{"text": "p", "kind": "hands"}]}, {"seeds": True}):
        assert post(world, "/tests/check", {"draft": draft_of(world, **broken)}).status_code == 400, broken


def test_check_names_a_pick_of_another_base_model(world, monkeypatch):
    T = world.hooks.tester
    real = T.read_config

    def read(path):
        cfg = dict(real(path))
        if "finished-mia" in str(path):
            cfg["model_arch"] = "another-model"
        return cfg

    monkeypatch.setattr(T, "read_config", read)
    out = post(world, "/tests/check", {"draft": draft_of(world)}).json()
    assert out["picks"][0]["reason"] is None and "model_arch" in out["picks"][1]["reason"]


def test_check_shows_a_live_test_and_start_leaves_it_to_the_start_lock(tmp_path, monkeypatch):
    w = make_world(tmp_path, monkeypatch, age_queued=False)
    out = post(w, "/tests/check", {"draft": draft_of(w)}).json()
    assert out["live"] == w.tests["queued"]
    assert out["refusal"] == f"Test {w.tests['queued']} is still running; wait for it or stop it first."


# ---------------------------------------------------------------- start


def test_start_writes_the_test_and_a_repeat_of_its_key_gets_the_same_answer(world, monkeypatch):
    launched = []
    real = demo_runs.demo_test_launch
    monkeypatch.setattr(world.hooks.tester, "start_local", lambda spec, names: webui.lt_start_local(
        spec, names, base=world.root, launch=lambda d, b: launched.append(d) or real(d, b),
        intruders=world.root / "output" / "_intruders"))
    d = draft_of(world)
    first = start(world, d, key="same-key-123")
    assert first.status_code == 200, first.text
    out = first.json()
    assert out["started"] is True and out["where"] == "pc" and out["repeat"] is False
    assert out["url"] == f"/api/v1/tests/pc/{out['test_id']}"
    spec = json.loads((world.root / "output" / "_tests" / out["test_id"] / "spec.json").read_text(encoding="utf-8"))
    assert spec["contestants"][0]["run_id"] == "finished-elena-20261129-100000"
    assert spec["contestants"][0]["lora"].startswith("output/finished-elena/")  # relative to the install folder
    again = start(world, d, key="same-key-123").json()
    assert again["repeat"] is True and again["test_id"] == out["test_id"] and len(launched) == 1
    assert post(world, "/tests", {"draft": d, "start_key": "same-key-124"}).status_code == 400  # no confirm
    assert post(world, "/tests", {"draft": d, "start_key": "x", "confirm": True}).status_code == 400
    assert world.ui.test_keys.begin("busy-key-0001", testroutes.fingerprint(d)) is None
    r = start(world, d, key="busy-key-0001")
    assert r.status_code == 409 and r.json()["error"] == "in_progress"
    # a key belongs to its draft: the same key with another draft is refused, and nothing starts
    other = start(world, {**d, "name": "Another"}, key="same-key-123")
    assert other.status_code == 409 and other.json()["error"] == "start_key_reused" and len(launched) == 1


def test_start_keys_keep_answers_after_which_a_test_may_run():
    keys = testroutes.StartKeys(cap=2)
    assert keys.begin("k1", "a") is None
    keys.finish("k1", None)  # refused: may try again
    assert keys.begin("k1", "a") is None
    keys.finish("k1", {"test_id": "t1"})
    assert keys.begin("k1", "a") == (200, {"test_id": "t1"})
    assert keys.begin("k1", "b") is testroutes.StartKeys.MISMATCH
    assert keys.begin("k9", "a") is None and keys.begin("k9", "a") is testroutes.StartKeys.BUSY
    assert keys.begin("k9", "b") is testroutes.StartKeys.MISMATCH
    keys.finish("k9", {"test_id": "t9", "error": "unknown"}, 502)  # (a folder here could not be made: kept, 502)
    assert keys.begin("k9", "a") == (502, {"test_id": "t9", "error": "unknown"})
    keys.begin("k3", "a")
    keys.finish("k3", {"test_id": "k3"})
    assert keys.begin("k1", "a") is None  # the oldest went


def _remote_spec():
    picks = [{"path": "output/j/j.safetensors", "config": "output/j/config.yaml", "spec_lora": "output/j/j.safetensors",
              "spec_config": "output/j/config.yaml", "run_id": "rec-1", "label": "j"}]
    return webui.lt_build_spec("r", picks, [{"text": "p", "kind": "both"}], [1], [1.0], [], ["cuda:0"])


def test_remote_start_sends_its_own_test_id_and_looks_a_lost_answer_up(tmp_path):
    pulls = tmp_path / "pulls"
    pulls.mkdir()
    sent = {}

    def lost(args, config):
        sent["spec"] = json.loads(config)
        return Done(err="Connection reset by peer", code=255)

    found = Remote({"test-start": lost, "test-status": Done(out=json.dumps({"state": "queued"}))})
    got = webui.lt_start_remote(lambda iid: found, "42", _remote_spec(), pulls)
    tid = sent["spec"]["test_id"]
    assert loratest.TEST_ID_RE.match(tid) and got == {"test_id": tid, "started": True, "folder": True,
                                                      "message": f"Started test {tid} on instance 42."}
    assert found.calls[0][3] == webui.LT_START_TIMEOUT and found.calls[0][2] is False
    assert found.calls[1][0] == ("test-status", tid) and got.get("folder") is True
    mark = json.loads((pulls / "42" / "_tests" / tid / "remote.json").read_text(encoding="utf-8"))
    assert mark["loras"] == {"c1": "output/j/j.safetensors"} and mark["run_ids"] == {"c1": "rec-1"}
    assert "unconfirmed" not in mark
    # "No test named" right after a lost answer proves nothing (the start may still be checking the spec): may have
    # started, followed, never "Not started"
    gone = Remote({"test-start": Done(code=255), "test-status": Done(err="[refused] No test named x", code=1)})
    got = webui.lt_start_remote(lambda iid: gone, "43", _remote_spec(), pulls)
    assert got["started"] is None and got["folder"] is True and "May have started" in got["message"]
    assert json.loads((pulls / "43" / "_tests" / got["test_id"] / "remote.json").read_text(
        encoding="utf-8"))["unconfirmed"] is True
    # a success whose answer cannot be read: may have started, under the id this PC sent
    odd = Remote({"test-start": Done(out="garbage")})
    got = webui.lt_start_remote(lambda iid: odd, "46", _remote_spec(), pulls)
    assert got["started"] is None and got["test_id"] == json.loads(odd.calls[0][1])["test_id"]
    # no ssh route at all (nothing was sent): a clean "Not started"
    def no_route(iid):
        raise SystemExit("no instance 47 in the fleet")

    got = webui.lt_start_remote(no_route, "47", _remote_spec(), pulls)
    assert got["started"] is False and got["test_id"] is None and got["message"].startswith("Not started")
    # no answer either way: "may have started", followed under its id, never "Not started"
    silent = Remote({"test-start": Done(code=124), "test-status": Done(code=255)})
    got = webui.lt_start_remote(lambda iid: silent, "44", _remote_spec(), pulls)
    assert got["started"] is None and got["test_id"]
    assert "May have started on instance 44" in got["message"] and "Check that test before starting again" in \
        got["message"] and "Not started" not in got["message"]
    mark = json.loads((pulls / "44" / "_tests" / got["test_id"] / "remote.json").read_text(encoding="utf-8"))
    assert mark["unconfirmed"] is True
    # an exception on the way (rulz_remote raises SystemExit) is a lost answer too
    def broke(args, config):
        raise SystemExit("ssh died")

    got = webui.lt_start_remote(lambda iid: Remote({"test-start": broke, "test-status": Done(code=255)}), "45",
                                _remote_spec(), pulls)
    assert got["started"] is None and "May have started" in got["message"]


def test_the_start_route_says_may_have_started_for_an_instance_that_went_quiet(tmp_path, monkeypatch):
    remote = Remote({"test-start": Done(code=255), "test-status": Done(code=255)},
                    {"files": {"base": "/w/output", "files": [{"path": "j/j.safetensors", "size": 9},
                                                              {"path": "j/config.yaml", "size": 9}]}})
    w = make_world(tmp_path, monkeypatch, tester=fake_tester(remote))
    spawned = []
    w.ui.test_state["follower"] = testroutes.RemoteFollower(w.hooks.tester, spawn=spawned.append)
    r = start(w, draft_of(w, keys=["job:j::j.safetensors"], target="4242"))
    assert r.status_code == 200, r.text
    out = r.json()
    assert out["started"] is None and out["where"] == "4242" and "May have started" in out["message"]
    assert len(spawned) == 1  # the follower checks it in the background
    view = get(w, f"/tests/4242/{out['test_id']}").json()
    assert view["unconfirmed"] is True and view["state"] == "queued"
    refusing = Remote({"test-start": Done(err="[refused] A training job is running", code=1)},
                      {"files": remote.json["files"]})
    w.hooks.tester = fake_tester(refusing)(w.root)
    r = start(w, draft_of(w, keys=["job:j::j.safetensors"], target="4242"), key="start-key-0009")
    assert r.status_code == 409 and r.json()["message"] == "Not started: [refused] A training job is running"


# ---------------------------------------------------------------- the instance follower


class FakeTester:
    remote_mark = "remote.json"

    def __init__(self, polls, pull=None):
        self.polls, self.pull_fn, self.calls = list(polls), pull, []

    def poll(self, iid, dest, tid):
        self.calls.append("poll")
        got = self.polls.pop(0)
        if isinstance(got, BaseException):
            raise got
        if got[0] is not None:
            loratest.write_json(Path(dest) / "status.json", got[0])
        return got

    def pull(self, iid, dest, tid):
        self.calls.append("pull")
        if self.pull_fn is not None:
            self.pull_fn()
        webui.lt_remote_mark(dest, iid, tid, True)

    def mark(self, *a, **k):
        webui.lt_remote_mark(*a, **k)


def _dest(tmp_path, **mark):
    d = tmp_path / "fleet" / "42" / "_tests" / "t1"
    d.mkdir(parents=True)
    webui.lt_remote_mark(d, 42, "t1", **mark)
    return d


def test_follower_checks_once_at_a_time_at_most_every_interval_and_pulls_once(tmp_path):
    clock = [1000.0]
    queued = []
    t = FakeTester([({"state": "rendering"}, ""), ({"state": "done"}, ""), ({"state": "done"}, "")])
    f = testroutes.RemoteFollower(t, clock=lambda: clock[0], spawn=queued.append)
    d = _dest(tmp_path)
    assert f.kick("42", "t1", d) is True and f.kick("42", "t1", d) is False  # one at a time
    assert f.info("42", "t1")["state"] == "checking"
    queued.pop()()
    assert t.calls == ["poll"] and f.info("42", "t1")["state"] == "ok"
    assert f.kick("42", "t1", d) is False  # not again within 10 s
    clock[0] += 10
    assert f.kick("42", "t1", d) is True
    queued.pop()()
    assert t.calls == ["poll", "poll", "pull"]  # ended: downloaded once
    clock[0] += 10
    f.kick("42", "t1", d)
    queued.pop()()
    assert t.calls == ["poll", "poll", "pull", "poll"]  # pulled already: not again


def test_follower_backs_off_and_shows_an_instance_that_does_not_answer(tmp_path):
    clock = [1000.0]
    queued = []
    t = FakeTester([(None, "ssh: connect to host 1.2.3.4 port 22: Connection timed out"), SystemExit("gone"),
                    ({"state": "rendering"}, "")])
    f = testroutes.RemoteFollower(t, clock=lambda: clock[0], spawn=queued.append)
    d = _dest(tmp_path)
    f.kick("42", "t1", d)
    queued.pop()()
    info = f.info("42", "t1")
    assert info["state"] == "no_answer" and info["retry_in"] == 20 and info["last_answer"] is None
    assert "1.2.3.4" not in info["error"] and "Connection timed out" in info["error"]
    clock[0] += 19
    assert f.kick("42", "t1", d) is False
    clock[0] += 1
    f.kick("42", "t1", d)
    queued.pop()()
    assert f.info("42", "t1")["retry_in"] == 40  # longer each time
    clock[0] += 40
    f.kick("42", "t1", d)
    queued.pop()()
    assert f.info("42", "t1")["state"] == "ok" and f.info("42", "t1")["last_answer"] == clock[0]


def test_follower_gives_up_a_pull_the_listing_makes_unsafe_but_retries_a_broken_copy(tmp_path):
    clock = [0.0]
    queued = []

    def unsafe():
        raise webui.LtPullRefused("Unsafe test file path in the instance's listing; nothing was downloaded.")

    t = FakeTester([({"state": "done"}, "")] * 3, pull=unsafe)
    t.pull = lambda iid, dest, tid: (t.calls.append("pull"), unsafe())
    t.pull_refused = webui.LtPullRefused
    f = testroutes.RemoteFollower(t, clock=lambda: clock[0], spawn=queued.append)
    d = _dest(tmp_path)
    for _ in range(3):
        f.kick("42", "t1", d)
        queued.pop()()
        clock[0] += 10
    assert t.calls.count("pull") == 1 and "Unsafe" in f.info("42", "t1")["pull_error"]
    assert f.given_up("42", "t1")  # (the routes stop checking that ended test)
    t3 = FakeTester([({"state": "done"}, "")])  # a plain OSError whose text says "Unsafe" is not a refusal
    t3.pull = lambda iid, dest, tid: (_ for _ in ()).throw(OSError("Unsafe words in a passing fault"))
    t3.pull_refused = webui.LtPullRefused
    f3 = testroutes.RemoteFollower(t3, clock=lambda: clock[0], spawn=queued.append)
    d3 = tmp_path / "y" / "fleet" / "42" / "_tests" / "t1"
    d3.mkdir(parents=True)
    f3.kick("42", "t1", d3)
    queued.pop()()
    assert not f3.given_up("42", "t1")
    t2 = FakeTester([({"state": "done"}, "")] * 2)
    t2.pull = lambda iid, dest, tid: (t2.calls.append("pull"), (_ for _ in ()).throw(SystemExit("tar broke")))
    f2 = testroutes.RemoteFollower(t2, clock=lambda: clock[0], spawn=queued.append)
    d2 = tmp_path / "x" / "fleet" / "42" / "_tests" / "t1"
    d2.mkdir(parents=True)
    for _ in range(2):
        f2.kick("42", "t1", d2)
        queued.pop()()
        clock[0] += 10
    assert t2.calls.count("pull") == 2


def test_follower_marks_a_start_that_never_arrived_as_failed_only_after_the_grace(tmp_path):
    queued = []
    clock = [time.time()]
    t = FakeTester([(None, "[refused] No test named t1")] * 2)
    f = testroutes.RemoteFollower(t, clock=lambda: clock[0], spawn=queued.append)
    d = _dest(tmp_path, unconfirmed=True)
    (d / "spec.json").write_text("{}", encoding="utf-8")
    loratest.write_json(d / "status.json", {"state": "queued"})
    f.kick("42", "t1", d)
    queued.pop()()  # just started: the start may still be checking the spec there
    assert json.loads((d / "status.json").read_text(encoding="utf-8"))["state"] == "queued"
    assert f.info("42", "t1")["state"] == "ok" and "may still be on its way" in f.info("42", "t1")["note"]
    clock[0] += webui.LT_START_TIMEOUT + testroutes.UNCONFIRMED_GRACE_EXTRA + 5
    f.kick("42", "t1", d)
    queued.pop()()
    st = json.loads((d / "status.json").read_text(encoding="utf-8"))
    assert st["state"] == "failed" and "did not reach it" in st["error"]
    assert "unconfirmed" not in json.loads((d / "remote.json").read_text(encoding="utf-8"))


def test_follower_marks_a_test_the_instance_lost_after_the_grace(tmp_path):
    queued = []
    clock = [1000.0]
    t = FakeTester([(None, "[refused] No test named t1")] * 2)
    t.lost_state = "lost"
    f = testroutes.RemoteFollower(t, clock=lambda: clock[0], spawn=queued.append)
    d = _dest(tmp_path)
    loratest.write_json(d / "status.json", {"state": "rendering"})
    f.kick("42", "t1", d)
    queued.pop()()
    assert json.loads((d / "status.json").read_text(encoding="utf-8"))["state"] == "rendering"
    clock[0] += testroutes.LOST_GRACE
    f.kick("42", "t1", d)
    queued.pop()()
    st = json.loads((d / "status.json").read_text(encoding="utf-8"))
    assert st["state"] == "lost" and webui.lt_state(d, st, remote=True) == "lost"
    assert "lost" not in webui.LT_ACTIVE_STATES


def test_follower_notes_are_bounded():
    f = testroutes.RemoteFollower(FakeTester([]), spawn=lambda fn: None)
    for i in range(testroutes.FOLLOWED_KEPT + 20):
        f.info("42", f"t{i}")
    assert len(f._info) <= testroutes.FOLLOWED_KEPT


def test_an_instance_test_answer_never_waits_on_the_instance(world):
    spawned = []
    world.ui.test_state["follower"] = testroutes.RemoteFollower(world.hooks.tester, spawn=spawned.append)
    tid = world.tests["instance"]
    d = world.root / "fleet" / "4242" / "_tests" / tid
    get(world, f"/tests/4242/{tid}")
    assert spawned == []  # done and pulled: nothing to follow
    (d / "status.json").write_text(json.dumps({"state": "rendering", "done": 3, "total": 16}), encoding="utf-8")
    out = get(world, f"/tests/4242/{tid}").json()
    assert out["state"] == "rendering" and out["contact"]["state"] == "checking" and len(spawned) == 1
    get(world, f"/tests/4242/{tid}")
    assert len(spawned) == 1  # still checking: no second check
    spawned.pop()()  # the demo instance answers from the folder
    assert get(world, f"/tests/4242/{tid}").json()["contact"]["state"] == "ok"


# ---------------------------------------------------------------- the answers


def test_a_done_test_answers_its_grid_with_picture_addresses(world):
    tid = world.tests["done"]
    out = no_tmp(world, get(world, f"/tests/pc/{tid}"))
    assert out["state"] == "done" and out["state_text"] == "Done" and out["can_stop"] is False
    assert out["spec"]["pictures"] == 16 and [c["run_id"] for c in out["spec"]["contestants"]] == \
        ["finished-elena-20261129-100000", "finished-mia-20261129-103000"]
    cols = out["grid"]["columns"]
    assert [(c["contestant"], c["strength"]) for c in cols] == [("c1", 0.8), ("c1", 1.0), ("c2", 0.8), ("c2", 1.0)]
    assert sum(c["winner"] for c in cols) == 1 and sum(c["best"] for c in cols) == 2
    win = out["results"]["winner"]
    assert next(c for c in cols if c["winner"])["contestant"] == win["contestant"] and win["label"]
    assert out["results"]["render"]["width"] == 512 and out["results"]["render"]["gpus"] == 1
    rows = out["grid"]["rows"]
    assert len(rows) == 4 and rows[0]["prompt_index"] == 0 and rows[0]["kind"] == "face"
    img = rows[0]["cells"][0]["img"]
    assert img == f"/api/v1/tests/pc/{tid}/img/images/c1/s0.80_p0_seed1.png"
    r = world.client.get(img)
    assert r.status_code == 200 and r.headers["content-type"] == "image/png"
    for bad in ("images/../spec.json", "spec.json", "images/c1/../../status.json", "..%2F..%2Fdemo.json"):
        assert get(world, f"/tests/pc/{tid}/img/{bad}").status_code == 404, bad
    for bad in ("x", "4242x", "..", "pc/.."):
        assert get(world, f"/tests/{bad}/{tid}").status_code == 404, bad
    assert get(world, "/tests/pc/../demo").status_code == 404


def test_running_stopped_and_failed_tests(world):
    t = world.tests
    stopped = get(world, f"/tests/pc/{t['stopped']}").json()
    assert stopped["state"] == "stopped" and stopped["results"]["complete"] is False
    assert sum(c is not None for r in stopped["grid"]["rows"] for c in r["cells"]) == 9
    failed = get(world, f"/tests/pc/{t['failed']}").json()
    assert failed["state"] == "failed" and failed["error"] == "CUDA out of memory (demo)" and failed["results"] is None
    assert sum(c is not None for r in failed["grid"]["rows"] for c in r["cells"]) == 3  # the pictures already made
    demo_runs.freshen_tests(world.root)  # (this process stands in for the tester)
    running = get(world, f"/tests/pc/{t['running']}").json()
    assert running["state"] == "rendering" and running["active"] and running["can_stop"]
    assert running["done"] == 5 and running["eta_text"] == "5:30 left"
    stop = post(world, f"/tests/pc/{t['running']}/stop", {"confirm": True}).json()
    assert stop == {"stopping": True, "message": webui.LT_STOPPING}
    assert (world.root / "output" / "_tests" / t["running"] / "STOP").is_file()
    assert post(world, f"/tests/pc/{t['running']}/stop", {}).status_code == 400
    listed = get(world, "/tests").json()
    assert listed["live"] in (t["running"], t["queued"])  # (freshen_tests makes both live; the newest is named)
    assert [x["where"] for x in listed["tests"] if x["id"] == t["instance"]] == ["4242"]


def test_a_pulled_test_is_read_as_instance_data(world):
    """A test downloaded from an instance whose spec and results are hostile: only what fits the spec is shown, the
    picture paths are made here, the run ids come from remote.json, and texts are cleaned."""
    tid = "t20261201-000000-bad0"
    d = world.root / "fleet" / "4242" / "_tests" / tid
    spec = demo_runs.demo_test_spec(tid, "x" * 900, [
        {"id": "c1", "label": "ok", "lora": "output/vast-run/vast-run.safetensors", "config": "c", "run_id": "evil"},
        {"id": "../c2", "label": "bad id", "lora": "l", "config": "c"}, "not a dict"])
    spec["strengths"] = [1.0, 7.0, "x"]
    spec["seeds"] = [1, True, 2.5]
    demo_runs.write_json(d / "spec.json", spec)
    (d / "images" / "c1").mkdir(parents=True)
    demo_runs.picture(d / "images" / "c1" / "s1.00_p0_seed1.png", 1)
    (world.root / "fleet" / "4242" / "secret.png").write_bytes(b"x")
    demo_runs.write_json(d / "results.json", {
        "complete": "yes", "scale": "<script>", "scale_note": "read C:\\Users\\someone\\refs and /home/u/x/y.png",
        "contestants": [{"id": "c1", "label": "fine"}],
        "cells": [{"contestant": "c1", "strength": 1.0, "prompt": 0, "seed": 1, "image": "../../secret.png",
                   "face": 50, "body": "NaN", "gold": None, "combined": 1e999},
                  {"contestant": "evil", "strength": 1.0, "prompt": 0, "seed": 1, "image": "x"},
                  {"contestant": "c1", "strength": 7.0, "prompt": 0, "seed": 1},
                  {"contestant": "c1", "strength": 1.0, "prompt": 99, "seed": 1},
                  {"contestant": "c1", "strength": 1.0, "prompt": True, "seed": 1}],
        "columns": [{"contestant": "c1", "strength": 1.0, "combined": 50, "n": 1}],
        "best_strength": {"c1": 1.0, "evil": 1.0}, "winner": {"contestant": "c1", "strength": 1.0}})
    demo_runs.write_json(d / "status.json", {"state": "done"})
    demo_runs.write_json(d / "remote.json", {"instance": "4242", "test_id": tid, "pulled": True,
                                             "run_ids": {"c1": "vast-4242-vast-run-20261129-180000"},
                                             "loras": {"c1": "output/vast-run/vast-run.safetensors"}})
    out = no_tmp(world, get(world, f"/tests/4242/{tid}"))
    assert len(out["name"]) <= 200 and [c["id"] for c in out["spec"]["contestants"]] == ["c1"]
    assert out["spec"]["strengths"] == [1.0] and out["spec"]["seeds"] == [1]
    assert out["spec"]["contestants"][0]["run_id"] == "vast-4242-vast-run-20261129-180000"  # remote.json, not "evil"
    cells = [c for r in out["grid"]["rows"] for c in r["cells"] if c is not None]
    assert len(cells) == 1 and cells[0]["img"].endswith("/img/images/c1/s1.00_p0_seed1.png")
    assert cells[0]["face"] == 50 and cells[0]["body"] is None and cells[0]["combined"] is None
    assert out["results"]["scale"] is None and out["results"]["complete"] is False
    assert "C:\\Users" not in out["results"]["scale_note"] and "/home/u" not in out["results"]["scale_note"]
    assert "evil" not in json.dumps(out["results"])
    assert world.client.get(cells[0]["img"]).status_code == 200
    pick = get(world, f"/tests/4242/{tid}/pick/c1").json()
    assert pick["run_id"] == "vast-4242-vast-run-20261129-180000" and pick["file"] == "vast-run.safetensors"


def test_exports_are_made_on_demand(world):
    tid = world.tests["done"]
    r = get(world, f"/tests/pc/{tid}/file/grid")
    assert r.status_code == 200 and r.headers["content-type"] == "image/jpeg" and r.headers["x-pages"] == "1"
    assert (world.root / "output" / "_tests" / tid / "export" / "grid.jpg").is_file()
    assert get(world, f"/tests/pc/{tid}").json()["exports"]["grid"] == ["grid.jpg"]
    assert get(world, f"/tests/pc/{tid}/file/grid", page=2).status_code == 404
    assert get(world, f"/tests/pc/{tid}/file/report.exe").status_code == 404
    assert get(world, f"/tests/pc/{world.tests['failed']}/file/grid").status_code == 409
    pytest.importorskip("openpyxl")
    r = get(world, f"/tests/pc/{tid}/file/scores")
    assert r.status_code == 200 and "attachment" in r.headers["content-disposition"]


# ---------------------------------------------------------------- Pick


def test_pick_a_column_of_this_pc(world):
    out = no_tmp(world, get(world, f"/tests/pc/{world.tests['done']}/pick/c1"))
    assert out == {"run_id": "finished-elena-20261129-100000", "file": "finished-elena_000200.safetensors",
                   "label": "000200", "step": 200, "strength": 1.0, "where": "pc", "local": True, "instance": None,
                   "job": "finished-elena", "fetched": None}
    assert get(world, f"/tests/pc/{world.tests['done']}/pick/c9").status_code == 404
    r = post(world, f"/tests/pc/{world.tests['done']}/pick/c1/download", {"confirm": True})
    assert r.status_code == 400


def test_soups_and_loose_folders_cannot_be_picked(world):
    tid = "t20261201-000000-50c0"
    spec = demo_runs.demo_test_spec(tid, "soup", [
        {"id": "c1", "label": "a", "lora": "output/finished-elena/finished-elena.safetensors", "config": "c",
         "run_id": "finished-elena-20261129-100000"},
        {"id": "c2", "label": "loose", "lora": "output/loose/loose.safetensors", "config": "c", "run_id": None}])
    spec["soups"] = [{"id": "s1", "label": "soup c1+c2", "of": ["c1", "c2"], "weights": None}]
    demo_runs.demo_test_folder(world.root / "output" / "_tests" / tid, spec, {"state": "done"}, 0, False)
    for cid, word in (("s1", "soup"), ("c2", "loose folder")):
        r = get(world, f"/tests/pc/{tid}/pick/{cid}")
        assert r.status_code == 409 and r.json()["error"] == "cannot_pick" and word in r.json()["message"]


def wait_download(w, job):
    for _ in range(300):
        job = get(w, f"/tests/downloads/{job['id']}").json()
        if job["state"] != "running":
            return job
        time.sleep(0.02)
    raise AssertionError(job)


def test_pick_an_instance_column_downloads_that_one_file_with_progress(world):
    tid = world.tests["instance"]
    before = get(world, f"/tests/4242/{tid}/pick/c1").json()
    assert before["local"] is False and before["fetched"] is None and before["job"] == "vast-run"
    assert post(world, f"/tests/4242/{tid}/pick/c1/download", {}).status_code == 400  # no confirm
    job = post(world, f"/tests/4242/{tid}/pick/c1/download", {"confirm": True}).json()
    assert job["instance"] == "4242" and job["file"] == "vast-run_000200.safetensors"
    done = wait_download(world, job)
    size = len(demo_runs.demo_lora_bytes(200))
    assert done["state"] == "done" and done["size"] == size and done["bytes"] == size and done["frac"] == 1.0
    f = world.root / "fleet" / "4242" / "vast-run" / "vast-run_000200.safetensors"
    assert f.read_bytes() == demo_runs.demo_lora_bytes(200)
    assert (f.parent / "config.yaml").is_file()  # (Copy to ComfyUI reads the model from it)
    after = get(world, f"/tests/4242/{tid}/pick/c1").json()
    assert after["local"] is True and after["fetched"]["download"].endswith("/vast-run/vast-run_000200.safetensors")
    r = world.client.get(after["fetched"]["download"])
    assert r.status_code == 200 and r.content == f.read_bytes() and "attachment" in r.headers["content-disposition"]
    r = world.client.post(after["fetched"]["comfyui"], json={}, headers=world.head)
    assert r.status_code == 409 and r.json()["error"] == "comfyui_folder"  # actions.comfyui answered
    for bad in ("/tests/fetched/4242/vast-run/..%2F..%2Fdemo.json", "/tests/fetched/4242/../x.safetensors",
                "/tests/fetched/x/vast-run/vast-run.safetensors", "/tests/fetched/4242/vast-run/config.yaml"):
        assert world.client.get("/api/v1" + bad).status_code == 404, bad
    assert get(world, "/tests/downloads/nope").status_code == 404


def test_a_download_that_breaks_ends_failed_and_can_be_tried_again(world, monkeypatch):
    class BrokenRR(demo_runs.DemoRR):
        @staticmethod
        def fetch(remote, base, files, dest, *, progress=None):
            raise SystemExit("rsync died talking to root@10.1.2.3 at C:\\Users\\someone\\fleet")

    monkeypatch.setattr(world.hooks.tester, "fetch_lora", lambda iid, job, name, progress=None, on_size=None:
                        webui.lt_fetch_lora(demo_runs.DemoRemote(world.root, iid), iid, job, name,
                                            world.root / "fleet", rr=BrokenRR, progress=progress, on_size=on_size))
    tid = world.tests["instance"]
    job = post(world, f"/tests/4242/{tid}/pick/c1/download", {"confirm": True}).json()
    done = wait_download(world, job)
    assert done["state"] == "failed" and "rsync died" in done["error"] and "C:\\Users" not in done["error"]
    again = post(world, f"/tests/4242/{tid}/pick/c1/download", {"confirm": True}).json()
    assert again["id"] != job["id"]  # not blocked by the failed one


def test_a_local_launch_that_fails_answers_started_false_with_its_test(world, monkeypatch):
    def broken(test_dir, base):
        raise OSError("no python here")

    monkeypatch.setattr(world.hooks.tester, "start_local", lambda spec, names: webui.lt_start_local(
        spec, names, base=world.root, launch=broken, intruders=world.root / "output" / "_intruders"))
    out = start(world, draft_of(world)).json()
    assert out["started"] is False and out["test_id"] and "did not start" in out["message"]
    assert get(world, f"/tests/pc/{out['test_id']}").json()["state"] == "failed"


class FakeRR:
    def __init__(self, data=b"", moving=None):
        self.data, self.moving, self.fetched = data, moving, []

    def fleet_move_in_progress(self):
        return self.moving

    def fetch(self, remote, base, files, dest, *, progress=None):
        self.fetched.append(list(files))
        for rel in files:
            p = Path(dest) / rel
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_bytes(self.data)


def test_fetch_lora_copies_only_a_listed_file_and_removes_a_short_copy(tmp_path):
    pulls = tmp_path / "pulls"
    pulls.mkdir()
    listing = {"base": "/w/output", "files": [{"path": "j/j.safetensors", "size": 10},
                                              {"path": "j/config.yaml", "size": 3}]}
    remote = Remote({}, {"files": listing})
    rr = FakeRR(b"0123456789")
    sizes = []
    got = webui.lt_fetch_lora(remote, "42", "j", "j.safetensors", pulls, rr=rr, on_size=sizes.append)
    assert got == pulls / "42" / "j" / "j.safetensors" and sizes == [10]
    assert rr.fetched == [["j/j.safetensors", "j/config.yaml"]]
    webui.lt_fetch_lora(remote, "42", "j", "j.safetensors", pulls, rr=rr)
    assert len(rr.fetched) == 1  # already here at its size: nothing copied again
    short = FakeRR(b"0123")
    with pytest.raises(OSError, match="came short"):
        webui.lt_fetch_lora(remote, "43", "j", "j.safetensors", pulls, rr=short)
    assert not (pulls / "43" / "j" / "j.safetensors").exists()
    with pytest.raises(OSError, match="does not have"):
        webui.lt_fetch_lora(remote, "42", "j", "other.safetensors", pulls, rr=rr)
    with pytest.raises(OSError, match="being moved"):
        webui.lt_fetch_lora(remote, "42", "j", "j.safetensors", pulls, rr=FakeRR(moving={"pid": 1}))
    for iid, job, name in (("x", "j", "j.safetensors"), ("42", "../j", "j.safetensors"), ("42", "_tests", "a.safetensors"),
                           ("42", "j", "../j.safetensors"), ("42", "j", "j.yaml"), ("42", "j", "con.safetensors")):
        with pytest.raises(OSError):
            webui.lt_fetch_lora(remote, iid, job, name, pulls, rr=rr)


# ---------------------------------------------------------------- blind compare of test columns


def test_blind_compare_of_two_columns_votes_as_the_classic_tab(world, monkeypatch, tmp_path):
    monkeypatch.setattr(blind, "coin", lambda: False)
    for where, tid in (("pc", world.tests["done"]), ("4242", world.tests["instance"])):
        x, y = {"contestant": "c1", "strength": 0.8}, {"contestant": "c2", "strength": 1.0}
        s = post(world, f"/tests/{where}/{tid}/blind", {"x": x, "y": y}).json()
        assert s["total"] == 4 and s["pair"]["label"] == "Prompt 1, seed 1"
        assert world.client.get(s["pair"]["x_img"]).status_code == 200
        before = len(votes.load(world.root / "history"))
        post(world, f"/compare/blind/{s['session']}/vote", {"pair": s["pair"]["id"], "choice": "x"})
        new = votes.load(world.root / "history")[before:]
        # classic: the same columns, its builder and its record call, into another folder
        d = (world.root / "output" / "_tests" if where == "pc" else world.root / "fleet" / "4242" / "_tests") / tid
        results = json.loads((d / "results.json").read_text(encoding="utf-8"))
        pairs = webui.blind_pairs_from_test(results, x, y, d)
        classic = tmp_path / f"classic-{where}"
        classic.mkdir()
        p = sorted(pairs, key=lambda q: (q["prompt"], q["seed"]))[0]
        votes.record(p["a"]["item"], p["b"]["item"], p["prompt"], p["seed"], "a", True,
                     {"a": p["a"].get("scores"), "b": p["b"].get("scores")}, root=classic)
        old = votes.load(classic)
        assert len(new) == 1 and len(old) == 1
        n, o = new[0], old[0]
        assert (n["a"], n["b"], n["probe"], n["seed"], n["winner"], n["blind"], n.get("scores")) == \
            (o["a"], o["b"], o["probe"], o["seed"], o["winner"], o["blind"], o.get("scores"))
        assert n["a"] == votes.test_item(tid, "c1", 0.8) and n["probe"] == "0"
        assert votes.comparison_key(n) == votes.comparison_key(o)
    r = post(world, f"/tests/pc/{world.tests['done']}/blind", {"x": {"contestant": "c1", "strength": 0.8},
                                                                "y": {"contestant": "c1", "strength": 0.8}})
    assert r.status_code == 400
    r = post(world, f"/tests/pc/{world.tests['done']}/blind", {"x": {"contestant": "c1", "strength": 0.5},
                                                                "y": {"contestant": "c2", "strength": 1.0}})
    assert r.status_code == 400
    assert post(world, f"/tests/pc/{world.tests['failed']}/blind",
                {"x": {"contestant": "c1", "strength": 0.8}, "y": {"contestant": "c2", "strength": 1.0}}
                ).status_code == 409


def test_a_test_pair_never_points_outside_its_folder(tmp_path):
    d = tmp_path / "_tests" / "t9"
    (d / "images").mkdir(parents=True)
    demo_runs.picture(d / "images" / "a.png", 1)
    demo_runs.picture(tmp_path / "secret.png", 2)
    cells = [{"contestant": "c1", "strength": 1.0, "prompt": 0, "seed": 1, "image": "images/a.png"},
             {"contestant": "c2", "strength": 1.0, "prompt": 0, "seed": 1, "image": "../../secret.png"},
             {"contestant": "c1", "strength": 1.0, "prompt": 1, "seed": 1, "image": "images/a.png"},
             {"contestant": "c2", "strength": 1.0, "prompt": 1, "seed": 1, "image": "images/a.png"}]
    pairs = blindpairs.blind_pairs_from_test({"cells": cells}, {"contestant": "c1", "strength": 1.0},
                                             {"contestant": "c2", "strength": 1.0}, d)
    assert [(p["prompt"], p["seed"]) for p in pairs] == [("1", 1)]


# ---------------------------------------------------------------- small parts


def test_redact_takes_out_paths_addresses_and_tokens():
    text = ("could not read C:\\Users\\someone\\x.yaml, \\\\server\\share\\a, /workspace/RulzTrainer/output/j/a and "
            "https://example.com/a?X-Amz-Signature=abc token " + "a" * 40 + " hf_" + "b" * 20)
    out = testroutes.redact(text)
    for gone in ("C:\\Users", "\\\\server", "/workspace", "example.com", "a" * 40, "hf_"):
        assert gone not in out, gone
    assert testroutes.redact("output/j/j.safetensors is missing") == "output/j/j.safetensors is missing"
    assert testroutes.redact(None) is None and len(testroutes.redact("x" * 1000)) == 400


def test_redact_takes_out_hosts_ips_and_secret_pairs():
    text = ("ssh root@ssh5.vast.ai -p 41234 to 10.20.30.40:22 failed; token=abc api_key: 'xyz' password=p4ss "
            "Authorization: Bearer abcdef key=CIVITAIKEY123")
    out = testroutes.redact(text)
    for gone in ("root@", "ssh5.vast.ai", "10.20.30.40", "abc ", "xyz", "p4ss", "abcdef", "CIVITAIKEY123"):
        assert gone not in out, (gone, out)
    assert "<address>" in out and "<token>" in out
    assert testroutes.redact("c1 @ 0.80 is the winner") == "c1 @ 0.80 is the winner"


def test_the_tester_routes_answer_503_without_a_tester(world):
    world.hooks.tester = None
    assert get(world, "/tests").status_code == 503


# ---------------------------------------------------------------- review fixes


def _pulled(world, tid="t20261201-000000-ba5e", status=None, spec=None, results=None, mark=True):
    d = world.root / "fleet" / "4242" / "_tests" / tid
    d.mkdir(parents=True, exist_ok=True)
    demo_runs.write_json(d / "spec.json", spec if spec is not None else demo_runs.demo_test_spec(tid, "pulled", [
        {"id": "c1", "label": "ok", "lora": "output/vast-run/vast-run.safetensors", "config": "c"}]))
    demo_runs.write_json(d / "status.json", status if status is not None else {"state": "done"})
    if results is not None:
        demo_runs.write_json(d / "results.json", results)
    if mark:
        demo_runs.write_json(d / "remote.json", {"instance": "4242", "test_id": tid, "pulled": True,
                                                 "run_ids": {"c1": "vast-4242-vast-run-20261129-180000"},
                                                 "loras": {"c1": "output/vast-run/vast-run.safetensors"}})
    return tid, d


def test_hostile_status_and_spec_types_never_break_the_list_or_the_page(world):
    bad_status = {"state": ["rendering"], "done": "x", "total": {"a": 1}, "eta_s": [1], "current": ["a"] * 9000,
                  "error": {"x": "C:\\Users\\someone"}, "pid": 999999}
    bad_spec = {"name": ["n"], "contestants": [{"id": ["c1"]}, {"id": "c1", "label": {"x": 1}, "lora": ["l"]}],
                "soups": [{"id": "s1", "of": [["c1"], {"a": 1}, "c1"]}], "prompts": ["p", ["q"]],
                "prompt_kinds": [["face"], {"k": 1}], "seeds": [1, [2]], "strengths": [1.0, [1.0]], "devices": [["x"]]}
    bad_results = {"cells": [{"contestant": ["c1"], "strength": 1.0, "prompt": 0, "seed": 1}, "x"],
                   "columns": [{"contestant": {"c": 1}, "strength": 1.0}], "winner": {"contestant": ["c1"]},
                   "contestants": [{"id": ["c1"], "label": "x"}], "best_strength": {"c1": [1]}}
    tid, _ = _pulled(world, status=bad_status, spec=bad_spec, results=bad_results)
    r = get(world, f"/tests/4242/{tid}")
    assert r.status_code == 200, r.text
    out = r.json()
    assert out["state"] == "unknown" and out["done"] == 0 and out["total"] == 0 and out["eta_text"] == ""
    assert "C:\\Users" not in json.dumps(out) and [c["id"] for c in out["spec"]["contestants"]] == ["c1"]
    listed = get(world, "/tests")
    assert listed.status_code == 200 and [x["state"] for x in listed.json()["tests"] if x["id"] == tid] == ["unknown"]
    # a pulled test without remote.json: its state is the instance's own, never one made from a pid here
    tid2, _ = _pulled(world, tid="t20261201-000000-ba5f", status={"state": "rendering", "pid": 999999}, mark=False)
    assert get(world, f"/tests/4242/{tid2}").json()["state"] == "rendering"
    r = get(world, f"/tests/4242/{tid2}/pick/c1")
    assert r.status_code == 409 and r.json()["error"] == "cannot_pick"
    # a file over the size cap is not read
    tid3, d3 = _pulled(world, tid="t20261201-000000-ba60")
    (d3 / "spec.json").write_bytes(b" " * (testroutes.JSON_MAX + 1))
    assert get(world, f"/tests/4242/{tid3}").json()["spec"]["contestants"] == []


def test_a_spec_with_more_pictures_than_a_test_may_render_shows_no_grid(world):
    spec = demo_runs.demo_test_spec("t20261201-000000-b16", "big", [
        {"id": f"c{i}", "label": "x", "lora": "l", "config": "c"} for i in range(1, 60)])
    spec["seeds"] = list(range(200))
    tid, _ = _pulled(world, tid="t20261201-000000-b160", spec=spec)
    out = get(world, f"/tests/4242/{tid}").json()
    assert out["spec"]["contestants"] == [] and out["grid"]["rows"] == []


def test_pick_of_an_instance_test_takes_its_file_only_from_remote_json(world):
    tid, d = _pulled(world, tid="t20261201-000000-a0a0", results={"cells": []})
    mark = json.loads((d / "remote.json").read_text(encoding="utf-8"))
    mark.pop("loras")
    demo_runs.write_json(d / "remote.json", mark)  # (an older Trainer's notes: run ids, no files)
    r = get(world, f"/tests/4242/{tid}/pick/c1")
    assert r.status_code == 409 and r.json()["error"] == "cannot_pick" and "older Trainer" in r.json()["message"]
    assert post(world, f"/tests/4242/{tid}/pick/c1/download", {"confirm": True}).status_code == 409


def test_exports_of_an_instance_test_use_the_checked_data(world):
    tid, d = _pulled(world, tid="t20261201-000000-e0e0", results={
        "complete": True, "scale_note": "refs in C:\\Users\\someone\\refs",
        "cells": [{"contestant": "c1", "strength": 1.0, "prompt": 0, "seed": 1, "image": "../../../demo.json",
                   "combined": 50}], "columns": [{"contestant": "c1", "strength": 1.0, "combined": 50, "n": 1}]})
    (d / "export").mkdir()
    (d / "export" / "grid.jpg").write_bytes(b"an instance's own file")  # never served for an instance test
    seen = {}
    real = world.hooks.tester.export

    def spy(kind, test_dir, data=None, out_dir=None):
        seen.update(kind=kind, data=data, out_dir=out_dir)
        return real(kind, test_dir, data=data, out_dir=out_dir)

    world.hooks.tester.export = spy
    r = get(world, f"/tests/4242/{tid}/file/grid")
    assert r.status_code == 200 and r.content != b"an instance's own file"
    assert seen["data"] is not None and Path(seen["out_dir"]).name == "export-checked"
    spec, results = seen["data"]
    assert results["cells"][0]["image"] == "images/c1/s1.00_p0_seed1.png" and "C:\\Users" not in results["scale_note"]
    assert "lora" not in spec["contestants"][0]
    assert get(world, f"/tests/4242/{tid}").json()["exports"]["grid"] == ["grid.jpg"]  # (export-checked/'s)


def test_the_exports_of_an_instance_test_keep_the_measures_and_its_one_column_without_a_lora(world):
    from openpyxl import load_workbook

    tid = "t20261201-000000-e1e1"
    spec = demo_runs.demo_test_spec(tid, "pulled", [
        {"id": c, "label": c, "lora": f"output/vast-run/{c}.safetensors", "config": "c"} for c in ("c1", "c2")])
    spec.update(strengths=[0.0, 1.0], without_once=True)
    said = {"ok": True, "note": None}
    _pulled(world, tid=tid, spec=spec, results={
        "complete": True, "cells": [],
        "columns": [{"contestant": c, "strength": s, "combined": 50, "n": 4, "clarity": 12.0, "soft": False,
                     "framing": {"kept": 3, "counted": 4, "base_miss": 0}, "copy": 0.2, "copied": 0}
                    for c, s in (("c1", 0.0), ("c1", 1.0), ("c2", 1.0))],
        "measures": {"clarity": said, "framing": said, "copy": said},
        "suggested": {"contestant": "c2", "strength": 1.0, "why": "Framing kept 3 of 4.", "not_checked": []}})
    r = get(world, f"/tests/4242/{tid}/file/scores")
    assert r.status_code == 200, r.text
    wb = load_workbook(io.BytesIO(r.content))
    head, *rows = [[c.value for c in row] for row in wb["Columns"]]
    assert [(x[head.index("Contestant")], x[head.index("Strength")]) for x in rows] == [("c1", 0), ("c1", 1), ("c2", 1)]
    assert rows[2][head.index("Framing kept")] == "3 of 4" and rows[2][head.index("Suggested")] == "suggested"
    settings = {row[0].value: row[1].value for row in wb["Test"].iter_rows()}
    assert settings["suggested"] == "Advice only: c2 (c2) at strength 1.00. Framing kept 3 of 4."


def test_a_pull_never_writes_into_export_checked(tmp_path):
    dest = tmp_path / "pulls" / "42" / "_tests" / "t1"
    dest.mkdir(parents=True)
    with pytest.raises(webui.LtPullRefused):
        webui.lt_check_pull(dest, [{"path": "export-checked/grid.jpg"}], tmp_path / "pulls")
    webui.lt_check_pull(dest, [{"path": "export/grid.jpg"}, {"path": "images/c1/a.png"}], tmp_path / "pulls")


def test_an_instance_that_does_not_answer_during_check_or_start_is_said_so(tmp_path, monkeypatch):
    def down(*a, **k):
        raise SystemExit("ssh: connect to host 10.0.0.9 port 22: Connection refused")

    remote = Remote({}, {"files": down, "jobs": down, "status": down})
    w = make_world(tmp_path, monkeypatch, tester=fake_tester(remote))
    d = draft_of(w, keys=["job:j::j.safetensors"], target="4242")
    r = post(w, "/tests/check", {"draft": d})
    assert r.status_code == 200 and r.json()["ok"] is False
    assert r.json()["refusal"].startswith("Instance 4242 did not answer") and "10.0.0.9" not in r.text
    r = start(w, d)
    assert r.status_code == 409 and r.json()["error"] == "not_started" and "did not answer" in r.json()["message"]
    assert not any(c[0][0] == "test-start" for c in remote.calls)


def test_a_start_that_may_have_reached_the_instance_is_never_sent_twice(tmp_path, monkeypatch):
    listing = {"files": {"base": "/w/output", "files": [{"path": "j/j.safetensors", "size": 9},
                                                        {"path": "j/config.yaml", "size": 9}]}}
    remote = Remote({"test-start": Done(code=255), "test-status": Done(err="[refused] No test named x", code=1)},
                    listing)
    w = make_world(tmp_path, monkeypatch, tester=fake_tester(remote))
    w.ui.test_state["follower"] = testroutes.RemoteFollower(w.hooks.tester, spawn=lambda fn: None)
    d = draft_of(w, keys=["job:j::j.safetensors"], target="4242")
    first = start(w, d, key="maybe-key-001").json()
    assert first["started"] is None and first["test_id"]
    again = start(w, d, key="maybe-key-001").json()
    assert again["repeat"] is True and again["test_id"] == first["test_id"]
    assert sum(c[0][0] == "test-start" for c in remote.calls) == 1
    # started, but the folder here could not be made: 502 with the test id, kept for the key too
    monkeypatch.setattr(webui, "lt_check_dest", lambda dest, pulls=None: (_ for _ in ()).throw(
        webui.LtPullRefused("The test's download folder is a link; it is not used.")) if dest.name != "t" else dest)
    ok_remote = Remote({"test-start": lambda args, config: Done(out=json.dumps({"test_id": json.loads(config)[
        "test_id"]}))}, listing)
    w.hooks.tester = fake_tester(ok_remote)(w.root)
    r = start(w, d, key="folder-key-01")
    assert r.status_code == 502 and r.json()["error"] == "unknown" and r.json()["test_id"]
    r2 = start(w, d, key="folder-key-01")
    assert r2.status_code == 502 and r2.json()["repeat"] is True
    assert sum(c[0][0] == "test-start" for c in ok_remote.calls) == 1


def test_a_copy_that_breaks_mid_way_leaves_no_file_and_no_part_folder(tmp_path):
    pulls = tmp_path / "pulls"
    pulls.mkdir()
    listing = {"base": "/w/output", "files": [{"path": "j/j.safetensors", "size": 10}]}

    class Breaks(FakeRR):
        def fetch(self, remote, base, files, dest, *, progress=None):
            p = Path(dest) / "j" / "j.safetensors"
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_bytes(b"0123")
            raise SystemExit("the stream dropped")

    with pytest.raises(SystemExit):
        webui.lt_fetch_lora(Remote({}, {"files": listing}), "42", "j", "j.safetensors", pulls, rr=Breaks())
    assert not (pulls / "42" / "j" / "j.safetensors").exists()
    assert not [p for p in (pulls / "42").iterdir() if p.name.startswith(webui.LT_PART_PREFIX)]


def test_a_file_being_downloaded_is_not_offered_as_here(world):
    tid = world.tests["instance"]
    f = world.root / "fleet" / "4242" / "vast-run" / "vast-run_000200.safetensors"
    f.parent.mkdir(parents=True, exist_ok=True)
    f.write_bytes(demo_runs.demo_lora_bytes(200))
    assert get(world, f"/tests/4242/{tid}/pick/c1").json()["local"] is True
    dl = world.ui.test_state["downloads"]
    dl.spawn = lambda fn: None  # (the copy never runs: it stays "running")
    dl.start("4242", "vast-run", "vast-run_000200.safetensors")
    pick = get(world, f"/tests/4242/{tid}/pick/c1").json()
    assert pick["local"] is False and pick["fetched"] is None
    r = get(world, "/tests/fetched/4242/vast-run/vast-run_000200.safetensors")
    assert r.status_code == 409 and r.json()["error"] == "downloading"


def test_the_follower_and_downloader_are_made_once_under_concurrent_first_requests(tmp_path, monkeypatch):
    import threading

    w = make_world(tmp_path, monkeypatch)
    w.ui.test_state.update(follower=None, downloads=None)
    seen = []

    def hit():
        get(w, "/tests")
        seen.append((id(w.ui.test_state["follower"]), id(w.ui.test_state["downloads"])))

    threads = [threading.Thread(target=hit) for _ in range(8)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert len(set(seen)) == 1


def test_your_votes_name_a_test_column_by_its_test_and_lora(world, monkeypatch):
    monkeypatch.setattr(blind, "coin", lambda: False)
    for where, tid in (("pc", world.tests["done"]), ("4242", world.tests["instance"])):
        s = post(world, f"/tests/{where}/{tid}/blind", {"x": {"contestant": "c1", "strength": 0.8},
                                                       "y": {"contestant": "c2", "strength": 1.0}}).json()
        post(world, f"/compare/blind/{s['session']}/vote", {"pair": s["pair"]["id"], "choice": "x"})
    rows = get(world, "/compare/votes").json()["rows"]
    texts = {r["item"] for r in rows}
    name = json.loads((world.root / "output" / "_tests" / world.tests["done"] / "spec.json").read_text(
        encoding="utf-8"))["name"]
    assert any(t.startswith(f"{name} · ") and t.endswith("at strength 0.80") for t in texts), texts
    assert not any(t.startswith("Test t2026") for t in texts), texts
    # a test that is gone: the classic text
    votes.record(votes.test_item("t20200101-000000-dead", "c1", 1.0), votes.test_item("t20200101-000000-dead", "c2",
                                                                                     1.0), "0", 1, "a", True, {},
                 root=world.root / "history")
    texts = {r["item"] for r in get(world, "/compare/votes").json()["rows"]}
    assert "Test t20200101-000000-dead · c1 at strength 1.00" in texts


def test_the_demo_queued_test_stays_queued_while_the_server_runs(world):
    demo_runs.freshen_tests(world.root)
    age(world.root / "output" / "_tests" / world.tests["queued"])  # (long after the 120 s start gap)
    out = get(world, f"/tests/pc/{world.tests['queued']}").json()
    assert out["state"] == "queued" and out["active"] is True


def test_a_finished_test_the_instance_no_longer_has_is_never_rewritten(tmp_path):
    queued = []
    clock = [1000.0]
    t = FakeTester([(None, "[refused] No test named t1")] * 2)
    f = testroutes.RemoteFollower(t, clock=lambda: clock[0], spawn=queued.append)
    d = _dest(tmp_path)
    loratest.write_json(d / "status.json", {"state": "done"})
    for _ in range(2):
        f.kick("42", "t1", d)
        queued.pop()()
        clock[0] += testroutes.LOST_GRACE
    assert json.loads((d / "status.json").read_text(encoding="utf-8"))["state"] == "done"
    assert f.given_up("42", "t1") and f.info("42", "t1")["pull_error"]


def test_a_start_whose_folder_writes_fail_after_the_send_is_kept_and_never_sent_twice(tmp_path, monkeypatch):
    listing = {"files": {"base": "/w/output", "files": [{"path": "j/j.safetensors", "size": 9},
                                                        {"path": "j/config.yaml", "size": 9}]}}
    ok_remote = Remote({"test-start": lambda args, config: Done(out=json.dumps({"test_id": json.loads(config)[
        "test_id"]}))}, listing)
    w = make_world(tmp_path, monkeypatch, tester=fake_tester(ok_remote))
    real = loratest.write_json

    def full_disk(path, data):
        if "fleet" in str(path):
            raise OSError("No space left on device")
        return real(path, data)

    monkeypatch.setattr(loratest, "write_json", full_disk)
    d = draft_of(w, keys=["job:j::j.safetensors"], target="4242")
    r = start(w, d, key="disk-key-0001")
    assert r.status_code == 502 and r.json()["started"] is True and r.json()["test_id"]
    r2 = start(w, d, key="disk-key-0001")
    assert r2.status_code == 502 and r2.json()["repeat"] is True and r2.json()["test_id"] == r.json()["test_id"]
    assert sum(c[0][0] == "test-start" for c in ok_remote.calls) == 1


def test_also_load_files_go_through_the_check_and_start(world):
    """ "Also load": the draft's companions reach the classic validation; an instance and a bad shape are refused."""
    from test_loratest import lora_file

    path = world.root / "extra" / "detail.safetensors"
    lora_file(path, seed=9)
    extra = [{"path": str(path), "strength": 0.6}]
    ok = no_tmp(world, post(world, "/tests/check", {"draft": draft_of(world, companions=extra)}))
    assert ok["ok"], ok
    gone = post(world, "/tests/check", {"draft": draft_of(world, companions=[{"path": "no.safetensors",
                                                                            "strength": 1}])}).json()
    assert not gone["ok"] and "no.safetensors does not exist" in gone["refusal"]
    far = post(world, "/tests/check", {"draft": draft_of(world, keys=["job:vast-run::vast-run.safetensors"],
                                                         target="4242", companions=extra)}).json()
    assert not far["ok"] and "this PC only" in far["refusal"]
    bad = post(world, "/tests/check", {"draft": draft_of(world, companions=[{"path": 3, "strength": 1}])})
    assert bad.status_code == 400
    got = start(world, draft_of(world, companions=extra)).json()
    spec = json.loads((world.root / "output" / "_tests" / got["test_id"] / "spec.json").read_text(encoding="utf-8"))
    assert [c["strength"] for c in spec["companions"]] == [0.6]
    view = no_tmp(world, get(world, f"/tests/pc/{got['test_id']}"))
    assert view["spec"]["companions"] == [{"name": "detail.safetensors", "strength": 0.6}]
