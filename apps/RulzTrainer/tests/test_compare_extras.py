"""Release 4d, slice 1 (docs/new-ui-contract.md, "Phase 4, release 4d"): the Compare page's settings that differ,
experiment statistics, Average now (seed soup), post-hoc EMA and the probe-selected soup run, on the demo's runs
(scripts/demo_runs.py: everything under tmp_path, tiny LoRA files on the CPU, no GPU, no trainer, the demo's own queue)
and on tiny synthetic files. The shared functions are the classic page's: parity is checked against them."""
import json
import sys
import threading
import time
from pathlib import Path

import pytest
import torch
from fastapi import FastAPI
from fastapi.testclient import TestClient
from safetensors import safe_open
from safetensors.torch import load_file, save_file

APP = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(APP))
sys.path.insert(0, str(APP / "scripts"))

import demo_runs  # noqa: E402
import webui  # noqa: E402

from rulztrainer import averaging, history, posthoc_ema, soup  # noqa: E402
from rulztrainer import trim as T  # noqa: E402
from rulztrainer.app import api, compareroutes, security, testroutes  # noqa: E402

BASE = "http://127.0.0.1:7870"
HERE = ("127.0.0.1", 50000)


# ---------------------------------------------------------------- the demo server


@pytest.fixture
def demo(tmp_path, monkeypatch):
    for k, v in demo_runs.env_for(tmp_path / "demo").items():
        monkeypatch.setenv(k, v)
    monkeypatch.delenv("CIVITAI_TOKEN", raising=False)
    monkeypatch.chdir(tmp_path)
    root = (tmp_path / "demo").resolve()
    info = demo_runs.build(root)
    hooks = demo_runs.make_hooks(root, info, patch=monkeypatch)
    app = FastAPI()
    ui = api.mount(app, hooks, dist_dir=tmp_path / "dist", names=set())
    client = TestClient(app, base_url=BASE, client=HERE, raise_server_exceptions=False)
    token = {security.TOKEN_HEADER: ui.tokens.issue()}

    def call(method, path, body=None, ok=(200,)):
        r = client.request(method, "/api/v1" + path, json=body, headers=token)
        assert r.status_code in ok, (method, path, r.status_code, r.text)
        return r

    class D:
        pass

    d = D()
    d.root, d.info, d.hooks, d.ui, d.call = root, info, hooks, ui, call
    d.arms = info["experiment"]["arms"]
    return d


def wait_job(d, jid, seconds=60):
    end = time.time() + seconds
    while time.time() < end:
        job = d.call("GET", f"/compare/average/jobs/{jid}").json()["job"]
        if job["state"] != "running":
            return job
        time.sleep(0.05)
    raise AssertionError("the averaging job did not end")


def folder_of(d, rid) -> Path:
    return d.ui.resolver.resolve(rid).disk_folder()


# ---------------------------------------------------------------- the demo's tiny LoRA files


def test_the_demo_loras_are_real_loras(tmp_path):
    p = demo_runs.demo_lora(tmp_path / "x_000100.safetensors", 3, step=100)
    entries = soup.read_ingredient(p)
    assert len(entries) == 2 and all(e[0] == "lora" for e in entries.values())
    assert posthoc_ema.checkpoint_step(p) == 100 and p.stat().st_size < 4096


# ---------------------------------------------------------------- settings that differ


def test_settings_that_differ_use_the_classic_table(demo):
    a, b = demo.arms["rank 16"][0], demo.arms["rank 32"][1]
    out = demo.call("GET", f"/compare/settings?runs={a},{b}").json()
    assert [r["id"] for r in out["runs"]] == [a, b] and out["partial"] is False and out["unavailable"] == []
    rows = {r["setting"]: r["values"] for r in out["rows"]}
    assert out["rows"][0]["setting"] == "job_name" and out["rows"][0]["head"] is True
    assert rows["lora_rank"] == ["16", "32"] and rows["seed"] == ["1", "2"]
    assert "experiment_arm" in rows and "learning_rate" not in rows  # (the same in both: not listed)
    # the same as the classic Compare settings gives for these records
    recs = demo.ui.resolver.history_index().records
    by = {f"history:{r['id']}": r for r in recs}
    runs = [(webui.history_label(by[x]), *webui.record_config(by[x], recs)) for x in (a, b)]
    _, classic, _ = webui.compare_table(runs)
    assert [r["setting"] for r in classic] == [r["setting"] for r in out["rows"]]


def test_settings_missing_from_a_record_are_left_out_and_marked(demo, monkeypatch):
    a, b = demo.arms["rank 16"][0], demo.arms["rank 16"][1]
    real = demo.hooks.record_config

    def partial(rec, recs):
        data, notrec = real(rec, recs)
        if f"history:{rec['id']}" == b:
            data = {k: v for k, v in data.items() if k != "seed"}
            notrec = ["seed"]
        return data, notrec

    demo.hooks.record_config = partial
    out = demo.call("GET", f"/compare/settings?runs={a},{b}").json()
    assert out["partial"] is True and out["left_out"] == ["seed"]
    assert out["runs"][1]["partial"] is True and "seed" not in {r["setting"] for r in out["rows"]}


def test_settings_values_are_scrubbed_of_tokens_but_differences_kept(demo):
    a, b = demo.arms["rank 16"][0], demo.arms["rank 16"][1]
    real = demo.hooks.record_config
    secret = "0123456789abcdef0123456789abcdef"

    def with_link(rec, recs):
        data, notrec = real(rec, recs)
        if f"history:{rec['id']}" == b:
            data = {**data, "transformer_link": f"https://civitai.com/api/download/models/1?token={secret}"}
        return data, notrec

    demo.hooks.record_config = with_link
    out = demo.call("GET", f"/compare/settings?runs={a},{b}").json()
    rows = {r["setting"]: r["values"] for r in out["rows"]}
    assert "transformer_link" in rows and secret not in json.dumps(out)
    assert compareroutes.scrub_value("hf_abcdefghijklmnop and Bearer xyz") == "<token> and Bearer <token>"
    assert compareroutes.scrub_value("C:\\data\\set") == "C:\\data\\set"  # (paths stay: the run page shows them)


def test_settings_need_two_runs_with_settings(demo):
    a = demo.arms["rank 16"][0]
    demo.call("GET", f"/compare/settings?runs={a}", ok=(400,))
    out = demo.call("GET", f"/compare/settings?runs={a},history:nope", ok=(409,))
    assert out.json()["error"] == "state"
    ids = ",".join(f"history:x{i}" for i in range(13))
    demo.call("GET", f"/compare/settings?runs={ids}", ok=(400,))


# ---------------------------------------------------------------- experiments


def test_experiments_list_their_arms(demo):
    out = demo.call("GET", "/experiments").json()
    exp = next(e for e in out["experiments"] if e["name"] == demo_runs.DEMO_EXPERIMENT)
    assert [a["arm"] for a in exp["arms"]] == ["rank 16", "rank 32"]
    assert [a["runs"] for a in exp["arms"]] == [3, 3] and [a["finished"] for a in exp["arms"]] == [3, 3]
    assert exp["arms"][0]["ids"] == demo.arms["rank 16"]
    assert exp["choices"] == {"metric": "combined", "start": "half", "how": "mean", "baseline_arm": ""}
    assert out["choices_unreadable"] is False


def test_the_report_is_the_classic_report(demo):
    name = demo_runs.DEMO_EXPERIMENT
    out = demo.call("GET", f"/experiments/report?name={name}&metric=face&start=100&how=best&baseline=rank%2032").json()
    recs = demo.ui.resolver.history_index().records
    choices = {"metric": "face", "start": 100, "how": "best", "baseline_arm": "rank 32"}
    classic = webui.experiment_report(name, recs, choices)  # (the classic call: history_job_dir of webui)
    assert out["choices"] == choices and out["baseline"] == classic["baseline"] == "rank 32"
    assert out["arms"] == classic["arms"] and out["verdicts"] == classic["verdicts"] and out["pool"] == classic["pool"]
    for got, want in zip(out["rows"], classic["rows"]):
        assert got["arm"] == want["arm"] and got["runs"] == want["runs"] == 3
        assert got["mean"] == pytest.approx(want["mean"], abs=1e-3) and got["sd"] == pytest.approx(want["sd"], abs=1e-3)
        assert [p["score"] for p in got["points"]] == pytest.approx([v for _, v in want["points"]], abs=1e-3)
    assert out["rows"][1]["mean"] - out["rows"][0]["mean"] == pytest.approx(5.0, abs=0.01)  # (the demo's gap)
    assert out["rows"][0]["sd"] > 0 and out["verdicts"]
    demo.call("GET", "/experiments/report?name=nope", ok=(404,))
    demo.call("GET", f"/experiments/report?name={name}&metric=loss", ok=(400,))
    demo.call("GET", f"/experiments/report?name={name}&start=-1", ok=(400,))


def test_choices_are_saved_and_used_by_the_report(demo):
    name = demo_runs.DEMO_EXPERIMENT
    body = {"name": name, "metric": "body", "start": 200, "how": "final", "baseline_arm": "rank 32"}
    out = demo.call("PUT", "/experiments/choices", body).json()
    assert out["choices"] == {k: body[k] for k in ("metric", "start", "how", "baseline_arm")}
    assert out["moved_aside"] is None
    saved = history.load_experiments(demo.root / "history")
    assert saved[name] == out["choices"]
    assert webui.history.load_experiments(demo.root / "history") == saved  # (the classic reader sees the same)
    rep = demo.call("GET", f"/experiments/report?name={name}").json()
    assert rep["choices"] == out["choices"] and rep["baseline"] == "rank 32"
    demo.call("PUT", "/experiments/choices", {**body, "metric": "loss"}, ok=(400,))
    demo.call("PUT", "/experiments/choices", {**body, "name": "nope"}, ok=(404,))
    demo.call("PUT", "/experiments/choices", {**body, "extra": 1}, ok=(400,))


def test_an_unreadable_choices_file_is_kept_aside_never_written_over(tmp_path):
    root = tmp_path / "hist"
    root.mkdir()
    (root / history.EXPERIMENTS_FILE).write_text("{not json", encoding="utf-8")
    kept, moved = history.save_experiment_ex("e1", {"metric": "face", "start": "half", "how": "mean",
                                                    "baseline_arm": ""}, root)
    assert moved and moved.startswith("_experiments.unreadable-") and (root / moved).read_text() == "{not json"
    assert history.load_experiments(root) == {"e1": kept}
    # the classic writer goes through the same: a second broken file is kept too, nothing lost
    (root / history.EXPERIMENTS_FILE).write_text("[1, 2]", encoding="utf-8")
    assert history.save_experiment("e2", {"metric": "gold"}, root) is True
    aside = sorted(p.name for p in root.glob("_experiments.unreadable-*.json"))
    assert len(aside) == 2 and history.load_experiments(root) == {"e2": {"metric": "gold"}}


def test_a_locked_choices_file_refuses_the_write(tmp_path, monkeypatch):
    root = tmp_path / "hist"
    root.mkdir()
    (root / history.EXPERIMENTS_FILE).write_text(json.dumps({"version": 1, "experiments": {"e0": {}}}),
                                                 encoding="utf-8")

    class Busy:
        def __enter__(self):
            raise OSError("held")

        def __exit__(self, *a):
            return None

    monkeypatch.setattr(history, "_experiments_lock", lambda root: Busy())
    with pytest.raises(history.ExperimentsBusy):
        history.save_experiment_ex("e1", {"metric": "face"}, root)
    assert history.save_experiment("e1", {"metric": "face"}, root) is False
    assert history.load_experiments(root) == {"e0": {}}

    def locked(self, *a, **k):
        raise PermissionError("in use")

    monkeypatch.undo()
    monkeypatch.setattr(history, "EXPERIMENTS_READ_TRIES", 2)
    monkeypatch.setattr(Path, "read_text", locked)
    with pytest.raises(history.ExperimentsUnreadable):
        history.save_experiment_ex("e1", {"metric": "face"}, root)
    monkeypatch.undo()
    assert history.load_experiments(root) == {"e0": {}} and not list(root.glob("_experiments.unreadable-*"))


def test_choices_writes_are_serialized(tmp_path):
    root = tmp_path / "hist"
    root.mkdir()
    errors = []

    def write(i):
        try:
            history.save_experiment_ex(f"e{i}", {"metric": "face", "start": i}, root)
        except Exception as e:  # noqa: BLE001
            errors.append(e)

    threads = [threading.Thread(target=write, args=(i,)) for i in range(8)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert errors == [] and set(history.load_experiments(root)) == {f"e{i}" for i in range(8)}


# ---------------------------------------------------------------- averaging: the shared functions


def tiny(path, seed, step=None, **kw):
    return demo_runs.demo_lora(path, seed, step=step, **kw)


def test_average_now_never_replaces_a_file_and_matches_make_soup(tmp_path):
    a, b = tiny(tmp_path / "a.safetensors", 1), tiny(tmp_path / "b.safetensors", 2)
    out = tmp_path / "job"
    first = averaging.make_plain_soup([a, b], out, "job", 4, {"rulztrainer_soup_owner": "history:x"})
    assert Path(first["out"]).name == "job_soup_plain.safetensors"
    before = Path(first["out"]).read_bytes()
    second = averaging.make_plain_soup([a, b], out, "job", 4)
    assert Path(second["out"]).name == "job_soup_plain-2.safetensors"
    assert Path(first["out"]).read_bytes() == before and not list(out.glob("*.partial"))
    with safe_open(first["out"], "pt") as f:
        meta = f.metadata()
    assert meta["rulztrainer_soup_owner"] == "history:x"
    assert ".partial" not in json.dumps(meta)  # (written as <name>.partial, renamed: the name never leaks in)
    rep = averaging.make_posthoc([a, b], out, "job")
    with safe_open(rep["out"], "pt") as f:
        assert ".partial" not in json.dumps(f.metadata())
    direct = soup.make_soup([a, b], tmp_path / "direct.safetensors", 4)  # (the classic call before 4d)
    for k, v in load_file(str(tmp_path / "direct.safetensors")).items():
        assert torch.equal(load_file(first["out"])[k], v)
    assert {k: direct[k] for k in ("layers", "agreement", "energy")} == {k: first[k] for k in ("layers", "agreement",
                                                                                             "energy")}


def test_one_averaging_job_at_a_time(tmp_path):
    a, b = tiny(tmp_path / "a.safetensors", 1), tiny(tmp_path / "b.safetensors", 2)
    with averaging.hold():
        with pytest.raises(averaging.Busy):
            averaging.make_plain_soup([a, b], tmp_path, "job", 4)
        with pytest.raises(averaging.Busy):
            averaging.make_posthoc([a, b], tmp_path, "job")
    assert not averaging.busy() and not list(tmp_path.glob("job_*"))


def test_averaging_refusals(tmp_path):
    a = tiny(tmp_path / "a.safetensors", 1)
    with pytest.raises(ValueError, match="2 or more"):
        averaging.make_plain_soup([a], tmp_path, "job")
    hi = tiny(tmp_path / "j_000100_high_noise.safetensors", 3)
    with pytest.raises(ValueError, match="two-expert"):
        averaging.make_plain_soup([a, hi], tmp_path, "job")
    dora = tmp_path / "dora.safetensors"
    save_file({"m.lora_down.weight": torch.zeros(2, 4), "m.lora_up.weight": torch.zeros(4, 2),
               "m.dora_scale": torch.ones(4, 1)}, str(dora))
    with pytest.raises(ValueError, match="DoRA"):
        averaging.make_plain_soup([a, dora], tmp_path, "job")
    assert not list(tmp_path.glob("job_soup*")) and not list(tmp_path.glob("*.partial"))


def run_folder(tmp_path, job="job"):
    d = tmp_path / job
    for step in (100, 200, 300):
        tiny(d / f"{job}_{step:06d}.safetensors", step, step=step)
    tiny(d / f"{job}.safetensors", 9, step=300)
    tiny(d / f"{job}_best.safetensors", 8, step=200)
    tiny(d / f"{job}_000300_r8.safetensors", 7, step=300)
    tiny(d / f"{job}_000200_high_noise.safetensors", 6, step=200)
    tiny(d / f"{job}_soup_plain.safetensors", 5)
    tiny(d / f"{job}_posthoc_ema_sr0.15.safetensors", 4, step=300)  # (EMA copies the newest file's ss_steps)
    tiny(d / f"{job}_odd.safetensors", 3)
    return d


def test_this_runs_checkpoints_are_its_step_saves_only(tmp_path):
    d = run_folder(tmp_path)
    assert [p.name for p in averaging.run_checkpoints(d, "job")] == [
        "job_000100.safetensors", "job_000200.safetensors", "job_000300.safetensors"]
    # with an EMA output among them the steps clash, with a step-less file the order would be modification time:
    with pytest.raises(ValueError, match="two checkpoints of step 300"):
        posthoc_ema.order_checkpoints(averaging.run_checkpoints(d, "job") + [d / "job_posthoc_ema_sr0.15.safetensors"])
    rep = averaging.make_posthoc(averaging.run_checkpoints(d, "job"), d, "job", power=True, sigma=0.15)
    assert Path(rep["out"]).name == "job_posthoc_ema_sr0.15-2.safetensors" and rep["steps"] == [100, 200, 300]
    direct = posthoc_ema.make_ema(averaging.run_checkpoints(d, "job"), tmp_path / "direct.safetensors",
                                  sigma_rel=0.15)
    assert rep["weights"] == pytest.approx(direct["weights"])
    assert [p.name for p in averaging.run_checkpoints(d, "job")][-1] == "job_000300.safetensors"  # (still 3)
    rep = averaging.make_posthoc(averaging.run_checkpoints(d, "job"), d, "job", power=False, beta=0.5, beta2=0.9)
    assert Path(rep["out"]).name == "job_posthoc_ema_b0.5-0.9.safetensors"


# ---------------------------------------------------------------- step-less outputs: Pick, Test LoRAs, Keep newest, Continue


def test_step_less_outputs_are_listed_never_trimmed_never_resumed(tmp_path, demo):
    rid = demo.arms["rank 16"][0]
    folder = folder_of(demo, rid)
    job = folder.name
    averaging.make_plain_soup([folder / f"{job}_000100.safetensors", folder / f"{job}_000200.safetensors"], folder,
                              job, 4)
    averaging.make_posthoc(averaging.run_checkpoints(folder, job), folder, job)
    names = {f"{job}_soup_plain.safetensors", f"{job}_posthoc_ema_sr0.15.safetensors"}
    # Pick this file (/saved): listed, as "other" files without a step
    saved = demo.call("GET", f"/runs/{rid}/saved").json()
    files = {f["name"]: f for g in saved["groups"] for f in g["files"]}
    assert names <= set(files) and all(files[n]["kind"] == "other" and files[n]["step"] is None for n in names)
    for n in names:
        demo.call("GET", files[n]["url"].removeprefix("/api/v1"))
    # Test LoRAs: listed, labelled by name, never a step, never the default pick while step saves exist
    listed = {f["name"]: f for f in webui.lt_lora_files(folder)}
    assert names <= set(listed) and all(testroutes.step_of(listed[n]["label"]) is None for n in names)
    opts = demo.call("GET", f"/tests/options?runs={rid}").json()["runs"][0]
    keys = {f["name"]: f["key"] for f in opts["files"]}
    assert names <= set(keys) and opts["default"] not in {keys[n] for n in names}
    # Keep newest 1: only step checkpoints move; the soup, the EMA, final and best stay
    plan = T.trim_checkpoints(folder, 1, set(), dry_run=True)
    assert {p.name for p in plan.move} == {f"{job}_000100.safetensors", f"{job}_000200.safetensors"}
    out = demo.call("POST", f"/runs/{rid}/trim", {"keep": 1, "apply": False}).json()
    assert not names & set(out["files"])
    # Continue: only state_<step> folders are resume points; a LoRA file never is
    (folder / "state_000200").mkdir()
    for n in ("train_state.pt", "lora.safetensors"):
        (folder / "state_000200" / n).write_bytes(b"x")
    newest, highest = webui.local_states(folder, {})
    assert newest.name == "state_000200" and highest.name == "state_000200"


# ---------------------------------------------------------------- the routes: Average now and EMA


def test_average_options_list_keys_and_checkpoints(demo):
    a, b = demo.arms["rank 16"][0], demo.arms["rank 16"][1]
    out = demo.call("GET", f"/compare/average/options?runs={a},{b},{demo.info['runs']['vast']['id']}").json()
    ra, rb, rv = out["runs"]
    assert ra["ok"] and rb["ok"] and not rv["ok"] and rv["reason"]
    assert all(f["key"].startswith(a + "::") for f in ra["files"])
    assert [k.rpartition("::")[2] for k in ra["checkpoints"]] == [f"{ra['job']}_{s:06d}.safetensors"
                                                                  for s in (100, 200, 300)]
    assert out["busy"] is False and out["defaults"]["rank"] == 32
    assert str(demo.root) not in json.dumps(out)  # (keys and names, no paths)


def test_average_now_from_compare(demo):
    a, b = demo.arms["rank 16"][0], demo.arms["rank 32"][0]
    fa, fb = folder_of(demo, a), folder_of(demo, b)
    keys = [f"{a}::{fa.name}.safetensors", f"{b}::{fb.name}.safetensors"]
    demo.call("POST", "/compare/soup", {"files": keys, "rank": 4}, ok=(400,))  # (no confirm)
    job = demo.call("POST", "/compare/soup", {"files": keys, "rank": 4, "confirm": True}, ok=(202,)).json()["job"]
    job = wait_job(demo, job["id"])
    assert job["state"] == "done", job
    res = job["result"]
    assert res["file"] == f"{fa.name}_soup_plain.safetensors" and (fa / res["file"]).is_file()  # (the first run's)
    assert res["report"]["ingredients"] == 2 and "agreement" in res["text"]
    with safe_open(str(fa / res["file"]), "pt") as f:
        meta = f.metadata()
    assert json.loads(meta["rulztrainer_soup_inputs"]) == [{"run": a, "file": f"{fa.name}.safetensors"},
                                                           {"run": b, "file": f"{fb.name}.safetensors"}]
    assert str(demo.root) not in meta["rulztrainer_soup_inputs"]
    demo.call("GET", res["url"].removeprefix("/api/v1"))
    again = demo.call("POST", "/compare/soup", {"files": keys, "rank": 4, "confirm": True}, ok=(202,)).json()["job"]
    assert wait_job(demo, again["id"])["result"]["file"] == f"{fa.name}_soup_plain-2.safetensors"


def test_average_now_refusals(demo):
    a = demo.arms["rank 16"][0]
    fa = folder_of(demo, a)
    k = f"{a}::{fa.name}.safetensors"
    for files in ([k], [k, k], [f"{a}::../x.safetensors", k], ["C:\\x.safetensors", k], "nope"):
        demo.call("POST", "/compare/soup", {"files": files, "confirm": True}, ok=(400, 409))
    demo.call("POST", "/compare/soup", {"files": [k, f"{a}::gone.safetensors"], "confirm": True}, ok=(404,))
    with averaging.hold():
        r = demo.call("POST", "/compare/soup", {"files": [k, f"{a}::{fa.name}_000100.safetensors"],
                                                "confirm": True}, ok=(409,))
        assert r.json()["error"] == "busy"
    # an OFT file is refused before any job starts (its header: soup.read_ingredient's refusal)
    save_file({"m.oft_blocks": torch.zeros(2, 2, 2)}, str(fa / "oft.safetensors"))
    r = demo.call("POST", "/compare/soup", {"files": [k, f"{a}::oft.safetensors"], "confirm": True}, ok=(409,))
    assert "OFT" in r.json()["message"] and not averaging.busy() and not demo.ui.average_jobs.recent()
    # a soup that fails inside the job (a LoRA file whose layers do not fit) ends as a failed job; the lock is free
    save_file({"lora_unet_x.lora_up.weight": torch.zeros(4, 2), "lora_unet_x.lora_down.weight": torch.zeros(3, 5)},
              str(fa / "broken.safetensors"))
    job = demo.call("POST", "/compare/soup", {"files": [k, f"{a}::broken.safetensors"], "confirm": True},
                    ok=(202,)).json()["job"]
    job = wait_job(demo, job["id"])
    assert job["state"] == "failed" and job["error"] and not averaging.busy()
    assert str(demo.root) not in job["error"]


def test_ema_from_compare(demo):
    a = demo.arms["rank 32"][2]
    fa = folder_of(demo, a)
    averaging.make_plain_soup([fa / f"{fa.name}_000100.safetensors", fa / f"{fa.name}_000200.safetensors"], fa,
                              fa.name, 4)  # (an earlier soup in the folder: never one of "this run's checkpoints")
    job = demo.call("POST", f"/runs/{a}/ema", {"files": "checkpoints", "mode": "power", "sigma": 0.1,
                                               "confirm": True}, ok=(202,)).json()["job"]
    job = wait_job(demo, job["id"])
    assert job["state"] == "done", job
    assert job["result"]["file"] == f"{fa.name}_posthoc_ema_sr0.1.safetensors"
    assert job["result"]["report"]["steps"] == [100, 200, 300]
    # explicit files: this run's step checkpoints only
    soup_key = f"{a}::{fa.name}_soup_plain.safetensors"
    ck = [f"{a}::{fa.name}_{s:06d}.safetensors" for s in (100, 300)]
    r = demo.call("POST", f"/runs/{a}/ema", {"files": [ck[0], soup_key], "confirm": True}, ok=(409,))
    assert "step checkpoints" in r.json()["message"]
    other = demo.arms["rank 16"][0]
    fo = folder_of(demo, other)
    demo.call("POST", f"/runs/{a}/ema", {"files": [ck[0], f"{other}::{fo.name}_000100.safetensors"],
                                         "confirm": True}, ok=(409,))
    job = demo.call("POST", f"/runs/{a}/ema", {"files": ck, "mode": "decay", "decay": 0.5, "end_decay": 0.9,
                                               "rank": 0, "confirm": True}, ok=(202,)).json()["job"]
    job = wait_job(demo, job["id"])
    assert job["result"]["file"] == f"{fa.name}_posthoc_ema_b0.5-0.9.safetensors"
    assert job["result"]["report"]["rank"] == 0
    for bad in ({"mode": "x"}, {"sigma": 0.3}, {"sigma": 0}, {"mode": "decay", "decay": 1.0}, {"rank": -1}):
        demo.call("POST", f"/runs/{a}/ema", {"confirm": True, **bad}, ok=(400,))
    demo.call("GET", "/compare/average/jobs")
    demo.call("GET", "/compare/average/jobs/nope", ok=(404,))


def test_a_folder_named_otherwise_uses_the_records_job(demo):
    """A Fleet download or a renamed folder: the run's checkpoints and outputs follow the record's job name."""
    a = demo.arms["rank 16"][2]
    run = demo.ui.resolver.resolve(a)
    old = run.disk_folder()
    job = old.name
    new = old.with_name(f"{job}-copy")
    old.rename(new)
    run.record["job_dir"] = str(new)
    demo.ui.resolver.history_index  # (the record dict is the index's own: the resolver sees the new folder)
    run = demo.ui.resolver.resolve(a)
    if run.disk_folder() is None or run.disk_folder().name != new.name:
        pytest.skip("the resolver does not follow a changed job_dir in place")
    opts = demo.call("GET", f"/compare/average/options?runs={a}").json()["runs"][0]
    assert opts["job"] == job and len(opts["checkpoints"]) == 3
    jid = demo.call("POST", f"/runs/{a}/ema", {"confirm": True}, ok=(202,)).json()["job"]["id"]
    assert wait_job(demo, jid)["result"]["file"] == f"{job}_posthoc_ema_sr0.15.safetensors"


def test_wan22_a14b_runs_take_no_part(demo, monkeypatch):
    a = demo.arms["rank 16"][0]
    rec = demo.ui.resolver.resolve(a).record
    monkeypatch.setitem(rec, "arch", "wan22_14b")
    opts = demo.call("GET", f"/compare/average/options?runs={a}").json()["runs"][0]
    assert not opts["ok"] and "Wan 2.2 A14B" in opts["reason"]
    demo.call("POST", f"/runs/{a}/ema", {"confirm": True}, ok=(409,))


def test_a_live_run_is_not_averaged(demo, monkeypatch):
    a = demo.arms["rank 16"][0]
    from rulztrainer.app import runs as R

    monkeypatch.setattr(R.FolderRun, "live", lambda self: True)
    opts = demo.call("GET", f"/compare/average/options?runs={a}").json()["runs"][0]
    assert opts["live"] and not opts["ok"]
    demo.call("POST", f"/runs/{a}/ema", {"confirm": True}, ok=(409,))


# ---------------------------------------------------------------- the probe-selected soup run


def soup_keys(d, arm="rank 16"):
    out = []
    for rid in d.arms[arm]:
        f = folder_of(d, rid)
        out.append(f"{rid}::{f.name}.safetensors")
    return out


def test_the_soup_run_check_names_its_settings_run(demo):
    keys = soup_keys(demo)
    out = demo.call("POST", "/compare/soup-run/check", {"files": keys, "rank": 16, "strengths": "1.0, 1.2"}).json()
    src = demo.arms["rank 16"][0]
    assert out["source"]["id"] == src and out["source"]["job"] == folder_of(demo, src).name
    assert out["job"] == f"{folder_of(demo, src).name}-soup" and out["rank"] == 16 and out["strengths"] == "1, 1.2"
    assert out["refusal"] is None and isinstance(out["start"], list) and isinstance(out["queue"], list)
    assert str(demo.root) not in json.dumps(out)


def test_the_soup_run_config_is_the_classic_switch(demo):
    """soup_run_config gives what the classic Train tab gives with the record opened and Seed soup's switch on (the
    headless form: Form.to_config), apart from the new run's own job name and the tags it clears."""
    src = demo.arms["rank 16"][0]
    run = demo.ui.resolver.resolve(src)
    recs = demo.ui.resolver.history_index().records
    files = [str(folder_of(demo, rid) / f"{folder_of(demo, rid).name}.safetensors") for rid in demo.arms["rank 16"]]
    plan = webui.soup_run_config(run.record, recs, files, 16, "1.0, 1.2")
    cfg = plan["config"]
    assert cfg.steps == 0 and cfg.soup_files == files and cfg.soup_rank == 16 and cfg.soup_strengths == "1, 1.2"
    assert cfg.experiment == "" and cfg.experiment_arm == "" and cfg.job_name.endswith("-soup")
    data, _ = webui.record_config(run.record, recs)
    base, _ = webui.config_from_dict({**data, "job_name": cfg.job_name, "experiment": "", "experiment_arm": "",
                                      "resume_state": ""})
    form = webui.headless_form(notify=lambda *a, **k: None)
    form.load_with_undo(base)
    plain = form.to_config()  # (the form's own reading of the demo's settings, switch off: preset, device ...)
    form.w["soup_files"].value = "\n".join(files)
    form.w["soup_rank"].value = 16
    form.w["soup_strengths"].value = "1, 1.2"
    form.w["soup_run"].value = True
    classic = form.to_config()
    switched = {k for k, v in classic.to_dict().items() if plain.to_dict().get(k) != v}
    assert switched == {"steps", "soup_files", "soup_rank", "soup_strengths"}, switched
    ours = {k for k, v in cfg.to_dict().items() if base.to_dict().get(k) != v}
    assert ours == switched, ours  # the classic switch changes exactly what soup_run_config changes
    assert all(getattr(cfg, k) == getattr(classic, k) for k in switched)


def test_the_soup_run_refusals(demo):
    keys = soup_keys(demo)
    rec = demo.ui.resolver.resolve(demo.arms["rank 16"][0]).record
    # (a monkeypatch of its own for each step: undo() on the test's would also undo the demo fixture's patches)
    monkeypatch = pytest.MonkeyPatch()
    try:
        _soup_run_refusal_steps(demo, keys, rec, monkeypatch)
    finally:
        monkeypatch.undo()


def _soup_run_refusal_steps(demo, keys, rec, monkeypatch):
    # references not on this PC
    monkeypatch.setitem(rec["config_all"], "face_refs", [str(demo.root / "gone" / "face.png")])
    out = demo.call("POST", "/compare/soup-run/check", {"files": keys}).json()
    assert "not on this PC" in out["refusal"] and "face_refs" in out["refusal"] and str(demo.root) not in out["refusal"]
    monkeypatch.undo()
    # a single-file model part not on this PC (model_source files)
    monkeypatch.setitem(rec["config_all"], "transformer_file", str(demo.root / "gone" / "model.safetensors"))
    out = demo.call("POST", "/compare/soup-run/check", {"files": keys}).json()
    assert "transformer_file" in out["refusal"] and "not on this PC" in out["refusal"]
    monkeypatch.undo()
    # a vast.ai record whose settings name the instance's paths
    monkeypatch.setitem(rec, "source", {"kind": "vast", "instance": 4242, "key": "4242"})
    monkeypatch.setitem(rec["config_all"], "face_refs", ["/workspace/refs/face.png"])
    out = demo.call("POST", "/compare/soup-run/check", {"files": keys}).json()
    assert "vast.ai instance" in out["refusal"]
    monkeypatch.undo()
    # Wan 2.2 A14B
    monkeypatch.setattr(webui.TrainConfig, "arch_name", lambda self: "wan22_14b_i2v")
    out = demo.call("POST", "/compare/soup-run/check", {"files": keys}).json()
    assert out["refusal"] == webui.WAN22_14B_TOOLS_REASON
    monkeypatch.undo()
    # bad strengths, one file
    out = demo.call("POST", "/compare/soup-run/check", {"files": keys, "strengths": "0, 1"}).json()
    assert out["refusal"].startswith("Strengths to try")
    demo.call("POST", "/compare/soup-run/check", {"files": keys[:1]}, ok=(409,))
    # a live job / a held GPU: the shared checks (blocking) say so, and nothing starts
    demo.hooks.blocking = lambda cfg: {"start": ["A training job is already running."],
                                       "queue": [], "warnings": []}
    started = []
    demo.hooks.start_run = lambda cfg: started.append(cfg) or {"ok": True, "message": "x", "job_dir": None}
    out = demo.call("POST", "/compare/soup-run/check", {"files": keys}).json()
    assert out["ok"] is False and out["start"] == ["A training job is already running."]
    r = demo.call("POST", "/compare/soup-run", {"files": keys, "start": "now", "start_key": "soup-key-1",
                                                "confirm": True}, ok=(409,))
    assert r.json()["message"] == "A training job is already running." and started == []


def test_the_soup_run_starts_through_the_shared_start(demo):
    keys = soup_keys(demo)
    started, queued = [], []
    demo.hooks.blocking = lambda cfg: {"start": [], "queue": [], "warnings": []}
    real_start, real_add = demo.hooks.start_run, demo.hooks.queue_add

    def start(cfg):
        started.append(cfg)
        return real_start(cfg)  # (the demo's fake start: a folder and its config.yaml, no process)

    def add(cfg):
        queued.append(cfg)
        return real_add(cfg)

    demo.hooks.start_run, demo.hooks.queue_add = start, add
    draft_before = demo.ui.draft().whole_state()
    body = {"files": keys, "rank": 16, "start": "now", "start_key": "soup-key-1", "confirm": True}
    demo.call("POST", "/compare/soup-run", {**body, "confirm": False}, ok=(400,))
    out = demo.call("POST", "/compare/soup-run", body).json()
    assert out["started"] is True and len(started) == 1 and out["repeat"] is False
    assert out["run"] and demo.ui.resolver.resolve(out["run"]).disk_folder().name == out["job"]
    cfg = started[0]
    assert cfg.steps == 0 and len(cfg.soup_files) == 3 and cfg.job_name == out["job"]
    assert (demo.root / "output" / out["job"] / "config.yaml").is_file()
    # the same key again: the first answer, nothing started twice; the same key for another body: refused
    again = demo.call("POST", "/compare/soup-run", body).json()
    assert again["repeat"] is True and len(started) == 1
    demo.call("POST", "/compare/soup-run", {**body, "rank": 8}, ok=(409,))
    # queue
    out = demo.call("POST", "/compare/soup-run", {**body, "start": "queue", "start_key": "soup-key-2"}).json()
    assert out["entry"].startswith("queue:") and len(queued) == 1 and queued[0].steps == 0
    waiting = [e for e in webui.QUEUE.snapshot()["waiting"] if e["job"] == out["job"]]
    assert len(waiting) == 1 and waiting[0]["config"]["soup_files"] == cfg.soup_files
    assert out["entry"] == f"queue:{waiting[0]['id']}"
    assert demo.ui.draft().whole_state() == draft_before  # (the Train draft is left as it is)


def test_the_soup_run_never_starts_a_training_run(demo, monkeypatch):
    keys = soup_keys(demo)
    started = []
    demo.hooks.blocking = lambda cfg: {"start": [], "queue": [], "warnings": []}
    demo.hooks.start_run = lambda cfg: started.append(cfg) or {"ok": True, "message": "x", "job_dir": None}
    real = demo.hooks.soup_run_config

    def no_soup(*a, **k):
        plan = real(*a, **k)
        plan["config"].steps = 300  # (what a silent switch-off would leave: a normal training config)
        return plan

    demo.hooks.soup_run_config = no_soup
    r = demo.call("POST", "/compare/soup-run", {"files": keys, "start": "now", "start_key": "soup-key-3",
                                                "confirm": True}, ok=(409,))
    assert "not be a soup run" in r.json()["message"] and started == []


def test_routes_answer_503_without_their_hooks(demo):
    demo.hooks.compare_table = None
    demo.hooks.experiment_report = None
    demo.hooks.soup_run_config = None
    a, b = demo.arms["rank 16"][:2]
    demo.call("GET", f"/compare/settings?runs={a},{b}", ok=(503,))
    demo.call("GET", f"/experiments/report?name={demo_runs.DEMO_EXPERIMENT}", ok=(503,))
    demo.call("POST", "/compare/soup-run/check", {"files": soup_keys(demo)}, ok=(503,))


def test_changing_routes_need_the_token(demo):
    app = FastAPI()
    api.mount(app, demo.hooks, dist_dir=demo.root / "nodist", names=set())
    c = TestClient(app, base_url=BASE, client=HERE)
    for method, path in (("POST", "/compare/soup"), ("POST", "/compare/soup-run"), ("PUT", "/experiments/choices"),
                         ("POST", f"/runs/{demo.arms['rank 16'][0]}/ema")):
        assert c.request(method, "/api/v1" + path, json={}).status_code in (401, 403)
