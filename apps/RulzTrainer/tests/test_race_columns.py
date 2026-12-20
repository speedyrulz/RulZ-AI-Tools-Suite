"""Release 4e, server slice 1: race configurations as Compare columns (rulztrainer/app/subruns.py) on the demo's race
data (scripts/demo_runs.py, in a temporary folder; nothing of the user's is read or written, no GPU, no network)."""
import builtins
import dataclasses
import io
import json
import os
import sys
from pathlib import Path
from types import SimpleNamespace
from urllib.parse import quote

import pytest
from fastapi import FastAPI
from fastapi.routing import APIRoute
from fastapi.testclient import TestClient

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "scripts" / "vast"))

import demo_runs  # noqa: E402

from rulztrainer import history as H  # noqa: E402
from rulztrainer.app import api, live, security, subruns  # noqa: E402

BASE = "http://127.0.0.1:7870"
HERE = ("127.0.0.1", 50000)


@pytest.fixture(autouse=True)
def isolated_home(tmp_path, monkeypatch):
    for k, v in demo_runs.env_for(tmp_path / "demo").items():
        monkeypatch.setenv(k, v)


@pytest.fixture
def world(tmp_path, monkeypatch):
    root = tmp_path / "demo"
    info = demo_runs.build(root)
    hooks = demo_runs.make_hooks(root, info, patch=monkeypatch)
    calls = []
    hooks.stop_training = lambda: calls.append("stop") or "Stopping."
    hooks.kill_training = lambda: calls.append("kill") or "Killed."
    hooks.request_race_drop = lambda d, n: calls.append(("drop", n))
    hooks.request_race_pick = lambda d, n: calls.append(("pick", n))
    app = FastAPI()
    ui = api.mount(app, hooks, dist_dir=tmp_path / "dist", names=set(), timing=live.Timing(hello_timeout=10.0))
    client = TestClient(app, base_url=BASE, client=HERE)
    return SimpleNamespace(root=root, info=info, hooks=hooks, ui=ui, app=app, client=client, calls=calls,
                           token={security.TOKEN_HEADER: ui.tokens.issue()})


def get(world, path, **kw):
    return world.client.get("/api/v1" + path, **kw)


def enc(rid: str) -> str:
    return quote(rid, safe="")  # the page's encodeURIComponent


def low(world, name=None) -> str:
    rid = world.info["races"]["lowdrop"]["id"]
    return rid if name is None else f"{rid}~{name}"


def relay(world, name=None) -> str:
    rid = world.info["races"]["relay"]["id"]
    return rid if name is None else f"{rid}~{name}"


def file_names(urls) -> list[str]:
    from urllib.parse import unquote

    return [unquote(u.rsplit("/", 1)[-1]) for u in urls]


# ---------------------------------------------------------------- names and attribution


@pytest.mark.parametrize("name,ok", [("lr_low", True), ("a+b.c", True), ("..", False), (".", False), ("...", False),
                                     ("CON", False), ("nul.txt", False), ("com1", False), ("LPT9.x", False),
                                     ("a~b", False), ("a/b", False), ("", False), ("x" * 41, False), ("a.", False),
                                     ("winner", True), ("000300", True), ("final", True)])
def test_name_rule(name, ok):
    assert subruns.name_ok(name) is ok


def test_bad_names_from_a_record_are_never_usable():
    assert subruns.clean_names(["..", "CON", "nul.txt", "ok_1", "dup", "dup", 5, None]) == ["ok_1"]


def test_image_attribution_overlaps():
    names = ["a", "a_b", "winner", "000300"]
    assert subruns.image_owner("a_step000100_face_1.png", names) == "a"
    assert subruns.image_owner("a_b_step000100_face_1.png", names) == "a_b"
    assert subruns.image_owner("winner_step000100_0.png", names) == "winner"
    assert subruns.image_owner("000300_step000100_0.png", names) == "000300"
    assert subruns.image_owner("step000300_face_1.png", names) == ""  # after the race
    assert subruns.image_owner("other_step000100_face_1.png", names) is None
    assert subruns.image_owner("round1_00.png", names) is None


def test_adapter_attribution_overlaps():
    names = ["a", "a_b", "final", "winner", "000300", "dropped"]
    own = lambda f: subruns.adapter_owner(f, "job", names)  # noqa: E731
    assert own("job_a_000100.safetensors") == "a"
    assert own("job_a_b_000100.safetensors") == "a_b"
    assert own("job_a_dropped.safetensors") == "a"
    assert own("job_a_best_face.safetensors") == "a"
    assert own("job_a_000100_high_noise.safetensors") == "a"
    assert own("job_000400.safetensors") == ""
    assert own("job.safetensors") == ""
    assert own("job_000300.safetensors") is None  # the run's step 300, or configuration 000300's final: nobody's
    assert own("job_final.safetensors") == "final"
    assert own("job_winner.safetensors") == "winner"
    assert own("job_dropped.safetensors") == "dropped"
    assert own("job_a_final.safetensors") == "a"
    assert own("other_a_000100.safetensors") is None
    assert own("job_winner.yaml") is None
    # "a" dropped, or a configuration "a_dropped" finishing: read two ways, nobody's
    assert subruns.adapter_owner("job_a_dropped.safetensors", "job", ["a", "a_dropped"]) is None
    assert subruns.adapter_owner("job_a_000300.safetensors", "job", ["a", "a_000300"]) is None


# ---------------------------------------------------------------- the winner join


def race(**kw):
    base = {"names": ["a", "b"], "winner": "a", "alive": ["a"], "last": "a", "follow": False, "drop_lowest": True,
            "patience": 0}
    base.update(kw)
    return base


SPLIT = {"probes": {"racers": {"a": {}}}, "probe_raw": {"names": ["a", "b"]}}


@pytest.mark.parametrize("state,rec,want", [
    (race(), SPLIT, "a"),  # decided, the last survivor, lowest drop
    (race(), None, "a"),  # a local run without a record yet
    (race(parallel=True), SPLIT, "a"),  # one per GPU: the survivor still trains on with the run's names
    (race(drop_lowest=False, alive=["b"], last="b"), SPLIT, None),  # keep-all: the winner is the best score reached
    (race(patience=2), SPLIT, None),  # patience: keep-all too
    (race(follow=True, drop_lowest=False), SPLIT, None),  # a relay: one shared lineage
    (race(winner=None, alive=["a", "b"], last=None), SPLIT, None),  # stopped before a decision
    (race(alive=["a", "b"]), SPLIT, None),
    (race(last="b"), SPLIT, None),
    (race(winner="zz"), SPLIT, None),
    (race(), {"probes": {"face": []}, "probe_raw": {"names": []}}, None),  # an old record: series not split
    (None, SPLIT, None),  # no race state kept (the folder is gone)
])
def test_winner_join_cases(state, rec, want):
    assert subruns.joined_name(state, ["a", "b"], rec) == want


# ---------------------------------------------------------------- race-configs


def test_race_configs_of_a_lowest_drop_race(world):
    body = get(world, f"/runs/{enc(low(world))}/race-configs").json()
    by = {c["name"]: c for c in body["configs"]}
    assert [c["name"] for c in body["configs"]] == ["lr_low", "lr_mid", "lr_high"]
    assert by["lr_low"] == {"id": low(world, "lr_low"), "name": "lr_low", "state": "winner", "dropped_at": None,
                            "winner": True}
    assert (by["lr_mid"]["state"], by["lr_mid"]["dropped_at"]) == ("dropped", 200)
    assert (by["lr_high"]["state"], by["lr_high"]["dropped_at"]) == ("dropped", 100)
    assert body["after_race"] == "joined:lr_low" and body["note"] is None


def test_race_configs_by_local_id_use_the_history_canonical(world):
    from rulztrainer.app import runs

    local = runs.local_id(world.info["runs"]["race_lowdrop"]["folder"])
    body = get(world, f"/runs/{enc(local)}/race-configs").json()
    assert body["configs"][0]["id"] == low(world, "lr_low")
    st = get(world, f"/runs/{enc(local + '~lr_mid')}/status").json()
    assert st["canonical"] == low(world, "lr_mid")


def test_race_configs_of_a_relay_and_of_a_non_race(world):
    body = get(world, f"/runs/{enc(relay(world))}/race-configs").json()
    by = {c["name"]: c["state"] for c in body["configs"]}
    assert by == {"a_fast": "finished", "b_slow": "winner"}
    assert body["after_race"] == "unattributed" and body["note"] is None  # (a relay has no after-race data)
    r = get(world, f"/runs/{enc(world.info['runs']['finished']['id'])}/race-configs")
    assert r.status_code == 404 and r.json()["error"] == "not_race"
    assert get(world, "/runs/history:nope/race-configs").status_code == 404


def test_old_race_without_rows_still_has_settings_from_its_race_block(world):
    rid = world.info["runs"]["race"]["id"]
    body = get(world, f"/runs/{enc(rid)}/race-configs").json()
    assert [c["state"] for c in body["configs"]] == ["winner", "dropped"]
    cfg = get(world, f"/runs/{enc(rid + '~lr_high')}/config").json()["config"]
    assert cfg["learning_rate"] == pytest.approx(3e-4) and cfg["race"] is False


def test_unknown_names_and_non_races_are_404(world):
    for rid in (low(world, "nope"), low(world, ".."), world.info["runs"]["finished"]["id"] + "~lr_low",
                "history:nope~lr_low", low(world) + "~lr_low~lr_low", "~lr_low"):
        assert get(world, f"/runs/{enc(rid)}/status").status_code == 404, rid
        assert get(world, f"/runs/{enc(rid)}/stop").status_code in (404, 405), rid
        r = world.client.post(f"/api/v1/runs/{enc(rid)}/stop", headers=world.token, json={})
        assert r.status_code == 404, rid


# ---------------------------------------------------------------- the opted-in reads


def test_status_is_filtered_to_the_configuration(world):
    mid = get(world, f"/runs/{enc(low(world, 'lr_mid'))}/status").json()
    st = mid["status"]
    assert mid["canonical"] == low(world, "lr_mid") and mid["race_config"]["state"] == "dropped"
    assert "race" not in st and "losses" not in st and "clock_racers" not in st and "lr" not in st
    assert [p["step"] for p in st["probes"]] == [100, 200]
    assert all(Path(i).name.startswith("lr_mid_step") for p in st["probes"] for i in p["images"])
    assert all(Path(s).name.startswith("lr_mid_step") for s in st["samples"])
    assert all(Path(s["image"]).name.startswith("lr_mid_step") for s in st["face_scores"])
    assert st["step"] == 200 and st["clock"]["rows"][-1][0] == 200
    assert mid["record"]["id"] == world.info["races"]["lowdrop"]["id"].split(":", 1)[1]  # the parent's (amendment 2)
    assert [p[0] for p in mid["record"]["probes"]["combined"]] == [100, 200]
    assert mid["record"]["probe_raw"]["names"] == [] and "racers" not in mid["record"]["probes"]
    win = get(world, f"/runs/{enc(low(world, 'lr_low'))}/status").json()
    winner = win["status"]
    assert [p["step"] for p in winner["probes"]] == [100, 200, 300, 400]  # joined: the after-race probes too
    assert winner["step"] == 400
    assert [p[0] for p in win["record"]["probes"]["combined"]] == [100, 200, 300, 400]
    assert "racers" not in win["record"]["probes"] and win["record"]["probe_raw"]["names"] == []


def test_record_view_without_its_folder(world):
    import shutil

    shutil.rmtree(world.info["runs"]["race_lowdrop"]["folder"])
    body = get(world, f"/runs/{enc(low(world))}/race-configs").json()
    assert {c["state"] for c in body["configs"]} == {"unknown"} and body["after_race"] == "unattributed"
    assert body["note"] == subruns.AFTER_RACE_NOTE
    mid = get(world, f"/runs/{enc(low(world, 'lr_mid'))}/status").json()
    assert mid["status"] is None
    rec = mid["record"]
    assert [p[0] for p in rec["probes"]["combined"]] == [100, 200]
    assert [r["step"] for r in rec["probe_raw"]["records"]] == [100, 200] and rec["probe_raw"]["names"] == []
    assert rec["identity"]["face"] == [] and rec["sweeps"] == [] and "maps" not in rec
    pics = get(world, f"/runs/{enc(low(world, 'lr_mid'))}/pictures").json()
    assert pics["source"] == "kept"
    urls = [i["url"] for s in pics["probes"] for i in s["images"]]
    assert urls and all(n.startswith("lr_mid_step") for n in file_names(urls))
    assert all("racer" not in i for s in pics["probes"] for i in s["images"])
    for u in urls:
        assert world.client.get(u).status_code == 200
    other = urls[0].replace("lr_mid_step", "lr_low_step")
    assert world.client.get(other).status_code == 404  # another configuration's kept picture: not this one's
    # the winner joins nothing without its race state
    win = get(world, f"/runs/{enc(low(world, 'lr_low'))}/status").json()["record"]
    assert [p[0] for p in win["probes"]["combined"]] == [100, 200]


def test_pictures_and_files_are_the_configurations_own(world):
    sub = low(world, "lr_mid")
    pics = get(world, f"/runs/{enc(sub)}/pictures").json()
    urls = [i["url"] for s in pics["probes"] + pics["samples"] for i in s["images"]] + [n["url"] for n in
                                                                                       pics["newest"]]
    assert urls and all(f"/runs/{quote(sub, safe=':')}/" in u for u in urls)
    assert all(n.startswith("lr_mid_step") for n in file_names(urls))
    assert all("racer" not in i for s in pics["probes"] for i in s["images"])
    for u in urls[:4]:
        assert world.client.get(u).status_code == 200
    base = f"/runs/{enc(sub)}/files/"
    assert get(world, base + "race-lowdrop_lr_mid_dropped.safetensors").status_code == 200
    for f in ("race-lowdrop_lr_low_000100.safetensors", "race-lowdrop.safetensors", "train.log", "config.yaml",
              "status.json", "race.json", "probes/lr_low_step000100_face_1.png", "probes/step000300_face_1.png",
              "race-lowdrop_winner.yaml"):
        assert get(world, base + f).status_code == 404, f
    win = f"/runs/{enc(low(world, 'lr_low'))}/files/"
    assert get(world, win + "race-lowdrop.safetensors").status_code == 200  # joined: the run's own names
    assert get(world, win + "probes/step000300_face_1.png").status_code == 200


def test_saved_files_of_a_configuration(world):
    saved = get(world, f"/runs/{enc(low(world, 'lr_mid'))}/saved").json()
    names = sorted(f["name"] for g in saved["groups"] for f in g["files"])
    assert names == ["race-lowdrop_lr_mid_000100.safetensors", "race-lowdrop_lr_mid_000200.safetensors",
                     "race-lowdrop_lr_mid_dropped.safetensors"]
    assert saved["zips"] == {"loras": None, "logs": None, "probes": None, "samples": None} and saved["states"] == []
    win = get(world, f"/runs/{enc(low(world, 'lr_low'))}/saved").json()
    wn = {f["name"] for g in win["groups"] for f in g["files"]}
    assert {"race-lowdrop.safetensors", "race-lowdrop_000300.safetensors", "race-lowdrop_best.safetensors",
            "race-lowdrop_lr_low_best.safetensors"} <= wn and not any("lr_mid" in n or "lr_high" in n for n in wn)
    # a relay: its after-race and shared files are nobody's
    rl = get(world, f"/runs/{enc(relay(world, 'b_slow'))}/saved").json()
    assert {f["name"] for g in rl["groups"] for f in g["files"]} == {"race-relay_b_slow_000100.safetensors"}


def test_summary_has_no_actions(world):
    body = get(world, f"/runs/{enc(low(world, 'lr_mid'))}").json()
    assert body["canonical"] == low(world, "lr_mid") and body["step"] == 200
    assert not any(v for v in body["actions"].values() if v is True)
    assert body["race_config"]["name"] == "lr_mid"


def test_settings_are_race_pys_and_match_the_winner_yaml(world, tmp_path):
    from rulztrainer import race as R
    from rulztrainer.config import TrainConfig

    rec = json.loads((world.root / "history" / (low(world).split(":", 1)[1] + ".json")).read_text(encoding="utf-8"))
    base = subruns._train_config(rec["config_all"])
    win = next(v for n, v, _ in R.variant_configs(base) if n == "lr_low")
    path = tmp_path / "race-lowdrop_winner.yaml"  # trainer._race_finish, word for word
    dataclasses.replace(win, race=False, race_configs=[], race_warmup_probes=0, race_patience_drop=False,
                        race_drop_lowest=True).save(path)
    got = get(world, f"/runs/{enc(low(world, 'lr_low'))}/config").json()
    assert TrainConfig.from_dict(got["config"]).to_dict() == TrainConfig.load(path).to_dict()
    mid = get(world, f"/runs/{enc(low(world, 'lr_mid'))}/config").json()["config"]
    assert mid["learning_rate"] == pytest.approx(2e-4) and mid["race"] is False and mid["race_configs"] == []
    assert mid["experiment"] in ("", None)


def test_compare_scale_and_settings_take_configurations(world):
    ids = [low(world, "lr_low"), low(world, "lr_mid"), world.info["runs"]["finished"]["id"]]
    scale = get(world, "/compare/scale?runs=" + ",".join(enc(i) for i in ids)).json()
    assert not scale["unknown"]
    assert set(scale["runs"]) | {o["id"] for o in scale["own"]} == set(ids)
    st = get(world, "/compare/settings?runs=" + ",".join(enc(i) for i in ids[:2])).json()
    row = next(r for r in st["rows"] if r["setting"] == "learning_rate")
    assert len(set(row["values"])) == 2
    assert [r["label"] for r in st["runs"]] == ["Race: lowest drop: lr_low", "Race: lowest drop: lr_mid"]


def test_comfyui_copy_takes_only_the_configurations_files(world, tmp_path):
    target = tmp_path / "comfy_loras"
    target.mkdir()
    (world.root / "settings.json").write_text(json.dumps({"comfy_loras": str(target)}), encoding="utf-8")
    url = f"/api/v1/runs/{enc(low(world, 'lr_mid'))}/comfyui"
    r = world.client.post(url, json={"name": "race-lowdrop_lr_low_000100.safetensors"}, headers=world.token)
    assert r.status_code == 404
    r = world.client.post(url, json={"name": "race-lowdrop_lr_mid_dropped.safetensors"}, headers=world.token)
    assert r.status_code == 200, r.text
    assert [p.name for p in target.rglob("*.safetensors")] == ["race-lowdrop_lr_mid_dropped.safetensors"]


def test_send_to_studio_takes_only_the_configurations_files(world, tmp_path, monkeypatch):
    """The twin of the Copy to ComfyUI test above (send-to-studio is opted in to the gate for the same reason): a
    configuration's own LoRA is copied and asked for, another configuration's file is not found, and nothing else moves."""
    from rulztrainer import rulz_sendto as rs
    from rulztrainer import sendto

    send = tmp_path / "send"
    (send / "requests").mkdir(parents=True)
    (send / "launcher.lnk").write_bytes(b"shortcut")
    monkeypatch.setenv("RULZ_SEND_DIR", str(send))
    started = []
    world.hooks.sendto = sendto.SendTo(module=rs, start=started.append)
    target = tmp_path / "comfy_loras"
    target.mkdir()
    (world.root / "settings.json").write_text(json.dumps({"comfy_loras": str(target)}), encoding="utf-8")
    own = next(world.root.rglob("race-lowdrop_lr_mid_dropped.safetensors"))
    demo_runs.demo_lora(own, 5)  # (the demo's stub has no LoRA layers: a real tiny one)
    url = f"/api/v1/runs/{enc(low(world, 'lr_mid'))}/send-to-studio"
    r = world.client.post(url, json={"name": "race-lowdrop_lr_low_000100.safetensors"}, headers=world.token)
    assert r.status_code == 404
    assert list((send / "requests").iterdir()) == [] and list(target.rglob("*.safetensors")) == []
    r = world.client.post(url, json={"name": "race-lowdrop_lr_mid_dropped.safetensors"}, headers=world.token)
    assert r.status_code == 200, r.text
    assert [p.name for p in target.rglob("*.safetensors")] == ["race-lowdrop_lr_mid_dropped.safetensors"]
    (req,) = [json.loads(p.read_text(encoding="utf-8")) for p in (send / "requests").iterdir()]
    assert req["paths"] == [os.path.abspath(str(own))] and req["lora"] == "race-lowdrop_lr_mid_dropped.safetensors"
    assert started == [send / "launcher.lnk"]


# ---------------------------------------------------------------- the gate, over the route table


OPTED_IN = {("GET", "/api/v1/runs/{run_id}"), ("GET", "/api/v1/runs/{run_id}/status"),
            ("GET", "/api/v1/runs/{run_id}/pictures"), ("GET", "/api/v1/runs/{run_id}/config"),
            ("GET", "/api/v1/runs/{run_id}/saved"), ("GET", "/api/v1/runs/{run_id}/files/{path:path}"),
            ("GET", "/api/v1/runs/{run_id}/kept/{path:path}"), ("POST", "/api/v1/runs/{run_id}/comfyui"),
            # Send to RulZ Render is Copy to ComfyUI plus a request (a configuration's own LoRA files go the same way)
            ("POST", "/api/v1/runs/{run_id}/send-to-studio"),
            ("GET", "/api/v1/compare/scale"), ("GET", "/api/v1/compare/settings"),
            ("GET", "/api/v1/compare/race-parts"),
            # slice 2 (tests/test_race_tools.py): the Compare tools, each filtered to the configuration's own files
            ("GET", "/api/v1/compare/blind/options"), ("POST", "/api/v1/compare/blind"),
            ("GET", "/api/v1/compare/votes"),
            ("GET", "/api/v1/compare/average/options"), ("POST", "/api/v1/compare/soup"),
            ("POST", "/api/v1/runs/{run_id}/ema"), ("POST", "/api/v1/compare/soup-run/check"),
            ("POST", "/api/v1/compare/soup-run"),
            ("POST", "/api/v1/compare/score-folders/check"), ("POST", "/api/v1/compare/score-folders"),
            ("GET", "/api/v1/runs/{run_id}/card"), ("POST", "/api/v1/runs/{run_id}/card"),
            ("GET", "/api/v1/runs/{run_id}/card/files/{path:path}"),
            ("POST", "/api/v1/runs/{run_id}/card/upload/plan"), ("POST", "/api/v1/runs/{run_id}/card/upload"),
            ("GET", "/api/v1/runs/{run_id}/card/upload/jobs/{jid}"),
            ("GET", "/api/v1/tests/options"), ("POST", "/api/v1/tests/check"), ("POST", "/api/v1/tests")}
ID_QUERY = ("runs", "run", "ids", "id")
ID_BODY = ("ids", "runs", "run", "files", "file", "key", "keys", "contestants", "refs", "from", "a", "b")


def all_routes(routes, prefix=""):
    """(path, APIRoute) of every route, routers included (FastAPI 0.143 keeps an included router as one entry)."""
    for r in routes:
        if isinstance(r, APIRoute):
            yield prefix + r.path, r
        elif hasattr(r, "original_router"):
            ctx = getattr(r, "include_context", None)
            yield from all_routes(r.original_router.routes, prefix + (getattr(ctx, "prefix", "") or ""))


def id_routes(app):
    """Every API route that takes a run id: in its path, its query, or (any non-GET with a body) its body."""
    found = list(all_routes(app.routes))
    assert len(found) > 50  # (the walk reached the API's routes)
    for path, r in found:
        if not path.startswith("/api/v1/") or "{rest:path}" in path:
            continue
        query = [p.name for p in r.dependant.query_params]
        for m in sorted(r.methods - {"HEAD"}):
            if "{run_id}" in path or any(q in ID_QUERY for q in query) or m != "GET":
                yield m, path, query


def snapshot(root: Path) -> dict:
    out = {}
    for p in root.rglob("*"):
        if p.is_file() and "_tests" not in p.parts:
            st = p.stat()
            out[str(p.relative_to(root))] = (st.st_size, st.st_mtime_ns)
    return out


# the routes that take run ids in their JSON body (a route list cannot tell): each with the body that reaches its
# resolve, and what it must answer for a configuration
BODY_ID_ROUTES = {("POST", "/api/v1/runs/remove"): "409", ("POST", "/api/v1/runs/remove-plan"): "409",
                  ("POST", "/api/v1/runs/queue-again"): "refused",
                  ("POST", "/api/v1/runs/queue-again/plan"): "refused"}
# POST routes under /runs/ that take no run id at all (4.105.0): the Fleet commit takes a plan id from the plan route
# above, Import old runs takes nothing
NO_ID_BODY_ROUTES = {("POST", "/api/v1/runs/queue-again/fleet"), ("POST", "/api/v1/runs/import-old")}


def spy_resolver(world, monkeypatch) -> list:
    """Every id the resolver is asked for (a route that never reached it did not test the gate)."""
    asked = []
    res = world.ui.resolver
    for m in ("resolve", "resolve_any", "get", "refuses"):
        orig = getattr(res, m)

        def wrap(rid, *a, _o=orig, **k):
            asked.append(str(rid))
            return _o(rid, *a, **k)
        monkeypatch.setattr(res, m, wrap)
    return asked


def fill(path: str, sub: str) -> str:
    import re

    url = path.replace("{run_id}", enc(sub)).replace("{path:path}", "x.safetensors")
    return re.sub(r"\{[^}]+\}", "x", url)


def gate_answers(world, monkeypatch, opted_in=OPTED_IN) -> tuple[int, list]:
    """(routes checked, problems): every route that takes a run id and is not opted in, called with a configuration
    id. A path route must answer exactly 409 `race_config` (or 404 `run`) after asking the resolver for that id; a
    body route its own refusal; a query route (every one is opted in now) 409 / 404 with our error code."""
    sub = low(world, "lr_mid")
    asked = spy_resolver(world, monkeypatch)
    checked, problems = 0, []
    routes = list(id_routes(world.app))
    for method, path, query in routes:
        if (method, path) in opted_in:
            continue
        params = {q: sub for q in query if q in ID_QUERY}
        if "{run_id}" not in path and not params:
            if (method, path) not in BODY_ID_ROUTES:
                continue  # takes no run id (draft, settings, queue entries, tests by their own id ...)
        asked.clear()
        body = None if method == "GET" else {}
        if path.endswith("/to-draft"):
            d = world.ui.draft()
            body = {"id": d.id, "rev": d.rev, "mode": "again"}
        elif (method, path) in BODY_ID_ROUTES:
            body = {"ids": [sub]}
        elif path.endswith(("/race/drop", "/race/pick")):
            body = {"name": "lr_mid"}
        r = world.client.request(method, fill(path, sub), params=params, headers=world.token, json=body)
        checked += 1
        try:
            got = r.json()
        except ValueError:
            got = {}
        err = got.get("error") if isinstance(got, dict) else None
        if sub not in asked:
            problems.append((method, path, "never asked the resolver", r.status_code, r.text[:120]))
        elif BODY_ID_ROUTES.get((method, path)) == "refused":
            if r.status_code != 200 or subruns.REFUSAL not in r.text or got.get("queued"):
                problems.append((method, path, r.status_code, r.text[:120]))
        elif (r.status_code, err) not in ((409, "race_config"), (404, "run")):
            problems.append((method, path, r.status_code, r.text[:120]))
    return checked, problems


def test_the_gate_refuses_a_configuration_on_every_other_route(world, monkeypatch):
    before = snapshot(world.root)
    checked, problems = gate_answers(world, monkeypatch)
    assert problems == []
    assert checked >= 15  # race-configs, log, maps, zip, likeness.xlsx, stop, kill, drop, pick, rename, trim ...
    assert world.calls == []  # no stop, kill, drop or pick reached the trainer
    after = snapshot(world.root)
    changed = {k for k in set(before) | set(after) if before.get(k) != after.get(k)}
    assert not {k for k in changed if not k.startswith(("home" + os.sep,))}, changed


def test_the_gate_test_catches_a_route_opted_in_by_mistake(world, monkeypatch):
    """Opt /runs/{id}/log in by mistake (its get_run takes a configuration): the gate check names it."""
    from rulztrainer.app import runs as R

    real_get = R.Resolver.get

    def lenient(self, run_id, allow_subrun=False):
        return real_get(self, run_id, allow_subrun=True)
    monkeypatch.setattr(R.Resolver, "get", lenient)
    _, problems = gate_answers(world, monkeypatch)
    assert any(p[1] == "/api/v1/runs/{run_id}/log" for p in problems)


def test_every_runs_body_route_is_known_to_the_gate(world):
    """A new POST under /runs/ that takes ids in its body must be added to BODY_ID_ROUTES (or opted in)."""
    for method, path, _ in id_routes(world.app):
        if path.startswith("/api/v1/runs/") and "{run_id}" not in path and method != "GET":
            assert (method, path) in BODY_ID_ROUTES or (method, path) in OPTED_IN or \
                (method, path) in NO_ID_BODY_ROUTES, (method, path)


@pytest.mark.parametrize("method,path,body", [
    ("POST", "/runs/{id}/stop", {}), ("POST", "/runs/{id}/kill", {}), ("POST", "/runs/{id}/race/drop", {"name": "x"}),
    ("POST", "/runs/{id}/race/pick", {"name": "x"}), ("PATCH", "/runs/{id}", {"label": "x"}),
    ("POST", "/runs/{id}/trim", {"keep": 1}), ("POST", "/runs/{id}/report", {}), ("GET", "/runs/{id}/log", None),
    ("GET", "/runs/{id}/maps", None), ("GET", "/runs/{id}/zip/loras", None), ("GET", "/runs/{id}/likeness.xlsx", None),
    ("GET", "/runs/{id}/race-configs", None)])
def test_mutations_and_run_wide_reads_answer_409_race_config(world, method, path, body):
    r = world.client.request(method, "/api/v1" + path.replace("{id}", enc(low(world, "lr_mid"))),
                             json=body, headers=world.token)
    assert r.status_code == 409 and r.json() == {"error": "race_config", "message": subruns.REFUSAL}


def test_remove_queue_again_and_to_draft_refuse_a_configuration(world):
    sub = low(world, "lr_mid")
    r = world.client.post("/api/v1/runs/remove", json={"ids": [sub]}, headers=world.token)
    assert r.status_code == 409 and r.json()["error"] == "race_config"
    r = world.client.post("/api/v1/runs/queue-again", json={"ids": [sub]}, headers=world.token)
    assert subruns.REFUSAL in r.text
    assert world.ui.resolver.resolve(sub) is None  # every caller that has not opted in: no run (fail closed)
    assert world.ui.resolver.resolve(sub, allow_subrun=True) is not None


def test_live_topics_take_no_configuration(world):
    assert world.ui.run_status_topic(low(world, "lr_mid")) == {"missing": True}


# ---------------------------------------------------------------- ids round trip


def test_a_name_with_plus_and_dot_round_trips(world):
    """A configuration `a+b.c` through a path route, a query route and the encoded address (`?runs=`)."""
    hist = world.root / "history"
    src = json.loads((hist / (low(world).split(":", 1)[1] + ".json")).read_text(encoding="utf-8"))
    rec = dict(src, id="plus-race-20261129-235000", job_dir="", label="Plus")
    rec["probe_raw"] = {"names": ["a+b.c", "zz"], "records": [{"step": 100, "face": 40, "body": 30, "racer": "a+b.c"},
                                                            {"step": 100, "face": 41, "body": 31, "racer": "zz"}]}
    rec["probes"] = {"face": [], "body": [], "combined": [[100, 35.0], [100, 36.0]],
                     "racers": {"a+b.c": {"face": [], "body": [], "combined": [[100, 35.0]]},
                                "zz": {"face": [], "body": [], "combined": [[100, 36.0]]}}}
    rec["probe_images"] = []
    H._write(hist / f"{rec['id']}.json", rec)
    sub = "history:plus-race-20261129-235000~a+b.c"
    body = get(world, f"/runs/{enc(sub)}/status").json()
    assert body["canonical"] == sub and body["record"]["probes"]["combined"] == [[100, 35.0]]
    configs = get(world, "/runs/history:plus-race-20261129-235000/race-configs").json()["configs"]
    assert configs[0]["id"] == sub
    scale = get(world, f"/compare/scale?runs={enc(sub)},{enc(low(world, 'lr_mid'))}").json()
    assert not scale["unknown"]
    assert get(world, f"/runs/{sub}/status").status_code == 200  # (a raw + in a path stays a +)


# ---------------------------------------------------------------- the synthesized record stays a view


def test_the_synthesized_record_is_never_kept_anywhere(world):
    hist = world.root / "history"
    before = sorted(p.name for p in hist.iterdir())
    for name in ("lr_low", "lr_mid", "lr_high"):
        for ep in ("", "/status", "/pictures", "/config", "/saved"):
            assert get(world, f"/runs/{enc(low(world, name))}{ep}").status_code == 200
    get(world, "/compare/settings?runs=" + ",".join(enc(low(world, n)) for n in ("lr_low", "lr_mid")))
    assert sorted(p.name for p in hist.iterdir()) == before
    assert not any("~" in r["id"] for r in H.list_runs(hist))
    assert not any("~" in r["id"] for r in get(world, "/runs").json()["runs"])
    assert "~" not in json.dumps(H.load_experiments(hist))


def test_no_network_path_is_looked_up(world, monkeypatch):
    """A record naming network paths (its pictures, its samples, its folder's files): the configuration's routes
    never touch a path starting with two slashes (the 4d rule: only plain drive paths are looked up)."""
    hist = world.root / "history"
    path = hist / (low(world).split(":", 1)[1] + ".json")
    rec = json.loads(path.read_text(encoding="utf-8"))
    for e in rec["probe_images"]:
        e["file"] = "\\\\nohost\\share\\" + Path(e["file"]).name
    rec["config_all"]["face_refs"] = ["\\\\nohost\\share\\face.png"]
    H._write(path, rec)
    folder = Path(world.info["runs"]["race_lowdrop"]["folder"])
    st = json.loads((folder / "status.json").read_text(encoding="utf-8"))
    st["samples"].append("\\\\nohost\\share\\lr_mid_step000100_0.png")
    (folder / "status.json").write_text(json.dumps(st), encoding="utf-8")
    touched = []

    def guard(fn):
        def inner(p, *a, **k):
            s = os.fspath(p) if isinstance(p, (str, bytes, os.PathLike)) else ""
            if isinstance(s, str) and (s.startswith("\\\\") or s.startswith("//")):
                touched.append(s)
                raise OSError("network path looked up")
            return fn(p, *a, **k)
        return inner

    for mod, name in ((os, "stat"), (os, "lstat"), (os, "scandir"), (builtins, "open"), (io, "open")):
        monkeypatch.setattr(mod, name, guard(getattr(mod, name)))
    sub = enc(low(world, "lr_mid"))
    for ep in ("/status", "/pictures", "/config", "/saved", "/files/probes/lr_mid_step000100_face_1.png"):
        assert get(world, f"/runs/{sub}{ep}").status_code == 200, ep
    assert get(world, f"/runs/{sub}/kept/share/face.png").status_code == 404
    monkeypatch.undo()
    assert touched == []


# ---------------------------------------------------------------- Fleet split races


def test_race_parts_of_a_split(world):
    parts = world.info["races"]["split"]["parts"]
    hi, p2 = parts["split-race_hi"]["id"], parts["split-race_part2"]["id"]
    want = {"group": "split-race", "split": "split-race-demo00000001", "ids": [hi, f"{p2}~lo", f"{p2}~mid"],
            "missing": []}
    assert get(world, f"/compare/race-parts?run={enc(hi)}").json() == want
    assert get(world, f"/compare/race-parts?run={enc(p2 + '~mid')}").json() == want
    r = get(world, f"/compare/race-parts?run={enc(low(world))}")
    assert r.status_code == 404 and r.json()["error"] == "not_split"
    assert get(world, "/compare/race-parts?run=history:nope").status_code == 404
    # the second part removed from Previous Runs: missing, not downloaded
    (world.root / "history" / (p2.split(":", 1)[1] + ".json")).unlink()
    got = get(world, f"/compare/race-parts?run={enc(hi)}").json()
    assert got["ids"] == [hi] and got["missing"] == [{"part": "split-race_part2", "why": "not downloaded"}]


def test_a_split_part_race_has_its_configurations(world):
    p2 = world.info["races"]["split"]["parts"]["split-race_part2"]["id"]
    body = get(world, f"/runs/{enc(p2)}/race-configs").json()
    assert {c["name"]: c["state"] for c in body["configs"]} == {"lo": "dropped", "mid": "winner"}
    assert body["after_race"] == "joined:mid"
    # its download folder is held although status.json carries the instance's own run id
    mid = get(world, f"/runs/{enc(p2 + '~mid')}/status").json()
    assert mid["status"] is not None and mid["status"]["step"] == 300
    assert [p["step"] for p in mid["status"]["probes"]] == [100, 200, 300]
    assert [p[0] for p in mid["record"]["probes"]["combined"]] == [100, 200, 300]
    lo = get(world, f"/runs/{enc(p2 + '~lo')}/status").json()["status"]
    assert [p["step"] for p in lo["probes"]] == [100] and lo["step"] == 100


def test_race_parts_from_fleet_records_only(world, tmp_path):
    """An imported record from before 4.101.0 (no fleet fields) is joined through its Fleet record; a Fleet record
    without a split id joins only the Fleet records of its group without one either."""
    hist = world.root / "history"
    recs = {}
    for job in ("old-race_a", "old-race_b"):
        rid = f"vast-k-{job}"
        src = json.loads((hist / (world.info["races"]["split"]["parts"]["split-race_hi"]["id"].split(":", 1)[1]
                                  + ".json")).read_text(encoding="utf-8"))
        rec = {k: v for k, v in src.items() if not k.startswith("fleet_")}
        rec.update(id=rid, job=job, source={"kind": "vast", "key": f"k-{job}", "instance": 1}, job_dir="")
        H._write(hist / f"{rid}.json", rec)
        recs[job] = rid
    fleet_recs = {f"k-{j}": {"key": f"k-{j}", "job": j, "group": "old-race"} for j in recs}
    fleet_recs["k-new"] = {"key": "k-new", "job": "old-race_c", "group": "old-race", "split": {"id": "s2", "parts": []}}

    class FakeFleet:
        def load_run(self, key):
            return fleet_recs.get(key)

        def runs(self, group=None, **kw):
            return [r for r in fleet_recs.values() if r.get("group") == group]

    world.ui.resolver.fleet = lambda: FakeFleet()
    got = get(world, f"/compare/race-parts?run={enc('history:' + recs['old-race_a'])}").json()
    assert got["group"] == "old-race" and got["split"] is None
    assert sorted(got["ids"]) == sorted(f"history:{r}" for r in recs.values()) and got["missing"] == []


def test_fleet_plan_marks_a_split_with_its_own_id(tmp_path):
    from rulz_fleet import Fleet

    fleet = Fleet(home=tmp_path / "fleet", list_instances=lambda: [])
    race_cfg = {"steps": 100, "race": True, "race_configs": [{"name": "lo", "learning_rate": 5e-5},
                                                           {"name": "hi", "learning_rate": 2e-4}]}
    a = fleet.plan("r", race_cfg, split=2)
    b = fleet.plan("r", race_cfg, split=2)
    ids = {e["split"]["id"] for e in a}
    assert len(ids) == 1 and ids != {e["split"]["id"] for e in b}  # one id per split, a new one for the next
    assert a[0]["split"]["parts"] == [e["job"] for e in a] and all(e["group"] == "r" for e in a)
    assert "split" not in fleet.plan("r", race_cfg)[0]


def test_history_keeps_the_split_on_imported_records():
    fr = {"group": "r", "split": {"id": "r-abc", "parts": ["r_lo", "r_hi", "../x", 5]}}
    assert H.fleet_split_fields(fr) == {"fleet_group": "r", "fleet_split": {"id": "r-abc", "parts": ["r_lo", "r_hi"]}}
    assert H.fleet_split_fields({"group": "r"}) == {"fleet_group": "r"}
    assert H.fleet_split_fields({"group": "a/b"}) == {}
    assert H.fleet_split_fields({}) == {}


# ---------------------------------------------------------------- review fixes


@pytest.mark.parametrize("drop", ["follow", "patience"])
def test_winner_join_needs_follow_and_patience_given(drop):
    state = race()
    del state[drop]
    assert subruns.joined_name(state, ["a", "b"], SPLIT) is None


@pytest.mark.parametrize("field,value", [("follow", None), ("follow", 0), ("patience", None), ("patience", "0"),
                                         ("patience", False), ("patience", 0.0), ("patience", "x")])
def test_winner_join_refuses_odd_follow_or_patience(field, value):
    assert subruns.joined_name(race(**{field: value}), ["a", "b"], SPLIT) is None


def test_names_differing_only_in_case_are_dropped():
    assert subruns.clean_names(["A", "a", "b", "lr_Low", "LR_low", "c"]) == ["b", "c"]


@pytest.mark.parametrize("job_dir", ["\\\\nohost\\share\\run", "//nohost/share/run", "\\\\?\\C:\\run", "\\??\\C:\\run",
                                     "\\run", "run", "\\\\.\\pipe\\x"])
def test_network_job_dir_is_never_looked_up(world, monkeypatch, job_dir):
    """A record naming a network (or any non-drive) job_dir: resolving it, the race and its configuration never hand
    that path to the filesystem (resolve, stat, open, scandir), for plain ids too."""
    from rulztrainer.app import runs as R

    if os.name != "nt" and not job_dir.startswith(("//", "\\")):
        pytest.skip("a relative path: no network form off Windows")
    hist = world.root / "history"
    path = hist / (low(world).split(":", 1)[1] + ".json")
    rec = json.loads(path.read_text(encoding="utf-8"))
    rec["job_dir"] = job_dir
    H._write(path, rec)
    touched = []

    def bad(s) -> bool:
        s = os.fspath(s) if isinstance(s, (str, os.PathLike)) else ""
        return isinstance(s, str) and ("nohost" in s or s.startswith(("\\\\", "//", "\\??", "\\run")) or s == "run"
                                       or s.startswith("run" + os.sep))

    def guard(fn):
        def inner(p, *a, **k):
            if bad(p):
                touched.append(os.fspath(p))
                raise OSError("network path looked up")
            return fn(p, *a, **k)
        return inner

    real_resolve = Path.resolve

    def resolve_guard(self, *a, **k):
        if bad(self):
            touched.append(str(self))
            raise OSError("network path resolved")
        return real_resolve(self, *a, **k)

    world.ui.resolver._history = (None, None)  # (read the history again)
    for mod, name in ((os, "stat"), (os, "lstat"), (os, "scandir"), (builtins, "open"), (io, "open")):
        monkeypatch.setattr(mod, name, guard(getattr(mod, name)))
    monkeypatch.setattr(Path, "resolve", resolve_guard)
    assert R.network_path(job_dir)
    for rid in (low(world), low(world, "lr_mid")):
        get(world, f"/runs/{enc(rid)}/status")
        get(world, f"/runs/{enc(rid)}/pictures")
    get(world, "/runs")
    monkeypatch.undo()
    assert touched == []


def test_plain_drive_paths_are_still_looked_up():
    from rulztrainer.app import runs as R

    if os.name == "nt":
        assert not R.network_path("C:\\runs\\a") and not R.network_path("d:/runs/a")
    else:
        assert not R.network_path("/home/x/runs/a")
    assert R.network_path("") and R.network_path(None) and R.network_path("\\\\host\\share")


def test_a_dropped_configuration_reports_its_own_step_without_the_folder(world):
    import shutil

    shutil.rmtree(world.info["runs"]["race_lowdrop"]["folder"])
    mid = low(world, "lr_mid")
    assert get(world, f"/runs/{enc(mid)}").json()["step"] == 200
    assert get(world, f"/runs/{enc(mid)}/status").json()["record"]["step"] == 200
    # a configuration with no probe of its own: None, never the race's 400
    hist = world.root / "history"
    path = hist / (low(world).split(":", 1)[1] + ".json")
    rec = json.loads(path.read_text(encoding="utf-8"))
    rec["probe_raw"]["records"] = [r for r in rec["probe_raw"]["records"] if r.get("racer") != "lr_high"]
    H._write(path, rec)
    assert get(world, f"/runs/{enc(low(world, 'lr_high'))}").json()["step"] is None
    assert get(world, f"/runs/{enc(low(world, 'lr_high'))}/status").json()["record"]["step"] is None


def test_files_and_kept_need_no_settings(world, monkeypatch):
    calls = []
    real = subruns.RaceConfigRun._make_settings
    monkeypatch.setattr(subruns.RaceConfigRun, "_make_settings", lambda self: calls.append(1) or real(self))
    real_rec = subruns.RaceConfigRun._record
    monkeypatch.setattr(subruns.RaceConfigRun, "_record", lambda self: calls.append(2) or real_rec(self))
    sub = enc(low(world, "lr_mid"))
    assert get(world, f"/runs/{sub}/files/probes/lr_mid_step000100_face_1.png").status_code == 200
    kept = json.loads((world.root / "history" / (low(world).split(":", 1)[1] + ".json")).read_text(
        encoding="utf-8"))["probe_images"]
    rel = next(e["file"] for e in kept if e.get("racer") == "lr_mid")
    rel = rel.split("/", 1)[-1] if "/" in rel else rel
    assert get(world, f"/runs/{sub}/kept/{rel}").status_code == 200
    assert calls == []
    get(world, f"/runs/{sub}/status")
    assert calls  # (the view, made when a route needs it)


def test_settings_that_cannot_be_made_leave_the_configuration_open(world, monkeypatch):
    def broken(*a, **k):
        raise ImportError("no race module")
    monkeypatch.setattr(subruns, "config_settings", broken)
    sub = enc(low(world, "lr_mid"))
    body = get(world, f"/runs/{sub}/status")
    assert body.status_code == 200 and body.json()["record"]["probes"]["combined"]
    assert get(world, f"/runs/{sub}/pictures").status_code == 200
    assert get(world, f"/runs/{sub}/config").status_code == 404
    st = get(world, "/compare/settings?runs=" + enc(low(world, "lr_mid"))).json()
    assert not any(u.get("reason") == "No such run." for u in st.get("unavailable") or [])


def test_a_configurations_state_is_its_own(world):
    states = {n: get(world, f"/runs/{enc(low(world, n))}").json()["state"] for n in ("lr_low", "lr_mid", "lr_high")}
    assert states == {"lr_low": "finished", "lr_mid": "stopped", "lr_high": "stopped"}
    assert get(world, f"/runs/{enc(low(world, 'lr_mid'))}/status").json()["state"] == "stopped"
    rl = {n: get(world, f"/runs/{enc(relay(world, n))}/status").json()["state"] for n in ("a_fast", "b_slow")}
    assert rl == {"a_fast": "finished", "b_slow": "finished"}


def test_scale_without_settings_keeps_the_races_scoring_fields(world, monkeypatch):
    """A configuration without settings is rescored on the race's own probe_ema and body score, not on defaults."""
    hist = world.root / "history"
    path = hist / (low(world).split(":", 1)[1] + ".json")
    rec = json.loads(path.read_text(encoding="utf-8"))
    rec["config"]["probe_ema"] = 0.0
    rec["config"]["body_score"] = "anchored"
    rec["config_all"]["probe_ema"] = 0.0
    rec["config_all"]["body_score"] = "anchored"
    H._write(path, rec)
    sub = low(world, "lr_mid")
    with_settings = get(world, f"/compare/scale?runs={enc(sub)}").json()["runs"][sub]
    monkeypatch.setattr(subruns, "config_settings", lambda *a, **k: None)
    without = get(world, f"/compare/scale?runs={enc(sub)}").json()["runs"][sub]
    assert without == with_settings
    view = get(world, f"/runs/{enc(sub)}/status").json()["record"]
    assert view.get("config", {}).get("probe_ema") == 0.0 and "learning_rate" not in view.get("config", {})