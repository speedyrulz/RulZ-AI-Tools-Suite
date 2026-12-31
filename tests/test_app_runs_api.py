"""Phase 2 (Runs) of the new UI: canonical run ids, the run list, a run's status, pictures, maps, log, saved files and
settings, the writes, the queue, the Settings routes and the live run topics, on the fake runs of scripts/demo_runs.py
(in a temporary folder; nothing of the user's is read or written)."""
import json
import os
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

import demo_runs  # noqa: E402

from rulztrainer import atomic  # noqa: E402
from rulztrainer.app import actions, api, live, runs, runview, security  # noqa: E402

BASE = "http://127.0.0.1:7870"
HERE = ("127.0.0.1", 50000)
URL = "ws://127.0.0.1:7870/api/v1/live"
ORIGIN = {"origin": BASE}


@pytest.fixture(autouse=True)
def isolated_home(tmp_path, monkeypatch):
    """The trainer's per-user files go to the temporary folder, never the real home."""
    for k, v in demo_runs.env_for(tmp_path / "demo").items():
        monkeypatch.setenv(k, v)


@pytest.fixture
def world(tmp_path, monkeypatch):
    root = tmp_path / "demo"
    info = demo_runs.build(root)
    hooks = demo_runs.make_hooks(root, info, patch=monkeypatch)  # (webui's globals pointed at DIR, put back after)
    hooks.stop_training = lambda: "Stopping after this step."
    hooks.kill_training = lambda: "Killed."
    calls = []
    hooks.request_race_drop = lambda d, n: calls.append(("drop", Path(d).name, n))
    hooks.request_race_pick = lambda d, n: calls.append(("pick", Path(d).name, n))
    app = FastAPI()
    ui = api.mount(app, hooks, dist_dir=tmp_path / "dist", names=set(),
                   timing=live.Timing(hello_timeout=10.0, runs_every=0.05, queue_every=0.05, run_status_every=0.05,
                                      run_log_every=0.05, run_images_every=0.05, gpus_every=0.05, current_every=0.05,
                                      machine_every=0.5, ping_every=0.2))
    client = TestClient(app, base_url=BASE, client=HERE)
    return SimpleNamespace(root=root, info=info, hooks=hooks, ui=ui, client=client, calls=calls,
                           token={security.TOKEN_HEADER: ui.tokens.issue()})


def rid_of(world, name: str) -> str:
    r = world.info["runs"][name]
    return r.get("id") or runs.local_id(r["folder"])


def get(world, path, **kw):
    return world.client.get("/api/v1" + path, **kw)


def post(world, path, body=None, method="POST", headers=None):
    return world.client.request(method, "/api/v1" + path, json={} if body is None else body,
                                headers={**world.token, **(headers or {})})


def rows(world) -> dict:
    return {r["id"]: r for r in get(world, "/runs").json()["runs"]}


# ---------------------------------------------------------------- canonical ids and the list


def test_a_run_with_a_record_goes_by_its_history_id_everywhere(world):
    listed = rows(world)
    for name in ("finished", "failed", "stopped", "race", "watch", "big"):
        rid = world.info["runs"][name]["id"]
        assert rid in listed
        assert get(world, f"/runs/{rid}").json()["canonical"] == rid
    # the job folder of a record is the same run under its local: id: it answers with the history id
    local = runs.local_id(world.info["runs"]["finished"]["folder"])
    assert get(world, f"/runs/{local}").json()["canonical"] == world.info["runs"]["finished"]["id"]
    assert local not in listed


def test_a_record_less_folder_is_a_local_run(world):
    rid = rid_of(world, "local")
    assert rid.startswith("local:")
    row = rows(world)[rid]
    assert row["state"] == "finished"


def test_the_list_has_the_interrupted_rule_and_the_queue(world):
    data = get(world, "/runs").json()
    assert set(data) >= {"rev", "runs", "queue", "history"}
    listed = {r["id"]: r for r in data["runs"]}
    inter = listed[world.info["runs"]["interrupted"]["id"]]
    assert inter["state"] == "stopped" and inter["interrupted"] is True
    assert listed[world.info["runs"]["vast"]["id"]]["state"] == "running"  # a vast.ai record: running is true
    assert listed[world.info["runs"]["failed"]["id"]]["state"] == "failed"
    assert [e["id"] for e in data["queue"]["waiting"]] == [f"queue:{i}" for i in world.info["queue"]]
    assert data["queue"]["paused"] is True


def test_the_list_rev_changes_with_the_runs(world):
    a = get(world, "/runs").json()["rev"]
    assert get(world, "/runs").json()["rev"] == a
    rid = world.info["runs"]["finished"]["id"]
    assert post(world, f"/runs/{rid}", {"label": "renamed"}, method="PATCH").status_code == 200
    assert get(world, "/runs").json()["rev"] != a


def test_a_queue_entry_is_a_run(world):
    q = f"queue:{world.info['queue'][0]}"
    body = get(world, f"/runs/{q}/status").json()
    assert body["state"] == "queued" and body["canonical"] == q and body["status"] is None
    assert get(world, f"/runs/{q}/config").status_code == 200


@pytest.mark.parametrize("rid", ["history:nope", "queue:nope", "local:0123456789abcdef01234567", "history:..",
                                 "bad"])
def test_an_unknown_run_is_404(world, rid):
    for ep in ("", "/status", "/pictures", "/maps", "/log", "/saved", "/config"):
        r = get(world, f"/runs/{rid}{ep}")
        assert r.status_code == 404, (rid, ep)


# ---------------------------------------------------------------- status, pictures, maps, log, saved, config


def test_status_is_cleaned_and_paths_are_relative(world):
    folder = Path(world.info["runs"]["finished"]["folder"])
    st = folder / "status.json"
    raw = json.loads(st.read_text(encoding="utf-8"))
    raw["losses"][0] = float("nan")
    raw["lr"] = float("inf")
    raw["stray"] = str(world.root.parent / "elsewhere" / "x.png")
    raw["samples"].append(str(world.root.parent / "outside" / "s.png"))
    st.write_text(json.dumps(raw), encoding="utf-8")  # (python writes NaN/Infinity literals)
    rid = world.info["runs"]["finished"]["id"]
    body = get(world, f"/runs/{rid}/status").json()
    s = body["status"]
    assert s["losses"][0] is None and s["lr"] is None
    assert all(not os.path.isabs(p) for p in s["samples"]) and "outside" not in json.dumps(s["samples"])
    assert s["samples"][0].startswith("samples/") and s["saved"][0].endswith(".safetensors")
    assert s["probes"][0]["images"][0].startswith("probes/")
    assert "elsewhere" not in json.dumps(s["stray"])  # a stray absolute path outside the folder is dropped
    assert body["state"] == "finished" and body["interrupted"] is False


def test_status_of_the_big_run_is_small_and_capped(world):
    rid = world.info["runs"]["big"]["id"]
    s = get(world, f"/runs/{rid}/status").json()["status"]
    assert s["step"] == 3000 and len(s["losses"]) == 2000
    assert len(json.dumps(s, separators=(",", ":"))) < 120_000


def test_pictures_samples_and_clips(world):
    rid = world.info["runs"]["video"]["id"]
    p = get(world, f"/runs/{rid}/pictures").json()
    assert p["source"] == "folder" and p["samples"] and p["probes"]
    first = p["samples"][0]["images"][0]
    assert first["media"] in ("image", "video", "clip")
    url = first["url"]
    assert url.startswith("/api/v1/runs/") and get(world, url[len("/api/v1"):]).status_code == 200


def test_pictures_of_a_record_whose_folder_is_gone_come_from_the_kept_copies(world):
    rid = world.info["runs"]["gone"]["id"]
    p = get(world, f"/runs/{rid}/pictures").json()
    assert p["source"] == "kept" and p["probes"] and p["samples"] == []
    url = p["probes"][0]["url"] if "url" in p["probes"][0] else p["probes"][0]["images"][0]["url"]
    assert "/kept/" in url
    r = get(world, url[len("/api/v1"):])
    assert r.status_code == 200 and r.headers["cache-control"]
    assert r.headers.get("x-content-type-options") == "nosniff"


def test_the_kept_route_refuses_escapes_and_unknown_runs(world):
    rid = world.info["runs"]["gone"]["id"]
    for bad in ("..%2f..%2fx.json", "%2e%2e/x", "a%5cb", "C:/x", ""):
        assert get(world, f"/runs/{rid}/kept/{bad}").status_code == 404, bad
    local = rid_of(world, "local")
    assert get(world, f"/runs/{local}/kept/x.jpg").status_code == 404  # a local run has no kept folder


def test_maps_come_from_the_folder_or_the_kept_copy(world):
    live_folder = get(world, f"/runs/{world.info['runs']['maps']['id']}/maps").json()
    assert live_folder["source"] == "folder" and live_folder["steps"] == [100, 200, 300]
    kept = get(world, f"/runs/{world.info['runs']['gone']['id']}/maps").json()
    assert kept["source"] == "kept" and kept["probes"][0]["url"].find("/kept/maps/") > 0
    assert get(world, f"/runs/{world.info['runs']['maps']['id']}/maps?step=200").json()["captures"][0]["step"] == 200
    assert get(world, f"/runs/{world.info['runs']['failed']['id']}/maps").json()["source"] == "none"


def test_log_lines_and_the_console_of_a_run_that_did_not_finish(world):
    rid = world.info["runs"]["finished"]["id"]
    body = get(world, f"/runs/{rid}/log?lines=5").json()
    assert len(body["lines"]) == 5 and "console" not in body or body["console"] in ([], None)
    failed = Path(world.info["runs"]["failed"]["folder"])
    (failed / "console.log").write_text("\n".join(f"c{i}" for i in range(50)) + "\n", encoding="utf-8")
    body = get(world, f"/runs/{world.info['runs']['failed']['id']}/log").json()
    assert body["console"][-1] == "c49" and len(body["console"]) == 30


def test_saved_files_and_zip(world):
    rid = world.info["runs"]["finished"]["id"]
    saved = get(world, f"/runs/{rid}/saved").json()
    names = {f["name"] for g in saved["groups"] for f in g["files"]}
    assert "finished-elena_best.safetensors" in names
    assert saved["zips"]["loras"].endswith("/zip/loras")
    assert get(world, f"/runs/{rid}/zip/nonsense").status_code == 404
    assert get(world, f"/runs/{rid}/zip/%2e%2e").status_code == 404


def test_a_best_file_shows_the_step_and_score_its_own_header_holds(world):
    """A best file has no step in its name, so the Step and Likeness columns were empty for all four. The trainer
    writes both into the file's header: the table reads them, and says what a part score is of."""
    import torch
    from safetensors.torch import save_file

    from rulztrainer.app import runview

    rid = world.info["runs"]["finished"]["id"]
    folder = Path(world.info["runs"]["finished"]["folder"])
    job = folder.name
    made = {f"{job}_best.safetensors": {"ss_steps": "40", "likeness_best": "25.13"},
            f"{job}_best_face.safetensors": {"ss_steps": "60", "likeness_best_face": "24.80"},
            f"{job}_best_body.safetensors": {"ss_steps": "100", "likeness_best_body": "34.90"},
            f"{job}_holdout_best.safetensors": {"ss_steps": "80", "holdout_best": "0.4321"}}
    for name, meta in made.items():
        save_file({"w": torch.zeros(1)}, str(folder / name), metadata=meta)
    files = {f["name"]: f for g in get(world, f"/runs/{rid}/saved").json()["groups"] for f in g["files"]}
    got = {n: (files[n]["step"], files[n]["likeness"], files[n]["likeness_of"], files[n]["best"]) for n in made}
    assert got == {f"{job}_best.safetensors": (40, 25.1, None, True),
                   f"{job}_best_face.safetensors": (60, 24.8, "face", True),
                   f"{job}_best_body.safetensors": (100, 34.9, "body", True),
                   f"{job}_holdout_best.safetensors": (80, 43.2, "held-out", True)}
    # written again at a new best: the next answer has the new step (the header is read again when the file changed)
    save_file({"w": torch.zeros(2)}, str(folder / f"{job}_best.safetensors"),
              metadata={"ss_steps": "120", "likeness_best": "31.00"})
    files = {f["name"]: f for g in get(world, f"/runs/{rid}/saved").json()["groups"] for f in g["files"]}
    assert (files[f"{job}_best.safetensors"]["step"], files[f"{job}_best.safetensors"]["likeness"]) == (120, 31.0)
    # a file that is no safetensors file, or has no such header: no step and no score, and no error
    (folder / f"{job}_best_face.safetensors").write_bytes(b"not a LoRA")
    assert runview.best_file_facts(folder / f"{job}_best_face.safetensors", "best_face") == (None, None)
    files = {f["name"]: f for g in get(world, f"/runs/{rid}/saved").json()["groups"] for f in g["files"]}
    assert files[f"{job}_best_face.safetensors"]["step"] is None
    assert files[f"{job}_best_face.safetensors"]["likeness_of"] is None


def test_copy_to_comfyui_says_what_it_copied(world, tmp_path):
    """The answer names the files it wrote (`copied`), so the page can say "Copied X to <folder>" or "Already in
    ComfyUI" as the classic Files box does; Keep both writes a new name and says so."""
    rid = world.info["runs"]["finished"]["id"]
    name = "finished-elena_best.safetensors"
    folder = tmp_path / "comfy-copy"
    folder.mkdir()
    assert post(world, "/settings/comfyui", {"folder": str(folder), "subfolders": False}, method="PUT").status_code == 200
    try:
        first = post(world, f"/runs/{rid}/comfyui", {"name": name}).json()
        assert first["result"] == "copied" and [Path(p).name for p in first["copied"]] == [name]
        again = post(world, f"/runs/{rid}/comfyui", {"name": name}).json()
        assert again["result"] == "same" and again["copied"] == [] and [Path(p).name for p in again["targets"]] == [name]
        (folder / name).write_bytes(b"other contents")
        clash = post(world, f"/runs/{rid}/comfyui", {"name": name})
        assert clash.status_code == 409 and clash.json()["error"] == "exists"
        both = post(world, f"/runs/{rid}/comfyui", {"name": name, "how": "both"}).json()
        assert both["result"] == "copied" and Path(both["copied"][0]).name != name and Path(both["copied"][0]).is_file()
        assert (folder / name).read_bytes() == b"other contents"
    finally:
        post(world, "/settings/comfyui", {"folder": "", "subfolders": False}, method="PUT")


def test_config_of_a_run_and_of_a_record_without_a_folder(world):
    cfg = get(world, f"/runs/{world.info['runs']['finished']['id']}/config").json()
    assert cfg["config"]["steps"] == 300 or "steps" in json.dumps(cfg)
    gone = get(world, f"/runs/{world.info['runs']['gone']['id']}/config")
    assert gone.status_code == 200  # the record keeps the whole config


def test_likeness_xlsx_needs_probes(world):
    ok = get(world, f"/runs/{world.info['runs']['finished']['id']}/likeness.xlsx")
    assert ok.status_code in (200, 404)  # 200 where openpyxl is there; never a 500
    assert get(world, f"/runs/{rid_of(world, 'failed')}/likeness.xlsx").status_code in (200, 404)


# ---------------------------------------------------------------- writes


def test_every_write_needs_the_token(world):
    rid = world.info["runs"]["finished"]["id"]
    for method, path in (("POST", f"/runs/{rid}/stop"), ("POST", f"/runs/{rid}/kill"),
                         ("POST", f"/runs/{rid}/save-now"), ("POST", f"/runs/{rid}/sample-now"),
                         ("PATCH", f"/runs/{rid}"), ("POST", "/runs/remove"), ("POST", f"/runs/{rid}/trim"),
                         ("POST", f"/runs/{rid}/report"), ("POST", f"/runs/{rid}/clarity"),
                         ("POST", "/queue/clear"), ("POST", "/queue/pause"),
                         ("PUT", "/settings/autostop")):
        r = world.client.request(method, "/api/v1" + path, json={})
        assert r.status_code == 401, (method, path)


def test_stop_and_kill_need_a_running_job(world):
    rid = world.info["runs"]["finished"]["id"]
    for what in ("stop", "kill", "save-now", "sample-now"):
        r = post(world, f"/runs/{rid}/{what}")
        assert r.status_code == 409 and r.json()["error"] == "state"


def test_race_drop_and_pick_check_the_state_first(world):
    rid = world.info["runs"]["race"]["id"]
    assert post(world, f"/runs/{rid}/race/drop", {"name": "lr_low"}).status_code == 409  # not running
    assert post(world, f"/runs/{rid}/race/pick", {"name": "lr_low"}).status_code == 409
    assert post(world, f"/runs/{rid}/race/drop", {}).status_code == 400
    assert world.calls == []


def test_rename_and_remove_touch_the_record_only(world):
    rid = world.info["runs"]["failed"]["id"]
    assert post(world, f"/runs/{rid}", {"label": "  my label "}, method="PATCH").json() == \
        {"ok": True, "label": "my label"}
    assert rows(world)[rid]["label"] == "my label"
    assert post(world, f"/runs/{rid}", {"label": 5}, method="PATCH").status_code == 400
    assert post(world, f"/runs/{rid}", {"label": "x" * 300}, method="PATCH").status_code == 400
    folder = Path(world.info["runs"]["failed"]["folder"])
    assert post(world, "/runs/remove", {"ids": [rid]}).json() == {"ok": True, "removed": 1, "skipped": []}
    assert folder.is_dir() and (folder / "status.json").is_file() and rid not in rows(world)
    assert post(world, "/runs/remove", {"ids": []}).status_code == 400
    assert post(world, "/runs/remove", {"ids": "history:nope"}).status_code == 400
    assert post(world, "/runs/remove", {"ids": ["x"] * (actions.REMOVE_MAX + 1)}).status_code == 400
    # an id that is in no list any more is named, not an error: one stale row does not stop the others
    assert post(world, "/runs/remove", {"ids": ["history:nope"]}).json() == \
        {"ok": True, "removed": 0, "skipped": [{"id": "history:nope", "why": "It is not in the list any more."}]}


def test_remove_takes_a_job_folder_with_no_record_off_the_list(world):
    """4.136.1: a `local:` row was refused with 409, and that one row refused every other ticked run with it."""
    local, rid = rid_of(world, "local"), world.info["runs"]["stopped"]["id"]
    folder = Path(world.info["runs"]["local"]["folder"])
    before = sorted(p.name for p in folder.rglob("*"))
    assert local in rows(world)
    assert post(world, "/runs/remove", {"ids": [local, rid]}).json() == {"ok": True, "removed": 2, "skipped": []}
    listed = rows(world)
    assert local not in listed and rid not in listed
    assert sorted(p.name for p in folder.rglob("*")) == before  # nothing in the folder is touched
    assert get(world, f"/runs/{local}").status_code == 200  # (its page still opens by its address)


def test_removed_runs_do_not_come_back_as_folder_rows_or_at_the_next_import(world):
    """Before 4.136.1 a removed record's job folder came straight back as a `local:` row (which could not be removed),
    and the import at the next start made a new "-imported" record of it."""
    from rulztrainer import history as H

    root, output = world.ui.resolver.history_root(), world.root / "output"
    before = rows(world)
    ids = [i for i, r in before.items() if r["state"] != "running"]
    folders = [Path(r["folder"]) for r in world.info["runs"].values() if r.get("folder") and Path(r["folder"]).is_dir()]
    assert len(ids) >= 20 and len(folders) >= 15
    done = post(world, "/runs/remove", {"ids": ids}).json()
    assert done == {"ok": True, "removed": len(ids), "skipped": []}
    after = rows(world)
    assert [i for i in after if i not in before] == []  # no folder row took a removed run's place
    assert set(after) == {i for i, r in before.items() if r["state"] == "running"}
    assert all((f / "status.json").is_file() for f in folders)  # every job folder is still there, whole
    assert H.import_jobs(output=output, root=root) == 0  # the start-up import makes no run of a hidden folder
    assert set(rows(world)) == set(after)
    # Import old runs, pressed by hand, brings every folder on disk back
    assert H.unhide_folders(root) > 0 and H.hidden_folders(root) == {}
    assert len(rows(world)) > len(after)
    assert H.import_jobs(output=output, root=root) > 0


def test_a_new_run_in_a_removed_folder_shows_again(world):
    from rulztrainer import history as H

    local = rid_of(world, "local")
    folder = Path(world.info["runs"]["local"]["folder"])
    assert post(world, "/runs/remove", {"ids": [local]}).json()["removed"] == 1
    assert local not in rows(world)
    assert H.hidden_folders(world.ui.resolver.history_root()) == {runs.local_token(folder): H.folder_mark(folder)}
    status = json.loads((folder / "status.json").read_text(encoding="utf-8"))
    (folder / "status.json").write_text(json.dumps({**status, "run_id": "local-only-20270101-000000"}),
                                        encoding="utf-8")
    world.ui.resolver._scan = (0.0, {})
    assert local in rows(world)


def test_remove_takes_more_than_500_runs_and_leaves_what_it_may_not_remove(world):
    """A long list ticked whole (the report: 368 of 534) is one request; ids that name nothing are skipped by name."""
    rid = world.info["runs"]["stopped"]["id"]
    stale = [f"history:gone-{n}" for n in range(600)]
    got = post(world, "/runs/remove", {"ids": [*stale, rid, rid]}).json()
    assert got["removed"] == 1 and len(got["skipped"]) == 600 and rid not in rows(world)
    # a waiting run (and a vast.ai row) has its own menu: refused whole, and nothing else in the request is removed
    keep = world.info["runs"]["failed"]["id"]
    assert post(world, "/runs/remove", {"ids": [keep, f"queue:{world.info['queue'][0]}"]}).status_code == 409
    race = world.info["runs"]["race"]["id"]
    sub = post(world, "/runs/remove", {"ids": [keep, f"{race}~nope", f"{race}~{racer_name(world)}"]})
    assert sub.status_code == 409 and sub.json()["error"] == "race_config"
    assert keep in rows(world) and race in rows(world)


def racer_name(world) -> str:
    from rulztrainer.app import subruns

    return subruns.race_facts(world.ui.resolver.resolve(world.info["runs"]["race"]["id"])).names[0]


def test_removing_an_imported_record_hides_the_folder_it_was_made_from(world):
    """A folder whose status.json names a run with no record is a `local:` row beside the "-imported" record the import
    made of it. Removing the record alone used to leave the import to make it again at the next start."""
    from rulztrainer import history as H

    root, output = world.ui.resolver.history_root(), world.root / "output"
    folder = Path(world.info["runs"]["failed"]["folder"])
    old = world.info["runs"]["failed"]["record"]
    rec = json.loads((root / f"{old}.json").read_text(encoding="utf-8"))
    (root / f"{old}.json").unlink()
    made = {**rec, "id": f"{old}-imported", "job_dir": str(folder.resolve())}
    (root / f"{made['id']}.json").write_text(json.dumps(made), encoding="utf-8")
    world.ui.resolver._scan = (0.0, {})
    listed = rows(world)
    local = runs.local_id(folder)
    assert f"history:{made['id']}" in listed and local in listed  # the same run, twice in the list
    assert post(world, "/runs/remove", {"ids": [f"history:{made['id']}"]}).json()["removed"] == 1
    after = rows(world)
    assert f"history:{made['id']}" not in after and local not in after
    H.import_jobs(output=output, root=root)  # (it makes a run of the demo's one folder with no record, as it should)
    assert [r["id"] for r in H.list_runs(root) if r["job"] == rec["job"]] == [] and (folder / "status.json").is_file()
    assert local not in rows(world)


def test_the_classic_remove_hides_the_same_folders(world):
    """The classic Previous Runs tab's Remove (webui.removed_run_folders, then history.hide_folders): the folder that
    still holds the run and the folder an imported record was made from; a vast.ai run has none."""
    import webui
    from rulztrainer import history as H

    root = world.ui.resolver.history_root()
    records = H.list_runs(root)
    by_id = {r["id"]: r for r in records}
    held = by_id[world.info["runs"]["failed"]["record"]]
    vast = by_id[world.info["runs"]["vast"]["record"]]
    gone = by_id[world.info["runs"]["gone"]["record"]]
    folder = Path(world.info["runs"]["failed"]["folder"])
    found = webui.removed_run_folders([held, vast, gone], records, world.root)
    assert [p.resolve() for p in found] == [folder.resolve()]
    imported = {**held, "id": held["id"] + "-imported", "job_dir": str(folder)}
    assert [p.resolve() for p in webui.removed_run_folders([imported], records, world.root)] == [folder.resolve()]
    assert webui.removed_run_folders([{**held, "job_dir": "//server/share/job"}], records, world.root) == []


def test_the_hidden_list_names_folders_the_way_local_ids_do(tmp_path):
    from rulztrainer import history as H

    assert H.folder_key(tmp_path / "a job") == runs.local_token(tmp_path / "a job")


def test_trim_plans_then_applies(world):
    rid = world.info["runs"]["finished"]["id"]
    folder = Path(world.info["runs"]["finished"]["folder"])
    before = sorted(p.name for p in folder.glob("*.safetensors"))
    plan = post(world, f"/runs/{rid}/trim", {"keep": 1, "apply": False})
    assert plan.status_code == 200 and sorted(p.name for p in folder.glob("*.safetensors")) == before
    assert post(world, f"/runs/{rid}/trim", {"keep": 0, "apply": False}).status_code == 400
    assert post(world, f"/runs/{rid}/trim", {"keep": 1, "apply": "yes"}).status_code == 400
    done = post(world, f"/runs/{rid}/trim", {"keep": 1, "apply": True})
    assert done.status_code in (200, 409)


def test_report_comfyui_and_exports_answer_errors_not_500s(world):
    rid = world.info["runs"]["finished"]["id"]
    assert post(world, f"/runs/{rid}/report").status_code in (200, 409)
    assert post(world, f"/runs/{rid}/comfyui", {"name": "x.safetensors"}).status_code in (404, 409)
    assert post(world, f"/runs/{rid}/comfyui", {"how": "bad", "name": "x"}).status_code == 400
    gone = world.info["runs"]["gone"]["id"]
    assert post(world, f"/runs/{gone}/trim", {"keep": 1, "apply": False}).status_code == 409
    assert post(world, f"/runs/{gone}/report").status_code == 409


def test_measure_clarity_measures_a_finished_run_and_every_reader_merges_it(world):
    rid = world.info["runs"]["finished"]["id"]
    folder = Path(world.info["runs"]["finished"]["folder"])
    assert not (folder / "clarity.jsonl").exists()
    plain = get(world, f"/runs/{rid}/status").json()["status"]["probes"]
    assert all(p.get("face_clarity") is None for p in plain)
    before = {n: (folder / n).read_bytes() for n in ("status.json",) if (folder / n).exists()}
    r = post(world, f"/runs/{rid}/clarity")
    assert r.status_code == 200 and r.json()["ok"] is True
    assert r.json()["pictures_measured"] > 0 and r.json()["steps_measured"] > 0 and r.json()["pictures_missing"] == 0
    assert (folder / "clarity.jsonl").is_file()
    assert {n: (folder / n).read_bytes() for n in before} == before  # the run's own files are not touched
    ans = get(world, f"/runs/{rid}/status").json()
    probes = ans["status"]["probes"]
    assert all(p["face_clarity"] is not None and p["body_clarity"] is not None for p in probes)
    assert ans["record"]["probes"]["face_clarity"] and ans["record"]["probes"]["body_clarity"]
    pics = get(world, f"/runs/{rid}/pictures").json()
    imgs = [i for p in pics["probes"] for i in p["images"] if i.get("kind") in ("face", "body")]
    assert imgs and all(isinstance(i.get("clarity"), float) and i["clarity_area"] > 0 for i in imgs)
    other = world.info["runs"]["finished_b"]["id"]
    assert post(world, f"/runs/{other}/clarity").status_code == 200
    scale = get(world, f"/compare/scale?runs={rid},{other}").json()
    assert set(scale["clarity"]["runs"]) == {rid, other}
    one = scale["clarity"]["runs"][rid]
    assert one["face_clarity"] and one["body_clarity"] and one["clarity_area"]["face"]
    assert set(scale["clarity"]["soft"]) == {"face", "body"} and set(scale["clarity"]["mixed"]) == {"face", "body"}


def test_measure_clarity_refuses_what_it_cannot_measure(world):
    gone = world.info["runs"]["gone"]["id"]
    assert post(world, f"/runs/{gone}/clarity").status_code == 409
    assert post(world, "/runs/history:nope/clarity").status_code == 404
    race = world.info["runs"]["race"]
    sub = f"{race['id']}~{race['names'][0]}" if race.get("names") else None
    if sub:
        assert post(world, f"/runs/{sub}/clarity").status_code == 409  # a configuration is not a run of its own
    rid = go_live(world)
    r = post(world, f"/runs/{rid}/clarity")
    assert r.status_code == 409 and r.json()["error"] == "state"
    assert not (Path(world.info["runs"]["stopped"]["folder"]) / "clarity.jsonl").exists()


class FakeProc:
    pid = 4242

    def poll(self):
        return None


def go_live(world, name="stopped"):
    """The job this WebUI looks after is a running process in that demo run's folder."""
    world.hooks.job.proc = FakeProc()
    world.hooks.job.job_dir = Path(world.info["runs"][name]["folder"])
    return world.info["runs"][name]["id"]


def test_a_live_run_that_has_a_record_is_listed_running_once(world):
    rid = go_live(world)
    listed = get(world, "/runs").json()["runs"]
    mine = [r for r in listed if r["id"] == rid or r["job"] == "stopped-run"]
    assert len(mine) == 1 and mine[0]["id"] == rid
    assert mine[0]["state"] == "running" and mine[0]["interrupted"] is False
    assert get(world, f"/runs/{rid}/status").json()["state"] == "running"


def test_save_now_and_sample_now_ask_the_trainer_only_for_what_it_takes(world):
    from rulztrainer import livereq

    rid = go_live(world)
    folder = Path(world.info["runs"]["stopped"]["folder"])
    world.hooks.request_now = livereq.ask  # (webui's hook)
    raw = json.loads((folder / "status.json").read_text(encoding="utf-8"))

    def says(**kw):
        (folder / "status.json").write_text(json.dumps({**raw, **kw}), encoding="utf-8")

    says()  # an older trainer, or one that is still loading: it would not look
    r = post(world, f"/runs/{rid}/save-now")
    assert r.status_code == 409 and r.json()["message"] == f"Save now: {livereq.NOT_NOW}"
    says(requests={"save": "", "sample": livereq.NO_PROMPTS})
    assert get(world, f"/runs/{rid}/status").json()["status"]["requests"] == {"save": "", "sample": livereq.NO_PROMPTS}
    r = post(world, f"/runs/{rid}/sample-now")
    assert r.status_code == 409 and r.json()["message"] == f"Sample now: {livereq.NO_PROMPTS}"
    assert not list(folder.glob("*_NOW"))
    r = post(world, f"/runs/{rid}/save-now")
    assert r.status_code == 200 and r.json() == {"ok": True, "message": livereq.ASKED["save"]}
    assert [p.name for p in folder.glob("*_NOW")] == ["SAVE_NOW"]
    says(requests={"save": "", "sample": ""})
    assert post(world, f"/runs/{rid}/sample-now").json()["message"] == livereq.ASKED["sample"]
    (folder / "SAMPLE_NOW").unlink()
    (folder / "STOP").touch()
    r = post(world, f"/runs/{rid}/sample-now")
    assert r.status_code == 409 and livereq.STOPPING in r.json()["message"] and not (folder / "SAMPLE_NOW").exists()


def test_stop_kill_and_race_actions_hold_the_job_start_lock(world):
    import threading

    rid = go_live(world)
    lock = world.hooks.job.start_lock
    seen = []

    def held_by_us() -> bool:
        got = []
        t = threading.Thread(target=lambda: got.append(lock.acquire(blocking=False)))
        t.start()
        t.join()
        if got[0]:
            lock.release()
        return not got[0]  # another thread could not take it: this thread holds it

    def hook(what):
        def run(*a):
            seen.append((what, held_by_us()))
            return "ok"
        return run

    world.hooks.stop_training = hook("stop")
    world.hooks.kill_training = hook("kill")
    world.hooks.request_race_drop = hook("drop")
    world.hooks.request_race_pick = hook("pick")
    world.hooks.request_now = hook("now")
    assert post(world, f"/runs/{rid}/stop").status_code == 200
    assert post(world, f"/runs/{rid}/kill").status_code == 200
    # a race in the live run's status
    folder = Path(world.info["runs"]["stopped"]["folder"])
    raw = json.loads((folder / "status.json").read_text(encoding="utf-8"))
    raw["race"] = demo_runs.race_block(["a", "b"], round_=1, awaiting="a", follow=True)
    (folder / "status.json").write_text(json.dumps(raw), encoding="utf-8")
    assert post(world, f"/runs/{rid}/race/pick", {"name": "a"}).status_code == 200
    raw["race"], raw["requests"] = demo_runs.race_block(["a", "b"], round_=1), {"save": "", "sample": ""}
    (folder / "status.json").write_text(json.dumps(raw), encoding="utf-8")
    assert post(world, f"/runs/{rid}/race/drop", {"name": "b"}).status_code == 200
    assert post(world, f"/runs/{rid}/save-now").status_code == 200
    assert seen == [("stop", True), ("kill", True), ("pick", True), ("drop", True), ("now", True)]
    assert world.hooks.job.start_lock.acquire(blocking=False)  # (and released afterwards)
    world.hooks.job.start_lock.release()


# ---------------------------------------------------------------- the queue


def queue_ids(world) -> list[str]:
    return [e["id"] for e in world.hooks.queue().snapshot()["waiting"]]


def test_queue_pause_move_remove_clear(world):
    a, b = world.info["queue"]
    assert post(world, "/queue/pause", {"paused": False}).json() == {"ok": True, "paused": False}
    assert post(world, "/queue/pause", {"paused": "no"}).status_code == 400
    assert post(world, f"/queue/{b}/move", {"to": 0}).status_code == 200
    assert queue_ids(world) == [b, a]
    assert post(world, f"/queue/{a}/move", {"to": -1}).status_code == 400
    assert post(world, "/queue/nope/move", {"to": 0}).status_code == 404
    assert post(world, f"/queue/{a}", method="DELETE").status_code == 200
    assert post(world, f"/queue/{a}", method="DELETE").status_code == 404
    assert post(world, "/queue/clear").status_code == 200 and queue_ids(world) == []


def test_a_paused_queue_carries_why_its_run_could_not_start(world):
    queue = world.hooks.queue()
    a, b = world.info["queue"]
    queue.set_paused(False)
    queue.advance(False, lambda config: (False, "Not started: turbo_lora: x (a krea2 file)"))
    rows = {e["entry"]: e["error"] for e in get(world, "/runs").json()["queue"]["waiting"]}
    assert rows == {a: "Not started: turbo_lora: x (a krea2 file)", b: None}


def test_move_to_puts_an_entry_at_a_position(world):
    q = world.hooks.queue()
    third = q.add({"job_name": "queued-three"}, "third")
    a, b = world.info["queue"]
    assert q.move_to(third["id"], 0) is True
    assert queue_ids(world) == [third["id"], a, b]
    assert q.move_to(third["id"], 99) is True and queue_ids(world)[-1] == third["id"]
    assert q.move_to("nope", 0) is False


# ---------------------------------------------------------------- settings


def test_settings_overview_has_no_address(world):
    s = get(world, "/settings").json()
    assert s["local"] is True and "history" in s and s["notify"] == {"configured": False, "channels": 0}
    assert s["native_dialog"] is False


def test_notify_roundtrip_masks_the_address_and_keeps_it_on_an_empty_save(world):
    url = "https://ntfy.example/very-secret-topic"
    r = post(world, "/settings/notify", {"channels": [{"id": "c1", "kind": "ntfy", "url": url, "enabled": True}]},
             method="PUT")
    assert r.status_code == 200
    ch = r.json()["channels"][0]
    assert ch["has_url"] and "very-secret-topic" not in json.dumps(r.json())
    again = post(world, "/settings/notify", {"channels": [{"id": "c1", "kind": "ntfy", "url": ""}]}, method="PUT")
    assert again.json()["channels"][0]["has_url"] is True  # (the saved address stayed)
    assert "very-secret-topic" not in get(world, "/settings/notify").text
    assert post(world, "/settings/notify", {"channels": [{"kind": "ntfy", "url": "ftp://x"}]},
                method="PUT").status_code == 400
    assert post(world, "/settings/notify", {"nope": 1}, method="PUT").status_code == 400


def test_notify_pictures_and_link_are_off_until_ticked_and_the_old_key_is_ignored(world):
    ch = {"id": "p1", "kind": "ntfy", "url": "https://ntfy.example/t", "pictures": True}  # the box that did nothing
    got = post(world, "/settings/notify", {"channels": [ch]}, method="PUT").json()["channels"][0]
    assert got["send_pictures"] is False and got["link"] is False and "pictures" not in got
    on = post(world, "/settings/notify", {"channels": [{**ch, "url": "", "send_pictures": True, "link": True}]},
              method="PUT").json()["channels"][0]
    assert on["send_pictures"] is True and on["link"] is True
    assert get(world, "/settings/notify").json()["channels"][0]["send_pictures"] is True


def test_after_queue_and_pick_folder(world):
    from rulztrainer import power

    assert post(world, "/settings/after", {"action": "nonsense"}, method="PUT").status_code == 400
    assert post(world, "/settings/after", {"action": power.ACTIONS[0]}, method="PUT").status_code == 200
    assert post(world, "/settings/after/cancel").status_code == 200
    assert post(world, "/settings/pick-folder", {}).status_code == 503  # no desktop in the demo


def test_this_pc_settings(world, monkeypatch):
    from rulztrainer import awake

    monkeypatch.setattr(awake, "supported", lambda platform=None: True)
    default = {"keep_awake": True, "gpu_busy_warn_gb": 2.5, "windows": True, "auto_test": False,
               "auto_test_last": {"note": "", "state": ""}}
    assert get(world, "/settings").json()["pc"] == default  # on by default
    r = post(world, "/settings/pc", {"keep_awake": False}, method="PUT")
    assert r.status_code == 200 and r.json() == {"ok": True, **default, "keep_awake": False}
    assert get(world, "/settings").json()["pc"]["keep_awake"] is False
    assert awake.load(world.hooks.settings_file) == {"keep_awake": False}
    for bad in ({}, {"keep_awake": "yes"}, {"keep_awake": 1}, []):
        assert post(world, "/settings/pc", bad, method="PUT").status_code == 400, bad
    assert get(world, "/settings").json()["pc"]["keep_awake"] is False  # nothing was saved
    assert world.client.put("/api/v1/settings/pc", json={"keep_awake": True}).status_code == 401  # no page token
    world.hooks.instance = lambda: {"id": 7}  # a rental has no such switch
    assert post(world, "/settings/pc", {"keep_awake": True}, method="PUT").status_code == 409
    assert get(world, "/settings").json()["pc"]["windows"] is False


def test_the_gpu_warning_threshold_setting(world, monkeypatch):
    from rulztrainer import awake, gpubusy

    monkeypatch.setattr(awake, "supported", lambda platform=None: True)
    path = world.hooks.settings_file
    r = post(world, "/settings/pc", {"gpu_busy_warn_gb": 4}, method="PUT")
    assert r.status_code == 200 and r.json()["gpu_busy_warn_gb"] == 4.0 and r.json()["keep_awake"] is True
    r = post(world, "/settings/pc", {"keep_awake": False, "gpu_busy_warn_gb": 0}, method="PUT")  # both at once
    assert r.status_code == 200 and (r.json()["keep_awake"], r.json()["gpu_busy_warn_gb"]) == (False, 0.0)
    for bad in (-1, 64.5, "3", True, None):
        body = {"keep_awake": True, "gpu_busy_warn_gb": bad}
        assert post(world, "/settings/pc", body, method="PUT").status_code == 400, bad
    assert (gpubusy.load(path), awake.load(path)["keep_awake"]) == (0.0, False)  # nothing was saved
    world.hooks.instance = lambda: {"id": 7}  # on a rental the warning works, keeping awake does not
    assert post(world, "/settings/pc", {"gpu_busy_warn_gb": 64}, method="PUT").status_code == 200
    assert post(world, "/settings/pc", {"keep_awake": True, "gpu_busy_warn_gb": 1}, method="PUT").status_code == 409
    assert gpubusy.load(path) == 64.0


def test_the_automatic_test_switch(world):
    from rulztrainer import autotest

    path = world.hooks.settings_file
    r = post(world, "/settings/pc", {"auto_test": True}, method="PUT")
    assert r.status_code == 200 and r.json()["auto_test"] is True and autotest.load(path) is True
    for bad in ("yes", 1, None):
        assert post(world, "/settings/pc", {"auto_test": bad}, method="PUT").status_code == 400, bad
    world.hooks.auto_test = lambda: {"note": "Testing the LoRAs of a now.", "state": "testing"}
    assert get(world, "/settings").json()["pc"]["auto_test_last"]["state"] == "testing"
    world.hooks.instance = lambda: {"id": 7}  # not on a rental yet
    assert post(world, "/settings/pc", {"auto_test": False}, method="PUT").status_code == 409
    assert get(world, "/settings").json()["pc"]["auto_test"] is None and autotest.load(path) is True


def test_the_queue_says_that_it_waits_for_an_automatic_test(world):
    note = {"note": "Waiting for the automatic LoRA test of a to start.", "state": "waiting"}
    world.hooks.auto_test = lambda: note
    snap = {"paused": False, "waiting": [{"id": "q1", "job": "b", "config": {"steps": 5}}], "recent": []}
    world.hooks.queue = lambda: SimpleNamespace(snapshot=lambda: snap)
    assert get(world, "/runs").json()["queue"]["hold"] == note["note"]
    snap["paused"] = True  # (paused by the user: that is what it waits for)
    assert get(world, "/runs").json()["queue"]["hold"] == ""
    snap["paused"], note["state"] = False, "done"
    assert get(world, "/runs").json()["queue"]["hold"] == ""


def test_the_keep_awake_box_is_for_windows_only(world, monkeypatch):
    from rulztrainer import awake

    monkeypatch.setattr(awake, "supported", lambda platform=None: False)
    assert get(world, "/settings").json()["pc"]["windows"] is False


def test_comfyui_folder_settings(world, tmp_path):
    first = get(world, "/settings/comfyui").json()
    assert first == {"folder": "", "subfolders": first["subfolders"], "card": True, "available": True}
    folder = tmp_path / "comfy-loras"
    folder.mkdir()
    r = post(world, "/settings/comfyui", {"folder": str(folder), "subfolders": True}, method="PUT")
    assert r.status_code == 200 and r.json() == {"ok": True, "message": "ComfyUI LoRA folder saved"}
    assert get(world, "/settings/comfyui").json() == {"folder": str(folder), "subfolders": True, "card": True,
                                                      "available": True}
    # not a folder: 400 and nothing saved
    bad = post(world, "/settings/comfyui", {"folder": str(tmp_path / "nope"), "subfolders": False}, method="PUT")
    assert bad.status_code == 400 and bad.json()["error"] == "bad_request" and "Nothing was saved" in bad.json()["message"]
    assert get(world, "/settings/comfyui").json()["folder"] == str(folder)
    assert post(world, "/settings/comfyui", {"folder": 3, "subfolders": True}, method="PUT").status_code == 400
    # an empty folder clears it
    assert post(world, "/settings/comfyui", {"folder": "", "subfolders": False}, method="PUT").status_code == 200
    assert get(world, "/settings/comfyui").json()["folder"] == ""
    # detect
    world.hooks.comfy_detect = lambda: [str(folder)]
    assert post(world, "/settings/comfyui/detect").json() == {"found": [str(folder)]}
    world.hooks.comfy_detect = lambda: (_ for _ in ()).throw(OSError("no wsl"))
    assert post(world, "/settings/comfyui/detect").json() == {"found": []}


def test_comfyui_folder_writes_need_the_token_and_are_refused_on_an_instance(world):
    for method, path in (("PUT", "/settings/comfyui"), ("POST", "/settings/comfyui/detect")):
        assert world.client.request(method, "/api/v1" + path, json={}).status_code == 401
    world.hooks.instance = lambda: {"id": 7}
    assert get(world, "/settings/comfyui").status_code == 409
    assert post(world, "/settings/comfyui", {"folder": "", "subfolders": False}, method="PUT").status_code == 409
    assert post(world, "/settings/comfyui/detect").status_code == 409
    assert get(world, "/settings/comfyui").json()["error"] == "state"


def test_history_folder_plan_does_not_change_anything(world):
    target = world.root.parent / "elsewhere-history"
    r = post(world, "/settings/history", {"folder": str(target)}, method="PUT")
    assert r.status_code == 200 and "plan" in r.json()
    assert not target.exists() or not any(target.iterdir())
    assert post(world, "/settings/history", {"folder": ""}, method="PUT").status_code == 400
    assert post(world, "/settings/history", {"folder": str(target), "mode": "x"}, method="PUT").status_code == 400


def test_autostop_is_for_an_instance_only(world):
    assert post(world, "/settings/autostop", {"armed": True}, method="PUT").status_code == 409
    assert post(world, "/settings/autostop/stop-now").status_code == 409
    assert post(world, "/settings/autostop", {"armed": "x"}, method="PUT").status_code == 400


LOCAL_ROUTES = [("GET", "/settings/notify"), ("PUT", "/settings/notify"), ("POST", "/settings/notify/test"),
                ("PUT", "/settings/after"), ("POST", "/settings/after/cancel"), ("PUT", "/settings/pc"),
                ("POST", "/settings/pick-folder")]


def test_the_local_only_routes_are_registered_and_refuse_a_proxied_request(world):
    for method, path in LOCAL_ROUTES:
        assert (method, "/api/v1" + path) in security.LOCAL_ONLY_ROUTES
        r = world.client.request(method, "/api/v1" + path, json={},
                                 headers={"x-forwarded-for": "100.64.0.9", **world.token})
        assert r.status_code == 403 and r.json()["error"] == "local_only", (method, path)
    r = get(world, "/settings", headers={"x-forwarded-for": "100.64.0.9"})
    assert r.status_code == 200 and r.json()["local"] is False and r.json()["after"] is None


def test_a_proxied_run_list_has_no_after_queue_command(world):
    q = get(world, "/runs", headers={"x-forwarded-for": "100.64.0.9"}).json()["queue"]
    assert q["after"] is None


# ---------------------------------------------------------------- the status diff


def test_slide_of_finds_a_list_that_moved_on():
    old = list(range(10))
    assert runview.slide_of(old, list(range(3, 13))) == (3, [10, 11, 12])
    assert runview.slide_of(old, old + [10]) == (0, [10])
    assert runview.slide_of(old, [99, 98]) is None
    assert runview.slide_of([], [1]) is None


def test_diff_and_apply_roundtrip():
    old = {"step": 5, "losses": list(range(2000)), "gone": 1, "same": {"a": 1}, "samples": ["a", "b"]}
    new = {"step": 6, "losses": list(range(1, 2001)), "same": {"a": 1}, "samples": ["c", "a", "b"],
           "added": [1]}
    d = runview.diff_status(old, new)
    assert d["drop"] == ["gone"] and d["set"]["step"] == 6 and d["set"]["added"] == [1]
    assert d["slide"]["losses"] == {"drop": 1, "append": [2000]}
    assert "same" not in d["set"]
    assert runview.apply_diff(old, d) == new
    assert len(json.dumps(d)) < 400  # the point: a tick is small


def test_a_tick_of_the_big_run_is_small(world):
    folder = Path(world.info["runs"]["big"]["folder"])
    raw = json.loads((folder / "status.json").read_text(encoding="utf-8"))
    old = runview.clean_status(raw, folder)
    raw["step"] += 1
    raw["losses"] = raw["losses"][1:] + [0.1234]
    raw["step_times"] = raw["step_times"][1:] + [1.2]
    raw["grad_norms"] = raw["grad_norms"][1:] + [0.3]
    new = runview.clean_status(raw, folder)
    d = runview.diff_status(old, new)
    assert set(d["slide"]) == {"losses", "step_times", "grad_norms"} and len(json.dumps(d)) < 600
    assert runview.apply_diff(old, d) == new


def test_the_watch_tables_keep_their_image_names(tmp_path):
    """losswatch/regionwatch rows carry `image` as a bare file name (Path(key).name) beside the full `path`: the name
    stays, the dataset path outside the run's folder goes, and a name that could point somewhere is still refused."""
    folder = tmp_path / "run"
    (folder / "samples").mkdir(parents=True)
    (folder / "samples" / "step000010_0.png").write_bytes(b"x")
    outside = (tmp_path / "dataset" / "img_001.png").as_posix()
    raw = {"loss_watch": {"rows": [{"image": "img_001.png", "path": outside, "verdict": "stuck"},
                                   {"image": "..", "path": outside}, {"image": "NUL.png", "path": outside}]},
           "region_watch": {"rows": [{"image": "img_001.png", "path": outside, "background": 1.1}]},
           "face_scores": [{"image": (folder / "samples" / "step000010_0.png").as_posix(), "face": 0.9}]}
    out = runview.clean_status(raw, folder)
    rows = out["loss_watch"]["rows"]
    assert rows[0]["image"] == "img_001.png" and rows[0]["path"] is None
    assert rows[1]["image"] is None and rows[2]["image"] is None
    assert out["region_watch"]["rows"][0]["image"] == "img_001.png"
    assert out["face_scores"][0]["image"] == "samples/step000010_0.png"


# ---------------------------------------------------------------- live topics


def next_event(ws, topic=None, limit=300) -> dict:
    for _ in range(limit):
        msg = ws.receive_json()
        if msg["type"] == "event" and (topic is None or msg["topic"] == topic):
            return msg
    raise AssertionError(f"no {topic} event")


def collect(ws, wanted: set, limit=400) -> dict:
    """The next event of each wanted topic (they may arrive in any order)."""
    got = {}
    for _ in range(limit):
        msg = ws.receive_json()
        if msg["type"] == "event" and msg["topic"] in wanted:
            got[msg["topic"]] = msg["data"]
            if set(got) == wanted:
                return got
    raise AssertionError(f"only {sorted(got)} of {sorted(wanted)}")


def hello(world, ws):
    ws.send_json({"type": "hello", "token": world.ui.tokens.issue()})
    assert ws.receive_json()["type"] == "hello"


def test_live_runs_queue_and_gpus_topics(world):
    with world.client.websocket_connect(URL, headers=ORIGIN) as ws:
        hello(world, ws)
        ws.send_json({"type": "subscribe", "topics": ["runs", "queue", "gpus"]})
        seen = {}
        for _ in range(60):
            m = ws.receive_json()
            if m["type"] == "event":
                seen[m["topic"]] = m["data"]
            if len(seen) == 3:
                break
        assert set(seen) == {"runs", "queue", "gpus"}
        assert seen["runs"]["rev"] == get(world, "/runs").json()["rev"]
        assert "bucket_download" in seen["gpus"] and "gpus" in seen["gpus"] and "ram" in seen["gpus"]
        assert "waiting" in seen["queue"]


def test_the_queue_topic_hides_the_after_queue_command_from_a_proxied_socket(world):
    from rulztrainer import power

    world.hooks.after_queue().configure(power.ACTIONS[-1], "secret-command --now")
    for headers, expect_block in ((ORIGIN, True), ({**ORIGIN, "x-forwarded-for": "100.64.0.9"}, False)):
        with world.client.websocket_connect(URL, headers=headers) as ws:
            hello(world, ws)
            ws.send_json({"type": "subscribe", "topics": ["queue"]})
            data = collect(ws, {"queue"})["queue"]
            assert (data["after"] is not None) == expect_block
            if expect_block:
                assert data["after"]["command"] == "secret-command --now"
            else:
                assert "secret-command" not in json.dumps(data)


def test_live_run_status_is_full_then_diffs_and_the_log_appends(world):
    folder = Path(world.info["runs"]["stopped"]["folder"])
    rid = world.info["runs"]["stopped"]["id"]
    with world.client.websocket_connect(URL, headers=ORIGIN) as ws:
        hello(world, ws)
        ws.send_json({"type": "subscribe", "topics": ["run.status", "run.log"], "run": rid})
        got = collect(ws, {"run.status", "run.log"})
        first, log0 = got["run.status"], got["run.log"]
        assert first["id"] == rid and "full" in first and first["full"]["status"]["step"] == 200
        assert log0["reset"] is True and log0["lines"]
        raw = json.loads((folder / "status.json").read_text(encoding="utf-8"))
        raw["step"] = 201
        raw["losses"] = raw["losses"][1:] + [0.5] if len(raw["losses"]) >= 2000 else raw["losses"] + [0.5]
        with atomic.writing(folder / "status.json") as tmp:  # in one move, as the trainer does: the live reader polls
            tmp.write_text(json.dumps(raw), encoding="utf-8")
        with open(folder / "train.log", "a", encoding="utf-8") as f:
            f.write("[stopped-run] one more line\n")
        got = collect(ws, {"run.status", "run.log"})
        diff, app = got["run.status"], got["run.log"]
        assert diff["id"] == rid and "diff" in diff and diff["diff"]["set"]["step"] == 201
        assert app["append"] == ["[stopped-run] one more line"]


def test_the_per_run_cache_keeps_at_most_eight_runs(world):
    cache = world.ui.cache
    ids = [f"history:r{i}" for i in range(12)]
    for rid in ids:
        cache.get("run.status", rid)
    assert len(cache.run_ids()) <= live.RUN_CACHE_KEEP == 8


def test_a_run_topic_without_a_run_id_is_ignored(world):
    with world.client.websocket_connect(URL, headers=ORIGIN) as ws:
        hello(world, ws)
        ws.send_json({"type": "subscribe", "topics": ["run.status", "queue"]})
        assert next_event(ws)["topic"] == "queue"


# ---------------------------------------------------------------- the pill and the demo


def test_the_state_answer_gives_the_canonical_id_of_the_live_job(world):
    job = world.hooks.job
    folder = Path(world.info["runs"]["finished"]["folder"])
    job.job_dir = folder
    body = get(world, "/state").json()
    assert body["run"]["id"] in (None, world.info["runs"]["finished"]["id"])
    assert body["run"]["state"] in ("finished", "idle")


def test_the_demo_has_every_kind_of_run(world):
    assert set(world.info["runs"]) >= {"finished", "failed", "stopped", "interrupted", "race", "local", "gone", "maps",
                                       "watch", "video", "vast", "big"}
    assert len(world.info["queue"]) == 2
    env = demo_runs.env_for(world.root)
    assert env["RULZ_TRAINER_HOME"].startswith(str(world.root))


def test_the_classic_header_has_the_try_the_new_ui_button():
    src = (ROOT / "webui.py").read_text(encoding="utf-8")
    assert 'ui.button("Back to the new UI", icon="open_in_new"' in src and 'ui.navigate.to("/app/")' in src  # release 3a: the start page
