"""Release 4e, server slice 2: the Compare tools on race configuration columns (`<race id>~<name>`): Blind compare and
votes, Test LoRAs, Average now / post-hoc EMA / the soup run, Score sample folders, the model card, experiments. On the
demo's race data (scripts/demo_runs.py, in a temporary folder; nothing of the user's is read or written, no GPU, no
network: the hub and the tester are the demo's fakes)."""
import json
import sys
import time
from pathlib import Path
from types import SimpleNamespace
from urllib.parse import quote

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "scripts" / "vast"))

import demo_runs  # noqa: E402

from rulztrainer import averaging  # noqa: E402
from rulztrainer import modelcard as MC  # noqa: E402
from rulztrainer import score_folders as SF  # noqa: E402
from rulztrainer import votes  # noqa: E402
from rulztrainer.app import api, security, subruns  # noqa: E402

BASE = "http://127.0.0.1:7870"
HERE = ("127.0.0.1", 50000)
JOB = "race-lowdrop"


@pytest.fixture
def world(tmp_path, monkeypatch):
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

    def call(method, path, body=None, ok=(200,), params=None):
        r = client.request(method, "/api/v1" + path, json=body, headers=token, params=params)
        assert r.status_code in ok, (method, path, r.status_code, r.text[:400])
        return r

    w = SimpleNamespace(root=root, info=info, hooks=hooks, ui=ui, client=client, token=token, call=call, tmp=tmp_path)
    w.race = info["races"]["lowdrop"]["id"]
    w.folder = Path(ui.resolver.resolve(w.race).disk_folder())
    return w


def cfg(w, name) -> str:
    return f"{w.race}~{name}"


def enc(rid: str) -> str:
    return quote(rid, safe="")


def relay(w, name) -> str:
    return f"{w.info['races']['relay']['id']}~{name}"


def wait_job(w, jid, seconds=60):
    end = time.time() + seconds
    while time.time() < end:
        job = w.call("GET", f"/compare/average/jobs/{jid}").json()["job"]
        if job["state"] != "running":
            return job
        time.sleep(0.02)
    raise AssertionError("the averaging job did not end")


def f(name: str) -> str:
    return f"{JOB}_{name}.safetensors" if name else f"{JOB}.safetensors"


# ---------------------------------------------------------------- helpers and names


def test_derived_outputs_belong_to_their_configuration():
    names = ["lr_low", "lr_mid", "lr_high"]
    own = lambda n: subruns.adapter_owner(n, JOB, names)  # noqa: E731
    assert own(f"{JOB}_lr_mid_soup_plain.safetensors") == "lr_mid"
    assert own(f"{JOB}_lr_mid_soup_plain-2.safetensors") == "lr_mid"
    assert own(f"{JOB}_lr_low_posthoc_ema_sr0.1.safetensors") == "lr_low"
    assert own(f"{JOB}_lr_low_posthoc_ema_b0.5-0.9.safetensors") == "lr_low"
    assert own(f"{JOB}_soup_plain.safetensors") is None  # (the race's own soup: nobody's)
    assert own(f"{JOB}_posthoc_ema_sr0.1.safetensors") is None
    assert own(f"{JOB}_lr_mid_000100.safetensors") == "lr_mid"  # (slice 1 unchanged)
    assert own(f"{JOB}_000300.safetensors") == ""


@pytest.mark.parametrize("name,ok", [("lr_mid", True), ("a+b.c", True), ("images", True), ("README.md", True),
                                     ("card.json", True), ("x.safetensors", True), ("..", False), ("CON", False)])
def test_card_folder_names(name, ok):
    # (fix s2-1: the configurations' cards are under card/_configs/, so the race card's own entry names are fine)
    assert (subruns.card_name_problem(name) is None) is ok


def test_vote_keys_and_racer_arguments_round_trip_odd_names():
    assert subruns.vote_parent("race-1~a+b.c") == ("race-1", "a+b.c")
    assert subruns.vote_parent("race-1~..") is None and subruns.vote_parent("race-1") is None
    racer = {"racer": "a+b.c", "names": ["a+b.c", "a"], "after": True}
    name, back = SF.parse_racer(SF.racer_arg("Race: a+b.c", racer))
    assert name == "Race: a+b.c" and back == racer
    for bad in ("x=a|a|2", "x=..|..|0", "x=b|a|0", "x=a|a"):
        with pytest.raises(ValueError):
            SF.parse_racer(bad)


def test_the_scorers_picture_rule_matches_subruns():
    names = ["a", "a_b", "winner", "000300", "face"]
    files = ["a_step000100_face_1.png", "a_b_step000100_face_1.png", "winner_step000100_0.png", "000300_step000100_0.png",
             "step000300_face_1.png", "other_step000100_face_1.png", "round1_00.png", "face_step000100_body_2.png",
             "a_step00010_face.png"]
    for n in files:
        assert SF.racer_of(n, names) == subruns.image_owner(n, names), n


def test_the_scorer_takes_one_configurations_pictures(tmp_path):
    for n in ("face_hi_step000100_body_1.png", "face_hi_step000200_body_1.png", "lo_step000100_face_1.png",
              "step000300_face_1.png", "step000400_body_1.png"):
        demo_runs.picture(tmp_path / n, 1)
    names = ["face_hi", "lo"]
    got = SF.collect("x", tmp_path, racer={"racer": "face_hi", "names": names, "after": False})
    # (the prefix is taken off before the kind and the step: face_hi's pictures are body pictures of steps 100, 200)
    assert [(Path(p.path).name, p.kind, p.step) for p in got] == [
        ("face_hi_step000100_body_1.png", "body", 100), ("face_hi_step000200_body_1.png", "body", 200)]
    got = SF.collect("x", tmp_path, racer={"racer": "lo", "names": names, "after": True})
    assert [(p.kind, p.step) for p in got] == [("face", 100), ("face", 300), ("body", 400)]
    assert len(SF.collect("x", tmp_path)) == 5


# ---------------------------------------------------------------- Average now, post-hoc EMA


def avg_rows(w, *ids):
    out = w.call("GET", "/compare/average/options", params={"runs": ",".join(ids)}).json()
    return {r["id"]: r for r in out["runs"]}


def test_average_options_per_configuration(world):
    rows = avg_rows(world, cfg(world, "lr_mid"), cfg(world, "lr_low"), cfg(world, "lr_high"))
    mid, lowr, high = rows[cfg(world, "lr_mid")], rows[cfg(world, "lr_low")], rows[cfg(world, "lr_high")]
    assert {x["name"] for x in mid["files"]} == {f("lr_mid_000100"), f("lr_mid_000200"), f("lr_mid_dropped")}
    assert [k.rpartition("::")[2] for k in mid["checkpoints"]] == [f("lr_mid_000100"), f("lr_mid_000200")]
    assert {x["kind"] for x in mid["files"] if x["name"] != f("lr_mid_dropped")} == {"step"}
    # the joined winner also has the run's after-race files; nobody else has them
    assert {f("000300"), f(""), f("best")} <= {x["name"] for x in lowr["files"]}
    assert [k.rpartition("::")[2] for k in lowr["checkpoints"]] == [f("lr_low_000100"), f("lr_low_000200"),
                                                                  f("000300")]
    # a configuration dropped after round 1: its _dropped file is offered, one step save is too few for EMA
    assert {x["name"] for x in high["files"]} == {f("lr_high_000100"), f("lr_high_dropped")}
    assert all(x["url"].startswith(f"/api/v1/runs/{enc(cfg(world, 'lr_high'))}/") or
               x["url"].startswith(f"/api/v1/runs/{quote(cfg(world, 'lr_high'), safe=':')}/") for x in high["files"])


def test_bad_configuration_names_are_refused(world):
    for name in ("..", "CON", "nul.txt", "nope"):
        row = avg_rows(world, f"{world.race}~{name}")[f"{world.race}~{name}"]
        assert not row["ok"] and not row["files"]
        world.call("GET", f"/runs/{enc(world.race + '~' + name)}/card", ok=(404,))
        world.call("POST", f"/runs/{enc(world.race + '~' + name)}/ema", {"confirm": True}, ok=(404,))


def test_a_soup_takes_only_the_configurations_own_files(world):
    mid = cfg(world, "lr_mid")
    body = {"files": [f"{mid}::{f('lr_mid_000100')}", f"{mid}::{f('lr_low_000100')}"], "rank": 0, "confirm": True}
    assert world.call("POST", "/compare/soup", body, ok=(404,)).json()["error"] == "file"
    body["files"][1] = f"{mid}::{f('000300')}"  # (the joined winner's file: not lr_mid's)
    world.call("POST", "/compare/soup", body, ok=(404,))
    body["files"][1] = f"{mid}::{f('lr_mid_dropped')}"
    job = wait_job(world, world.call("POST", "/compare/soup", body, ok=(202,)).json()["job"]["id"])
    assert job["state"] == "done", job
    out = job["result"]["file"]
    assert out == f("lr_mid_soup_plain")
    assert (world.folder / out).is_file()  # (in the race's folder)
    assert job["result"]["url"].startswith(f"/api/v1/runs/{quote(mid, safe=':')}/files/")
    assert world.client.get(job["result"]["url"], headers=world.token).status_code == 200
    meta = json.loads(averaging.read_header(world.folder / out).get("__metadata__", {}).get("rulztrainer_soup_inputs", "[]"))
    assert [m["run"] for m in meta] == [mid, mid]
    rows = avg_rows(world, mid, cfg(world, "lr_low"))
    assert out in {x["name"] for x in rows[mid]["files"]}
    assert out not in {x["name"] for x in rows[cfg(world, "lr_low")]["files"]}
    assert out not in [k.rpartition("::")[2] for k in rows[mid]["checkpoints"]]


def test_post_hoc_ema_of_one_configuration(world):
    mid, lowk = cfg(world, "lr_mid"), cfg(world, "lr_low")
    url = f"/runs/{enc(mid)}/ema"
    # a file of another configuration: refused at the key (not its file) and at the run (not its step save)
    world.call("POST", url, {"files": [f"{mid}::{f('lr_mid_000100')}", f"{mid}::{f('lr_low_000100')}"],
                             "confirm": True}, ok=(404,))
    world.call("POST", url, {"files": [f"{mid}::{f('lr_mid_000100')}", f"{lowk}::{f('lr_low_000100')}"],
                             "confirm": True}, ok=(409,))
    world.call("POST", url, {"files": [f"{mid}::{f('lr_mid_000100')}", f"{mid}::{f('lr_mid_dropped')}"],
                             "confirm": True}, ok=(409,))
    world.call("POST", f"/runs/{enc(cfg(world, 'lr_high'))}/ema", {"confirm": True}, ok=(409,))  # (one save)
    before = {p.name: p.stat().st_mtime_ns for p in world.folder.iterdir()}
    names = []
    for _ in range(2):
        job = wait_job(world, world.call("POST", url, {"confirm": True}, ok=(202,)).json()["job"]["id"])
        assert job["state"] == "done", job
        assert job["result"]["report"]["steps"] == [100, 200]
        names.append(job["result"]["file"])
    assert names[0].startswith(f"{JOB}_lr_mid_posthoc_ema_") and names[1] == names[0].replace(".safetensors",
                                                                                              "-2.safetensors")
    assert all(world.folder.joinpath(n).stat().st_mtime_ns == t for n, t in before.items())  # (nothing replaced)
    # the joined winner averages its race saves and the run's step save after the race
    job = wait_job(world, world.call("POST", f"/runs/{enc(lowk)}/ema", {"confirm": True}, ok=(202,)).json()["job"]["id"])
    assert job["result"]["report"]["steps"] == [100, 200, 300] and job["result"]["file"].startswith(f"{JOB}_lr_low_")


def test_the_soup_run_takes_the_configurations_settings(world):
    seen = {}
    real = world.ui.hooks.soup_run_config

    def capture(rec, runs, files, rank, strengths, name):  # (the real webui.soup_run_config, its input and output kept)
        seen.update(rec=rec, files=files, name=name)
        seen["plan"] = real(rec, runs, files, rank, strengths, name)
        return seen["plan"]

    world.ui.hooks.soup_run_config = capture
    mid = cfg(world, "lr_mid")
    out = world.call("POST", "/compare/soup-run/check",
                     {"files": [f"{mid}::{f('lr_mid_000100')}", f"{mid}::{f('lr_mid_000200')}"]}).json()
    assert out["refusal"] is None, out
    assert out["source"]["job"] == f"{JOB}_lr_mid" and out["job"] == f"{JOB}_lr_mid-soup"
    rec = seen["rec"]
    assert rec["job"] == f"{JOB}_lr_mid" and rec["config_all"]["learning_rate"] == pytest.approx(2e-4)
    assert not rec["config_all"].get("race") and not rec["config_all"].get("race_configs")
    built = seen["plan"]["config"]
    assert built.job_name == f"{JOB}_lr_mid-soup" and not built.race and not built.race_configs
    assert built.learning_rate == pytest.approx(2e-4) and built.steps == 0
    assert Path(built.output_dir, built.job_name) != world.folder
    assert built.face_refs == [str(world.root / "refs" / "face_1.png")]
    assert sorted(Path(p).name for p in built.soup_files) == [f("lr_mid_000100"), f("lr_mid_000200")]
    # a relay race's configuration: refused with a reason, nothing built
    seen.clear()
    rel = relay(world, "a_fast")
    keys = [r["key"] for r in avg_rows(world, rel)[rel]["files"]]
    assert len(keys) == 2  # (race-relay_a_fast_000100, race-relay_a_fast_final)
    out = world.call("POST", "/compare/soup-run/check", {"files": keys}).json()
    assert out["refusal"] == subruns.RELAY_SOUP and not seen
    # ... also when the relay's file is not the first one
    out = world.call("POST", "/compare/soup-run/check", {"files": [f"{mid}::{f('lr_mid_000100')}", keys[0]]}).json()
    assert out["refusal"] == subruns.RELAY_SOUP and not seen


def test_a_configuration_of_a_running_race_is_refused(world, monkeypatch):
    mid = cfg(world, "lr_mid")
    keys = [r["key"] for r in avg_rows(world, mid)[mid]["files"]][:2]
    body = card_body(world, mid)
    parent = world.ui.resolver.resolve(world.race)
    monkeypatch.setattr(type(parent), "live", lambda self: True)  # (the race runs now: its configurations follow it)
    assert world.ui.resolver.resolve_any(mid).live()
    row = avg_rows(world, mid)[mid]
    assert row["live"] and not row["ok"]
    world.call("POST", "/compare/soup", {"files": keys, "confirm": True}, ok=(409,))
    world.call("POST", f"/runs/{enc(mid)}/ema", {"confirm": True}, ok=(409,))
    world.call("POST", f"/runs/{enc(mid)}/card", body, ok=(409,))
    assert not (world.folder / "card").exists()


# ---------------------------------------------------------------- Blind compare and votes


def test_blind_compare_two_configurations_votes_under_their_own_keys(world):
    lo, mid = cfg(world, "lr_low"), cfg(world, "lr_mid")
    opts = {r["id"]: r for r in world.call("GET", "/compare/blind/options", params={"runs": f"{lo},{mid}"}).json()["runs"]}
    assert opts[lo]["ok"] and opts[mid]["ok"], opts
    step = sorted(set(opts[lo]["steps"]) & set(opts[mid]["steps"]))[0]
    s = world.call("POST", "/compare/blind", {"x": {"run": lo, "step": step}, "y": {"run": mid, "step": step}}).json()
    world.call("POST", f"/compare/blind/{s['session']}/vote", {"pair": s["pair"]["id"], "choice": "x"})
    rid = world.race.split(":", 1)[1]
    text = (Path(world.ui.resolver.history_root()) / "_votes.json").read_text(encoding="utf-8")
    assert f"{rid}~lr_low" in text and f"{rid}~lr_mid" in text
    assert votes.probe_item(f"{rid}~lr_low", step)["run"] == f"{rid}~lr_low"
    got = world.call("GET", "/compare/votes", params={"runs": lo}).json()
    assert json.dumps(got).count("lowest drop: lr_low") >= 1
    # the race's own votes are not the configuration's
    race = world.call("GET", "/compare/votes", params={"runs": world.race}).json()
    assert "lowest drop: lr_low" not in json.dumps(race)
    # votes of a configuration key are never pruned as "no history record": all of them stay listed
    everything = world.call("GET", "/compare/votes").json()
    assert "lowest drop: lr_low" in json.dumps(everything) and "a removed run" not in json.dumps(everything)


def test_vote_rows_name_a_configuration_key():
    from rulztrainer.app.blind import vote_item_text

    names = {"race-1": "Race: one"}
    assert vote_item_text({"kind": "probe", "run": "race-1~a+b.c", "step": 100}, names) == "Race: one: a+b.c step 100"
    assert vote_item_text({"kind": "probe", "run": "gone~a", "step": 1}, names) == "a removed run step 1"


# ---------------------------------------------------------------- the model card


def card_body(w, rid, **kw):
    got = w.call("GET", f"/runs/{enc(rid)}/card").json()
    body = {**got["defaults"], "file": got["file"], "confirm": True}
    body.pop("images")
    body.pop("include_scores")
    body.update(title="Race LoRA", repo_file="race_lora.safetensors", trigger_word="racetok", license_id="apache-2.0",
                images=[got["pictures"][0]["key"]] if got["pictures"] else [])
    body.update(kw)
    return body


def test_a_configurations_card_is_its_own(world):
    mid = cfg(world, "lr_mid")
    got = world.call("GET", f"/runs/{enc(mid)}/card").json()
    assert {x["name"] for x in got["files"]} == {f("lr_mid_000100"), f("lr_mid_000200"), f("lr_mid_dropped")}
    assert got["pictures"] and all(p["key"].startswith("lr_mid_") for p in got["pictures"])
    world.call("GET", f"/runs/{enc(mid)}/card", params={"file": f("lr_low_000100")}, ok=(404,))
    world.call("POST", f"/runs/{enc(mid)}/card", card_body(world, mid, file=f("000300")), ok=(404,))
    # a picture of another configuration is never offered, nor taken
    lowc = world.call("GET", f"/runs/{enc(cfg(world, 'lr_low'))}/card", params={"file": f("lr_low_000100")}).json()
    assert lowc["pictures"] and all(p["key"].startswith(("lr_low_", "step")) for p in lowc["pictures"])
    world.call("POST", f"/runs/{enc(mid)}/card", card_body(world, mid, images=[lowc["pictures"][0]["key"]]), ok=(400,))
    # the scores at the file's step are the configuration's own likeness rows, never another's of the same step (the
    # race's own card takes the last row of the step, as before)
    rows = [{"step": 100, "face": face, "images": [f"probes/{n}_step000100_face_{i}.png" for i in (1, 2)]}
            for n, face in (("lr_low", 55.0), ("lr_mid", 52.0), ("lr_high", 40.0))]
    (world.folder / "likeness.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    midc = world.call("GET", f"/runs/{enc(mid)}/card", params={"file": f("lr_mid_000100")}).json()
    lowc = world.call("GET", f"/runs/{enc(cfg(world, 'lr_low'))}/card", params={"file": f("lr_low_000100")}).json()
    assert midc["scores"] == {"face": 52.0} and lowc["scores"] == {"face": 55.0}
    racec = world.call("GET", f"/runs/{enc(world.race)}/card", params={"file": f("lr_high_000100")}).json()
    assert racec["scores"] == {"face": 40.0}
    # the starting values come from the configuration's settings
    settings = world.call("GET", f"/runs/{enc(mid)}/config").json()
    assert midc["defaults"]["trigger_word"] == (settings.get("config") or {}).get("trigger_word", "")
    world.call("POST", f"/runs/{enc(mid)}/card", card_body(world, mid))
    card = world.folder / "card" / "_configs" / "lr_mid"
    assert (card / "README.md").is_file() and (card / "card.json").is_file()
    assert world.client.get(f"/api/v1/runs/{enc(mid)}/card/files/README.md", headers=world.token).status_code == 200
    # the race's own card: written beside it, never deleting it, never listing or serving it
    world.call("POST", f"/runs/{enc(world.race)}/card", card_body(world, world.race, replace_existing=True))
    assert (card / "README.md").is_file()
    names = [rel for rel, _ in MC.upload_list(world.folder / "card")]
    assert not any(n.startswith("lr_mid/") for n in names), names
    assert world.client.get(f"/api/v1/runs/{enc(world.race)}/card/files/_configs/lr_mid/README.md",
                            headers=world.token).status_code == 404
    # rewriting the race's card keeps the configuration's; the configuration's own card asks before replacing
    world.call("POST", f"/runs/{enc(world.race)}/card", card_body(world, world.race, replace_existing=True))
    assert (card / "card.json").is_file()
    assert world.call("POST", f"/runs/{enc(mid)}/card", card_body(world, mid), ok=(409,)).json()["error"] == "exists"
    # one lock per (folder, name): the configuration's card is not busy while the race's is held
    with MC.card_lock(world.folder):
        world.call("POST", f"/runs/{enc(mid)}/card", card_body(world, mid, replace_existing=True))
    with MC.card_lock(world.folder, "lr_mid"):
        assert world.call("POST", f"/runs/{enc(mid)}/card", card_body(world, mid, replace_existing=True),
                          ok=(409,)).json()["error"] == "busy"


def test_a_configurations_card_uploads_alone_and_the_races_never_carries_it(world):
    token = "SENTINELq7Wz3TOKENxx9"
    mid = cfg(world, "lr_mid")
    world.call("POST", f"/runs/{enc(mid)}/card", card_body(world, mid))
    world.call("POST", f"/runs/{enc(world.race)}/card", card_body(world, world.race, title="Whole race"))
    body = {"repo_id": "demo/new-repo", "private": True, "token": token}
    p = world.call("POST", f"/runs/{enc(mid)}/card/upload/plan", body).json()
    names = {x["name"] for x in p["files"]}
    assert "README.md" in names and not any("/" in n and not n.startswith("images/") for n in names)
    up = world.call("POST", f"/runs/{enc(mid)}/card/upload", {**body, "manifest_hash": p["manifest_hash"],
                                                               "upload_key": "press-cfg-0001", "confirm": True},
                    ok=(202,)).json()
    end = time.time() + 20
    while True:
        job = world.call("GET", f"/runs/{enc(mid)}/card/upload/jobs/{up['job']['id']}").json()["job"]
        if job["state"] != "uploading" or time.time() > end:
            break
        time.sleep(0.02)
    assert job["state"] == "done", job
    commit = [c for c in world.hooks.demo_hub.calls if c[0] == "create_commit"][-1]
    readme = (world.folder / "card" / "_configs" / "lr_mid" / "README.md").read_text(encoding="utf-8")
    assert "Race LoRA" in readme and "Whole race" not in readme
    assert not any("lr_mid/" in str(x) for x in commit[2])
    # the job is the configuration's: the race's id does not find it
    world.call("GET", f"/runs/{enc(world.race)}/card/upload/jobs/{up['job']['id']}", ok=(404,))
    # the race's own plan never lists the configuration's card folder
    rp = world.call("POST", f"/runs/{enc(world.race)}/card/upload/plan", body).json()
    assert not any(x["name"].startswith("lr_mid/") for x in rp["files"])
    for bad in ("lr_mid/README.md", "_configs/lr_mid/README.md", "images/../_configs/lr_mid/README.md",
                "images%2F..%2F_configs%2Flr_mid%2FREADME.md"):
        assert world.client.get(f"/api/v1/runs/{enc(world.race)}/card/files/{bad}",
                                headers=world.token).status_code == 404, bad
    # the configuration's card is scanned against the race's job folder (its path in the README is a problem)
    readme = world.folder / "card" / "_configs" / "lr_mid" / "README.md"
    readme.write_text(readme.read_text(encoding="utf-8") + f"\nfrom {world.folder}\n", encoding="utf-8")
    assert world.call("POST", f"/runs/{enc(mid)}/card/upload/plan", body, ok=(400,)).json()["error"] == "privacy"


def test_a_configuration_card_privacy_scan_runs_against_the_race_folder(world):
    mid = cfg(world, "lr_mid")
    world.call("POST", f"/runs/{enc(mid)}/card", card_body(world, mid))
    card = world.folder / "card" / "_configs" / "lr_mid"
    assert MC.privacy_scan(card, world.folder) == []
    (card / "README.md").write_text((card / "README.md").read_text(encoding="utf-8") + f"\n{world.folder}\n",
                                    encoding="utf-8")
    assert MC.privacy_scan(card, world.folder)


# ---------------------------------------------------------------- Score sample folders


def test_score_check_and_start_for_a_configuration(world):
    mid = cfg(world, "lr_mid")
    out = world.call("POST", "/compare/score-folders/check", {"runs": [mid, world.race], "gpu": "cpu"}).json()
    rows = out["runs"]
    probes = world.folder / "probes"
    all_pics = SF.picture_files(probes)
    own = [p for p in all_pics if subruns.image_owner(p.name, ["lr_low", "lr_mid", "lr_high"]) == "lr_mid"]
    assert own
    assert rows[0]["ok"] and rows[0]["pictures"] == len(own)
    assert rows[1]["pictures"] == len(all_pics) > len(own)
    # refs.from a configuration: its own settings' references
    out = world.call("POST", "/compare/score-folders/check", {"runs": [mid], "refs": {"from": mid}, "gpu": "cpu"}).json()
    assert out["refs"]["face"] == 1
    body = {"runs": [mid], "gpu": "cpu", "start_key": "score-race-0001", "confirm": True}
    started = world.call("POST", "/compare/score-folders", body).json()
    meta = json.loads((world.root / "output" / "_compare" / started["id"] / "run.json").read_text(encoding="utf-8"))
    (name, racer), = meta["racers"].items()
    assert racer == {"racer": "lr_mid", "names": ["lr_low", "lr_mid", "lr_high"], "after": False}
    import webui

    cmd = webui.sf_command(Path("x"), meta)
    assert f"--racer={name}=lr_mid|lr_low,lr_mid,lr_high|0" in cmd
    # a plain run's spec and command are as before
    plain = world.call("POST", "/compare/score-folders/check", {"runs": [world.race], "gpu": "cpu"}).json()
    assert "racers" not in json.dumps(plain)


# ---------------------------------------------------------------- Test LoRAs


def test_test_options_offer_the_configurations_files_and_settings(world):
    mid = cfg(world, "lr_mid")
    out = world.call("GET", "/tests/options", params={"runs": f"{mid},{cfg(world, 'lr_low')}"}).json()
    rows = {r["id"]: r for r in out["runs"]}
    row = rows[mid]
    assert row["ok"], row
    assert row["run_id"].endswith("~lr_mid")
    assert {x["name"] for x in row["files"]} == {f("lr_mid_000100"), f("lr_mid_000200"), f("lr_mid_dropped")}
    assert all(x["key"].startswith("cfg:lr_mid|run:") for x in row["files"])
    assert f("000300") in {x["name"] for x in rows[cfg(world, "lr_low")]["files"]}
    where = Path(world.ui.hooks.tester.tests_root(None)) / "_race_configs"
    assert not where.exists() or not list(where.iterdir())  # a GET writes nothing (fix 10)
    key = next(x["key"] for x in row["files"] if x["name"] == f("lr_mid_000200"))
    draft = {"target": "pc", "name": "Race test", "picks": [{"key": key}],
             "prompts": [{"text": "a portrait", "kind": "face"}], "seeds": [1], "strengths": [1.0],
             "devices": ["cuda:0"]}
    world.call("POST", "/tests/check", {"draft": draft})  # a check writes the settings file, content-named
    written = list(where.glob("lr_mid-*.yaml"))
    assert len(written) == 1
    world.call("POST", "/tests/check", {"draft": draft})  # (the same settings: the same file, not a second one)
    assert list(where.glob("lr_mid-*.yaml")) == written
    import yaml

    assert yaml.safe_load(written[0].read_text(encoding="utf-8"))["learning_rate"] == pytest.approx(2e-4)
    # a foreign file under the configuration's key: refused when the test is checked
    okey = row["files"][0]["key"].rpartition("::")[0]
    bad = world.call("POST", "/tests/check", {"draft": {"target": "pc", "picks": [f"{okey}::{f('lr_low_000100')}"]}},
                     ok=(400,)).json()
    assert "no longer there" in bad["message"]
    bad = world.call("POST", "/tests/check", {"draft": {"target": "pc", "picks": [
        f"cfg:..|{okey.split('|', 1)[1]}::{f('lr_mid_000100')}"]}}, ok=(400,)).json()
    assert bad["error"] == "bad_request"


def test_a_test_of_a_configurations_file_carries_its_id_and_settings(world):
    import os
    import time as _time

    for st in (world.root / "output" / "_tests").glob("*/status.json"):  # (the demo's queued test, aged: not live)
        old = _time.time() - 3600
        os.utime(st, (old, old))
    mid = cfg(world, "lr_mid")
    opts = world.call("GET", "/tests/options", params={"runs": mid}).json()
    key = next(x["key"] for x in opts["runs"][0]["files"] if x["name"] == f("lr_mid_000200"))
    draft = {"target": "pc", "name": "Race test", "picks": [{"key": key}],
             "prompts": [{"text": "a portrait", "kind": "face"}], "seeds": [1], "strengths": [1.0],
             "devices": ["cuda:0"]}
    assert world.call("POST", "/tests/check", {"draft": draft}).json()["ok"] is True
    out = world.call("POST", "/tests", {"draft": draft, "start_key": "race-test-0001", "confirm": True}).json()
    spec = json.loads((world.root / "output" / "_tests" / out["test_id"] / "spec.json").read_text(encoding="utf-8"))
    (c,) = spec["contestants"]
    assert c["run_id"] == f"{world.race.split(':', 1)[1]}~lr_mid"
    assert "_race_configs" in str(c["config"]) and Path(c["lora"]).name == f("lr_mid_000200")
    assert c.get("scale_dir")  # (fix s2-6: the race's folder, for the likeness scale) ... never in an answer
    view = world.call("GET", f"/tests/pc/{out['test_id']}").text
    assert str(world.folder) not in view and str(world.folder).replace("\\", "/") not in view
    assert "scale_dir" not in view


def test_instance_tests_offer_a_configurations_files_only(world, monkeypatch):
    part2 = world.info["races"]["split"]["parts"]["split-race_part2"]["id"]
    names = ["split-race_part2_lo_000100", "split-race_part2_mid_000100", "split-race_part2_lo_dropped",
             "split-race_part2_000200", "split-race_part2"]
    real_files = demo_runs.DemoRemote.files

    def files(self, job):
        if job != "split-race_part2":
            return real_files(self, job)
        return {"base": "/workspace/RulzTrainer/output",
                "files": [{"path": f"{job}/{n}.safetensors", "size": 16, "mtime": 0} for n in names] +
                         [{"path": f"{job}/config.yaml", "size": 64, "mtime": 0}]}

    monkeypatch.setattr(demo_runs.DemoRemote, "JOBS", ("vast-run", "other-run", "split-race_part2"))
    monkeypatch.setattr(demo_runs.DemoRemote, "files", files)
    lo, mid = f"{part2}~lo", f"{part2}~mid"
    out = world.call("GET", "/tests/options", params={"runs": f"{lo},{mid}", "target": "4242"}).json()
    rows = {r["id"]: r for r in out["runs"]}
    assert rows[lo]["ok"] and rows[mid]["ok"], rows
    assert {x["name"] for x in rows[lo]["files"]} == {"split-race_part2_lo_000100.safetensors",
                                                     "split-race_part2_lo_dropped.safetensors"}
    assert {x["name"] for x in rows[mid]["files"]} == {"split-race_part2_mid_000100.safetensors",
                                                      "split-race_part2_000200.safetensors",
                                                      "split-race_part2.safetensors"}
    assert all(x["key"].startswith("cfg:lo|job:split-race_part2::") for x in rows[lo]["files"])
    assert rows[lo]["run_id"].endswith("~lo")
    # a file of the other configuration under this one's key is refused when the test is checked
    bad = rows[lo]["files"][0]["key"].rpartition("::")[0] + "::split-race_part2_mid_000100.safetensors"
    draft = {"target": "4242", "picks": [{"key": bad}], "prompts": [{"text": "a portrait", "kind": "face"}],
             "seeds": [1], "strengths": [1.0]}
    assert "not one of that race configuration" in world.call("POST", "/tests/check", {"draft": draft},
                                                              ok=(400,)).json()["message"]
    # a configuration that changes the LoRA's layout cannot be tested with the race's config on the instance
    orig = subruns.RaceConfigRun.settings_view

    def wider(self):
        got = orig(self)
        if not got or self.name != "lo":
            return got
        return {**got, "config": {**got["config"], "lora_rank": int(got["config"].get("lora_rank") or 16) * 2}}

    monkeypatch.setattr(subruns.RaceConfigRun, "settings_view", wider)
    out = world.call("GET", "/tests/options", params={"runs": f"{lo},{mid}", "target": "4242"}).json()
    rows = {r["id"]: r for r in out["runs"]}
    assert not rows[lo]["ok"] and "layout" in rows[lo]["reason"] and rows[mid]["ok"]
    good = rows[mid]["files"][0]["key"].replace("cfg:mid|", "cfg:lo|").rpartition("::")[0] + \
        "::split-race_part2_lo_000100.safetensors"
    assert "layout" in world.call("POST", "/tests/check", {"draft": {**draft, "picks": [{"key": good}]}},
                                  ok=(400,)).json()["message"]


# ---------------------------------------------------------------- a name with + and . through every tool


@pytest.fixture
def odd(tmp_path, monkeypatch):
    """The demo with the lowest-drop race's lr_mid renamed a+b.c everywhere (its files, pictures, status, race.json,
    record, kept pictures), before the server is made."""
    return renamed_world(tmp_path, monkeypatch, "a+b.c")


def renamed_world(tmp_path, monkeypatch, new: str | None = None, renames=()):
    """The demo with the lowest-drop race's lr_mid renamed `new` (and each (old, new) of `renames`) everywhere, before
    the server is made."""
    for k, v in demo_runs.env_for(tmp_path / "demo").items():
        monkeypatch.setenv(k, v)
    monkeypatch.delenv("CIVITAI_TOKEN", raising=False)
    monkeypatch.chdir(tmp_path)
    root = (tmp_path / "demo").resolve()
    info = demo_runs.build(root)
    for old, to in ([("lr_mid", new)] if new else []) + list(renames):
        for p in sorted(root.rglob("*"), key=lambda p: len(p.parts), reverse=True):
            if p.is_file() and p.suffix in (".json", ".jsonl", ".yaml", ".yml", ".txt", ".log"):
                text = p.read_text(encoding="utf-8")
                if old in text:
                    p.write_text(text.replace(old, to), encoding="utf-8")
            if old in p.name:
                p.rename(p.with_name(p.name.replace(old, to)))
    hooks = demo_runs.make_hooks(root, info, patch=monkeypatch)
    app = FastAPI()
    ui = api.mount(app, hooks, dist_dir=tmp_path / "dist", names=set())
    client = TestClient(app, base_url=BASE, client=HERE, raise_server_exceptions=False)
    token = {security.TOKEN_HEADER: ui.tokens.issue()}

    def call(method, path, body=None, ok=(200,), params=None):
        r = client.request(method, "/api/v1" + path, json=body, headers=token, params=params)
        assert r.status_code in ok, (method, path, r.status_code, r.text[:400])
        return r

    w = SimpleNamespace(root=root, info=info, hooks=hooks, ui=ui, client=client, token=token, call=call)
    w.race = info["races"]["lowdrop"]["id"]
    w.folder = Path(ui.resolver.resolve(w.race).disk_folder())
    return w


def test_a_name_with_plus_and_dot_round_trips_through_the_tools(odd):
    sub = cfg(odd, "a+b.c")
    assert odd.call("GET", f"/runs/{enc(sub)}/status").json()["canonical"] == sub
    row = avg_rows(odd, sub)[sub]
    own = {f("a+b.c_000100"), f("a+b.c_000200"), f("a+b.c_dropped")}
    assert {x["name"] for x in row["files"]} == own and len(row["checkpoints"]) == 2
    job = wait_job(odd, odd.call("POST", "/compare/soup", {"files": [x["key"] for x in row["files"]][:2],
                                                           "rank": 0, "confirm": True}, ok=(202,)).json()["job"]["id"])
    assert job["state"] == "done" and job["result"]["file"] == f("a+b.c_soup_plain")
    assert odd.client.get(job["result"]["url"], headers=odd.token).status_code == 200
    job = wait_job(odd, odd.call("POST", f"/runs/{enc(sub)}/ema", {"confirm": True}, ok=(202,)).json()["job"]["id"])
    assert job["state"] == "done" and job["result"]["file"].startswith(f"{JOB}_a+b.c_posthoc_ema_")
    odd.call("POST", f"/runs/{enc(sub)}/card", card_body(odd, sub))
    assert (odd.folder / "card" / "_configs" / "a+b.c" / "README.md").is_file()
    assert odd.client.get(f"/api/v1/runs/{enc(sub)}/card/files/README.md", headers=odd.token).status_code == 200
    opts = odd.call("GET", "/tests/options", params={"runs": sub}).json()["runs"][0]
    assert opts["ok"] and all(x["key"].startswith("cfg:a+b.c|run:") for x in opts["files"])
    assert {x["name"] for x in opts["files"]} >= own
    out = odd.call("POST", "/compare/score-folders/check", {"runs": [sub], "gpu": "cpu"}).json()
    assert out["runs"][0]["ok"] and out["runs"][0]["pictures"] == len(
        [p for p in SF.picture_files(odd.folder / "probes") if p.name.startswith("a+b.c_step")])
    blind = odd.call("GET", "/compare/blind/options", params={"runs": sub}).json()["runs"][0]
    assert blind["ok"], blind


# ---------------------------------------------------------------- experiments


def test_configurations_never_enter_experiments(world):
    out = world.call("GET", "/experiments").json()
    assert "~" not in json.dumps(out)
    assert not (Path(world.ui.resolver.history_root()) / "_experiments.json").exists() or \
        "~" not in (Path(world.ui.resolver.history_root()) / "_experiments.json").read_text(encoding="utf-8")


# ---------------------------------------------------------------- Pick this file (fix 11)


def test_pick_label_of_a_configuration_contestant(world):
    import webui

    rid = world.race.split(":", 1)[1]
    hist = world.root / "history"
    got = []

    def setter(r, label):
        got.append((r, label))
        return True

    spec = {"contestants": [{"id": "c1", "label": "", "run_id": f"{rid}~lr_mid"},
                            {"id": "c2", "label": "My pick", "run_id": f"{rid}~lr_mid"},
                            {"id": "c3", "label": "", "run_id": f"{rid}~.."},
                            {"id": "c4", "label": "", "run_id": "nope-20261129~lr_mid"}]}
    ok, msg = webui.lt_pick_label(spec, "c1", 0.8, set_label=setter, root=hist)
    assert ok and got == [(rid, "Race: lowest drop: lr_mid @ 0.80")], msg
    ok, _ = webui.lt_pick_label(spec, "c2", 1.0, set_label=setter, root=hist)
    assert ok and got[-1] == (rid, "My pick (lr_mid) @ 1.00")
    for cid in ("c3", "c4"):
        ok, _ = webui.lt_pick_label(spec, cid, 1.0, set_label=setter, root=hist)
        assert not ok
    assert len(got) == 2

# ---------------------------------------------------------------- review fixes (slice 2)


@pytest.mark.parametrize("name", ["images", "IMAGES", "README.md"])
def test_a_configuration_card_named_like_a_race_card_entry_keeps_both(tmp_path, monkeypatch, name):
    """Fix s2-1: a configuration named images (any case) or README.md has its card under card/_configs/<name>/: the
    race's card and the configuration's, rebuilt one after the other, keep each other's files."""
    w = renamed_world(tmp_path, monkeypatch, name)
    sub = cfg(w, name)
    w.call("POST", f"/runs/{enc(sub)}/card", card_body(w, sub, title="Config card"))
    mine = w.folder / "card" / "_configs" / name
    assert (mine / "README.md").is_file()
    w.call("POST", f"/runs/{enc(w.race)}/card", card_body(w, w.race, title="Race card", replace_existing=True))
    race_files = {rel for rel, _ in MC.upload_list(w.folder / "card")}
    assert (mine / "README.md").is_file() and "Config card" in (mine / "README.md").read_text(encoding="utf-8")
    w.call("POST", f"/runs/{enc(sub)}/card", card_body(w, sub, title="Config card 2", replace_existing=True))
    assert {rel for rel, _ in MC.upload_list(w.folder / "card")} == race_files
    assert all((w.folder / "card" / rel).is_file() for rel in race_files)
    assert "Race card" in (w.folder / "card" / "README.md").read_text(encoding="utf-8")
    assert not any(rel.startswith("_configs") for rel in race_files)
    r = w.client.get(f"/api/v1/runs/{enc(w.race)}/card/files/_configs/{name}/README.md", headers=w.token)
    assert r.status_code == 404


def test_card_locks_ignore_case_on_windows(tmp_path):
    import os

    a, b = MC.card_lock(tmp_path, "Images"), MC.card_lock(tmp_path, "images")
    assert (a is b) == (os.name == "nt")
    assert MC.card_lock(tmp_path, "images") is not MC.card_lock(tmp_path)

def test_a_configurations_soup_and_ema_take_a_name_read_one_way(tmp_path, monkeypatch):
    """Fix s2-4: with configurations a and a_soup_plain (here lr_mid and lr_mid_soup_plain: the race's lr_low renamed),
    <job>_lr_mid_soup_plain reads as both, so lr_mid's soup takes <job>_lr_mid_soup_plain-2, which reads as lr_mid's
    alone. The same for EMA names."""
    # lr_low becomes lr_mid_soup_plain, and lr_high lr_mid_posthoc_ema_sr0.15, everywhere
    w = renamed_world(tmp_path, monkeypatch, renames=[("lr_low", "lr_mid_soup_plain"),
                                                      ("lr_high", "lr_mid_posthoc_ema_sr0.15")])
    names = ["lr_mid_soup_plain", "lr_mid", "lr_mid_posthoc_ema_sr0.15"]
    assert subruns.adapter_owner(f("lr_mid_soup_plain"), JOB, names) is None  # (read two ways: nobody's)
    mid = cfg(w, "lr_mid")
    keys = [x["key"] for x in avg_rows(w, mid)[mid]["files"] if x["name"] in (f("lr_mid_000100"), f("lr_mid_000200"))]
    assert len(keys) == 2
    job = wait_job(w, w.call("POST", "/compare/soup", {"files": keys, "rank": 0, "confirm": True},
                             ok=(202,)).json()["job"]["id"])
    assert job["state"] == "done", job
    out = job["result"]["file"]
    assert out == f("lr_mid_soup_plain-2") and subruns.adapter_owner(out, JOB, names) == "lr_mid"
    assert not (w.folder / f("lr_mid_soup_plain")).exists()
    assert out in {x["name"] for x in avg_rows(w, mid)[mid]["files"]}
    job = wait_job(w, w.call("POST", f"/runs/{enc(mid)}/ema", {"confirm": True, "sigma": 0.15},
                             ok=(202,)).json()["job"]["id"])
    assert job["state"] == "done", job
    out = job["result"]["file"]
    assert out == f("lr_mid_posthoc_ema_sr0.15-2") and subruns.adapter_owner(out, JOB, names) == "lr_mid"


def test_the_race_own_soup_name_reads_as_nobody():
    names = ["a", "soup_plain"]
    assert not subruns.output_name_ok(f"{JOB}_soup_plain.safetensors", JOB, names, None)
    assert subruns.output_name_ok(f"{JOB}_soup_plain-2.safetensors", JOB, names, None)
    assert subruns.output_name_ok(f"{JOB}_a_soup_plain.safetensors", JOB, names, "a")
    assert not subruns.output_name_ok(f"{JOB}_a_soup_plain.safetensors", JOB, ["a", "a_soup_plain"], "a")
    assert subruns.output_name_ok(f"{JOB}_a_soup_plain-2.safetensors", JOB, ["a", "a_soup_plain"], "a")
    # no name of the 1000 reads one way: refused before anything is written
    every = ["a"] + ["a_soup_plain"] + [f"a_soup_plain-{n}" for n in range(2, averaging.FREE_TRIES + 2)]
    assert averaging.output_names(Path(f"{JOB}_a_soup_plain.safetensors"),
                                  lambda n: subruns.output_name_ok(n, JOB, every, "a")) == []


def test_a_soup_of_mixed_configurations_is_the_races_own(world):
    """Fix s2-5: files of lr_mid and lr_low go to the race's own soup name, in no column, and the answer says so."""
    mid, lo = cfg(world, "lr_mid"), cfg(world, "lr_low")
    keys = [f"{mid}::{f('lr_mid_000100')}", f"{lo}::{f('lr_low_000100')}"]
    r = world.call("POST", "/compare/soup", {"files": keys, "rank": 0, "confirm": True}, ok=(202,)).json()
    job = wait_job(world, r["job"]["id"])  # (first: a failed check must not leave the job holding the lock)
    assert r["note"] == "This soup mixes configurations, so it is in the race's own files, not in a column."
    assert job["state"] == "done", job
    out = job["result"]["file"]
    assert out == f("soup_plain") and (world.folder / out).is_file()
    assert job["result"]["note"] == r["note"] and job["result"]["text"].startswith(r["note"])
    assert job["result"]["url"].startswith(f"/api/v1/runs/{quote(world.race, safe=':')}/files/")
    meta = averaging.read_header(world.folder / out)["__metadata__"]
    assert meta["rulztrainer_soup_owner"] == world.race
    rows = avg_rows(world, mid, lo, cfg(world, "lr_high"))
    assert not any(out in {x["name"] for x in row["files"]} for row in rows.values())
    assert out in {x["name"] for x in avg_rows(world, world.race)[world.race]["files"]}
    # a configuration's file with the race's own after-race file: the race's soup too (-2: the name is taken)
    r = world.call("POST", "/compare/soup", {"files": [f"{mid}::{f('lr_mid_000200')}", f"{world.race}::{f('000300')}"],
                                             "rank": 0, "confirm": True}, ok=(202,)).json()
    assert wait_job(world, r["job"]["id"])["result"]["file"] == f("soup_plain-2")
    assert r["note"].startswith("This soup mixes configurations")
    # ... in either order (the race's own file first)
    r = world.call("POST", "/compare/soup", {"files": [f"{world.race}::{f('000300')}", f"{mid}::{f('lr_mid_000200')}"],
                                             "rank": 0, "confirm": True}, ok=(202,)).json()
    assert wait_job(world, r["job"]["id"])["result"]["file"] == f("soup_plain-3")
    assert r["note"].startswith("This soup mixes configurations")


def test_a_soup_of_a_configuration_and_another_run_never_takes_its_name(world):
    mid = cfg(world, "lr_mid")
    other = world.info["card_run"]
    okeys = [x["key"] for x in avg_rows(world, other)[other]["files"]]
    keys = [f"{mid}::{f('lr_mid_000100')}", okeys[0]]
    r = world.call("POST", "/compare/soup", {"files": keys, "rank": 0, "confirm": True}, ok=(202,)).json()
    job = wait_job(world, r["job"]["id"])
    assert r["note"] and "not in a column" in r["note"]
    assert job["state"] == "done" and job["result"]["file"] == f("soup_plain"), job  # (the race's own, 4d's folder)
    assert (world.folder / f("soup_plain")).is_file()


def test_a_soup_run_of_mixed_configurations_keeps_the_first_ones_settings_under_the_race_name(world):
    seen = {}
    real = world.ui.hooks.soup_run_config

    def capture(rec, runs, files, rank, strengths, name):
        seen.update(rec=rec)
        return real(rec, runs, files, rank, strengths, name)

    world.ui.hooks.soup_run_config = capture
    mid, lo = cfg(world, "lr_mid"), cfg(world, "lr_low")
    out = world.call("POST", "/compare/soup-run/check",
                     {"files": [f"{mid}::{f('lr_mid_000100')}", f"{lo}::{f('lr_low_000100')}"]}).json()
    assert out["refusal"] is None, out
    assert out["job"] == f"{JOB}-soup" and out["source"]["job"] == JOB
    assert seen["rec"]["config_all"]["learning_rate"] == pytest.approx(2e-4)  # (lr_mid's settings: the first file's)
    assert any("lr_mid" in n and "settings" in n for n in out["notes"]), out["notes"]
    # all of one configuration: its own name, as before
    out = world.call("POST", "/compare/soup-run/check",
                     {"files": [f"{mid}::{f('lr_mid_000100')}", f"{mid}::{f('lr_mid_000200')}"]}).json()
    assert out["job"] == f"{JOB}_lr_mid-soup" and not any("not all" in n for n in out["notes"])


def test_a_running_race_refuses_scoring_and_the_soup_run_of_its_configurations(world, monkeypatch):
    """Fix s2-8: the running-race refusals the other tools already had a test for."""
    mid = cfg(world, "lr_mid")
    parent = world.ui.resolver.resolve(world.race)
    monkeypatch.setattr(type(parent), "live", lambda self: True)
    out = world.call("POST", "/compare/score-folders/check", {"runs": [mid], "gpu": "cpu"}).json()
    assert not out["runs"][0]["ok"] and "running" in (out["runs"][0].get("reason") or "").lower(), out["runs"][0]
    world.call("POST", "/compare/score-folders", {"runs": [mid], "gpu": "cpu", "start_key": "score-live-0001",
                                                  "confirm": True}, ok=(400, 409))
    out = world.call("POST", "/compare/soup-run/check",
                     {"files": [f"{mid}::{f('lr_mid_000100')}", f"{mid}::{f('lr_mid_000200')}"]}, ok=(409,)).json()
    assert out["error"] == "state"
    world.call("POST", "/compare/soup-run", {"files": [f"{mid}::{f('lr_mid_000100')}", f"{mid}::{f('lr_mid_000200')}"],
                                             "start": "now", "start_key": "soup-live-0001", "confirm": True},
               ok=(409,))


def test_test_loras_take_a_running_races_configuration_as_any_running_run(world, monkeypatch):
    """Fix s2-2: Test LoRAs takes the saved files of a run training now (no live check: lt_run_options offers its job
    folder), so a configuration of a race training now is offered too, and its check agrees with the listing, also
    when the race is offered by its job folder alone (dir:<job>, no record yet)."""
    import os
    import time as _time

    for st in (world.root / "output" / "_tests").glob("*/status.json"):  # (the demo's queued test, aged: not live)
        old = _time.time() - 3600
        os.utime(st, (old, old))
    parent = world.ui.resolver.resolve(world.race)
    monkeypatch.setattr(type(parent), "live", lambda self: True)
    T = world.ui.hooks.tester
    real = T.run_options
    rec_id = world.race.split(":", 1)[1]

    def by_folder():  # (the race as a job folder of output/ without its record: a run training now)
        out = []
        for o in real():
            if o.get("run_id") == rec_id:
                o = {**o, "key": f"dir:{Path(o['job_dir']).name}", "run_id": None}
            out.append(o)
        return out

    def check(mid):
        row = world.call("GET", "/tests/options", params={"runs": mid}).json()["runs"][0]
        assert row["ok"], row
        key = next(x["key"] for x in row["files"] if x["name"] == f("lr_mid_000200"))
        draft = {"target": "pc", "name": "Live race test", "picks": [{"key": key}],
                 "prompts": [{"text": "a portrait", "kind": "face"}], "seeds": [1], "strengths": [1.0],
                 "devices": ["cuda:0"]}
        assert world.call("POST", "/tests/check", {"draft": draft}).json()["ok"] is True

    for options in (real, by_folder):
        monkeypatch.setattr(T, "run_options", options)
        check(cfg(world, "lr_mid"))
    # the race with no record at all (local:<token>, its job folder only)
    monkeypatch.setattr(T, "run_options", real)
    (Path(world.ui.resolver.history_root()) / f"{rec_id}.json").unlink()
    local = world.ui.resolver.local_id(world.folder)
    assert local.startswith("local:")
    check(f"{local}~lr_mid")


def test_instance_tests_refuse_a_configuration_that_differs_in_a_key_the_test_reads(world, monkeypatch):
    """Fix s2-3: the instance tests with the race's settings, so a configuration that differs in anything a test reads
    (here train_text_embedder, beyond the base and layout keys) is refused there; a learning rate is not read."""
    part2 = world.info["races"]["split"]["parts"]["split-race_part2"]["id"]
    names = ["split-race_part2_lo_000100", "split-race_part2_mid_000100"]
    real_files = demo_runs.DemoRemote.files

    def files(self, job):
        if job != "split-race_part2":
            return real_files(self, job)
        return {"base": "/workspace/RulzTrainer/output",
                "files": [{"path": f"{job}/{n}.safetensors", "size": 16, "mtime": 0} for n in names] +
                         [{"path": f"{job}/config.yaml", "size": 64, "mtime": 0}]}

    monkeypatch.setattr(demo_runs.DemoRemote, "JOBS", ("vast-run", "other-run", "split-race_part2"))
    monkeypatch.setattr(demo_runs.DemoRemote, "files", files)
    lo, mid = f"{part2}~lo", f"{part2}~mid"
    orig = subruns.RaceConfigRun.settings_view

    def with_te(self):
        got = orig(self)
        if not got or self.name != "lo":
            return got
        return {**got, "config": {**got["config"], "train_text_embedder": not got["config"].get("train_text_embedder")}}

    monkeypatch.setattr(subruns.RaceConfigRun, "settings_view", with_te)
    out = world.call("GET", "/tests/options", params={"runs": f"{lo},{mid}", "target": "4242"}).json()
    rows = {r["id"]: r for r in out["runs"]}
    assert not rows[lo]["ok"] and "this PC" in rows[lo]["reason"], rows[lo]
    assert rows[mid]["ok"], rows[mid]  # (mid differs from the race in its learning rate only)
    good = rows[mid]["files"][0]["key"].replace("cfg:mid|", "cfg:lo|").rpartition("::")[0] + \
        "::split-race_part2_lo_000100.safetensors"
    draft = {"target": "4242", "picks": [{"key": good}], "prompts": [{"text": "a portrait", "kind": "face"}],
             "seeds": [1], "strengths": [1.0]}
    assert "this PC" in world.call("POST", "/tests/check", {"draft": draft}, ok=(400,)).json()["message"]
    assert subruns.test_ignores("learning_rate") and subruns.test_ignores("race_configs")
    assert not subruns.test_ignores("train_text_embedder") and not subruns.test_ignores("lora_rank")
    assert not subruns.test_ignores("some_key_added_later")  # (unknown keys count as read: fails closed)
    from rulztrainer.remoterender import RECIPE_FIELDS

    assert not any(subruns.test_ignores(k) for k in RECIPE_FIELDS)  # (what changes a render is always read)
    assert not subruns.test_ignores("int8_backward") and not subruns.test_ignores("fused_lora")


def test_a_configurations_test_reads_the_scale_from_the_race_folder(world):
    """Fix s2-6: a configuration's settings file sits in _race_configs/, so the test's scale_dir names the race's
    folder (its likeness.jsonl), and loratest reads the scale from there."""
    from rulztrainer import loratest

    mid = cfg(world, "lr_mid")
    row = world.call("GET", "/tests/options", params={"runs": mid}).json()["runs"][0]
    key = next(x["key"] for x in row["files"] if x["name"] == f("lr_mid_000200"))
    draft = {"target": "pc", "name": "Scale test", "picks": [{"key": key}],
             "prompts": [{"text": "a portrait", "kind": "face"}], "seeds": [1], "strengths": [1.0],
             "devices": ["cuda:0"]}
    T = world.ui.hooks.tester
    seen = {}
    real = T.form_spec

    def keep(*a, **k):
        spec, why, n = real(*a, **k)
        seen["spec"] = spec
        return spec, why, n

    T.form_spec = keep
    try:
        world.call("POST", "/tests/check", {"draft": draft})
    finally:
        T.form_spec = real
    (c,) = seen["spec"]["contestants"]
    assert "_race_configs" in str(c["config"]) and "scale_dir" in c
    import webui

    base = getattr(T, "base", None) or webui.ROOT
    base = base() if callable(base) else base
    plan_dir = Path(c["scale_dir"]) if Path(c["scale_dir"]).is_absolute() else Path(base) / c["scale_dir"]
    assert plan_dir.resolve() == world.folder.resolve()
    # loratest.validate turns the spec's field (as lt_path_text wrote it) into the plan's scale_dir
    plan = loratest.validate({**seen["spec"], "test_id": "scale-test"}, base=Path(base))
    assert Path(plan.files[0]["scale_dir"]).resolve() == world.folder.resolve()
    assert Path(plan.files[0]["config_path"]).parent.resolve() != world.folder.resolve()
    with pytest.raises(loratest.SpecError):  # (a scale_dir that is no folder: refused)
        bad = {**seen["spec"], "test_id": "scale-test",
               "contestants": [{**c, "scale_dir": str(world.folder / "nope")}]}
        loratest.validate(bad, base=Path(base))
    # loratest reads the scale from scale_dir, never from the settings file's folder
    first = {"id": "c1", "config_path": Path(c["config"]), "scale_dir": world.folder, "cfg": {}}
    calls = []

    class Core:
        def job_scale(self, d):
            calls.append(Path(d))
            return {}

    orig = loratest._load_core
    loratest._load_core = lambda base: Core()
    try:
        loratest.recorded_scale_problems(SimpleNamespace(base=world.root), first)
    finally:
        loratest._load_core = orig
    assert calls == [world.folder]


def test_experiments_never_take_a_configuration_as_a_run(world):
    """Fix s2-8: a race tagged as an experiment arm is one run of it; its configurations are never runs of it."""
    rid = world.race.split(":", 1)[1]
    p = Path(world.ui.resolver.history_root()) / f"{rid}.json"
    rec = json.loads(p.read_text(encoding="utf-8"))
    for key in ("config_all", "config"):
        if isinstance(rec.get(key), dict):
            rec[key].update(experiment="demo-exp", experiment_arm="race arm")
    p.write_text(json.dumps(rec), encoding="utf-8")
    exps = {e["name"]: e for e in world.call("GET", "/experiments").json()["experiments"]}
    arms = {a["arm"]: a for a in exps["demo-exp"]["arms"]}
    assert arms["race arm"]["ids"] == [world.race] and arms["race arm"]["runs"] == 1
    assert "~" not in json.dumps(exps)
    rep = world.call("GET", "/experiments/report", params={"name": "demo-exp"}).json()
    assert "~" not in json.dumps(rep) and "lr_mid" not in json.dumps(rep)
    # (a configuration id is never an experiment name)
    world.call("GET", "/experiments/report", params={"name": cfg(world, "lr_mid")}, ok=(404,))

def test_two_settings_writes_never_share_a_temp_file(world, monkeypatch):
    """Fix s2-7: each write of a configuration's settings file has a temp name of its own (two checks at once in one
    process never write or remove each other's)."""
    import os

    run = world.ui.resolver.resolve_any(cfg(world, "lr_mid"))
    dest = world.tmp / "_race_configs"
    temps = []
    real = os.replace

    def spy(src, dst):
        temps.append(Path(src).name)
        return real(src, dst)

    monkeypatch.setattr(os, "replace", spy)
    first = run.write_settings(dest)
    first.unlink()
    assert run.write_settings(dest) == first and first.is_file()
    assert len(temps) == 2 and temps[0] != temps[1], temps
    assert not [p for p in dest.iterdir() if p.suffix == ".tmp"]