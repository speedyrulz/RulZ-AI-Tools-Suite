"""Phase 5, slice 2: Check dataset, the near-identical groups and the look filter routes (docs/new-ui-contract.md,
"Phase 5: Datasets") on the slice 1 test world (tests/test_app_datasets.World: every file in the test's temporary
folder). The copy detector is a fake (datacheck._make_checker: a small picture's own pixels), the face and pose models
are refused (the check says so), the look embedders are fakes (the picture's mean colour) and the GPU claim is a fake:
nothing loads a model, downloads or touches a GPU."""
import shutil
import sys
import threading
import time
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tests"))

import webui  # noqa: E402
from rulztrainer import datacheck, lookfilter  # noqa: E402
from test_app_datasets import World  # noqa: E402

RED, PINK, BLUE = (220, 30, 30), (230, 60, 50), (20, 40, 230)


def pattern(path: Path, seed: int, tint=(0, 0, 0), caption: str | None = None) -> Path:
    """A 64 x 48 picture of random blocks (its own seed) shifted towards `tint`."""
    rnd = np.random.default_rng(seed)
    blocks = rnd.integers(0, 120, size=(6, 8, 3))
    arr = np.clip(np.kron(blocks, np.ones((8, 8, 1))) + np.array(tint) * 0.5, 0, 255).astype("uint8")
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(arr).save(path)
    if caption is not None:
        path.with_suffix(".txt").write_text(caption, encoding="utf-8")
    return path


class FakeChecker:
    """datacheck's copy detector: the picture's 6 x 8 pixels, centred and normalized (a copy scores 1.0)."""

    def embed(self, path):
        a = np.asarray(Image.open(path).convert("L").resize((8, 6)), dtype=np.float32).ravel()
        a = a - a.mean()
        return a / (np.linalg.norm(a) or 1.0)


def colour_embed(path):
    """A look embedding: the picture's mean colour, centred and normalized (None for a grey picture: 'no face')."""
    m = np.asarray(Image.open(path).convert("RGB"), dtype=np.float32).reshape(-1, 3).mean(0)
    v = m - m.mean()
    n = float(np.linalg.norm(v))
    return None if n < 1 else (v / n).astype("float32")


def refuse(*a, **k):
    raise RuntimeError("no model in tests")


@pytest.fixture
def w(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    world = World(tmp_path, monkeypatch)
    monkeypatch.setattr(datacheck, "_make_checker", lambda models_dir, device: FakeChecker())
    monkeypatch.setattr(datacheck, "_make_face_scorer", refuse)
    monkeypatch.setattr(datacheck, "_make_body_scorer", refuse)
    world.embeds = []
    world.ds.look_face_embedder = lambda progress=None: (world.embeds.append("face"), colour_embed)[1]
    world.ds.look_body_embedder = lambda device, progress=None: (world.embeds.append(device), colour_embed)[1]
    world.claims = []
    world.ds.gpu_claim = lambda device: (world.claims.append(("claim", device)), (None, "tok-1"))[1]
    world.ds.gpu_release = lambda token: world.claims.append(("release", token))
    return world


def faces(w, name="eve") -> Path:
    """Five reddish pictures, one blue one (the outlier), one near-identical copy of the first."""
    ds = w.root / name
    for i in range(5):
        pattern(ds / f"r{i}.png", seed=i, tint=RED if i % 2 else PINK, caption=f"eve {i}")
    pattern(ds / "blue.png", seed=9, tint=BLUE, caption="eve blue")
    shutil.copyfile(ds / "r0.png", ds / "r0_copy.png")
    return ds


# ---------------------------------------------------------------- check


def test_check_job_report_findings_near_dups_and_resolutions(w):
    ds = faces(w)
    ident = w.ident(ds)
    first = w.call("GET", f"/datasets/{ident}/check").json()
    first.pop("captions")  # (worked out at every look, saved report or not: tests/test_app_setaside.py)
    assert first == {"report": None, "stale": False, "findings": [], "resolutions": None, "near_dups": []}
    w.change({"resolutions": [1.0, 2.0]})
    r = w.client.post(f"/api/v1/datasets/{ident}/check", headers=w.token)  # (no body: the page sends none)
    assert r.status_code == 200, r.text
    job = r.json()["job"]
    assert job["kind"] == "check"
    done = w.wait(job["id"])
    assert done["state"] == "done" and done["result"]["count"] == 7, done
    body = w.call("GET", f"/datasets/{ident}/check").json()
    assert body["stale"] is False and body["report"]["count"] == 7
    assert body["near_dups"] == [{"pictures": ["r0.png", "r0_copy.png"], "score": 1.0}]
    assert body["resolutions"]["target_mp"] == 2.0 and body["resolutions"]["buckets"] >= 1
    assert sum(body["resolutions"]["sizes"].values()) == 7
    kinds = {f["kind"] for f in body["findings"]}
    assert "upscaled" in kinds and "warning" in kinds  # (64 x 48 pictures at 2 MP; the face check was skipped)
    up = next(f for f in body["findings"] if f["kind"] == "upscaled")
    assert set(up["pictures"]) == {p.name for p in ds.glob("*.png")}
    assert any("face check was skipped" in f["text"] for f in body["findings"])
    # a picture added since: stale
    pattern(ds / "new.png", seed=20)
    assert w.call("GET", f"/datasets/{ident}/check").json()["stale"] is True
    assert w.call("POST", f"/datasets/{ident}/check", {"x": 1}, ok=(400,)).json()["error"] == "bad_request"


def test_check_cancel_and_busy(w, monkeypatch):
    ds = faces(w)
    ident = w.ident(ds)
    started = threading.Event()

    def slow(folder, cdir, resolutions=None, progress=None, cancel=None):
        started.set()
        for _ in range(1000):
            if cancel():
                raise datacheck.CheckCancelled()
            time.sleep(0.01)
        raise AssertionError("never cancelled")

    monkeypatch.setattr(w.ds, "check_run", slow)
    job = w.call("POST", f"/datasets/{ident}/check", {}).json()["job"]
    assert started.wait(5)
    assert w.call("POST", f"/datasets/{ident}/check", {}, ok=(409,)).json()["error"] == "busy"
    w.call("POST", f"/datasets/jobs/{job['id']}/cancel")
    end = w.wait(job["id"])
    assert end["state"] == "cancelled" and "kept for the next check" in end["text"]


def test_near_dups_move_plan_apply_and_refs(w):
    ds = faces(w)
    ident = w.ident(ds)
    w.wait(w.call("POST", f"/datasets/{ident}/check", {}).json()["job"]["id"])
    w.change({"face_refs": str(ds / "r0_copy.png") + "\n" + str(ds / "r1.png"), "body_refs": str(ds / "r0_copy.png")})
    rev = w.ui.draft().rev
    route = f"/datasets/{ident}/near-dups/move"
    groups = [{"keep": "r0.png", "others": ["r0_copy.png"]}]
    plan = w.call("POST", route, {"groups": groups, "apply": False}).json()
    assert plan["count"] == 1 and plan["captions"] == 0 and plan["token"] and "excluded_by_look" in plan["text"]
    # not a group of the saved check; the kept one among the others; a bad name
    assert w.call("POST", route, {"groups": [{"keep": "r1.png", "others": ["r2.png"]}], "apply": False},
                  ok=(409,)).json()["error"] == "changed"
    assert w.call("POST", route, {"groups": [{"keep": "r0.png", "others": ["r0.png"]}], "apply": False},
                  ok=(400,)).json()["error"] == "bad_request"
    assert w.call("POST", route, {"groups": [{"keep": "r0.png", "others": ["../x.png"]}], "apply": False},
                  ok=(400,)).json()["error"] == "name"
    assert w.call("POST", route, {"groups": groups, "apply": True, "token": "old"}, ok=(409,)).json()["error"] == \
        "changed"
    out = w.call("POST", route, {"groups": groups, "apply": True, "token": plan["token"]}).json()
    assert out["moved"] == ["r0_copy.png"] and out["errors"] == [] and out["draft_rev"] == rev + 1
    assert (ds / "excluded_by_look" / "r0_copy.png").is_file() and not (ds / "r0_copy.png").exists()
    form = w.ui.draft().whole_state()["form"]
    assert form["face_refs"].splitlines() == [str(ds / "r1.png")] and form["body_refs"].strip() == ""
    # the moved picture is no longer in a group
    assert w.call("GET", f"/datasets/{ident}/check").json()["near_dups"] == []


# ---------------------------------------------------------------- look


def test_face_scan_marks_suggest_move_out_and_back(w):
    ds = faces(w)
    ident = w.ident(ds)
    look = w.call("GET", f"/datasets/{ident}/look").json()
    assert look["mode"] is None and look["scores"] == {} and look["device"] == "cpu"
    job = w.call("POST", f"/datasets/{ident}/look/scan", {"mode": "face", "baselines": ["r1.png", "r3.png"]}).json()
    done = w.wait(job["job"]["id"])
    assert done["state"] == "done" and done["result"]["scanned"] == 7 and w.claims == [] and w.embeds == ["face"]
    look = w.call("GET", f"/datasets/{ident}/look").json()
    assert look["mode"] == "face" and look["device"] == "cpu" and look["baselines"] == ["r1.png", "r3.png"]
    assert set(look["scores"]) == {p.name for p in ds.glob("*.png")} and look["scores"]["blue.png"] < 0.25
    assert look["suggested"] == ["blue.png"] and look["marks"] == []
    pics = {p["name"]: p for p in w.call("GET", f"/datasets/{ident}/pictures").json()["pictures"]}
    assert pics["r1.png"]["look"]["baseline"] is True and pics["blue.png"]["look"]["score"] < 0.25
    # marks; suggest (no body) replaces them with the suggestion
    assert w.call("PUT", f"/datasets/{ident}/look/marks", {"marked": ["r2.png"]}).json()["marks"] == ["r2.png"]
    assert w.call("PUT", f"/datasets/{ident}/look/marks", {"marked": ["nope.png"]}, ok=(404,))
    r = w.client.post(f"/api/v1/datasets/{ident}/look/suggest", headers=w.token)
    assert r.status_code == 200 and r.json()["marks"] == ["blue.png"]
    assert w.call("GET", f"/datasets/{ident}/look").json()["marks"] == ["blue.png"]
    assert w.call("GET", f"/datasets/{ident}/pictures").json()["pictures"][0]["look"] is not None
    # move out: plan, apply (its reference leaves the draft), then a same-name file appears and Move all back numbers
    w.change({"face_refs": str(ds / "blue.png")})
    plan = w.call("POST", f"/datasets/{ident}/look/move-out", {"apply": False}).json()
    assert plan["count"] == 1 and plan["captions"] == 1
    out = w.call("POST", f"/datasets/{ident}/look/move-out", {"apply": True, "token": plan["token"]}).json()
    assert out["moved"] == ["blue.png"] and out["draft_rev"] is not None
    assert w.ui.draft().whole_state()["form"]["face_refs"].strip() == ""
    assert (ds / "excluded_by_look" / "blue.txt").is_file() and w.call("GET", f"/datasets/{ident}/look").json()[
        "marks"] == []
    assert w.call("POST", f"/datasets/{ident}/look/move-out", {"apply": False}, ok=(400,)).json()["error"] == "empty"
    pattern(ds / "blue.png", seed=30)  # (a new picture of the same name)
    back = w.call("POST", f"/datasets/{ident}/look/move-back", {}).json()
    assert back["moved"] == ["blue_2.png"] and back["kept"] == [] and (ds / "blue_2.txt").is_file()
    assert not (ds / "excluded_by_look").exists()
    assert w.call("POST", f"/datasets/{ident}/look/move-back", {"x": 1}, ok=(400,))


def test_body_scan_claims_the_gpu_and_lets_it_go(w, monkeypatch):
    ds = faces(w)
    ident = w.ident(ds)
    w.change({"body_device": "cuda:1"})
    route = f"/datasets/{ident}/look/scan"
    body = {"mode": "body", "baselines": ["r1.png"]}
    # held: refused with the classic text, nothing started
    w.ds.gpu_claim = lambda device: ("Not started: cuda:1 is busy (training). Pick another GPU, or the CPU.", None)
    r = w.call("POST", route, body, ok=(409,)).json()
    assert r == {"error": "gpu_busy", "message": "Not started: cuda:1 is busy (training). Pick another GPU, or the CPU."}
    assert w.svc().jobs.running(ident) == []
    # a scan that fails still lets the claim go
    w.ds.gpu_claim = lambda device: (w.claims.append(("claim", device)), (None, "tok-2"))[1]

    def broken(device, progress=None):
        raise RuntimeError("the body model is broken")

    monkeypatch.setattr(w.ds, "look_body_embedder", broken)
    end = w.wait(w.call("POST", route, body).json()["job"]["id"])
    assert end["state"] == "failed" and "broken" in end["error"]
    assert w.claims == [("claim", "cuda:1"), ("release", "tok-2")]
    # a scan that works: on the draft's body device, the device shown in GET look, released once
    w.claims.clear()
    monkeypatch.setattr(w.ds, "look_body_embedder", lambda device, progress=None: (w.embeds.append(device),
                                                                                   colour_embed)[1])
    end = w.wait(w.call("POST", route, body).json()["job"]["id"])
    assert end["state"] == "done" and w.embeds[-1] == "cuda:1"
    assert w.claims == [("claim", "cuda:1"), ("release", "tok-2")]
    look = w.call("GET", f"/datasets/{ident}/look").json()
    assert look["mode"] == "body" and look["device"] == "cuda:1"
    assert w.call("GET", f"/datasets/{ident}/look?mode=face").json()["scores"] == {}
    assert w.call("GET", f"/datasets/{ident}/look?mode=x", ok=(400,))


def test_scan_cancel_between_pictures_and_refusals(w, monkeypatch):
    ds = faces(w)
    ident = w.ident(ds)
    route = f"/datasets/{ident}/look/scan"
    for bad in ({"mode": "hands", "baselines": ["r1.png"]}, {"mode": "face"}, {"mode": "face", "baselines": "r1.png"}):
        assert w.call("POST", route, bad, ok=(400,)).json()["error"] == "bad_request"
    assert w.call("POST", route, {"mode": "face", "baselines": []}, ok=(400,)).json()["error"] == "baselines"
    assert w.call("POST", route, {"mode": "face", "baselines": ["nope.png"]}, ok=(404,))
    assert w.call("POST", route, {"mode": "face", "baselines": ["CON.png"]}, ok=(400,)).json()["error"] == "name"
    assert w.call("POST", f"/datasets/{ident}/look/suggest", {}, ok=(409,)).json()["error"] == "no_scan"
    # a baseline without a face: the classic reason as the job's error
    pattern(ds / "grey.png", seed=1)
    Image.new("RGB", (32, 24), (128, 128, 128)).save(ds / "grey.png")
    end = w.wait(w.call("POST", route, {"mode": "face", "baselines": ["grey.png"]}).json()["job"]["id"])
    assert end["state"] == "failed" and "No face found in baseline grey.png" in end["error"]
    # Cancel stops between pictures; nothing is saved
    gate = threading.Event()

    def slow_embed(path):
        gate.wait(0.05)
        return colour_embed(path)

    monkeypatch.setattr(w.ds, "look_face_embedder", lambda progress=None: slow_embed)
    job = w.call("POST", route, {"mode": "face", "baselines": ["r1.png"]}).json()["job"]
    assert w.call("POST", route, {"mode": "face", "baselines": ["r1.png"]}, ok=(409,)).json()["error"] == "busy"
    w.call("POST", f"/datasets/jobs/{job['id']}/cancel")
    end = w.wait(job["id"])
    assert end["state"] == "cancelled" and not (ds / lookfilter.SCORES_FILE).exists()


def test_slice2_routes_refuse_draft_only_rows_and_busy_datasets(w, tmp_path, monkeypatch):
    loose = tmp_path / "loose"
    pattern(loose / "a.png", seed=1)
    w.change({"datasets": [{"path": str(loose)}]})
    lid = w.ident(loose)
    for method, route, body in (("GET", "/check", None), ("POST", "/check", {}), ("GET", "/look", None),
                                ("POST", "/look/scan", {"mode": "face", "baselines": ["a.png"]}),
                                ("PUT", "/look/marks", {"marked": []}), ("POST", "/look/suggest", {}),
                                ("POST", "/look/move-out", {"apply": False}), ("POST", "/look/move-back", {}),
                                ("POST", "/near-dups/move", {"groups": [{"keep": "a.png", "others": []}],
                                                             "apply": False})):
        r = w.call(method, f"/datasets/{lid}{route}", body, ok=(409,))
        assert r.json()["error"] == "not_added", route
    # a copy running on the dataset: no move, no scan, no check
    ds = faces(w)
    ident = w.ident(ds)
    release = threading.Event()

    def slow(src, dest, progress=None, cancel=None):
        release.wait(10)
        return {"copied": 0, "kept": 0, "ignored": 0}

    monkeypatch.setattr(w.ds, "copy", slow)
    job = w.call("POST", f"/datasets/{ident}/copy-from", {"path": str(loose)}).json()["job"]
    try:
        for method, route, body in (("POST", "/look/move-back", {}), ("POST", "/look/move-out", {"apply": False}),
                                    ("POST", "/check", {})):
            assert w.call(method, f"/datasets/{ident}{route}", body, ok=(409,)).json()["error"] == "busy", route
    finally:
        release.set()
        w.wait(job["id"])


def test_look_gpu_claim_is_the_classic_score_claim(monkeypatch):
    """webui.look_gpu_claim: no claim on the CPU; on a GPU, sf_claim (the start lock, sf_refusal, scoreruns.claim),
    and look_gpu_release lets that token go. The classic look tab's Body scan and the new UI both call these."""
    seen = []
    monkeypatch.setattr(webui, "sf_claim", lambda device: (seen.append(device), (None, "t9"))[1])
    released = []
    monkeypatch.setattr(webui.scoreruns, "release", lambda token=None: released.append(token) or True)
    assert webui.look_gpu_claim("cpu") == (None, None) and seen == []
    assert webui.look_gpu_claim("cuda:0") == (None, "t9") and seen == ["cuda:0"]
    webui.look_gpu_release(None)
    webui.look_gpu_release("t9")
    assert released == ["t9"]
    api = webui.ds_api()
    assert api.gpu_claim("cuda:1") == (None, "t9") and seen[-1] == "cuda:1"
