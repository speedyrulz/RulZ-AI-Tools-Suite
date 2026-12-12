"""Phase 5 (Datasets), the slice 2 review fixes (fixes_5_s2): one test per finding (most red on the code before the
fix; the item 14 tests are new coverage). The slice 2 test world (test_app_dsscan: fake copy detector, fake look
embedders, fake GPU claim; nothing loads a model or touches a GPU)."""
import json
import os
import shutil
import sys
import threading
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tests"))

import webui  # noqa: E402
from rulztrainer import lookfilter  # noqa: E402
from rulztrainer.app import dsscan, security  # noqa: E402
from test_app_ds_fixes import junction  # noqa: E402
from test_app_dsscan import colour_embed, faces, pattern, w  # noqa: E402,F401

BACKSLASH = chr(92)


def scanned(w, ds, mode="face", bases=("r1.png", "r3.png")):
    ident = w.ident(ds)
    job = w.call("POST", f"/datasets/{ident}/look/scan", {"mode": mode, "baselines": list(bases)}).json()["job"]
    assert w.wait(job["id"])["state"] == "done"
    return ident


# ---------------------------------------------------------------- 1. excluded_by_look is a real folder


def test_1_a_linked_excluded_folder_is_refused(w, tmp_path):
    ds = faces(w)
    ident = w.ident(ds)
    out = tmp_path / "outside"
    pattern(out / "x.png", seed=3)
    junction(out, ds / "excluded_by_look")
    r = w.call("POST", f"/datasets/{ident}/look/move-back", {}, ok=None)
    assert r.status_code == 409 and r.json()["error"] == "refused", r.text
    assert (out / "x.png").is_file() and not (ds / "x.png").exists()
    w.call("PUT", f"/datasets/{ident}/look/marks", {"marked": ["r2.png"]})
    r = w.call("POST", f"/datasets/{ident}/look/move-out", {"apply": False}, ok=None)
    assert r.status_code == 409 and r.json()["error"] == "refused"


def test_1_move_back_leaves_a_link_inside_excluded(tmp_path):
    root = tmp_path / "ds"
    (root / "excluded_by_look").mkdir(parents=True)
    out = tmp_path / "outside"
    pattern(out / "y.png", seed=4)
    junction(out, root / "excluded_by_look" / "j")
    moved, errors = lookfilter.move_back(root)
    assert moved == [] and errors and (out / "y.png").is_file()


# ---------------------------------------------------------------- 2. move back never meets an old caption


def test_2_move_back_picks_a_stem_whose_captions_are_free(tmp_path):
    root = tmp_path / "ds"
    pattern(root / "excluded_by_look" / "a.png", seed=5, caption="mine")
    (root / "a.txt").write_text("other", encoding="utf-8")  # (a caption without its picture, left here)
    moved, errors = lookfilter.move_back(root)
    assert errors == [] and [Path(p).name for p in moved] == ["a_2.png"]
    assert (root / "a_2.txt").read_text(encoding="utf-8") == "mine"
    assert (root / "a.txt").read_text(encoding="utf-8") == "other" and not (root / "a.png").exists()


# ---------------------------------------------------------------- 3. partial moves count what moved


def test_3_a_caption_that_cannot_follow_does_not_hide_the_moved_picture(tmp_path, monkeypatch):
    root = tmp_path / "ds"
    pattern(root / "b.png", seed=6, caption="b caption")
    real = shutil.move

    def picky(src, dst):
        if str(src).endswith(".txt"):
            raise PermissionError(13, "locked")
        return real(src, dst)

    monkeypatch.setattr(lookfilter.shutil, "move", picky)
    moved, errors = lookfilter.move_out(root, [root / "b.png"])
    assert moved == [str(root / "b.png")] and any("b.txt" in e for e in errors)


def test_3_refs_leave_the_draft_for_what_moved_before_a_refusal(w, monkeypatch):
    ds = faces(w)
    ident = scanned(w, ds)
    w.change({"face_refs": str(ds / "r2.png") + "\n" + str(ds / "r4.png")})
    w.call("PUT", f"/datasets/{ident}/look/marks", {"marked": ["r2.png", "r4.png"]})
    plan = w.call("POST", f"/datasets/{ident}/look/move-out", {"apply": False}).json()
    s = w.svc()
    real = s.writing
    calls = {"n": 0}

    def flaky(e):
        calls["n"] += 1
        if calls["n"] == 2:
            raise security.ApiError(409, "busy", "Deleting is running on this dataset.")
        return real(e)

    monkeypatch.setattr(s, "writing", flaky)
    r = w.call("POST", f"/datasets/{ident}/look/move-out", {"apply": True, "token": plan["token"]}, ok=(409,))
    assert r.json()["error"] == "busy"
    assert (ds / "excluded_by_look" / "r2.png").is_file()
    assert w.ui.draft().whole_state()["form"]["face_refs"].splitlines() == [str(ds / "r4.png")]


# ---------------------------------------------------------------- 4. near-identical requests


def test_4_near_dup_request_cross_names_and_changed_pictures(w):
    ds = faces(w)
    ident = w.ident(ds)
    w.wait(w.call("POST", f"/datasets/{ident}/check", {}).json()["job"]["id"])
    route = f"/datasets/{ident}/near-dups/move"
    cross = [{"keep": "r0.png", "others": ["r0_copy.png"]}, {"keep": "r0_copy.png", "others": ["r0.png"]}]
    assert w.call("POST", route, {"groups": cross, "apply": False}, ok=(400,)).json()["error"] == "bad_request"
    st = (ds / "r0_copy.png").stat()
    os.utime(ds / "r0_copy.png", ns=(st.st_atime_ns, st.st_mtime_ns + 3_000_000_000))
    r = w.call("POST", route, {"groups": [{"keep": "r0.png", "others": ["r0_copy.png"]}], "apply": False}, ok=(409,))
    assert r.json() == {"error": "changed", "message": dsscan.CHANGED_SINCE_CHECK}


# ---------------------------------------------------------------- 5. only pictures are marked


def test_5_only_pictures_can_be_marked(w):
    ds = faces(w)
    ident = w.ident(ds)
    assert w.call("PUT", f"/datasets/{ident}/look/marks", {"marked": ["r1.txt"]}, ok=(400,)).json()["error"] == \
        "name"
    (ds / ".rulz_cache").mkdir(exist_ok=True)
    dsscan.marks_path(ds).write_text(json.dumps({"mode": "face", "marks": {"face": ["r1.txt", "r2.png"]}}),
                                     encoding="utf-8")
    assert w.call("GET", f"/datasets/{ident}/look").json()["marks"] == ["r2.png"]


# ---------------------------------------------------------------- 6. untrusted saved files


def test_6_untrusted_scores_and_marks_are_checked_before_any_file_call(w, monkeypatch):
    ds = faces(w)
    ident = w.ident(ds)
    unc = BACKSLASH * 2 + "nas-box" + BACKSLASH + "share" + BACKSLASH + "x.png"
    (ds / lookfilter.SCORES_FILE).write_text(
        '{"baselines": ["r1.png", "' + unc.replace(BACKSLASH, BACKSLASH * 2) + '"], "median": "x", "cutoff": NaN, '
        '"scores": {"' + unc.replace(BACKSLASH, BACKSLASH * 2) + '": 0.5, "../nas-box.png": 0.4, "r1.png": 0.9, '
        '"r2.png": "0.3", "r3.png": NaN, "r4.png": 0.8, "r0.png": 0.85, "blue.png": 0.1}, "stamps": []}',
        encoding="utf-8")
    (ds / lookfilter.BODY_SCORES_FILE).write_text('{"scores": ["r1.png"], "baselines": {"a": 1}}', encoding="utf-8")
    (ds / ".rulz_cache").mkdir(exist_ok=True)
    dsscan.marks_path(ds).write_text(json.dumps({"mode": "face", "marks": {"face": [unc, "../nas-box.png"],
                                                                           "body": "x"}}), encoding="utf-8")
    looked: list = []

    def recorder(name, real):
        def fn(path, *a, **k):
            if "nas-box" in str(path).lower():
                looked.append((name, str(path)))
                raise OSError("a network path was touched")
            return real(path, *a, **k)
        return fn

    for mod, name in ((os, "stat"), (os, "lstat"), (os, "scandir"), (os.path, "realpath"), (os.path, "isdir"),
                      (os.path, "exists"), (os.path, "isfile")):
        monkeypatch.setattr(mod, name, recorder(f"{mod.__name__}.{name}", getattr(mod, name)))
    look = w.call("GET", f"/datasets/{ident}/look").json()
    assert set(look["scores"]) == {"r1.png", "r4.png", "r0.png", "blue.png"} and look["baselines"] == ["r1.png"]
    assert look["marks"] == []
    w.call("GET", f"/datasets/{ident}/look?mode=body")
    w.call("GET", f"/datasets/{ident}/pictures")
    assert looked == []
    saved = lookfilter.save_scores(ds, [ds / "r1.png"], {str(ds / "r1.png"): 0.9, str(ds / "r2.png"): float("nan")})
    text = Path(saved).read_text(encoding="utf-8")
    assert "NaN" not in text and "r2.png" not in json.loads(text)["scores"]


# ---------------------------------------------------------------- 7. cancel at the edges of a scan


def test_7_a_cancel_during_the_last_picture_saves_nothing(w, monkeypatch):
    ds = faces(w)
    ident = w.ident(ds)
    s = w.svc()
    n = {"calls": 0}
    total = 2 + len(list(ds.glob("*.png")))  # (2 baselines, then every picture)

    def embed(path):
        n["calls"] += 1
        if n["calls"] == total:
            for j in s.jobs.running(ident):
                s.jobs.cancel(j["id"])
        return colour_embed(path)

    monkeypatch.setattr(w.ds, "look_face_embedder", lambda progress=None: embed)
    job = w.call("POST", f"/datasets/{ident}/look/scan", {"mode": "face", "baselines": ["r1.png", "r3.png"]}).json()
    end = w.wait(job["job"]["id"])
    assert end["state"] == "cancelled" and not (ds / lookfilter.SCORES_FILE).exists()


def test_7_a_cancel_during_the_model_load_lets_the_claim_go(w, monkeypatch):
    ds = faces(w)
    ident = w.ident(ds)
    s = w.svc()
    w.change({"body_device": "cuda:1"})

    def loading(device, progress=None):
        for j in s.jobs.running(ident):
            s.jobs.cancel(j["id"])
        return lambda path: (_ for _ in ()).throw(AssertionError("embedded after a cancel"))

    monkeypatch.setattr(w.ds, "look_body_embedder", loading)
    w.ds.look_body_drop = lambda device: w.claims.append(("drop", device))
    job = w.call("POST", f"/datasets/{ident}/look/scan", {"mode": "body", "baselines": ["r1.png"]}).json()
    end = w.wait(job["job"]["id"])
    assert end["state"] == "cancelled"
    assert w.claims == [("claim", "cuda:1"), ("drop", "cuda:1"), ("release", "tok-1")]


# ---------------------------------------------------------------- 8. move out names its kind


def test_8_move_out_takes_the_mode_and_names_it(w):
    ds = faces(w)
    ident = w.ident(ds)
    (ds / ".rulz_cache").mkdir(exist_ok=True)
    dsscan.marks_path(ds).write_text(json.dumps({"mode": "face", "marks": {"face": ["r2.png"],
                                                                           "body": ["r3.png", "r4.png"]}}),
                                     encoding="utf-8")
    plan = w.call("POST", f"/datasets/{ident}/look/move-out", {"apply": False, "mode": "body"}).json()
    assert plan["count"] == 2 and "marked in the Body scan" in plan["text"]
    face = w.call("POST", f"/datasets/{ident}/look/move-out", {"apply": False, "mode": "face"}).json()
    assert face["count"] == 1 and "Face scan" in face["text"] and face["token"] != plan["token"]


# ---------------------------------------------------------------- 9 and 14. the body model goes before the claim


def test_9_14_body_model_dropped_before_the_claim_goes_done_failed_cancelled(w, monkeypatch):
    ds = faces(w)
    ident = w.ident(ds)
    w.change({"body_device": "cuda:1"})
    w.ds.look_body_drop = lambda device: w.claims.append(("drop", device))
    route = f"/datasets/{ident}/look/scan"
    body = {"mode": "body", "baselines": ["r1.png"]}
    # done
    end = w.wait(w.call("POST", route, body).json()["job"]["id"])
    assert end["state"] == "done"
    assert w.claims == [("claim", "cuda:1"), ("drop", "cuda:1"), ("release", "tok-1")]
    # failed
    w.claims.clear()

    def broken(device, progress=None):
        raise RuntimeError("the body model is broken")

    monkeypatch.setattr(w.ds, "look_body_embedder", broken)
    assert w.wait(w.call("POST", route, body).json()["job"]["id"])["state"] == "failed"
    assert w.claims == [("claim", "cuda:1"), ("drop", "cuda:1"), ("release", "tok-1")]
    # cancelled mid-scan: cancel once the first picture was embedded
    w.claims.clear()
    first, go = threading.Event(), threading.Event()

    def slow(path):
        first.set()
        go.wait(5)
        return colour_embed(path)

    monkeypatch.setattr(w.ds, "look_body_embedder", lambda device, progress=None: slow)
    before = (ds / lookfilter.BODY_SCORES_FILE).read_bytes()  # (the done scan's)
    job = w.call("POST", route, body).json()["job"]
    assert first.wait(5)
    w.call("POST", f"/datasets/jobs/{job['id']}/cancel")
    go.set()
    assert w.wait(job["id"])["state"] == "cancelled" and (ds / lookfilter.BODY_SCORES_FILE).read_bytes() == before
    assert w.claims == [("claim", "cuda:1"), ("drop", "cuda:1"), ("release", "tok-1")]


def test_9_drop_body_forgets_the_scorer():
    lookfilter._BODY[("models", "cuda:7")] = object()
    assert lookfilter.drop_body("models", "cuda:7") is True and ("models", "cuda:7") not in lookfilter._BODY
    assert lookfilter.drop_body("models", "cuda:7") is False


# ---------------------------------------------------------------- 10. marks wait for moves and scans


def test_10_marks_and_suggest_refused_while_a_scan_runs(w, monkeypatch):
    ds = faces(w)
    ident = scanned(w, ds)
    go = threading.Event()

    def slow(path):
        go.wait(5)
        return colour_embed(path)

    monkeypatch.setattr(w.ds, "look_face_embedder", lambda progress=None: slow)
    job = w.call("POST", f"/datasets/{ident}/look/scan", {"mode": "face", "baselines": ["r1.png"]}).json()["job"]
    try:
        assert w.call("PUT", f"/datasets/{ident}/look/marks", {"marked": ["r2.png"]}, ok=(409,)).json()["error"] == \
            "busy"
        assert w.call("POST", f"/datasets/{ident}/look/suggest", {}, ok=(409,)).json()["error"] == "busy"
    finally:
        go.set()
        w.wait(job["id"])


# ---------------------------------------------------------------- 11. one cutoff


def test_11_suggested_comes_from_the_cutoff_answered(w):
    ds = faces(w)
    ident = w.ident(ds)
    scores = {"r0.png": 0.9, "r1.png": 0.88, "r2.png": 0.86, "r3.png": 0.84, "r4.png": 0.5, "blue.png": 0.1}
    (ds / lookfilter.SCORES_FILE).write_text(json.dumps({"baselines": ["r1.png"], "median": 0.5, "cutoff": 0.95,
                                                         "scores": scores}), encoding="utf-8")
    look = w.call("GET", f"/datasets/{ident}/look").json()
    cut = look["cutoff"]
    want = sorted(n for n, s in look["scores"].items() if s is not None and s < cut and n not in look["baselines"])
    assert look["suggested"] == want and cut != 0.95


# ---------------------------------------------------------------- 12. findings drop pictures that are gone


def test_12_unreadable_and_upscaled_drop_gone_pictures(w):
    ds = faces(w)
    ident = w.ident(ds)
    w.ds.check_load = lambda folder, cdir="": {"unreadable": ["gone.png", "r1.png"], "faces": {"available": False},
                                               "resolution": {"upscaled": [["gone.png", 2.0], ["r2.png", 1.5]],
                                                              "target_mp": 1.0}}
    out = w.call("GET", f"/datasets/{ident}/check").json()
    bad = next(f for f in out["findings"] if f["kind"] == "unreadable")
    up = next(f for f in out["findings"] if f["kind"] == "upscaled")
    assert bad["pictures"] == ["r1.png"] and up["pictures"] == ["r2.png"]
    assert out["resolutions"]["upscaled"] == [["r2.png", 1.5]]


# ---------------------------------------------------------------- 13. parsed once, a page stats its own pictures


def test_13_scores_parsed_once_and_a_page_looks_at_its_names_only(w, monkeypatch):
    ds = faces(w)
    scanned(w, ds)
    loads = {"n": 0}
    real = lookfilter.load_scores
    monkeypatch.setattr(lookfilter, "load_scores", lambda *a, **k: (loads.__setitem__("n", loads["n"] + 1),
                                                                    real(*a, **k))[1])
    dsscan.scan_of(ds, "face")
    dsscan.scan_of(ds, "face")
    assert loads["n"] <= 1
    stats: list = []
    real_stat = Path.stat

    def counting(self, *a, **k):
        if self.suffix == ".png":
            stats.append(self.name)
        return real_stat(self, *a, **k)

    monkeypatch.setattr(Path, "stat", counting)
    got = dsscan.look_map(ds, ["r1.png"])
    assert set(got) == {"r1.png"} and set(stats) <= {"r1.png"}


# ---------------------------------------------------------------- 14. the real claim path, no GPU


def test_14_the_scan_claim_goes_through_the_real_sf_refusal(w, monkeypatch, tmp_path):
    ds = faces(w)
    ident = w.ident(ds)
    real = webui.ds_api(root=w.root)
    w.ds.gpu_claim, w.ds.gpu_release = real.gpu_claim, real.gpu_release
    monkeypatch.setattr(webui, "sf_root", lambda: tmp_path / "sf")
    monkeypatch.setattr(webui, "lt_live_test", lambda: None)
    monkeypatch.setattr(webui, "lt_current_job_gpus", lambda devs: {"cuda:1": "training"})  # (a fake training state)
    monkeypatch.setattr(webui, "it_busy_gpus", lambda devs: {})
    w.change({"body_device": "cuda:1"})
    r = w.call("POST", f"/datasets/{ident}/look/scan", {"mode": "body", "baselines": ["r1.png"]}, ok=(409,)).json()
    assert r["error"] == "gpu_busy" and "busy (training)" in r["message"]
    assert w.svc().jobs.running(ident) == [] and w.svc().locks.using(ident) == []
    # a free GPU: the real scoreruns claim is held during the scan and gone after it
    w.change({"body_device": "cuda:0"})
    w.ds.look_body_drop = lambda device: None
    seen = {}
    go = threading.Event()

    def slow(path):
        seen.setdefault("held", webui.scoreruns.holder(webui.sf_root()))
        go.wait(5)
        return colour_embed(path)

    monkeypatch.setattr(w.ds, "look_body_embedder", lambda device, progress=None: slow)
    job = w.call("POST", f"/datasets/{ident}/look/scan", {"mode": "body", "baselines": ["r1.png"]}).json()["job"]
    for _ in range(500):
        if "held" in seen:
            break
        time.sleep(0.01)
    go.set()
    assert w.wait(job["id"])["state"] == "done"
    assert seen.get("held") is not None and webui.scoreruns.holder(webui.sf_root()) is None
