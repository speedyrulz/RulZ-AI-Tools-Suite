"""Phase 5 (Datasets), round 3 of the review fixes (fixes_5_round3): one test per finding, each red on the code before
the fix. The slice 2 test world (test_app_dsscan: fakes for the models and the GPU claim; no GPU, no network)."""
import gc
import os
import sys
import threading
import weakref
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tests"))

import webui  # noqa: E402
from rulztrainer import lookfilter  # noqa: E402
from rulztrainer.app import datasets, security  # noqa: E402
from test_app_ds_fixes import anna, hf_downloaded, img  # noqa: E402
from test_app_dsscan import colour_embed, faces, w  # noqa: E402,F401


# ---------------------------------------------------------------- 1. the body model is gone before the claim goes


def test_1_no_reference_to_the_body_scorer_survives_until_release(w, monkeypatch):
    ds = faces(w)
    ident = w.ident(ds)
    w.change({"body_device": "cuda:1"})

    class Scorer:  # (a stand-in for DINOv2's scorer)
        def embed(self, path):
            return colour_embed(path)

    refs: list = []

    def embedder(device, progress=None):
        scorer = Scorer()
        refs.append(weakref.ref(scorer))
        return lambda path: scorer.embed(path)

    seen: list = []

    def release(token):
        gc.collect()
        seen.append(refs[0]() is None)

    monkeypatch.setattr(w.ds, "look_body_embedder", embedder)
    w.ds.look_body_drop = lambda device: lookfilter.drop_body("models", device)
    w.ds.gpu_release = release
    job = w.call("POST", f"/datasets/{ident}/look/scan", {"mode": "body", "baselines": ["r1.png"]}).json()["job"]
    assert w.wait(job["id"])["state"] == "done"
    assert seen == [True]


def test_1_also_when_the_scan_fails_half_way(w, monkeypatch):
    ds = faces(w)
    ident = w.ident(ds)
    w.change({"body_device": "cuda:1"})

    class Scorer:
        n = 0

        def embed(self, path):
            self.n += 1
            if self.n == 2:
                raise RuntimeError("a broken picture")
            return colour_embed(path)

    refs: list = []

    def embedder(device, progress=None):
        scorer = Scorer()
        refs.append(weakref.ref(scorer))
        return lambda path: scorer.embed(path)

    seen: list = []
    monkeypatch.setattr(w.ds, "look_body_embedder", embedder)
    w.ds.look_body_drop = lambda device: lookfilter.drop_body("models", device)
    w.ds.gpu_release = lambda token: (gc.collect(), seen.append(refs[0]() is None))
    job = w.call("POST", f"/datasets/{ident}/look/scan", {"mode": "body", "baselines": ["r1.png"]}).json()["job"]
    assert w.wait(job["id"])["state"] == "failed"
    assert seen == [True]


def test_1_the_classic_body_scan_lets_go_of_the_model_before_drop_body():
    """The classic tab's scan runs inside its page (no way to call it alone): its work() is read from the source. Its
    finally clears `embed` before drop_body, and an error's frames are cleared."""
    import ast

    tree = ast.parse((ROOT / "webui.py").read_text(encoding="utf-8"))
    works = [f for f in ast.walk(tree) if isinstance(f, ast.FunctionDef) and f.name == "work"
             and "body_embedder" in ast.unparse(f)]
    assert len(works) == 1
    tries = [t for t in ast.walk(works[0]) if isinstance(t, ast.Try) and t.finalbody]
    fin = ast.unparse(tries[0].finalbody)
    assert "embed = None" in fin and fin.index("embed = None") < fin.index("drop_body")
    assert "shed_frames" in ast.unparse(tries[0].handlers)


def test_1_shed_frames_lets_the_functions_of_a_traceback_go():
    class Model:
        pass

    def fail(m):
        raise RuntimeError("no")

    m = Model()
    ref = weakref.ref(m)
    holder = [lambda: fail(m)]
    try:
        try:
            holder[0]()
        except RuntimeError as err:
            raise ValueError("again") from err
    except ValueError as err:
        out = lookfilter.shed_frames(err)
        assert out is err and err.__traceback__ is None and err.__cause__.__traceback__ is None
    holder = m = None  # noqa: F841
    gc.collect()
    assert ref() is None


# ---------------------------------------------------------------- 2. the HF token is compared under the claim


def test_2_a_change_just_before_the_hf_claim_is_refused(w, monkeypatch):
    hf_downloaded(w)
    folder = w.root / "kiwi"
    (folder / "z1.txt").write_text("my edit", encoding="utf-8")
    plan = w.call("POST", "/datasets/hf/kiwi/download", {"apply": False}).json()
    s = w.svc()
    real_take = s.locks.take
    fetched = len(w.fetches)

    def take(ident, kind, *a, **k):
        if kind == "hf":
            (folder / "z1.txt").write_text("a later edit!", encoding="utf-8")  # (written just before the claim)
        return real_take(ident, kind, *a, **k)

    monkeypatch.setattr(s.locks, "take", take)
    r = w.call("POST", "/datasets/hf/kiwi/download", {"apply": True, "token": plan["token"]}, ok=None)
    assert r.status_code == 409 and r.json()["error"] == "changed", r.text
    assert len(w.fetches) == fetched and (folder / "z1.txt").read_text(encoding="utf-8") == "a later edit!"
    assert s.locks.using(w.ident(folder)) == []


def test_2_a_first_download_still_starts(w, monkeypatch):
    """A zip never unzipped has no folder yet: the classic guard refuses a write into a missing folder of the datasets
    folder, so the check under the mark must not wait on it."""
    monkeypatch.setattr(webui, "DATASETS_ROOT", w.root)
    hf_downloaded(w, "plum")
    assert (w.root / "plum").is_dir()


# ---------------------------------------------------------------- 3. caption writes are atomic


def _replace_spy(monkeypatch, fail_for: str | None = None):
    real = os.replace
    targets: list = []

    def spy(src, dst, *a, **k):
        targets.append(Path(dst).name)
        if fail_for and Path(dst).name == fail_for:
            raise PermissionError(13, "the disk said no")
        return real(src, dst, *a, **k)

    monkeypatch.setattr(os, "replace", spy)
    return targets


def test_3_a_caption_save_is_atomic_and_a_failure_keeps_the_old_file(w, monkeypatch):
    ds = anna(w)
    ident = w.ident(ds)
    targets = _replace_spy(monkeypatch, fail_for="a.txt")
    stamp = datasets.stamp_of(b"a red car")
    r = w.call("PUT", f"/datasets/{ident}/caption/a.png", {"text": "new", "stamp": stamp, "file": "a.txt"}, ok=None)
    assert r.status_code == 500 and "a.txt" in targets
    assert (ds / "a.txt").read_bytes() == b"a red car"
    assert not [p for p in ds.iterdir() if p.name.endswith(".tmp")]
    w.call("PUT", f"/datasets/{ident}/caption/b.png", {"text": "x", "stamp": "none", "file": "b.txt"})
    assert "b.txt" in targets


def test_3_bulk_writes_are_atomic_and_report_a_failure(w, monkeypatch):
    ds = anna(w)
    route = f"/datasets/{w.ident(ds)}/captions/bulk"
    p = w.call("POST", route, {"find": "car", "replace": "bike"}).json()
    targets = _replace_spy(monkeypatch, fail_for="a.txt")
    out = w.call("POST", route, {"find": "car", "replace": "bike", "apply": True, "token": p["token"]}).json()
    assert "c.txt" in targets and out["failed"] == ["a.txt"] and out["count"] == 1
    assert (ds / "a.txt").read_bytes() == b"a red car"


def test_3_undo_keeps_its_copy_when_a_restore_fails(w, monkeypatch):
    ds = anna(w)
    ident = w.ident(ds)
    route = f"/datasets/{ident}/captions/bulk"
    p = w.call("POST", route, {"find": "car", "replace": "bike"}).json()
    w.call("POST", route, {"find": "car", "replace": "bike", "apply": True, "token": p["token"]})
    _replace_spy(monkeypatch, fail_for="c.txt")
    out = w.call("POST", f"/datasets/{ident}/captions/undo").json()
    assert out["restored"] == 1 and out["failed"] == ["sub/c.txt"]
    assert (ds / "a.txt").read_text(encoding="utf-8") == "a red car"
    assert w.call("GET", f"/datasets/{ident}/captions/undo").json()["available"] is True


# ---------------------------------------------------------------- 4. marks are written under a claim


def test_4_a_scan_cannot_start_between_the_marks_check_and_its_write(w, monkeypatch):
    ds = faces(w)
    ident = w.ident(ds)
    s = w.svc()
    scans = w.ui.dataset_scans()
    real = s.writing
    started: dict = {}
    go = threading.Event()

    def slow(path):
        go.wait(5)
        return colour_embed(path)

    monkeypatch.setattr(w.ds, "look_face_embedder", lambda progress=None: slow)

    def writing(e):
        if "scan" not in started:
            try:
                started["scan"] = scans.look_scan(ident, {"mode": "face", "baselines": ["r1.png"]})
            except security.ApiError as err:
                started["scan"] = err.code
        return real(e)

    monkeypatch.setattr(s, "writing", writing)
    try:
        w.call("PUT", f"/datasets/{ident}/look/marks", {"marked": ["r2.png"]}, ok=None)
    finally:
        go.set()
        if isinstance(started.get("scan"), dict):
            w.wait(started["scan"]["id"])
    assert started["scan"] == "busy", started


# ---------------------------------------------------------------- 5. write paths read the list fresh


def test_5_a_write_after_a_folder_left_the_list_is_refused_at_once(w, tmp_path, monkeypatch):
    outside = tmp_path / "elsewhere" / "photos"
    img(outside / "p.png", "cap")
    ident = w.call("POST", "/datasets/add", {"path": str(outside)}).json()["id"]
    s = w.svc()
    monkeypatch.setattr(s, "_root_stamp", lambda: 1)  # (a file system whose folder times do not move)
    w.call("GET", "/datasets")
    webui.unregister_dataset(str(outside), w.root)  # (the classic tab)
    stamp = datasets.stamp_of(b"cap")
    r = w.call("PUT", f"/datasets/{ident}/caption/p.png", {"text": "x", "stamp": stamp, "file": "p.txt"}, ok=None)
    assert r.status_code == 404 and r.json()["error"] == "dataset", r.text
    assert (outside / "p.txt").read_text(encoding="utf-8") == "cap"


# ---------------------------------------------------------------- 6. a malformed check report


def test_6_malformed_near_dup_groups_are_ignored(w):
    ds = faces(w)
    ident = w.ident(ds)
    for groups in (5, "x", [5, None, ["r1.png"]], {"a": 1}):
        w.ds.check_load = lambda folder, cdir="", g=groups: {"duplicates": {"groups": g}, "faces": 7,
                                                             "resolution": [], "warnings": "w", "unreadable": 3}
        out = w.call("GET", f"/datasets/{ident}/check").json()
        assert out["near_dups"] == [] and out["findings"] == [], groups



def test_6_malformed_pairs_and_numbers_are_never_a_500(w):
    ds = faces(w)
    ident = w.ident(ds)
    for pairs in (5, [{}], [[1, 2, "x"]], [[1, 2, 10 ** 400]], [[1, 2, float("nan")]], [[1, 2, float("inf")]]):
        rep = {"duplicates": {"groups": [{"files": ["r1.png", "r2.png"], "pairs": pairs}]},
               "resolution": {"target_mp": float("nan"), "buckets": float("inf")}, "extra": [float("-inf")]}
        w.ds.check_load = lambda folder, cdir="", r=rep: r
        out = w.call("GET", f"/datasets/{ident}/check").json()
        assert out["near_dups"] == [{"pictures": ["r1.png", "r2.png"], "score": 0.0}], pairs
        assert out["resolutions"]["target_mp"] is None and out["report"]["extra"] == [None]


def test_4_two_marks_writes_may_overlap(w, monkeypatch):
    ds = faces(w)
    ident = w.ident(ds)
    s = w.svc()
    real = s.writing
    inner: dict = {}

    def writing(e):
        if "r" not in inner:
            inner["r"] = None  # (once: the inner PUT's own write comes through here too)
            inner["r"] = w.call("PUT", f"/datasets/{ident}/look/marks", {"marked": ["r3.png"]}, ok=None)
        return real(e)

    monkeypatch.setattr(s, "writing", writing)
    outer = w.call("PUT", f"/datasets/{ident}/look/marks", {"marked": ["r2.png"]}, ok=None)
    assert inner["r"].status_code == 200 and outer.status_code == 200, (inner["r"].text, outer.text)
