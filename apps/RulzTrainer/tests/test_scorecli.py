"""The scoring command (python -m rulztrainer.scorecli): request checking, reference sampling, the combined score's null
rule, the baseline zero point, groups equal to core.summarize, missing models (no scorer is built), the second face
off without its model, events apart from a library's print (run as a subprocess), the stdin watch and the atomic
result. Stand-in scorers: no models are loaded."""
import json
import os
import subprocess
import sys
import textwrap
import time
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from rulztrainer import scorecli  # noqa: E402
from rulztrainer.facesim import FaceScore, expand_refs  # noqa: E402

FACE = {"a.png": 60.0, "b.png": 40.0, "c.png": None, "d.png": 55.0, "base1.png": 20.0, "base2.png": 24.0,
        "ref1.png": 70.0, "ref2.png": 66.0}
BODY = {"a.png": 85.0, "b.png": None, "c.png": 83.0, "d.png": 84.0, "base1.png": 81.0, "base2.png": 83.0}
GOLD = {"a.png": 50.0, "b.png": 30.0, "d.png": 45.0, "base1.png": 10.0, "base2.png": 14.0}
PRESENT = {"face": {"present": True, "mb": 300}, "secondFace": {"present": True, "mb": 460},
           "body": {"present": True, "mb": 380}}


class FakeFace:
    def __init__(self):
        self.refs, self.ref_self_similarity = [], None
        self.gold = self.gold_refs = self.gold_self_similarity = None
        self.progress = None

    def set_gold(self, embedder):
        self.gold = embedder
        self.gold_refs = np.zeros((len(self.refs), 4), np.float32)
        self.gold_self_similarity = 0.6 if len(self.refs) >= 2 else None

    def set_references(self, paths):
        paths = expand_refs(paths)
        self.refs = [(str(p), None) for p in paths]
        self.ref_self_similarity = 0.68 if len(paths) >= 2 else None
        return [{"image": str(p), "faces": 1} for p in paths]

    def score(self, image, step=0, prompt_index=0, gold=False, qc=False):
        if not Path(image).is_file():
            raise FileNotFoundError(image)
        v = FACE.get(Path(image).name)
        s = FaceScore(step, str(image), prompt_index, 0 if v is None else 1, None if v is None else v / 100, v,
                      self.refs[0][0] if v is not None else None)
        if gold and self.gold is not None and v is not None:
            s.gold_percent = GOLD.get(Path(image).name)
            s.gold_cosine = None if s.gold_percent is None else s.gold_percent / 100
        return s


class FakeBody:
    def __init__(self):
        self.refs, self.ref_count, self.ref_self_similarity = [], 0, None
        self.progress = None

    @property
    def ready(self):
        return bool(self.refs)

    def window(self, path):
        return path

    def set_references(self, paths):
        paths = expand_refs(paths)
        for p in paths:
            self.window(p)
        self.refs = [(str(p), None) for p in paths]
        self.ref_count = len(paths)
        self.ref_self_similarity = 0.9 if len(paths) >= 2 else None
        return [{"image": str(p), "person": True, "used": True, "cover": 1.0} for p in paths]

    def score(self, path):
        v = BODY.get(Path(path).name)
        return (v, self.ref_count) if v is not None else (None, 0)


@pytest.fixture(scope="module")
def core():
    return scorecli._load_core()


@pytest.fixture
def world(monkeypatch, tmp_path, core):
    """Stand-in scorers, every model present, events collected in a list; returns a helper to run a request."""
    built = []
    face, body = FakeFace(), FakeBody()

    def face_model(*a, **k):
        built.append("face")
        return face

    def body_model(*a, **k):
        built.append("body")
        return body

    def gold_model(*a, **k):
        built.append("gold")
        return object()

    monkeypatch.setattr(core, "face_model", face_model)
    monkeypatch.setattr(core, "body_model", body_model)
    monkeypatch.setattr(core, "gold_model", gold_model)
    monkeypatch.setattr(scorecli, "_load_core", lambda: core)
    wanted = []
    monkeypatch.setattr(scorecli, "_require_libraries", lambda face=True, body=True: wanted.append((face, body)))
    monkeypatch.setattr(scorecli, "check_models", lambda d: json.loads(json.dumps(PRESENT)))
    events = []
    monkeypatch.setattr(scorecli, "_sink", events)
    for name in list(FACE):
        Image.new("RGB", (8, 8), (100, 120, 140)).save(tmp_path / name)
    (tmp_path / "refs").mkdir()
    for name in ("ref1.png", "ref2.png"):
        (tmp_path / name).replace(tmp_path / "refs" / name)

    class World:
        pass

    w = World()
    w.dir, w.events, w.built, w.core, w.libs = tmp_path, events, built, core, wanted

    def request(images, **extra):
        req = {"contract": 1, "faceReferences": [str(tmp_path / "refs")], "bodyReferences": [str(tmp_path / "refs")],
               "maxReferences": 24, "secondFace": True, "images": images}
        req.update(extra)
        return req

    def img(name, group="0", baseline=False, id=None):
        return {"id": id or name, "path": str(tmp_path / name), "group": group, "baseline": baseline}

    def run(req):
        (tmp_path / "req.json").write_text(json.dumps(req), encoding="utf-8")
        code = scorecli.main(["score", "--request", str(tmp_path / "req.json"), "--out", str(tmp_path / "out.json")])
        out = tmp_path / "out.json"
        return code, (json.loads(out.read_text(encoding="utf-8")) if out.is_file() else None)

    w.request, w.img, w.run = request, img, run
    return w


# ---------------------------------------------------------------- request and sampling


def test_request_checking_names_the_problem():
    good = {"contract": 1, "faceReferences": ["x"], "bodyReferences": [], "images": [
        {"id": "0", "path": "p.png", "group": "0", "baseline": False}]}
    out = scorecli.check_request(good)
    assert out["maxReferences"] == 24 and out["secondFace"] is True and out["images"][0]["group"] == "0"
    bad = [
        ([], "object"),
        ({**good, "contract": 2}, "contract"),
        ({**good, "contract": True}, "contract"),
        ({**good, "faceReferences": "x"}, "faceReferences"),
        ({**good, "maxReferences": 0}, "maxReferences"),
        ({**good, "secondFace": "yes"}, "secondFace"),
        ({**good, "images": []}, "images"),
        ({**good, "images": [{"id": str(i), "path": "p"} for i in range(401)]}, "images"),
        ({**good, "images": [{"id": "0"}]}, "id"),
        ({**good, "images": [{"id": "0", "path": "p"}, {"id": "0", "path": "q"}]}, "twice"),
        ({**good, "images": [{"id": "0", "path": "p", "baseline": "no"}]}, "baseline"),
    ]
    for req, word in bad:
        with pytest.raises(scorecli.Fail) as e:
            scorecli.check_request(req)
        assert e.value.code == "bad-request" and word in e.value.message


def test_samples_evenly_with_first_and_last():
    items = list(range(62))
    got = scorecli.sample_evenly(items, 24)
    assert len(got) == 24 and got[0] == 0 and got[-1] == 61 and got == sorted(set(got))
    assert scorecli.sample_evenly(items[:5], 24) == items[:5]
    assert scorecli.sample_evenly(items, 1) == [0] and scorecli.sample_evenly(items, 2) == [0, 61]


# ---------------------------------------------------------------- scoring through the stand-ins


def test_scores_groups_and_the_null_overall_rule(world, core):
    w = world
    images = [w.img("a.png", "g1"), w.img("b.png", "g1"), w.img("c.png", "g2"), w.img("d.png", "g2")]
    code, res = w.run(w.request(images))
    assert code == 0 and w.events[-1] == {"event": "done"}
    assert res["contract"] == 1 and res["secondFace"] is True and res["zeroPoint"] == "default"
    assert res["references"] == {"faceFound": 2, "faceGiven": 2, "faceUsed": 2, "bodyFound": 2, "bodyGiven": 2,
                                 "bodyUsed": 2}
    assert res["weights"] == {"face": 0.7, "body": 0.3} and len(res["signature"]) == 40
    by_id = {r["id"]: r for r in res["images"]}
    # c.png has no face: its overall is null, never its body score (83 raw)
    assert by_id["c.png"]["face"] is None and by_id["c.png"]["overall"] is None
    assert by_id["c.png"]["overallSecond"] is None and by_id["c.png"]["faceNote"] == "no face"
    assert by_id["c.png"]["body"] is not None and by_id["c.png"]["faces"] == 0
    # b.png has a face and no body: the face alone, as in core
    assert by_id["b.png"]["body"] is None and by_id["b.png"]["overall"] == pytest.approx(by_id["b.png"]["face"], abs=0.01)
    a = by_id["a.png"]
    assert a["overall"] == pytest.approx(core.combine(a["face"], a["body"], 0.7, 0.3), abs=0.02)
    assert a["overallSecond"] == pytest.approx(core.combine(a["secondFace"], a["body"], 0.7, 0.3), abs=0.02)
    # the groups are core.summarize over the group's pictures
    refs = core.build_references([str(w.dir / "refs")], [str(w.dir / "refs")], gold="adaface", models_dir="m",
                                 body_device="cpu")
    rows = core.score_rows(refs, [(n, w.dir / n) for n in ("a.png", "b.png")])
    scale = core.build_scale(refs)
    core.apply_scale(rows, scale)
    s = core.summarize(rows, scale)
    g1 = next(g for g in res["groups"] if g["group"] == "g1")
    assert g1["pictures"] == 2 and g1["withFace"] == 2
    assert g1["face"] == pytest.approx(s["face"], abs=0.01) and g1["body"] == pytest.approx(s["body"], abs=0.01)
    assert g1["secondFace"] == pytest.approx(s["gold"], abs=0.01) and g1["overall"] == pytest.approx(s["overall"], abs=0.01)
    assert g1["min"] == pytest.approx(s["overall_min"], abs=0.01) and g1["max"] == pytest.approx(s["overall_max"], abs=0.01)
    g2 = next(g for g in res["groups"] if g["group"] == "g2")
    assert g2["pictures"] == 2 and g2["withFace"] == 1 and g2["overall"] is not None
    # a group whose pictures have no face at all: no overall
    code, res = w.run(w.request([w.img("c.png", "z")]))
    assert res["groups"][0]["face"] is None and res["groups"][0]["overall"] is None
    assert res["groups"][0]["min"] is None and res["groups"][0]["body"] is not None


def test_baseline_pictures_set_the_zero_point(world, core):
    w = world
    images = [w.img("base1.png", "g", True), w.img("base2.png", "g", True), w.img("a.png", "g"), w.img("d.png", "g")]
    code, res = w.run(w.request(images))
    assert code == 0 and res["zeroPoint"] == "baseline"
    assert res["scale"]["face"][0] == pytest.approx(22.0)  # the mean of the baseline pictures' raw face scores
    assert res["scale"]["body"][0] == pytest.approx(82.0) and res["scale"]["secondFace"][0] == pytest.approx(12.0)
    g = res["groups"][0]
    assert g["pictures"] == 2  # the baseline pictures are not the group's
    code, res2 = w.run(w.request([w.img("a.png", "g"), w.img("d.png", "g")]))
    assert res2["zeroPoint"] == "default" and res2["signature"] != res["signature"]
    # a group made only of baseline pictures is summarized over all of them
    code, res3 = w.run(w.request([w.img("base1.png", "g", True), w.img("base2.png", "g", True)]))
    assert res3["groups"][0]["pictures"] == 2 and res3["zeroPoint"] == "baseline"


def test_a_picture_that_cannot_be_opened_is_null_and_the_run_goes_on(world):
    w = world
    images = [w.img("a.png"), {"id": "gone", "path": str(w.dir / "nothing.png"), "group": "0", "baseline": False},
              w.img("d.png")]
    code, res = w.run(w.request(images))
    assert code == 0
    gone = res["images"][1]
    assert gone["face"] is None and gone["overall"] is None and gone["faces"] == 0 and "open" in gone["faceNote"]
    assert res["images"][0]["overall"] is not None and res["images"][2]["overall"] is not None
    assert any("could not be opened" in n for n in res["notes"])
    progress = [e for e in w.events if e["event"] == "progress" and e["step"] == "Scoring the pictures"]
    assert progress[-1]["done"] == progress[-1]["total"] == 3 and len(progress) >= 3


def test_missing_models_build_nothing(world, monkeypatch):
    w = world
    for gone in ("face", "body"):
        files = json.loads(json.dumps(PRESENT))
        files[gone]["present"] = False
        monkeypatch.setattr(scorecli, "check_models", lambda d, files=files: files)
        w.events.clear()
        code, res = w.run(w.request([w.img("a.png")]))
        assert code == 2 and res is None and w.built == []
        errors = [e for e in w.events if e["event"] == "error"]
        assert len(errors) == 1 and errors[0]["code"] == "missing-models" and errors[0]["message"].endswith(".")


def test_a_missing_second_face_turns_gold_off(world, monkeypatch):
    w = world
    files = json.loads(json.dumps(PRESENT))
    files["secondFace"]["present"] = False
    monkeypatch.setattr(scorecli, "check_models", lambda d: files)
    code, res = w.run(w.request([w.img("a.png"), w.img("d.png")]))
    assert code == 0 and "gold" not in w.built
    assert res["secondFace"] is False and res["scale"]["secondFace"] is None
    assert all(r["secondFace"] is None and r["overallSecond"] is None for r in res["images"])
    assert any("second face" in n for n in res["notes"]) and res["images"][0]["overall"] is not None


def test_no_references_and_bad_requests_are_error_events(world):
    w = world
    code, res = w.run(w.request([w.img("a.png")], faceReferences=[str(w.dir / "none")], bodyReferences=[]))
    assert code == 2 and res is None
    assert w.events[-1]["event"] == "error" and w.events[-1]["code"] == "no-references"
    w.events.clear()
    (w.dir / "req.json").write_text("{not json", encoding="utf-8")
    assert scorecli.main(["score", "--request", str(w.dir / "req.json"), "--out", str(w.dir / "o.json")]) == 2
    assert w.events[-1]["code"] == "bad-request"
    w.events.clear()
    assert scorecli.main(["score"]) == 2 and w.events[-1]["code"] == "bad-request"
    w.events.clear()
    assert scorecli.main(["nonsense"]) == 2 and w.events[-1]["code"] == "bad-request"


def test_a_broken_scorer_is_a_failed_event_not_a_traceback(world, core, monkeypatch, capsys):
    def boom(*a, **k):
        raise RuntimeError("mediapipe is broken")

    monkeypatch.setattr(core, "body_model", boom)
    code, res = world.run(world.request([world.img("a.png")]))
    assert code == 2 and res is None
    err = world.events[-1]
    assert err["event"] == "error" and err["code"] == "failed" and "mediapipe is broken" in err["message"]
    assert "\n" not in err["message"] and "Traceback" in capsys.readouterr().err


def test_progress_is_reported_per_reference_and_repeated(world):
    w = world
    # the body references are counted through the scorer's window()
    code, res = w.run(w.request([w.img("a.png")]))
    steps = [e for e in w.events if e["event"] == "progress" and e["step"] == "Reading the body reference photos"]
    assert [e["done"] for e in steps] == [0, 1] and all(e["total"] == 2 for e in steps)
    # the heartbeat repeats the current step while nothing new happens
    events = []
    scorecli._sink = events
    p = scorecli.Progress(interval=0.2)
    p.start()
    p.set("Loading the face model")
    time.sleep(1.0)
    p.stop()
    assert len([e for e in events if e["step"] == "Loading the face model"]) >= 3
    scorecli.Progress().callback("finding the faces in the face references (3 of 24)", 0.1)
    assert events[-1] == {"event": "progress", "step": "Finding the faces in the face references (3 of 24)",
                          "done": 2, "total": 24}


def test_the_result_is_written_atomically(tmp_path, monkeypatch):
    out = tmp_path / "sub" / "result.json"
    scorecli.write_json_atomic(out, {"a": 1})
    scorecli.write_json_atomic(out, {"a": 2, "name": "é"})
    assert json.loads(out.read_text(encoding="utf-8")) == {"a": 2, "name": "é"}
    assert [p.name for p in out.parent.iterdir()] == ["result.json"]

    def fail(*a):
        raise OSError("disk")

    monkeypatch.setattr(os, "replace", fail)
    with pytest.raises(OSError):
        scorecli.write_json_atomic(out, {"a": 3})
    assert json.loads(out.read_text(encoding="utf-8")) == {"a": 2, "name": "\u00e9"}  # the old file is whole
    assert [p.name for p in out.parent.iterdir()] == ["result.json"]


# ---------------------------------------------------------------- as a process


def _driver(tmp_path: Path, body: str) -> Path:
    path = tmp_path / "driver.py"
    path.write_text("import json, os, sys, time\nsys.path.insert(0, %r)\nfrom rulztrainer import scorecli as s\n"
                    % str(ROOT) + textwrap.dedent(body), encoding="utf-8")
    return path


def _run(args, **kw):
    env = {k: v for k, v in os.environ.items() if k not in ("CUDA_VISIBLE_DEVICES", "HF_HUB_OFFLINE")}
    env["PYTHONUTF8"] = "1"
    return subprocess.run([sys.executable, *map(str, args)], capture_output=True, cwd=ROOT, env=env, timeout=120, **kw)


def test_events_stay_apart_from_a_librarys_print(tmp_path):
    from rulztrainer import __version__

    driver = _driver(tmp_path, """
        import json
        files = %r
        def noisy(models_dir):
            print("library says hello")
            os.write(1, b"raw write to fd 1\\n")
            return files
        s.check_models = noisy
        argv = sys.argv[1:]
        s._bootstrap(argv)
        code = s.main(argv)
        sys.stderr.flush()
        os._exit(code)
    """ % PRESENT)
    r = _run([driver, "check"])
    lines = r.stdout.decode("utf-8").splitlines()
    assert r.returncode == 0
    assert lines and all(line.startswith("@rulz-score ") for line in lines), lines
    first = json.loads(lines[0][len("@rulz-score "):])
    assert first["event"] == "check" and first["contract"] == 1 and first["version"] == __version__
    assert first["models"]["face"] == {"present": True, "mb": 300}
    assert "library says hello" in r.stderr.decode("utf-8") and "raw write to fd 1" in r.stderr.decode("utf-8")


def test_the_environment_is_set_before_anything_loads(tmp_path):
    driver = _driver(tmp_path, """
        s.check_models = lambda d: %r
        for command in ("score", "download", "check"):
            os.environ["HF_HUB_OFFLINE"] = "0"
            os.environ["CUDA_VISIBLE_DEVICES"] = ""
            s._bootstrap([command])
            print(command, os.environ.get("CUDA_VISIBLE_DEVICES"), os.environ.get("HF_HUB_OFFLINE"), file=sys.stderr)
        os._exit(0)
    """ % PRESENT)
    r = _run([driver])
    got = [line.split() for line in r.stderr.decode("utf-8").splitlines() if line.split()[:1] in (["score"], ["download"], ["check"])]
    assert got == [["score", "-1", "1"], ["download", "-1", "None"], ["check", "-1", "0"]]


def test_the_stdin_watch_ends_the_process_with_3(tmp_path):
    driver = _driver(tmp_path, """
        s.cmd_check = lambda a: time.sleep(60)
        s._bootstrap(["check"])
        os._exit(s.main(["check", "--watch-stdin"]))
    """)
    env = {**os.environ, "PYTHONUTF8": "1"}
    p = subprocess.Popen([sys.executable, str(driver)], stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                         stderr=subprocess.PIPE, cwd=ROOT, env=env)
    time.sleep(1.5)
    assert p.poll() is None
    p.stdin.close()
    assert p.wait(timeout=30) == 3
    p.stdout.close()
    p.stderr.close()


def test_check_runs_for_real_without_loading_torch():
    r = _run(["-X", "importtime", "-m", "rulztrainer.scorecli", "check"])
    lines = [line for line in r.stdout.decode("utf-8").splitlines() if line]
    assert r.returncode == 0 and lines[-1] == "@rulz-score " + json.dumps({"event": "done"})
    event = json.loads(lines[0][len("@rulz-score "):])
    assert event["event"] == "check" and set(event["models"]) == {"face", "secondFace", "body"}
    assert all(isinstance(m["present"], bool) and m["mb"] > 0 for m in event["models"].values())
    assert b" torch" not in r.stderr and b" onnxruntime" not in r.stderr


# ---------------------------------------------------------------- review fixes


def test_nothing_is_downloaded_while_scoring(world, core, monkeypatch):
    from rulztrainer import downloads

    before = (downloads.download_url, downloads._snapshot_download)

    def reaches_for_a_download(*a, **k):
        downloads.download_url("https://example.invalid/x", Path("x"), "x")  # a file that vanished after the check

    monkeypatch.setattr(core, "face_model", reaches_for_a_download)
    code, res = world.run(world.request([world.img("a.png")]))
    assert code == 2 and res is None
    err = world.events[-1]
    assert err["event"] == "error" and err["code"] == "missing-models"
    assert (downloads.download_url, downloads._snapshot_download) == before  # put back afterwards
    with scorecli._NoDownloads():
        with pytest.raises(scorecli.Fail):
            downloads._snapshot_download("repo", "x")


def test_a_partial_dinov2_snapshot_is_fetched_again(tmp_path, monkeypatch):
    import huggingface_hub

    from rulztrainer import downloads

    snap = tmp_path / "snap"
    snap.mkdir()
    (snap / "config.json").write_text("{}")
    (snap / "preprocessor_config.json").write_text("{}")
    monkeypatch.setattr(huggingface_hub, "snapshot_download", lambda *a, **k: str(snap))
    assert scorecli._dinov2_present() is False  # config but no model.safetensors
    (snap / "model.safetensors").write_text("w")
    assert scorecli._dinov2_present() is True
    (snap / "model.safetensors").unlink()

    fetched = []

    def fake_fetch(repo, label, progress=None, allow_patterns=None, **kw):
        fetched.append((repo, allow_patterns))
        (snap / "model.safetensors").write_text("w")
        return str(snap)

    monkeypatch.setattr(downloads, "_snapshot_download", fake_fetch)
    monkeypatch.setattr(downloads, "ensure_hf_snapshot", lambda *a, **k: pytest.fail("returns the partial snapshot"))
    (tmp_path / "pose_landmarker_full.task").write_text("p")
    events = []
    monkeypatch.setattr(scorecli, "_sink", events)
    files = {"face": PRESENT["face"], "secondFace": PRESENT["secondFace"], "body": {"present": False, "mb": 380}}
    monkeypatch.setattr(scorecli, "check_models", lambda d: files if not fetched else PRESENT)
    assert scorecli.main(["download", "--models-dir", str(tmp_path)]) == 0
    assert fetched and fetched[0][0] == "facebook/dinov2-base" and "model.safetensors" in fetched[0][1]
    assert events[-1] == {"event": "done"}


def test_an_unreadable_reference_photo_is_left_out(world):
    w = world
    (w.dir / "refs" / "broken.png").write_text("not a picture")
    code, res = w.run(w.request([w.img("a.png")]))
    assert code == 0
    assert res["references"]["faceFound"] == 3 and res["references"]["faceGiven"] == 3
    assert res["references"]["faceUsed"] == 2 and res["references"]["bodyUsed"] == 2
    assert any("1 reference photo could not be opened" in n for n in res["notes"])
    for p in (w.dir / "refs").iterdir():
        p.write_text("junk")
    code, res = w.run(w.request([w.img("a.png")]))
    assert code == 2 and w.events[-1]["code"] == "no-references"


def test_only_the_libraries_of_the_requested_kinds_are_checked(world):
    w = world
    w.run(w.request([w.img("a.png")], bodyReferences=[]))
    w.run(w.request([w.img("a.png")], faceReferences=[]))
    assert w.libs == [(True, False), (False, True)]


def test_the_command_is_found_wherever_it_stands():
    for argv, cmd in ((["score", "--models-dir", "X"], "score"), (["--models-dir", "X", "score"], "score"),
                      (["--watch-stdin", "download"], "download"), (["--models-dir", "X", "check"], "check"),
                      (["bogus"], ""), ([], "")):
        assert scorecli.find_command(argv) == cmd


def test_the_environment_follows_the_command_in_either_order(tmp_path):
    driver = _driver(tmp_path, """
        for argv in (["--models-dir", "X", "score"], ["score", "--models-dir", "X"],
                     ["--models-dir", "X", "download"], ["download", "--models-dir", "X"]):
            os.environ["HF_HUB_OFFLINE"] = "0"
            s._bootstrap(argv)
            print(argv[0] if argv[0] != "--models-dir" else argv[2], os.environ.get("HF_HUB_OFFLINE"), file=sys.stderr)
        os._exit(0)
    """)
    r = _run([driver])
    got = [line.split() for line in r.stderr.decode("utf-8").splitlines() if line.split()[:1] in (["score"], ["download"])]
    assert got == [["score", "1"], ["score", "1"], ["download", "None"], ["download", "None"]]


def test_no_progress_after_the_terminal_event(world, monkeypatch):
    w = world
    p = scorecli.Progress(interval=0.05)
    p.start()
    p.set("x")
    p.stop()
    n = len(w.events)
    p.set("late")
    time.sleep(0.3)
    assert len(w.events) == n
    w.run(w.request([w.img("a.png")]))
    assert w.events[-1] == {"event": "done"} and [e["event"] for e in w.events].count("done") == 1
    files = json.loads(json.dumps(PRESENT))
    files["face"]["present"] = False
    monkeypatch.setattr(scorecli, "check_models", lambda d: files)
    w.events.clear()
    code, _ = w.run(w.request([w.img("a.png")]))
    assert code == 2 and w.events[-1]["event"] == "error"
    assert [e["event"] for e in w.events].count("error") == 1


def test_a_held_open_stdin_does_not_stall_native_imports_and_eof_still_exits_3(tmp_path):
    driver = _driver(tmp_path, """
        def work(args):
            import numpy, PIL.Image  # noqa: F401
            try:
                import torch  # noqa: F401
            except Exception:
                pass
            time.sleep(1.5)  # long enough for the watcher to be polling while the imports ran
            print("imports done", file=sys.stderr)
            return 0
        s.cmd_check = work
        s._bootstrap(["check"])
        os._exit(s.main(["check", "--watch-stdin"]))
    """)
    env = {**os.environ, "PYTHONUTF8": "1"}
    p = subprocess.Popen([sys.executable, str(driver)], stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                         stderr=subprocess.PIPE, cwd=ROOT, env=env)
    try:
        # stdin stays open as a pipe for the whole run, as the app that starts the command holds it
        assert p.wait(timeout=180) == 0
        assert b"imports done" in p.stderr.read()
    finally:
        if p.poll() is None:
            p.kill()
        p.stdin.close()
        p.stdout.close()
        p.stderr.close()
