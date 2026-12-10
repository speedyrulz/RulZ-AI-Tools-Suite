import copy
import json

import pytest

from posematch.contract import JOINT_INDEX, JOINT_NAMES, PairScore, facing_camera_person
from posematch.engine.fake import FakeEngine, fake_person, make_fake_image
from tools.bakeoff.analyse import analyse_images, load_saved, path_key
from tools.bakeoff.bones import bone_table_stats
from tools.bakeoff.cli import _summary, main
from tools.bakeoff.pipeline import run_bakeoff


class Recorder(FakeEngine):
    """A fake engine that records how it was called."""

    def __init__(self, engine_id="rec-a", wrong_count=False, bone_table=None):
        super().__init__()
        self.engine_id = engine_id
        self.calls = []
        self.loads = 0
        self.wrong_count = wrong_count
        if bone_table is not None:
            self.bone_table = bone_table

    def load(self, device):
        self.loads += 1
        super().load(device)

    def analyse(self, image_rgb, boxes=None):
        self.calls.append(None if boxes is None else [tuple(b) for b in boxes])
        people = super().analyse(image_rgb, boxes)
        return people[:-1] if (self.wrong_count and boxes) else people


def _stub(q, r, w, allow_mirror):
    total = 50.0
    return PairScore("ok", total, total, total, False, 0.0, (), 9, False)


def _images(tmp_path):
    return [
        make_fake_image(tmp_path / "a.png", 0, second_person=True),
        make_fake_image(tmp_path / "b.png", 30),
        make_fake_image(tmp_path / "c.png", 0, no_person=True),
    ]


def _source(tmp_path, paths):
    src = Recorder("src")
    return analyse_images(src, paths, tmp_path / "src.json")


def _rec(data, name):
    return next(v for k, v in data["images"].items() if k.endswith("/" + name))


def test_boxes_given_in_source_order_not_resorted(tmp_path):
    paths = _images(tmp_path)
    source = _source(tmp_path, paths)
    rec_a = _rec(source, "a.png")
    assert len(rec_a["people"]) == 2
    rec_a["people"].reverse()  # small person first: sorting by prominence would flip it back
    want = [p["bbox"] for p in rec_a["people"]]
    eng = Recorder("box-b")
    res = analyse_images(eng, paths, tmp_path / "b.json", boxes_from=source)
    assert res["boxes_from"] == "src"
    got = _rec(res, "a.png")
    assert [p["bbox"] for p in got["people"]] == want
    assert got["boxes"] == [list(b) for b in want]
    assert eng.calls[0] == [tuple(b) for b in want]
    assert all(c is not None for c in eng.calls)
    assert _rec(res, "c.png")["status"] == "no_person" and _rec(res, "c.png")["boxes"] is None
    assert len(eng.calls) == 2  # c.png is not analysed
    assert load_saved(tmp_path / "b.json")["boxes_from"] == "src"


def test_own_detector_file_has_null_boxes_from(tmp_path):
    paths = _images(tmp_path)
    res = analyse_images(Recorder(), paths, tmp_path / "o.json")
    assert res["boxes_from"] is None
    assert all(r["boxes"] is None for r in res["images"].values())


def test_source_no_person_means_no_call_and_no_load(tmp_path):
    p = make_fake_image(tmp_path / "x.png", 0, no_person=True)
    source = _source(tmp_path, [p])
    eng = Recorder("box-b")
    res = analyse_images(eng, [p], tmp_path / "b.json", boxes_from=source)
    assert _rec(res, "x.png")["status"] == "no_person"
    assert eng.calls == [] and eng.loads == 0


def test_source_failure_is_engine_error_without_call_and_does_not_abort(tmp_path):
    paths = [make_fake_image(tmp_path / f"i{i}.png", 0) for i in range(7)]
    source = _source(tmp_path, paths)
    for rec in list(source["images"].values())[:6]:
        rec["status"], rec["error"], rec["people"] = "engine_error", "boom", []
    eng = Recorder("box-b")
    res = analyse_images(eng, paths, tmp_path / "b.json", boxes_from=source)
    errors = [r for r in res["images"].values() if r["status"] == "engine_error"]
    assert len(errors) == 6
    assert all("no boxes" in r["error"] for r in errors)
    assert len(eng.calls) == 1  # only the one image the source could do
    # an image missing from the source counts as a source failure
    res2 = analyse_images(Recorder("box-c"), paths[:1], tmp_path / "c.json", boxes_from={"engine_id": "src", "images": {}})
    assert _rec(res2, "i0.png")["status"] == "engine_error"
    assert "no boxes" in _rec(res2, "i0.png")["error"]


def test_source_unreadable(tmp_path):
    bad = tmp_path / "bad.jpg"
    bad.write_text("not an image")
    good = make_fake_image(tmp_path / "g.png", 0)
    source = _source(tmp_path, [bad, good])
    assert _rec(source, "bad.jpg")["status"] == "unreadable"
    eng = Recorder("box-b")
    res = analyse_images(eng, [bad, good], tmp_path / "b.json", boxes_from=source)
    assert _rec(res, "bad.jpg")["status"] == "unreadable"
    # the source says unreadable but the image reads here
    source2 = copy.deepcopy(source)
    rec = _rec(source2, "g.png")
    rec["status"], rec["people"] = "unreadable", []
    eng2 = Recorder("box-c")
    res2 = analyse_images(eng2, [good], tmp_path / "c.json", boxes_from=source2)
    assert _rec(res2, "g.png")["status"] == "engine_error"
    assert "box source" in _rec(res2, "g.png")["error"] and eng2.calls == []


def test_wrong_number_of_people_is_engine_error(tmp_path):
    paths = [make_fake_image(tmp_path / "a.png", 0, second_person=True)]
    source = _source(tmp_path, paths)
    res = analyse_images(Recorder("box-b", wrong_count=True), paths, tmp_path / "b.json", boxes_from=source)
    rec = _rec(res, "a.png")
    assert rec["status"] == "engine_error" and "1 people for 2 boxes" in rec["error"]


def test_resume_rules(tmp_path):
    paths = _images(tmp_path)
    source = _source(tmp_path, paths)
    saved = tmp_path / "b.json"
    first = Recorder("box-b")
    analyse_images(first, paths, saved, boxes_from=source)
    assert len(first.calls) == 2
    again = Recorder("box-b")
    analyse_images(again, paths, saved, boxes_from=source)
    assert again.calls == []
    # one source record's boxes change: exactly that image is analysed again
    changed = copy.deepcopy(source)
    rec = _rec(changed, "b.png")
    rec["people"][0]["bbox"][0] += 1.0
    third = Recorder("box-b")
    analyse_images(third, paths, saved, boxes_from=changed)
    assert len(third.calls) == 1
    assert third.calls[0][0][0] == rec["people"][0]["bbox"][0]
    # a file made without boxes_from is not reused with boxes_from set, and the reverse
    own = tmp_path / "own.json"
    analyse_images(Recorder("box-b"), paths, own)
    fed = Recorder("box-b")
    analyse_images(fed, paths, own, boxes_from=source)
    assert len(fed.calls) == 2
    back = Recorder("box-b")
    analyse_images(back, paths, own)
    assert len(back.calls) == 3 and all(c is None for c in back.calls)
    # an old saved file without the new keys counts as own-detector
    old = load_saved(own)
    old.pop("boxes_from")
    for r in old["images"].values():
        r.pop("boxes")
    (tmp_path / "old.json").write_text(json.dumps(old), encoding="utf-8")
    legacy = Recorder("box-b")
    analyse_images(legacy, paths, tmp_path / "old.json")
    assert legacy.calls == []


def _folders(tmp_path):
    ins, refs = tmp_path / "ins", tmp_path / "refs"
    make_fake_image(ins / "front.png", 0, second_person=True)
    make_fake_image(ins / "empty.png", 0, no_person=True)
    make_fake_image(refs / "r30.png", 30)
    make_fake_image(refs / "r90.png", 90)
    return ins, refs


def test_run_bakeoff_shared_boxes(tmp_path):
    ins, refs = _folders(tmp_path)
    a, b = Recorder("eng-a"), Recorder("eng-b")
    res = run_bakeoff([a, b], ins, refs, tmp_path / "out", scorer=_stub)
    assert all(c is None for c in a.calls)
    assert b.calls and all(c is not None for c in b.calls)
    ea, eb = res["engines"]
    assert ea["boxes_from"] is None and eb["boxes_from"] == "eng-a"
    assert ea["timings"]["detector_included"] is True
    assert eb["timings"]["detector_included"] is False
    # empty.png: the source analysed it (nobody found); the box-fed engine was never called for
    # it, so it must not count in the box-fed engine's timings
    assert ea["timings"]["images"] == 4 and eb["timings"]["images"] == 3
    assert ea["bone_table"] is None
    json.loads((tmp_path / "out" / "results.json").read_text(encoding="utf-8"))
    page = (tmp_path / "out" / "report.html").read_text(encoding="utf-8")
    assert "Person boxes" in page and "own detector" in page and "from eng-a" in page
    assert "pose only" in page
    text = _summary(res)
    assert "pose only, boxes from eng-a" in text


def test_run_bakeoff_own_detectors_and_duplicates(tmp_path):
    ins, refs = _folders(tmp_path)
    a, b = Recorder("eng-a"), Recorder("eng-b")
    res = run_bakeoff([a, b], ins, refs, tmp_path / "out", scorer=_stub, shared_boxes=False)
    assert all(c is None for c in a.calls + b.calls)
    assert [e["boxes_from"] for e in res["engines"]] == [None, None]
    assert all(e["timings"]["detector_included"] for e in res["engines"])
    with pytest.raises(ValueError, match="engine_id"):
        run_bakeoff([Recorder("same"), Recorder("same")], ins, refs, tmp_path / "o2", scorer=_stub)


def test_cli_accepts_own_detectors(tmp_path, capsys):
    ins, refs = _folders(tmp_path)
    code = main(["--engines", "fake", "--inputs", str(ins), "--refs", str(refs),
                 "--out", str(tmp_path / "o"), "--own-detectors"])
    assert code == 0
    assert "pose only" not in capsys.readouterr().out
    page = (tmp_path / "o" / "report.html").read_text(encoding="utf-8")
    assert "Person boxes" in page and "own detector" in page


def test_bone_table_stats():
    person = facing_camera_person()
    pairs = [("left_shoulder", "left_elbow"), ("left_hip", "left_knee")]

    def length(a, b):
        d = person.joints3d[JOINT_INDEX[a]].astype(float) - person.joints3d[JOINT_INDEX[b]].astype(float)
        return float((d ** 2).sum() ** 0.5)

    table = {f"{a}-{b}": (a, b, length(a, b)) for a, b in pairs}
    stats = bone_table_stats([person] * 3, table)
    assert list(stats) == list(table)
    for v in stats.values():
        assert v["n"] == 3 and v["median"] == pytest.approx(1.0)
        assert v["p5"] == pytest.approx(1.0) and v["p95"] == pytest.approx(1.0)
    legless = fake_person(0.0, hide_legs=True)
    mixed = bone_table_stats([person, legless], table)
    assert mixed["left_shoulder-left_elbow"]["n"] == 2
    assert mixed["left_hip-left_knee"]["n"] == 1
    none = bone_table_stats([legless], table)["left_hip-left_knee"]
    assert none == {"n": 0, "median": None, "p5": None, "p95": None}
    assert bone_table_stats([], table)["left_shoulder-left_elbow"]["n"] == 0


def test_bone_table_section_in_report(tmp_path):
    ins, refs = _folders(tmp_path)
    assert "left_shoulder" in JOINT_NAMES
    table = {"upper_arm_left": ("left_shoulder", "left_elbow", 0.3)}
    with_table = Recorder("eng-t", bone_table=table)
    res = run_bakeoff([with_table], ins, refs, tmp_path / "o1", scorer=_stub)
    stats = res["engines"][0]["bone_table"]
    assert list(stats) == ["upper_arm_left"] and stats["upper_arm_left"]["n"] >= 1
    page = (tmp_path / "o1" / "report.html").read_text(encoding="utf-8")
    assert "Bone lengths against the engine's own table" in page and "upper_arm_left" in page
    json.loads((tmp_path / "o1" / "results.json").read_text(encoding="utf-8"))
    run_bakeoff([Recorder("eng-n")], ins, refs, tmp_path / "o2", scorer=_stub)
    page2 = (tmp_path / "o2" / "report.html").read_text(encoding="utf-8")
    assert "against the engine" not in page2


def test_source_status_change_does_not_reuse_stale_record(tmp_path):
    p = make_fake_image(tmp_path / "x.png", 0)
    source = _source(tmp_path, [p])
    rec = _rec(source, "x.png")
    rec["status"], rec["people"] = "no_person", []
    saved = tmp_path / "b.json"
    res = analyse_images(Recorder("box-b"), [p], saved, boxes_from=source)
    assert _rec(res, "x.png")["status"] == "no_person"
    rec["status"] = "engine_error"
    res = analyse_images(Recorder("box-b"), [p], saved, boxes_from=source)
    assert _rec(res, "x.png")["status"] == "engine_error"
    assert "no boxes" in _rec(res, "x.png")["error"]


def test_unreadable_then_source_no_person(tmp_path):
    bad = tmp_path / "bad.jpg"
    bad.write_text("not an image")
    source = _source(tmp_path, [bad])
    assert _rec(source, "bad.jpg")["status"] == "unreadable"
    saved = tmp_path / "b.json"
    res = analyse_images(Recorder("box-b"), [bad], saved, boxes_from=source)
    assert _rec(res, "bad.jpg")["status"] == "unreadable"
    _rec(source, "bad.jpg")["status"] = "no_person"
    res = analyse_images(Recorder("box-b"), [bad], saved, boxes_from=source)
    assert _rec(res, "bad.jpg")["status"] == "no_person"


def test_unreadable_with_source_boxes_is_reused(tmp_path, monkeypatch):
    bad = tmp_path / "bad.jpg"
    bad.write_text("not an image")
    good = make_fake_image(tmp_path / "g.png", 0)
    source = _source(tmp_path, [good])
    fake_src = copy.deepcopy(_rec(source, "g.png"))
    source["images"][path_key(bad)] = fake_src  # a made-up box for the broken file
    saved = tmp_path / "b.json"
    res = analyse_images(Recorder("box-b"), [bad], saved, boxes_from=source)
    first = _rec(res, "bad.jpg")
    assert first["status"] == "unreadable" and first["boxes"] and first["plan"] == "boxes"
    import tools.bakeoff.analyse as mod
    calls = []
    real = mod.load_image
    monkeypatch.setattr(mod, "load_image", lambda q: (calls.append(q), real(q))[1])
    res = analyse_images(Recorder("box-b"), [bad], saved, boxes_from=source)
    assert calls == [] and _rec(res, "bad.jpg")["status"] == "unreadable"


def test_legacy_file_without_plan_reused_for_own_run(tmp_path):
    paths = _images(tmp_path)
    saved = tmp_path / "o.json"
    analyse_images(Recorder(), paths, saved)
    data = load_saved(saved)
    for r in data["images"].values():
        r.pop("plan")
    saved.write_text(json.dumps(data), encoding="utf-8")
    eng = Recorder()
    analyse_images(eng, paths, saved)
    assert eng.calls == []
