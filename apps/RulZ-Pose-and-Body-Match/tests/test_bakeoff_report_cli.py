import copy
import dataclasses
import json
import re

import numpy as np
import pytest

from posematch.contract import PairScore, ScoreWeights
from posematch.engine.fake import FakeEngine, make_fake_image
from tools.bakeoff.cli import main
from tools.bakeoff.pipeline import run_bakeoff
from tools.bakeoff.report import write_report



def _folders(tmp_path):
    ins, refs = tmp_path / "ins", tmp_path / "refs"
    make_fake_image(ins / "front.png", 0)
    make_fake_image(ins / "raised.png", 40, raised_arm=True)
    make_fake_image(ins / "empty.png", 0, no_person=True)
    make_fake_image(refs / "a&b (1).png", 0)
    make_fake_image(refs / "r30.png", 30)
    make_fake_image(refs / "r90.png", 90, hide_legs=True)
    make_fake_image(refs / "r180.png", 180)
    make_fake_image(refs / "mirror.png", -40, raised_right_arm=True)
    (refs / "bad.jpg").write_text("not an image")
    return ins, refs


def _stub(q, r, w, allow_mirror):
    """A stub scorer: nearer left-shoulder depth means a higher total."""
    qz = float(q.joints3d[5, 2])
    rz = float(r.joints3d[5, 2])
    total = 100.0 - 50.0 * abs(qz - rz)
    return PairScore("ok", total, total, total, False, 0.0, (), 9, False)


def test_run_with_stub_scorer_and_report(tmp_path):
    ins, refs = _folders(tmp_path)
    out = tmp_path / "out"
    picks = {"front.png": ["a&b (1).png", "r30.png"]}
    res = run_bakeoff(
        [FakeEngine()], ins, refs, out, picks=picks, top=3,
        baseline_2d=True, baseline_scorer=_stub, scorer=_stub, weights=ScoreWeights(),
    )
    data = json.loads((out / "results.json").read_text(encoding="utf-8"))
    for key in ("settings", "inputs", "refs", "picks", "engines"):
        assert key in data
    eng = data["engines"][0]
    assert eng["engine_id"] == "fake-v1" and eng["dir"] == "fake-v1"
    assert {"counts", "timings", "peak_vram", "bone_lengths", "variants"} <= set(eng)
    assert eng["counts"]["unreadable"] == 1 and eng["counts"]["no_person"] == 1
    assert [v["id"] for v in eng["variants"]] == ["3d", "2d_baseline"]
    entry = next(v for k, v in eng["variants"][0]["rankings"].items() if k.endswith("front.png"))
    assert {"path", "total", "pose", "facing", "mirrored", "limbs_compared", "facing_uncertain"} <= set(
        entry["ranked"][0]
    )
    assert (out / "fake-v1" / "inputs.json").exists() and (out / "fake-v1" / "refs.json").exists()
    assert res["_paths"]["report"].endswith("report.html")
    thumbs = list((out / "thumbs").glob("*.jpg"))
    assert thumbs


def test_report_html_escapes_and_stays_local(tmp_path):
    ins, refs = _folders(tmp_path)
    out = tmp_path / "out"
    res = run_bakeoff([FakeEngine()], ins, refs, out, top=3, scorer=_stub)
    res = copy.deepcopy(res)
    res.pop("_paths")
    odd = "/nowhere/a&b <1>.png"
    first_in = next(p for p in res["inputs"] if p.endswith("front.png"))
    ranked = res["engines"][0]["variants"][0]["rankings"][first_in]["ranked"]
    ranked.insert(0, dict(ranked[0], path=odd, mirrored=True, facing_uncertain=True))
    out2 = tmp_path / "out2"
    write_report(out2, res)
    page = (out2 / "report.html").read_text(encoding="utf-8")
    assert "a&amp;b &lt;1&gt;.png" in page
    assert "a&b <1>" not in page
    assert "Mirrored" in page and "&#9888;" in page and "/10 limbs" in page
    assert "<script" not in page
    refs_in_page = re.findall(r'(?:src|href)="([^"]*)"', page)
    assert refs_in_page
    for ref in refs_in_page:
        assert ref.startswith("thumbs/") and (out2 / ref).is_file()
    assert "http" not in re.sub(r"<[^>]*>", "", "".join(re.findall(r"<(?:link|img|a)[^>]*>", page)))


def test_report_marks_picks_and_missed(tmp_path):
    ins, refs = _folders(tmp_path)
    out = tmp_path / "out"
    run_bakeoff(
        [FakeEngine()], ins, refs, out, top=2, scorer=_stub,
        picks={"front.png": ["a&b (1).png", "r90.png"]},
    )
    page = (out / "report.html").read_text(encoding="utf-8")
    assert 'class="cell pick"' in page
    assert "Missed: r90.png (rank" in page


def test_cli_bad_arguments_and_files(tmp_path, capsys):
    ins, refs = _folders(tmp_path)
    out = tmp_path / "out"
    base = ["--engines", "fake", "--inputs", str(ins), "--refs", str(refs), "--out", str(out)]
    with pytest.raises(SystemExit) as e:
        main(["--engines", "fake"])
    assert e.value.code == 2
    assert main([*base[:1], "nope", *base[2:]]) == 2
    assert main(["--engines", "fake", "--inputs", str(tmp_path / "x"), "--refs", str(refs), "--out", str(out)]) == 2
    bad = tmp_path / "picks.json"
    bad.write_text("{not json")
    assert main([*base, "--picks", str(bad)]) == 2
    bad.write_text(json.dumps({"ghost.png": ["r30.png"]}))
    assert main([*base, "--picks", str(bad)]) == 2
    assert "ghost.png" in capsys.readouterr().err
    lab = tmp_path / "labels.json"
    lab.write_text(json.dumps({"front": "front.png"}))
    assert main([*base, "--labels", str(lab)]) == 2


def test_cli_reports_a_failed_engine_load_in_one_line(tmp_path, capsys, monkeypatch):
    from posematch.engine import registry

    class NoLoad(FakeEngine):
        def load(self, device):
            raise FileNotFoundError("model file missing: nowhere.onnx")

    monkeypatch.setitem(registry.ENGINE_FACTORIES, "noload", NoLoad)
    ins, refs = _folders(tmp_path)
    code = main(
        ["--engines", "noload", "--inputs", str(ins), "--refs", str(refs), "--out", str(tmp_path / "out")]
    )
    err = capsys.readouterr().err
    assert code == 1
    assert "could not be loaded" in err and "nowhere.onnx" in err and "FileNotFoundError" in err
    assert "Traceback" not in err


def test_cli_end_to_end_real_scorer(tmp_path, capsys):
    pytest.importorskip("posematch.scoring")
    ins, refs = tmp_path / "ins", tmp_path / "refs"
    make_fake_image(ins / "front.png", 0)
    make_fake_image(ins / "raised.png", 40, raised_arm=True)
    for name, yaw in (("r000", 0), ("r030", 30), ("r090", 90), ("r180", 180)):
        make_fake_image(refs / f"{name}.png", yaw)
    make_fake_image(refs / "mirror.png", -40, raised_right_arm=True)
    picks = tmp_path / "picks.json"
    picks.write_text(json.dumps({"front.png": ["r000.png", "r030.png"]}))
    labels = tmp_path / "labels.json"
    labels.write_text(json.dumps({
        "front": ["front.png"], "back": ["r180.png"],
        "mirrored_pairs": [["raised.png", "mirror.png"]],
    }))
    out = tmp_path / "out"
    code = main([
        "--engines", "fake", "--inputs", str(ins), "--refs", str(refs), "--out", str(out),
        "--picks", str(picks), "--labels", str(labels), "--top", "4", "--baseline-2d",
    ])
    assert code == 0
    printed = capsys.readouterr().out
    assert "report:" in printed and "front/back: ok; mirrored pairs: ok" in printed
    only_pairs = tmp_path / "only_pairs.json"
    only_pairs.write_text(json.dumps({"mirrored_pairs": [["raised.png", "mirror.png"]]}))
    assert main([
        "--engines", "fake", "--inputs", str(ins), "--refs", str(refs),
        "--out", str(tmp_path / "out_pairs"), "--labels", str(only_pairs), "--top", "4",
    ]) == 0
    assert "front/back: no labels; mirrored pairs: ok" in capsys.readouterr().out
    data = json.loads((out / "results.json").read_text(encoding="utf-8"))
    variant = data["engines"][0]["variants"][0]
    front = next(v for k, v in variant["rankings"].items() if k.endswith("front.png"))
    names = [r["path"].rsplit("/", 1)[-1] for r in front["ranked"]]
    assert names[0] == "r000.png" and names[-1] == "r180.png"
    raised = next(v for k, v in variant["rankings"].items() if k.endswith("raised.png"))
    mirror = next(r for r in raised["ranked"] if r["path"].endswith("mirror.png"))
    assert mirror["mirrored"] is True
    assert variant["pass_bar"]["passed"] is True
    assert [v["id"] for v in data["engines"][0]["variants"]] == ["3d", "2d_baseline"]
    assert (out / "report.html").exists()
    out2 = tmp_path / "out_nomirror"
    assert main([
        "--engines", "fake", "--inputs", str(ins), "--refs", str(refs), "--out", str(out2),
        "--no-mirror", "--pose-weight", "0.7", "--facing-weight", "0.3", "--combine", "product",
    ]) == 0


@pytest.mark.parametrize("extra", [
    ["--pose-weight", "-1"], ["--pose-weight", "inf"], ["--facing-weight", "nan"],
    ["--pose-weight", "0", "--facing-weight", "0"], ["--top", "0"],
])
def test_cli_rejects_bad_weights_and_top(tmp_path, capsys, extra):
    ins, refs = _folders(tmp_path)
    out = tmp_path / "out"
    code = main(["--engines", "fake", "--inputs", str(ins), "--refs", str(refs), "--out", str(out), *extra])
    assert code == 2
    assert "error" in capsys.readouterr().err
    assert not out.exists()  # no work done


def test_cli_duplicate_pick_exit_2(tmp_path, capsys):
    ins, refs = _folders(tmp_path)
    picks = tmp_path / "p.json"
    picks.write_text(json.dumps({"front.png": ["r30.png", "r30.png"]}))
    code = main(["--engines", "fake", "--inputs", str(ins), "--refs", str(refs),
                 "--out", str(tmp_path / "o"), "--picks", str(picks)])
    assert code == 2 and "r30.png" in capsys.readouterr().err


def test_engine_error_in_summary_results_and_report(tmp_path, capsys):
    ins, refs = _folders(tmp_path)

    class Flaky(FakeEngine):
        def analyse(self, image_rgb, boxes=None):
            if int(image_rgb[0, 0, 0]) == 135:  # yaw 90 reference
                raise RuntimeError("model crashed")
            return super().analyse(image_rgb, boxes)

    labels = {"front": ["empty.png"], "mirrored_pairs": [["empty.png", "mirror.png"]]}
    out = tmp_path / "out"
    res = run_bakeoff([Flaky()], ins, refs, out, scorer=_stub, labels=labels)
    eng = res["engines"][0]
    assert eng["counts"]["engine_error"] == 1
    assert eng["variants"][0]["pass_bar"]["passed"] is None  # nothing could be checked
    entry = next(v for k, v in eng["variants"][0]["rankings"].items() if k.endswith("front.png"))
    assert entry["engine_error"][0].endswith("r90.png")
    page = (out / "report.html").read_text(encoding="utf-8")
    assert "Engine errors" in page and "not checked" in page and "Skipped: no_person" in page
    from tools.bakeoff.cli import _summary
    text = _summary(res)
    assert "1 engine errors" in text and "not checked" in text


# -- a device per engine --------------------------------------------------------------------

def _two_recording_engines(monkeypatch):
    """Registers 'first' and 'second' stand-in engines; returns the list of (name, device)."""
    from posematch.engine import registry

    loaded = []

    def make(name):
        class Rec(FakeEngine):
            engine_id = f"rec-{name}"

            def load(self, device):
                loaded.append((name, device))
                super().load(device)

        return Rec

    monkeypatch.setitem(registry.ENGINE_FACTORIES, "first", make("first"))
    monkeypatch.setitem(registry.ENGINE_FACTORIES, "second", make("second"))
    return loaded


def test_cli_engine_device_gives_each_engine_its_own_device(tmp_path, monkeypatch):
    loaded = _two_recording_engines(monkeypatch)
    ins, refs = _folders(tmp_path)
    out = tmp_path / "out"
    code = main([
        "--engines", "first", "second", "--inputs", str(ins), "--refs", str(refs),
        "--out", str(out), "--device", "cpu", "--engine-device", "second=CARD",
    ])
    assert code == 0
    assert loaded == [("first", "cpu"), ("second", "CARD")]
    data = json.loads((out / "results.json").read_text(encoding="utf-8"))
    assert [e["device"] for e in data["engines"]] == ["cpu", "CARD"]
    assert data["settings"]["devices"] == ["cpu", "CARD"] and data["settings"]["device"] == "cpu"
    for name, device in (("rec-first", "cpu"), ("rec-second", "CARD")):
        saved = json.loads((out / name / "inputs.json").read_text(encoding="utf-8"))
        assert saved["device"] == device


def test_cli_engine_device_is_repeatable_and_default_is_device(tmp_path, monkeypatch):
    loaded = _two_recording_engines(monkeypatch)
    ins, refs = _folders(tmp_path)
    code = main([
        "--engines", "first,second", "--inputs", str(ins), "--refs", str(refs),
        "--out", str(tmp_path / "out"), "--device", "D0",
        "--engine-device", "first=A B", "--engine-device", "second=D2",
    ])
    assert code == 0 and loaded == [("first", "A B"), ("second", "D2")]


@pytest.mark.parametrize("bad", ["ghost=cpu", "first", "=x", "first=", "first=  "])
def test_cli_engine_device_errors_exit_2(tmp_path, capsys, monkeypatch, bad):
    _two_recording_engines(monkeypatch)
    ins, refs = _folders(tmp_path)
    out = tmp_path / "out"
    code = main([
        "--engines", "first", "--inputs", str(ins), "--refs", str(refs), "--out", str(out),
        "--engine-device", bad,
    ])
    err = capsys.readouterr().err
    assert code == 2 and not out.exists()
    assert err.startswith("error:") and len(err.strip().splitlines()) == 1


def test_cli_engine_device_naming_an_engine_not_in_engines(tmp_path, capsys, monkeypatch):
    _two_recording_engines(monkeypatch)
    ins, refs = _folders(tmp_path)
    code = main([
        "--engines", "first", "--inputs", str(ins), "--refs", str(refs),
        "--out", str(tmp_path / "out"), "--engine-device", "second=CARD",
    ])
    assert code == 2 and "second" in capsys.readouterr().err


def test_cli_load_error_names_the_failing_engines_own_device(tmp_path, capsys, monkeypatch):
    from posematch.engine import registry

    class Fails(FakeEngine):
        engine_id = "fails-v1"

        def load(self, device):
            raise RuntimeError("no such card")

    loaded = _two_recording_engines(monkeypatch)
    monkeypatch.setitem(registry.ENGINE_FACTORIES, "fails", Fails)
    ins, refs = _folders(tmp_path)
    code = main([
        "--engines", "first", "fails", "--inputs", str(ins), "--refs", str(refs),
        "--out", str(tmp_path / "out"), "--device", "cpu", "--engine-device", "fails=Some Card",
    ])
    err = capsys.readouterr().err
    assert code == 1 and loaded == [("first", "cpu")]
    assert "fails-v1" in err and "'Some Card'" in err and "'cpu'" not in err
    assert "Traceback" not in err


def test_run_bakeoff_devices_must_match_the_engines(tmp_path):
    ins, refs = _folders(tmp_path)
    with pytest.raises(ValueError, match="devices"):
        run_bakeoff([FakeEngine()], ins, refs, tmp_path / "out", scorer=_stub, devices=["a", "b"])
    with pytest.raises(ValueError, match="devices"):
        run_bakeoff([FakeEngine()], ins, refs, tmp_path / "out", scorer=_stub, devices=[])
    res = run_bakeoff([FakeEngine()], ins, refs, tmp_path / "out", scorer=_stub)
    assert res["settings"]["devices"] == ["cpu"] and res["engines"][0]["device"] == "cpu"


class _ConfOneEngine(FakeEngine):
    """Like the NLF adapter: every confidence 1.0, even for joints that are not seen."""

    def analyse(self, image_rgb, boxes=None):
        people = super().analyse(image_rgb, boxes)
        out = []
        for p in people:
            j3 = np.nan_to_num(p.joints3d, nan=0.0).astype(np.float32)
            j2 = np.nan_to_num(p.joints2d, nan=0.0).astype(np.float32)
            out.append(dataclasses.replace(p, joints3d=j3, joints2d=j2, conf=np.ones_like(p.conf)))
        return out


class _WithConf(_ConfOneEngine):
    engine_id = "with-conf"
    has_joint_conf = True


class _NoConf(_ConfOneEngine):
    engine_id = "no-conf"
    has_joint_conf = False


_NOT_RUN = "Front/back check: not run."


def _chest_away_folders(tmp_path):
    ins, refs = tmp_path / "ins", tmp_path / "refs"
    make_fake_image(ins / "back.png", 180)
    make_fake_image(refs / "r180.png", 180)
    make_fake_image(refs / "r150.png", 150)
    return ins, refs


@pytest.mark.parametrize("order", [(_WithConf, _NoConf), (_NoConf, _WithConf)])
def test_default_scorer_is_built_per_engine_from_its_flag(tmp_path, order):
    ins, refs = _chest_away_folders(tmp_path)
    res = run_bakeoff([cls() for cls in order], ins, refs, tmp_path / "out", top=3)
    assert [e["has_joint_conf"] for e in res["engines"]] == [cls.has_joint_conf for cls in order]
    for e in res["engines"]:
        ranked = [
            r for entry in e["variants"][0]["rankings"].values() for r in entry["ranked"]
        ]
        assert ranked
        assert all(r["facing_uncertain"] is e["has_joint_conf"] for r in ranked)
        assert e["front_back_check_skipped"] is (not e["has_joint_conf"])
    page = (tmp_path / "out" / "report.html").read_text(encoding="utf-8")
    assert page.count(_NOT_RUN) == 1 and f"no-conf: {_NOT_RUN}" in page


def test_passed_in_scorer_is_used_as_given_for_every_engine(tmp_path):
    ins, refs = _chest_away_folders(tmp_path)
    res = run_bakeoff([_NoConf(), _WithConf()], ins, refs, tmp_path / "out", top=3, scorer=_stub)
    for e in res["engines"]:
        assert e["front_back_check_skipped"] is False
        for entry in e["variants"][0]["rankings"].values():
            assert all(r["facing_uncertain"] is False for r in entry["ranked"])


def test_a_passed_in_scorer_that_runs_the_check_gets_no_not_run_line(tmp_path):
    from tools.bakeoff.rank import default_scorer

    ins, refs = _chest_away_folders(tmp_path)
    res = run_bakeoff([_NoConf()], ins, refs, tmp_path / "out", top=3, scorer=default_scorer())
    (e,) = res["engines"]
    ranked = [r for entry in e["variants"][0]["rankings"].values() for r in entry["ranked"]]
    assert ranked and all(r["facing_uncertain"] is True for r in ranked)
    assert e["has_joint_conf"] is False and e["front_back_check_skipped"] is False
    assert _NOT_RUN not in (tmp_path / "out" / "report.html").read_text(encoding="utf-8")


class _FalsyScorer:
    """A scorer object that is false in a boolean test. It must still be used."""

    def __init__(self):
        self.calls = 0

    def __bool__(self):
        return False

    def __call__(self, q, r, w, allow_mirror):
        self.calls += 1
        return _stub(q, r, w, allow_mirror)


def test_a_scorer_object_that_is_false_in_a_boolean_test_is_still_used(tmp_path):
    ins, refs = _chest_away_folders(tmp_path)
    scorer = _FalsyScorer()
    res = run_bakeoff([_NoConf()], ins, refs, tmp_path / "out", top=3, scorer=scorer)
    assert scorer.calls > 0
    assert res["engines"][0]["front_back_check_skipped"] is False


def test_report_says_the_front_back_check_was_not_run(tmp_path):
    ins, refs = _folders(tmp_path)
    res = run_bakeoff([FakeEngine()], ins, refs, tmp_path / "out", top=3, scorer=_stub)
    res = copy.deepcopy(res)
    res.pop("_paths")
    write_report(tmp_path / "yes", res)
    assert _NOT_RUN not in (tmp_path / "yes" / "report.html").read_text(encoding="utf-8")
    res["engines"][0]["has_joint_conf"] = False  # the flag alone does not say the check was skipped
    write_report(tmp_path / "flag", res)
    assert _NOT_RUN not in (tmp_path / "flag" / "report.html").read_text(encoding="utf-8")
    res["engines"][0]["front_back_check_skipped"] = True
    write_report(tmp_path / "no", res)
    page = (tmp_path / "no" / "report.html").read_text(encoding="utf-8")
    assert page.count(_NOT_RUN) == 1 and "fake-v1" in page
    del res["engines"][0]["front_back_check_skipped"]  # an older result dict: no line
    write_report(tmp_path / "old", res)
    assert _NOT_RUN not in (tmp_path / "old" / "report.html").read_text(encoding="utf-8")
