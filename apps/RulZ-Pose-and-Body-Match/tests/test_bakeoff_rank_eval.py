import numpy as np
import pytest

from posematch.contract import (
    JOINT_INDEX, PairScore, Person, ScoreWeights, facing_camera_person, person_to_dict,
)
from posematch.engine.fake import fake_person
from tools.bakeoff.bones import bone_length_stats
from tools.bakeoff.evaluate import InputFileError, evaluate_labels, evaluate_picks
from tools.bakeoff.rank import ScorerUnavailable, rank_references


def _saved(images):
    return {"format_version": 1, "engine_id": "t", "has_joint_conf": True, "device": "cpu",
            "images": images}


def _rec(status, z=0.0):
    people = []
    if status == "ok":
        p = facing_camera_person()
        j = p.joints3d.copy()
        j[JOINT_INDEX["left_shoulder"], 2] = z  # the stub scorer reads only this
        people = [person_to_dict(Person(j, p.conf, p.joints2d, p.bbox, 1.0))]
    return {"size": 1, "mtime_ns": 1, "width": 10, "height": 10, "status": status,
            "error": None, "load_s": 0.0, "analyse_s": 0.0, "people": people}


def stub_scorer(q, r, w, allow_mirror):
    qz = q.joints3d[JOINT_INDEX["left_shoulder"], 2]
    rz = r.joints3d[JOINT_INDEX["left_shoulder"], 2]
    if rz >= 50:  # "not enough body" marker
        return PairScore("not_enough_body", None, None, None, False, None, (), 0, False)
    total = 100.0 - abs(float(qz) - float(rz))
    return PairScore("ok", total, total, total, rz < 0, 0.0, (), 7, rz == 3)


def _ranking():
    inputs = _saved({"/in/a.png": _rec("ok", 0.0), "/in/b.png": _rec("no_person"),
                     "/in/c.png": _rec("unreadable"), "/in/d.png": _rec("ok", 10.0)})
    refs = _saved({"/r/r1.png": _rec("ok", 1.0), "/r/r2.png": _rec("ok", 5.0),
                   "/r/r3.png": _rec("ok", -1.0), "/r/r4.png": _rec("ok", 1.0),
                   "/r/r5.png": _rec("ok", 60.0), "/r/r6.png": _rec("no_person"),
                   "/r/r7.png": _rec("unreadable")})
    return rank_references(inputs, refs, stub_scorer, ScoreWeights(), True,
                           facing_label=lambda p: None)


def test_rank_order_ties_and_groups():
    rk = _ranking()
    a = rk["/in/a.png"]
    assert a["skipped"] is None
    # r1 and r4 and r3 all differ by 1 from the query: tie broken by path
    assert [r["path"] for r in a["ranked"]] == ["/r/r1.png", "/r/r3.png", "/r/r4.png", "/r/r2.png"]
    assert a["ranked"][1]["mirrored"] is True and a["ranked"][0]["mirrored"] is False
    assert a["ranked"][0]["limbs_compared"] == 7
    assert a["not_enough_body"] == ["/r/r5.png"]
    assert a["no_person"] == ["/r/r6.png"] and a["unreadable"] == ["/r/r7.png"]
    d = rk["/in/d.png"]
    assert [r["path"] for r in d["ranked"]][0] == "/r/r2.png"


def test_rank_skipped_inputs():
    rk = _ranking()
    assert rk["/in/b.png"]["skipped"] == "no_person" and rk["/in/b.png"]["ranked"] == []
    assert rk["/in/c.png"]["skipped"] == "unreadable"


def test_scorer_unavailable_message(monkeypatch):
    import sys
    from tools.bakeoff.rank import default_scorer
    monkeypatch.setitem(sys.modules, "posematch.scoring", None)
    with pytest.raises(ScorerUnavailable, match="posematch.scoring"):
        default_scorer()


# ---- picks and labels ----


def test_picks_pass_and_fail():
    rk = _ranking()
    picks = {"a.png": ["r1.png", "r3.png", "r4.png", "r2.png", "r5.png"], "d.png": ["r2.png"]}
    res = evaluate_picks(rk, picks, top=2)
    a = res["inputs"]["a.png"]
    assert a["in_top"] == 2 and a["needed"] == 4 and not a["passed"]
    ranks = {m["reference"]: (m["rank"], m["group"]) for m in a["missed"]}
    assert ranks == {"r4.png": (3, "ranked"), "r2.png": (4, "ranked"), "r5.png": (None, "not_enough_body")}
    assert res["inputs"]["d.png"]["passed"] and not res["passed"]
    assert res["passed_inputs"] == 1 and res["total_inputs"] == 2
    ok = evaluate_picks(rk, {"a.png": ["r1.png", "r3.png", "r4.png", "r2.png", "r5.png"]}, top=10)
    assert ok["inputs"]["a.png"]["needed"] == 4 and ok["inputs"]["a.png"]["in_top"] == 4
    assert ok["passed"]
    assert evaluate_picks(rk, {"a.png": ["r6.png", "r7.png"]}, top=10)["inputs"]["a.png"]["missed"][1]["group"] == "unreadable"
    skipped = evaluate_picks(rk, {"b.png": ["r1.png"]})
    assert skipped["inputs"]["b.png"]["missed"][0]["group"] == "input_no_person"


def test_picks_need_four_of_five_rounding():
    rk = _ranking()
    res = evaluate_picks(rk, {"a.png": ["r1.png", "r3.png", "r4.png"]}, top=3)
    assert res["inputs"]["a.png"]["needed"] == 3  # ceil(0.8 * 3)


def test_unknown_and_duplicate_names():
    rk = _ranking()
    with pytest.raises(InputFileError, match="zzz.png"):
        evaluate_picks(rk, {"zzz.png": ["r1.png"]})
    with pytest.raises(InputFileError, match="nope.png"):
        evaluate_picks(rk, {"a.png": ["nope.png"]})
    dup = {"/in/a.png": rk["/in/a.png"], "/in2/a.png": rk["/in/a.png"]}
    with pytest.raises(InputFileError, match="same name"):
        evaluate_picks(dup, {})
    with pytest.raises(InputFileError, match="ghost"):
        evaluate_labels(rk, {"front": ["ghost.png"]})
    with pytest.raises(InputFileError, match="mirrored pair"):
        evaluate_labels(rk, {"mirrored_pairs": [["a.png", "d.png"]]})


def test_labels_front_back_and_mirrored():
    rk = _ranking()
    bad = evaluate_labels(rk, {"front": ["a.png"], "back": ["r3.png"]}, top=3)
    assert not bad["front_back"]["passed"]
    assert bad["front_back"]["violations"][0]["reference"] == "r3.png"
    far = evaluate_labels(rk, {"front": ["a.png"], "back": ["r2.png"]}, top=3)
    assert far["front_back"]["passed"]  # r2 is rank 4, outside the top 3
    rev = evaluate_labels(rk, {"back": ["a.png"], "front": ["r1.png"]}, top=3)
    assert not rev["front_back"]["passed"]
    # r3 is flagged mirrored by the stub, r1 is not
    good = evaluate_labels(rk, {"mirrored_pairs": [["a.png", "r3.png"], ["r3.png", "d.png"]]})
    assert good["mirrored"]["passed"]
    miss = evaluate_labels(rk, {"mirrored_pairs": [["a.png", "r1.png"]]})
    assert not miss["mirrored"]["passed"] and not miss["passed"]
    unfound = evaluate_labels(rk, {"mirrored_pairs": [["a.png", "r5.png"]]})
    assert unfound["mirrored"]["pairs"][0]["found"] is False


# ---- bone lengths ----


def test_bone_lengths_fixture_ratio_one():
    stats = bone_length_stats([facing_camera_person()] * 3)
    assert stats["people"] == 3
    assert stats["upper_arm_lr_ratio"]["median"] == pytest.approx(1.0)
    assert stats["upper_arm_lr_ratio"]["share_outside"] == 0.0
    assert stats["thigh_lr_ratio"]["median"] == pytest.approx(1.0)
    aw = stats["upper_arm_over_shoulder_width"]
    assert aw["p5"] == pytest.approx(aw["p95"])


def test_bone_lengths_depth_stretch_changes_stats():
    turned = fake_person(90.0)
    j = turned.joints3d.copy()
    j[:, 2] *= 3.0
    stretched = Person(j, turned.conf, turned.joints2d, turned.bbox, 1.0)
    before = bone_length_stats([turned])["upper_arm_over_shoulder_width"]["p50"]
    after = bone_length_stats([stretched])["upper_arm_over_shoulder_width"]["p50"]
    assert after < before * 0.6
    mixed = bone_length_stats([fake_person(0.0), fake_person(90.0), stretched])
    aw = mixed["upper_arm_over_shoulder_width"]
    assert aw["p95"] > aw["p5"] * 1.5


def test_bone_lengths_hidden_legs_and_empty():
    legless = fake_person(20.0, hide_legs=True)
    stats = bone_length_stats([legless])
    assert stats["thigh_lr_ratio"]["n"] == 0 and stats["thigh_lr_ratio"]["median"] is None
    assert stats["upper_arm_lr_ratio"]["n"] == 1
    assert bone_length_stats([])["upper_arm_over_shoulder_width"]["p50"] is None
    asym = facing_camera_person()
    j = asym.joints3d.copy()
    j[JOINT_INDEX["left_elbow"]] += np.array([0.0, 0.5, 0.0], dtype=np.float32)
    out = bone_length_stats([Person(j, asym.conf, asym.joints2d, asym.bbox, 1.0)])
    assert out["upper_arm_lr_ratio"]["share_outside"] == 1.0


# ---- engine_error, duplicates, three-way results, backslash names ----


def test_rank_engine_error_groups_and_skipped():
    inputs = _saved({"/in/a.png": _rec("ok", 0.0), "/in/e.png": _rec("engine_error")})
    refs = _saved({"/r/r1.png": _rec("ok", 1.0), "/r/r2.png": _rec("engine_error")})
    rk = rank_references(inputs, refs, stub_scorer, ScoreWeights(), True, facing_label=lambda p: None)
    assert rk["/in/a.png"]["engine_error"] == ["/r/r2.png"]
    assert rk["/in/e.png"]["skipped"] == "engine_error"
    res = evaluate_picks(rk, {"a.png": ["r1.png", "r2.png"], "e.png": ["r1.png"]})
    miss = res["inputs"]["a.png"]["missed"][0]
    assert miss["reference"] == "r2.png" and miss["group"] == "engine_error"
    assert res["inputs"]["e.png"]["missed"][0]["group"] == "input_engine_error"


def test_duplicate_names_in_picks_and_labels_rejected():
    rk = _ranking()
    with pytest.raises(InputFileError, match="a.png.*r1.png"):
        evaluate_picks(rk, {"a.png": ["r1.png", "r3.png", "r1.png"]})
    with pytest.raises(InputFileError, match="front"):
        evaluate_labels(rk, {"front": ["a.png", "a.png"]})
    with pytest.raises(InputFileError, match="back"):
        evaluate_labels(rk, {"back": ["r1.png", "r1.png"]})
    with pytest.raises(InputFileError, match="both"):
        evaluate_labels(rk, {"front": ["a.png"], "back": ["a.png"]})
    with pytest.raises(InputFileError, match="twice"):
        evaluate_labels(rk, {"mirrored_pairs": [["a.png", "r3.png"], ["r3.png", "a.png"]]})


def test_front_back_unchecked_is_none_with_reasons():
    rk = _ranking()
    res = evaluate_labels(rk, {"front": ["b.png"], "back": ["r1.png"]})
    fb = res["front_back"]
    assert fb["passed"] is None and fb["inputs_checked"] == 0
    assert fb["skipped"] == [{"input": "b.png", "reason": "no_person"}]
    assert res["passed"] is None
    only_refs = evaluate_labels(rk, {"front": ["r1.png"], "back": ["r2.png"]})
    assert only_refs["front_back"]["passed"] is None and only_refs["passed"] is None
    nothing = evaluate_labels(rk, {})
    assert nothing["front_back"]["passed"] is True and nothing["passed"] is None


def test_mirrored_pair_with_skipped_input_is_none_and_overall_three_way():
    rk = _ranking()
    res = evaluate_labels(rk, {"mirrored_pairs": [["b.png", "r3.png"]]})
    pair = res["mirrored"]["pairs"][0]
    assert pair["passed"] is None and "no_person" in pair["reason"]
    assert res["mirrored"]["passed"] is None and res["passed"] is None
    mixed = evaluate_labels(rk, {"mirrored_pairs": [["b.png", "r3.png"], ["a.png", "r1.png"]]})
    assert mixed["passed"] is False  # False beats None
    good = evaluate_labels(rk, {"front": ["a.png"], "back": ["r2.png"],
                                "mirrored_pairs": [["a.png", "r3.png"]]}, top=3)
    assert good["passed"] is True
    none_and_ok = evaluate_labels(rk, {"front": ["b.png"], "mirrored_pairs": [["a.png", "r3.png"]]})
    assert none_and_ok["passed"] is None


def test_backslash_paths_in_helpers():
    from tools.bakeoff.names import file_name
    assert file_name(r"C:\photos\input.jpg") == "input.jpg"
    assert file_name("/a/b/c.png") == "c.png" and file_name("c.png") == "c.png"
    assert file_name(r"C:/x\y/z.png") == "z.png"
    rec = _rec("ok", 0.0)
    inputs = _saved({r"C:\photos\input.jpg": rec})
    refs = _saved({r"C:\refs\r1.jpg": _rec("ok", 1.0)})
    rk = rank_references(inputs, refs, stub_scorer, ScoreWeights(), True, facing_label=lambda p: None)
    res = evaluate_picks(rk, {"input.jpg": ["r1.jpg"]})
    assert res["passed"]
    assert evaluate_labels(rk, {"front": ["input.jpg"], "back": ["r1.jpg"]})["front_back"]["violations"]


def test_default_scorer_flag_turns_the_front_back_check_off():
    from posematch.contract import facing_camera_person
    from posematch.scoring import score_pair  # noqa: F401  (scoring must be importable)
    from tools.bakeoff.rank import default_scorer

    p = facing_camera_person()
    j = p.joints3d.copy()
    j[[JOINT_INDEX["left_shoulder"], JOINT_INDEX["right_shoulder"]]] = j[
        [JOINT_INDEX["right_shoulder"], JOINT_INDEX["left_shoulder"]]
    ]
    j[[JOINT_INDEX["left_hip"], JOINT_INDEX["right_hip"]]] = j[
        [JOINT_INDEX["right_hip"], JOINT_INDEX["left_hip"]]
    ]
    away = Person(j, p.conf, p.joints2d, p.bbox, 1.0)
    w = ScoreWeights()
    assert default_scorer()(away, p, w, False).facing_uncertain is True
    assert default_scorer(True)(away, p, w, False).facing_uncertain is True
    assert default_scorer(False)(away, p, w, False).facing_uncertain is False
