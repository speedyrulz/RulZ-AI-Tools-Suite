"""1.19.0 feature 5: how well a confidence separates the pictures marked Right from those marked Wrong, and the
confidence suggested from it. Hand-made marks with figures worked out by hand; no model."""

from __future__ import annotations

import json
import math

import pytest
from review_support import PicFake, make_client
from test_dataset_export import entry, make_run, solid
from test_multi_tags import _v1_run

from crawler_app.review import _step_below, measure_marks, near_miss_key

RED = (255, 0, 0)
META = {"tags": [{"id": "t", "rubric": "r", "threshold": 0.7, "prompt": ""}], "threshold": 0.6}


def res(match, conf):
    return {"match": match, "confidence": conf, "evidence": "", "passed": True}


def match(file, conf, **extra):
    return {"file": file, "tags": {"t": res(True, conf)}, **extra}


def near(n, yes, conf, tag="t"):
    sha = f"{n:064x}"
    return {"key": near_miss_key(sha), "sha256": sha, "source_path": "x", "tags": {tag: res(yes, conf)}}


def measure(right=(), wrong=(), near_right=(), near_wrong=(), meta=META, **kw):
    """right / wrong: confidences of saved matches; near_*: (yes?, confidence) of near-misses."""
    marks, matches, misses = {}, [], []
    for value, confs in ((True, right), (False, wrong)):
        for conf in confs:
            matches.append(match(f"{len(matches)}.png", conf))
            marks[matches[-1]["file"]] = value
    for value, answers in ((True, near_right), (False, near_wrong)):
        for yes, conf in answers:
            misses.append(near(len(misses), yes, conf))
            marks[misses[-1]["key"]] = value
    return measure_marks("t", {"t": marks}, meta, matches, misses, **kw)


def figures(threshold, kept_right, kept_wrong, precision, recall):
    return {"threshold": threshold, "kept_right": kept_right, "kept_wrong": kept_wrong,
            "precision": precision, "recall": recall}


def test_the_figures_are_the_ones_worked_out_by_hand():
    # Right 0.95 0.92 0.88 0.75, Wrong 0.90 0.80 0.78 0.72. F1 = 2 * kept right / (kept right + kept wrong + 4):
    # at 0.75: 4 right 3 wrong = 8/11 = 0.727; at 0.88: 3 right 1 wrong = 6/8 = 0.75; at 0.92: 2 right = 4/6 = 0.667
    m = measure(right=(0.95, 0.92, 0.88, 0.75), wrong=(0.90, 0.80, 0.78, 0.72))
    assert m == {"right": 4, "wrong": 4, "removed": 0, "ready": True,
                 "current": figures(0.7, 4, 4, 0.5, 1.0), "suggested": figures(0.88, 3, 1, 0.75, 0.75)}


def test_a_no_marked_right_lowers_recall_at_every_confidence():
    m = measure(right=(0.9, 0.9, 0.9), wrong=(0.8, 0.8, 0.8), near_right=[(False, 0.55)])
    assert m["right"] == 4
    assert m["current"] == figures(0.7, 3, 3, 0.5, 0.75)
    assert m["suggested"] == figures(0.9, 3, 0, 1.0, 0.75)


def test_a_yes_under_the_searchs_own_confidence_can_lower_the_suggestion():
    m = measure(right=(0.9, 0.8), wrong=(0.72,), near_right=[(True, 0.6), (True, 0.62)],
                near_wrong=[(True, 0.4), (False, 0.7)])
    assert m["current"] == figures(0.7, 2, 1, 2 / 3, 0.5)
    assert m["suggested"] == figures(0.6, 4, 1, 0.8, 1.0)  # below what this search saved: only a re-check can use it


@pytest.mark.parametrize("right, wrong, ready", [((), (), False), ((0.9,) * 2, (0.8,) * 9, False),
                                                 ((0.9,) * 9, (0.8,) * 2, False), ((0.9,) * 3, (0.8,) * 3, True)])
def test_no_figures_before_three_of_each(right, wrong, ready):
    m = measure(right=right, wrong=wrong)
    assert (m["right"], m["wrong"], m["ready"]) == (len(right), len(wrong), ready)
    assert (m["current"] is not None) is (m["suggested"] is not None) is ready


def test_equal_scores_go_to_the_better_precision_and_then_to_the_higher_confidence():
    # Right 0.9 0.8 0.7, Wrong 0.75 0.75 0.75. At 0.9: 1 right 0 wrong, F1 2/4; at 0.8: 2 right, 4/5; at 0.7: 6/9.
    assert measure(right=(0.9, 0.8, 0.7), wrong=(0.75,) * 3)["suggested"] == figures(0.8, 2, 0, 1.0, 2 / 3)
    # Right 0.95 0.95 0.7 0.7, Wrong 0.8 x 4: at 0.95 F1 = 4/6 (precision 1), at 0.7 F1 = 8/12 (precision 1/2): a tie
    assert measure(right=(0.95, 0.95, 0.7, 0.7), wrong=(0.8,) * 4)["suggested"] == figures(0.95, 2, 0, 1.0, 0.5)
    # every Wrong is a no: each confidence up to 0.9 keeps the same pictures, and the highest is taken
    m = measure(right=(0.9, 0.95, 0.99), near_wrong=[(False, 0.6)] * 3)
    assert m["suggested"] == figures(0.9, 3, 0, 1.0, 1.0)


def test_no_yes_among_the_right_ones_means_no_suggestion():
    m = measure(wrong=(0.9, 0.8, 0.75), near_right=[(False, 0.6)] * 3)
    assert m["ready"] is True and m["suggested"] is None
    assert m["current"] == figures(0.7, 0, 3, 0.0, 0.0)


def test_nothing_kept_has_no_precision_rather_than_none_right():
    m = measure(near_right=[(True, 0.5)] * 3, near_wrong=[(True, 0.4)] * 3)
    assert m["current"] == figures(0.7, 0, 0, None, 0.0) and m["suggested"] == figures(0.5, 3, 0, 1.0, 1.0)


def test_a_suggestion_is_a_step_of_the_slider_and_keeps_the_picture_it_came_from():
    for n in range(101):
        assert _step_below(n / 100) == n / 100  # 0.57 * 100 is 56.99999999999999
    for conf, step in ((0.5749, 0.57), (0.9999, 0.99), (math.nextafter(0.57, 0), 0.56), (0.004, 0.0), (1.0, 1.0)):
        assert _step_below(conf) == step
    # 0.915 and 0.912 share a step: the figures are those at 0.91, as the slider would keep them
    m = measure(right=(0.915, 0.916, 0.917), wrong=(0.912, 0.8, 0.8))
    assert m["suggested"] == figures(0.91, 3, 1, 0.75, 1.0)
    # measured again as the search's own confidence, it gives the same figures
    again = measure(right=(0.915, 0.916, 0.917), wrong=(0.912, 0.8, 0.8), meta={"tags": [{"id": "t", "threshold": 0.91}]})
    assert again["current"] == m["suggested"]


def test_removed_pictures_count_replaced_ones_and_stale_marks_do_not():
    matches = [match("a.png", 0.9), match("b.png", 0.9), match("c.png", 0.9), match("d.png", 0.8), match("e.png", 0.8),
               match("f.png", 0.8), match("small.png", 0.99, replaced_by="a.png"), match("unmarked.png", 0.99)]
    marks = dict.fromkeys(("a.png", "b.png", "c.png", "small.png", "gone.png", "nm:" + "0" * 64), True)
    marks |= dict.fromkeys(("d.png", "e.png", "f.png"), False)
    m = measure_marks("t", {"t": marks}, META, matches, [], frozenset({"c.png", "d.png", "e.png", "unmarked.png"}))
    assert (m["right"], m["wrong"], m["removed"], m["ready"]) == (3, 3, 3, True)
    assert m["suggested"] == figures(0.9, 3, 0, 1.0, 1.0)


def test_a_confidence_that_is_no_number_is_left_out_and_a_missing_threshold_gives_no_current_figures():
    matches = [match(f"{i}.png", c) for i, c in enumerate((0.9, 0.9, 0.9, 0.8, 0.8, 0.8))]
    matches += [match("nan.png", float("nan")), match("text.png", "high"), match("none.png", None), match("big.png", 7),
                {"file": "odd.png", "tags": {"t": "yes"}}, {"file": "other.png", "tags": {"u": res(True, 0.9)}}]
    marks = {m["file"]: i < 3 or i > 5 for i, m in enumerate(matches)}
    for thr in (None, "0.7", True, float("nan"), 10**400):
        m = measure_marks("t", {"t": marks}, {"tags": [{"id": "t", "threshold": thr}]}, matches, [])
        assert (m["right"], m["wrong"], m["current"]) == (3, 3, None) and m["suggested"]["threshold"] == 0.9
        json.dumps(m, allow_nan=False)
    m = measure_marks("t", {"t": marks}, {"tags": [{"id": "t"}], "threshold": 0.85}, matches, [])
    assert m["current"] == figures(0.85, 3, 0, 1.0, 1.0)  # the run's own, as a re-check takes it


# ---- through the routes ----------------------------------------------------------------------------------------------


def test_each_description_is_measured_by_itself_and_a_mark_answers_with_the_new_figures(tmp_path):
    tags = [{"id": "red", "rubric": "r", "threshold": 0.7, "prompt": ""},
            {"id": "big", "rubric": "r", "threshold": 0.5, "prompt": ""}]
    files = {f"{n}.png": solid(RED, (50, 50 + i)) for i, n in enumerate("abcdef")}
    entries = [entry(f, 0.9, tags={"red": res(True, 0.9 if i < 3 else 0.8), "big": res(i % 2 == 0, 0.6 + i / 100)})
               for i, f in enumerate(files)]
    folder = make_run(tmp_path, "run1", files, entries, tags=tags, mode="any", format=2)
    raw = (folder / "matches.json").read_bytes()
    empty = {"right": 0, "wrong": 0, "removed": 0, "ready": False, "current": None, "suggested": None}
    with make_client(tmp_path, PicFake()) as c:
        assert c.get("/api/history/run1/review").json()["stats"] == {"red": empty, "big": empty}
        for tag in ("red", "big"):
            for i, f in enumerate(files):
                r = c.post("/api/history/run1/labels", json={"tag_id": tag, "key": f, "value": i < 3}).json()
        assert r["stats"] == {  # big: Right 0.60 yes, 0.61 no, 0.62 yes; Wrong 0.63 no, 0.64 yes, 0.65 no
            "right": 3, "wrong": 3, "removed": 0, "ready": True,
            "current": figures(0.5, 2, 1, 2 / 3, 2 / 3), "suggested": figures(0.6, 2, 1, 2 / 3, 2 / 3)}
        stats = c.get("/api/history/run1/review").json()["stats"]
        assert stats["big"] == r["stats"]
        assert stats["red"] == {"right": 3, "wrong": 3, "removed": 0, "ready": True,
                                "current": figures(0.7, 3, 3, 0.5, 1.0), "suggested": figures(0.9, 3, 0, 1.0, 1.0)}
        # a removed picture still counts, and is told; it can still be marked
        assert c.post("/api/history/run1/removed", json={"file": "d.png", "removed": True}).status_code == 200
        assert c.get("/api/history/run1/review").json()["stats"]["red"] == {**stats["red"], "removed": 1}
        r = c.post("/api/history/run1/labels", json={"tag_id": "red", "key": "d.png", "value": None}).json()
        assert r["stats"] == {"right": 3, "wrong": 2, "removed": 0, "ready": False, "current": None, "suggested": None}
    assert (folder / "matches.json").read_bytes() == raw


def test_a_format_1_run_is_measured_through_its_one_description(tmp_path):
    folder, raw = _v1_run(tmp_path / "out")
    files = [m["file"] for m in json.loads(raw)["matches"]]  # confidences 0.7, 0.8, 0.9
    with make_client(tmp_path, PicFake()) as c:
        for f in files:
            r = c.post(f"/api/history/{folder.name}/labels", json={"tag_id": "red_shape", "key": f, "value": True})
        assert r.json()["stats"] == {"right": 3, "wrong": 0, "removed": 0, "ready": False, "current": None,
                                     "suggested": None}
    misses, doc = [near(i, True, 0.6, "red_shape") for i in range(3)], json.loads(raw)
    marks = dict.fromkeys(files, True) | {n["key"]: False for n in misses}
    m = measure_marks("red_shape", {"red_shape": marks}, doc, doc["matches"], misses)
    assert m["current"] == figures(0.7, 3, 0, 1.0, 1.0) == m["suggested"]
