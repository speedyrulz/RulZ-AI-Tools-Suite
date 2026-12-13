"""Clarity (rulztrainer/clarity.py): the measure, the softer flags, the record fields, the sidecar for finished runs,
the readers that merge it, and the places the numbers travel (agent, Fleet, remote summaries, history). CPU only,
generated pictures, nothing of the user's is read or written."""
import dataclasses
import json
import os
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from PIL import Image, ImageFilter

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from rulztrainer import clarity as C  # noqa: E402
from rulztrainer import history  # noqa: E402
from rulztrainer import likeness as L  # noqa: E402

# ---------------------------------------------------------------- pictures


def texture(size: int, seed: int = 1, smooth: float = 0.0) -> Image.Image:
    """A noise texture with edges: sharp detail at every pixel (smooth > 0 blurs the noise first)."""
    rng = np.random.default_rng(seed)
    a = (rng.random((size, size)) * 255).astype(np.uint8)
    im = Image.fromarray(a, "L").convert("RGB")
    return im.filter(ImageFilter.GaussianBlur(smooth)) if smooth else im


def save(im: Image.Image, path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    im.save(path)
    return path


# ---------------------------------------------------------------- measure


def test_a_blurred_picture_reads_lower(tmp_path):
    sharp = texture(512)
    a = C.measure(save(sharp, tmp_path / "a.png"))
    b = C.measure(save(sharp.filter(ImageFilter.GaussianBlur(1.2)), tmp_path / "b.png"))
    assert a["index"] > 3 * b["index"] > 0
    assert set(a) == {"index", "raw", "contrast", "area"} and a["area"] == 512 * 512


def test_the_same_picture_at_1024_and_2048_reads_alike(tmp_path):
    big = texture(2048, seed=3, smooth=1.5)  # detail rendered at 2048
    small = big.resize((1024, 1024), Image.Resampling.LANCZOS)  # the same picture saved at 1024
    a = C.measure(save(big, tmp_path / "big.png"))
    b = C.measure(save(small, tmp_path / "small.png"))
    assert a["area"] == b["area"] == C.MAX_AREA
    assert a["index"] == pytest.approx(b["index"], rel=0.03)


def test_a_small_picture_is_not_enlarged_and_a_tall_one_is_shrunk_to_the_area(tmp_path):
    assert C.measure(save(texture(512), tmp_path / "s.png"))["area"] == 512 * 512
    tall = Image.fromarray((np.random.default_rng(2).random((2400, 1200)) * 255).astype(np.uint8), "L")
    got = C.measure(save(tall, tmp_path / "t.png"))
    assert abs(got["area"] - C.MAX_AREA) / C.MAX_AREA < 0.01


def test_a_flat_picture_reads_zero_and_an_unreadable_one_reads_none(tmp_path):
    flat = C.measure(save(Image.new("RGB", (64, 64), (90, 90, 90)), tmp_path / "f.png"))
    assert flat["index"] == 0.0 and flat["area"] == 64 * 64
    junk = tmp_path / "junk.png"
    junk.write_bytes(b"not a picture")
    assert C.measure(junk) is None
    assert C.measure(tmp_path / "missing.png") is None
    assert C.measure(save(Image.new("RGB", (2, 2)), tmp_path / "tiny.png")) is None


# ---------------------------------------------------------------- the step summary and the flags


def test_step_summary_means_the_measured_pictures():
    m = lambda i, a=100: {"index": i, "raw": 0.01 * i, "contrast": 0.1, "area": a}  # noqa: E731
    out = C.step_summary({"face": [m(10), None, m(20)], "body": []})
    assert out["face_clarity"] == 15.0 and out["body_clarity"] is None
    assert out["clarity_seeds"] == {"face": [10, None, 20], "body": []}
    assert out["clarity_detail"]["face"][1] is None and out["clarity_detail"]["face"][0] == [0.1, 0.1, 100]
    none = C.step_summary({})
    assert none == {f: None for f in C.FIELDS}
    assert C.step_summary({"face": [None]})["face_clarity"] is None  # looked at, nothing readable


def test_soft_flags_use_the_ratio_and_only_the_same_area():
    area = {"a": 100, "b": 100, "c": 100, "d": 100}
    got = C.soft_flags({"a": 100.0, "b": 69.0, "c": 71.0, "d": 70.0}, area)
    assert got == {"a": False, "b": True, "c": False, "d": False}  # exactly 70% is not softer
    assert C.soft_flags({"a": 100.0, "b": 10.0}, {"a": 100, "b": 200}) == {"a": False, "b": False}  # not comparable
    assert C.soft_flags({"a": 100.0, "b": None, "c": 10.0}, {"a": 1, "b": 1, "c": 2}) == \
        {"a": False, "b": False, "c": False}  # a None is never flagged; c is alone at its area
    assert C.soft_flags({"a": 100.0, "b": 10.0, "c": 5.0}, {"a": 1, "b": 1, "c": None}) == \
        {"a": False, "b": True, "c": False}
    assert C.soft_below({"a": 100.0, "b": 69.0}, {"a": 1, "b": 1}) == {"b": 31}


def rec(step, face=None, body=None, area=1000, images=()):
    r = {"step": step, "face_clarity": face, "body_clarity": body, "images": list(images)}
    r["clarity_detail"] = {"face": [[0.1, 0.1, area]] if face is not None else [],
                           "body": [[0.1, 0.1, area]] if body is not None else []}
    return r


def test_compare_sets_flags_per_step_and_marks_mixed_areas():
    sets = C.compare_sets({"x": [rec(100, 50.0, 40.0), rec(200, 60.0, 40.0)],
                           "y": [rec(100, 20.0, 41.0), rec(200, 59.0, 10.0, area=2000)],
                           "z": [rec(300, 5.0, 5.0)]})
    assert sets["soft"]["face"] == {"100": {"y": 60}}
    assert sets["soft"]["body"] == {}  # step 200's body (10 against 40) is at different areas: never compared
    assert sets["mixed"]["body"] == [200] and sets["mixed"]["face"] == [200]


def test_series_of_lists_the_steps_that_have_a_value():
    out = C.series_of([rec(0, 40.0, None), rec(100, 30.0, 20.0)])
    assert out["face_clarity"] == [[0, 40.0], [100, 30.0]] and out["body_clarity"] == [[100, 20.0]]
    assert out["clarity_area"]["face"] == [[0, 1000], [100, 1000]]
    assert C.series_of([{"step": 5}])["face_clarity"] == []


# ---------------------------------------------------------------- the record


def test_the_record_carries_the_fields_and_an_old_row_reads_fine():
    fields = {f.name for f in dataclasses.fields(L.ProbeRecord)}
    assert set(C.FIELDS) <= fields
    r = L.ProbeRecord(0, None, None, None, None, None, None, 1.0, 0.0, None, None, 0)
    d = dataclasses.asdict(r)
    assert all(d[f] is None for f in C.FIELDS)
    old = {k: v for k, v in d.items() if k not in C.FIELDS}  # a row written before 4.106.0
    assert L.ProbeRecord(**old).face_clarity is None
    assert C.series_of([old])["face_clarity"] == []
    assert C.merged_records(None, [old]) == [old]


def test_the_controller_puts_the_measured_fields_on_the_record_even_without_a_face_score():
    cfg = SimpleNamespace()
    from rulztrainer.config import TrainConfig

    cfg = TrainConfig()
    ctl = L.LikenessController(cfg)
    m = {"index": 12.0, "raw": 0.012, "contrast": 1.0, "area": 4096}
    seeds = {"face": [None], "body": [], "clarity": {"face": [m], "body": []}}
    rec_, _ = ctl.update(0, None, None, ["step000000_face_0.png"], seeds)  # the face scorer found no face
    assert rec_.face_clarity == 12.0 and rec_.body_clarity is None
    assert rec_.clarity_seeds == {"face": [12.0], "body": []}
    assert rec_.clarity_detail["face"] == [[0.012, 1.0, 4096]]
    assert ctl.last_clarity["face_clarity"] == 12.0
    bare, _ = L.LikenessController(cfg).update(0, 50.0, None, [], {"face": [50.0], "body": []})
    assert bare.face_clarity is None and bare.clarity_seeds is None


def test_people_fields_are_the_mean_over_people():
    a = rec(0, 10.0, None)
    a["clarity_seeds"] = {"face": [10.0], "body": []}
    b = rec(0, 30.0, 8.0)
    b["clarity_seeds"] = {"face": [30.0], "body": [8.0]}
    out = C.people_fields([a, b])
    assert out["face_clarity"] == 20.0 and out["body_clarity"] == 8.0
    assert out["clarity_seeds"] == {"face": [10.0, 30.0], "body": [8.0]}
    assert len(out["clarity_detail"]["face"]) == 2
    assert C.people_fields([{"step": 0}])["face_clarity"] is None


# ---------------------------------------------------------------- the sidecar for a finished run


def make_run(tmp_path: Path):
    """A finished run folder: plain probes at steps 0 and 100, a race row's probes (prefixed), a prompt-check
    picture, and a face picture of step 100 that is gone."""
    run = tmp_path / "output" / "job"
    probes = run / "probes"
    save(texture(256, 1), probes / "step000000_face_0.png")
    save(texture(256, 2).filter(ImageFilter.GaussianBlur(1.5)), probes / "step000000_body_0.png")
    save(texture(256, 3), probes / "step000100_face_0.png")
    # step000100_face_1.png is missing on purpose
    save(texture(256, 4), probes / "step000100_check-cafe_0.png")
    save(texture(256, 5), probes / "lr_low_step000100_face_0.png")
    save(texture(256, 6).filter(ImageFilter.GaussianBlur(1.5)), probes / "lr_high_step000100_face_0.png")
    rows = [
        {"step": 0, "face": 50.0, "images": ["output/job/probes/step000000_face_0.png",
                                              "output/job/probes/step000000_body_0.png"]},
        {"step": 100, "face": 60.0, "images": ["output/job/probes/step000100_face_0.png",
                                                "output/job/probes/step000100_face_1.png",
                                                "output/job/probes/step000100_check-cafe_0.png"]},
        {"step": 100, "face": 61.0, "images": ["output/job/probes/lr_low_step000100_face_0.png"]},
        {"step": 100, "face": 41.0, "images": ["output/job/probes/lr_high_step000100_face_0.png"]},
    ]
    text = "".join(json.dumps(r) + "\n" for r in rows)
    (run / "likeness.jsonl").write_text(text, encoding="utf-8", newline="\n")
    return run, rows, text


def test_measure_run_writes_the_sidecar_and_leaves_likeness_alone(tmp_path):
    run, rows, text = make_run(tmp_path)
    before = (run / "likeness.jsonl").read_bytes()
    got = C.measure_run(run)
    assert got == {"steps_measured": 4, "pictures_measured": 5, "pictures_missing": 1}
    assert (run / "likeness.jsonl").read_bytes() == before
    assert not (run / "clarity.jsonl.tmp").exists()
    side = [json.loads(x) for x in (run / "clarity.jsonl").read_text(encoding="utf-8").splitlines()]
    assert [(r["step"], r["racer"]) for r in side] == [(0, ""), (100, ""), (100, "lr_low"), (100, "lr_high")]
    assert all(r["source"] == "measured" for r in side)
    assert side[0]["face_clarity"] is not None and side[0]["body_clarity"] is not None
    assert side[0]["body_clarity"] < side[0]["face_clarity"]  # the blurred body picture
    assert side[1]["clarity_seeds"]["face"][1] is None and side[1]["clarity_seeds"]["face"][0] is not None
    assert side[1]["face_clarity"] == side[1]["clarity_seeds"]["face"][0]  # the missing picture is not in the mean
    assert side[1]["clarity_detail"]["face"][1] is None
    assert side[2]["face_clarity"] > 3 * side[3]["face_clarity"]  # race rows stay apart by their prefix
    assert side[1]["clarity_detail"]["face"][0][2] == 256 * 256


def test_measure_run_is_atomic(tmp_path, monkeypatch):
    run, _rows, _text = make_run(tmp_path)
    (run / "clarity.jsonl").write_text('{"step": 0, "racer": "", "face_clarity": 1.0}\n', encoding="utf-8")

    def boom(*a, **k):
        raise OSError("disk full")

    monkeypatch.setattr(os, "replace", boom)
    with pytest.raises(OSError):
        C.measure_run(run)
    assert json.loads((run / "clarity.jsonl").read_text(encoding="utf-8"))["face_clarity"] == 1.0  # the old one stays


def test_measure_run_reads_status_json_and_skips_a_run_without_pictures(tmp_path):
    run = tmp_path / "output" / "other"
    save(texture(128, 1), run / "probes" / "step000050_face_0.png")
    (run / "status.json").write_text(json.dumps({"probes": [{"step": 50, "images": ["x/probes/step000050_face_0.png"]}]}),
                                     encoding="utf-8")
    assert C.measure_run(run)["pictures_measured"] == 1 and (run / "clarity.jsonl").is_file()
    empty = tmp_path / "empty"
    empty.mkdir()
    assert C.measure_run(empty) == {"steps_measured": 0, "pictures_measured": 0, "pictures_missing": 0}
    assert not (empty / "clarity.jsonl").exists()


def test_merged_records_fills_by_step_and_race_row_and_keeps_what_a_record_has(tmp_path):
    run, rows, _text = make_run(tmp_path)
    C.measure_run(run)
    own = dict(rows[0], face_clarity=99.0, clarity_seeds={"face": [99.0], "body": []})  # measured live
    merged = C.merged_records(run, [own, rows[1], rows[2], rows[3]])
    assert merged[0]["face_clarity"] == 99.0  # its own fields win
    assert merged[1]["face_clarity"] is not None and "face_clarity" not in rows[1]  # copies, inputs untouched
    assert merged[2]["face_clarity"] > 3 * merged[3]["face_clarity"]
    assert merged[2]["step"] == 100 and merged[2]["images"] == rows[2]["images"]
    assert C.merged_records(run / "nowhere", [rows[0]]) == [rows[0]]
    assert C.merged_records(None, [rows[0]]) == [rows[0]]


def test_a_step_logged_twice_by_a_resumed_run_keeps_each_records_own_numbers(tmp_path):
    run = tmp_path / "output" / "job"
    save(texture(128, 1), run / "probes" / "step000100_face_0.png")  # the first record's picture: sharp
    save(texture(128, 2).filter(ImageFilter.GaussianBlur(1.5)), run / "probes" / "step000100_face_1.png")  # the resumed one
    rows = [{"step": 100, "images": ["output/job/probes/step000100_face_0.png"]},
            {"step": 100, "images": ["output/job/probes/step000100_face_1.png"]}]
    (run / "likeness.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8", newline="\n")
    C.measure_run(run)
    merged = C.merged_records(run, rows)
    assert merged[0]["face_clarity"] > 3 * merged[1]["face_clarity"] > 0
    assert merged[0]["clarity_seeds"]["face"] == [merged[0]["face_clarity"]]
    # a record whose pictures are not the sidecar's (another step-100 record) gets nothing; an old sidecar row
    # (no "names") still matches by step and race row
    other = {"step": 100, "images": ["output/job/probes/step000100_face_9.png"]}
    assert C.merged_records(run, [other]) == [other]
    lines = [json.loads(x) for x in (run / "clarity.jsonl").read_text(encoding="utf-8").splitlines()]
    for ln in lines:
        ln.pop("names")
    (run / "clarity.jsonl").write_text("".join(json.dumps(r) + "\n" for r in lines), encoding="utf-8", newline="\n")
    assert C.merged_records(run, [other])[0]["face_clarity"] == lines[-1]["face_clarity"]


def test_measure_run_of_a_per_person_row_matches_what_the_live_row_has(tmp_path):
    run = tmp_path / "output" / "job"
    p = run / "probes"
    save(texture(128, 1), p / "step000100_a_face_0.png")  # person a: one sharp picture
    save(texture(128, 2), p / "step000100_b_face_0.png")  # person b: a sharp and a blurred one
    save(texture(128, 3).filter(ImageFilter.GaussianBlur(1.5)), p / "step000100_b_face_1.png")
    pa, pb0, pb1 = (f"output/job/probes/step000100_{n}.png" for n in ("a_face_0", "b_face_0", "b_face_1"))
    row = {"step": 100, "images": [pa, pb0, pb1], "people": {"a": {"images": [pa]}, "b": {"images": [pb0, pb1]}}}
    (run / "likeness.jsonl").write_text(json.dumps(row) + "\n", encoding="utf-8", newline="\n")
    C.measure_run(run)
    side = json.loads((run / "clarity.jsonl").read_text(encoding="utf-8").splitlines()[0])
    mean_a, mean_b = side["people"]["a"]["face_clarity"], side["people"]["b"]["face_clarity"]
    assert mean_b < mean_a
    assert side["face_clarity"] == pytest.approx((mean_a + mean_b) / 2, rel=1e-5)  # not the picture-weighted mean
    assert len(side["clarity_seeds"]["face"]) == 3
    assert side["face_clarity"] == C.people_fields(side["people"].values())["face_clarity"]


def test_measuring_again_after_a_picture_was_deleted_keeps_its_number(tmp_path):
    run, rows, _text = make_run(tmp_path)
    first = C.measure_run(run)
    side1 = [json.loads(x) for x in (run / "clarity.jsonl").read_text(encoding="utf-8").splitlines()]
    (run / "probes" / "step000000_body_0.png").unlink()  # step 0's body picture
    (run / "probes" / "lr_low_step000100_face_0.png").unlink()  # a whole race row's only picture
    again = C.measure_run(run)
    assert again["pictures_measured"] == first["pictures_measured"] - 2 and again["pictures_missing"] == 3
    side2 = [json.loads(x) for x in (run / "clarity.jsonl").read_text(encoding="utf-8").splitlines()]
    assert len(side2) == len(side1)
    for a, b in zip(side1, side2):
        for f in C.FIELDS:
            assert a[f] == b[f], (a["step"], a["racer"], f)
    assert side2[0]["body_clarity"] is not None
    # a picture that is still there but new for the row: the earlier None is filled, the other numbers stay
    save(texture(256, 7), run / "probes" / "step000100_face_1.png")
    C.measure_run(run)
    side3 = [json.loads(x) for x in (run / "clarity.jsonl").read_text(encoding="utf-8").splitlines()]
    seeds = side3[1]["clarity_seeds"]["face"]
    assert seeds[0] == side1[1]["clarity_seeds"]["face"][0] and seeds[1] is not None
    assert side3[1]["face_clarity"] == pytest.approx(sum(seeds) / 2, rel=1e-5)  # the mean follows the merged numbers
    # a record gone from likeness.jsonl keeps its earlier row
    (run / "likeness.jsonl").write_text(json.dumps(rows[0]) + "\n", encoding="utf-8", newline="\n")
    C.measure_run(run)
    assert len([x for x in (run / "clarity.jsonl").read_text(encoding="utf-8").splitlines()]) == 4


def test_run_softer_leaves_step_0_out_and_groups_by_area():
    def r(step, v, area=4096):
        return {"step": step, "face_clarity": v, "body_clarity": v,
                "clarity_detail": {"face": [[0.1, 0.1, area]], "body": [[0.1, 0.1, area]]}}

    got = C.run_softer([r(0, 100.0), r(100, 40.0), r(200, 30.0), r(300, 20.0), r(400, 90.0, 8192), r(500, 10.0, 8192)])
    # step 0 (100) is not the best to measure against: at area 4096 the best is 40
    assert got["face"] == {300: 50, 500: 89} and got["body"] == got["face"]
    assert C.run_softer([r(0, 5.0), r(100, 40.0)]) == {"face": {}, "body": {}}  # one checkpoint: nothing to compare
    assert C.run_softer([r(100, None), {"step": 200}]) == {"face": {}, "body": {}}


def test_the_status_answer_fills_every_place_the_record_carries_probe_numbers(tmp_path):
    from rulztrainer.app import runview

    probes = [{"step": 100, "face_ema": 50.0, "images": ["a/probes/lr_low_step000100_face_0.png"]},
              {"step": 100, "face_ema": 40.0, "images": ["a/probes/lr_high_step000100_face_0.png"]}]
    sidecar = {"lr_low": 40.0, "lr_high": 12.0}
    merged = [{**r, "face_clarity": sidecar[C.racer_of(r["images"])], "clarity_seeds": {"face": [1.0], "body": []},
               "clarity_detail": {"face": [[0.1, 0.1, 4096]], "body": []}} for r in probes]
    record = {"id": "r", "probes": {"face": [[100, 50.0]], "racers": {"lr_low": {"face": [[100, 50.0]]},
                                                                      "lr_high": {"face": [[100, 40.0]]}}},
              "probe_raw": {"names": ["lr_low", "lr_high"], "records": [
                  {"step": 100, "face": 50.0, "body": None, "racer": "lr_low"},
                  {"step": 100, "face": 40.0, "body": None, "racer": "lr_high"}]}}
    out = runview._record_with_clarity(record, merged)
    assert out["probes"]["racers"]["lr_low"]["face_clarity"] == [[100, 40.0]]
    assert out["probes"]["racers"]["lr_high"]["face_clarity"] == [[100, 12.0]]  # per racer: no collapsing
    assert out["probes"]["face_clarity"] == [[100, 40.0], [100, 12.0]]  # the top level is every probe, as the likeness is
    assert [(e["racer"], e["face_clarity"]) for e in out["probe_raw"]["records"]] == [("lr_low", 40.0), ("lr_high", 12.0)]
    assert out["probe_raw"]["records"][0]["clarity_detail"]["face"][0][2] == 4096
    assert "face_clarity" not in record["probes"] and "face_clarity" not in record["probe_raw"]["records"][0]  # a copy
    assert runview._record_with_clarity(None, merged) is None


# ---------------------------------------------------------------- transport


def test_the_agent_fleet_and_remote_summaries_carry_the_numbers():
    import rulz_agent
    import rulz_fleet

    for name in ("face_clarity", "body_clarity"):
        assert name in rulz_agent.PROBE_COLUMNS and name in rulz_fleet.PROBE_METRICS and name in rulz_fleet.METRICS
    probes = [{"step": 100, "face": 1.5, "face_clarity": 12.3456, "body_clarity": 7.0, "clarity_seeds": {"face": [1]}}]
    row = rulz_agent.probe_rows(probes)[0]
    assert row["face_clarity"] == 12.346 and row["body_clarity"] == 7.0 and "clarity_seeds" not in row
    brief = rulz_agent.status_brief({"probes": probes, "step": 100})
    assert brief["last_probe"]["body_clarity"] == 7.0
    snap = {"job_running": True, "job": {"last_probe": brief["last_probe"], "step": 1}}
    assert rulz_fleet.metrics_of(snap)["face_clarity"] == pytest.approx(12.3456)

    from rulztrainer.app import remoterun

    out = remoterun._summary({"last_probe": {"face": 1, "face_clarity": 5.5, "other": 3},
                              "probes": [{"step": 1, "face_clarity": 4.0, "body_clarity": 2.0, "clarity_seeds": {}}]})
    assert out["last_probe"] == {"face": 1.0, "face_clarity": 5.5}
    assert out["probes"] == [{"step": 1.0, "face_clarity": 4.0, "body_clarity": 2.0}] or \
        out["probes"][0]["face_clarity"] == 4.0 and "clarity_seeds" not in out["probes"][0]


def test_history_keeps_the_numbers(tmp_path):
    pic0 = save(texture(64), tmp_path / "probes" / "step000100_face_0.png")
    pic = save(texture(64), tmp_path / "probes" / "step000100_face_1.png")
    probes = [{"step": 100, "face": 50.0, "body": 40.0, "face_ema": 50.0, "body_ema": 40.0, "combined_ema": 45.0,
               "images": [str(pic0), str(pic)], "face_clarity": 12.0, "body_clarity": None,
               "clarity_seeds": {"face": [11.0, 13.0], "body": []},
               "clarity_detail": {"face": [[0.1, 0.1, 4096], [0.2, 0.1, 4096]], "body": []}},
              {"step": 200, "face": 51.0, "body": 41.0, "face_ema": 51.0, "body_ema": 41.0, "combined_ema": 46.0,
               "images": []}]  # (an old probe: no fields)
    series = history.probe_series(probes)
    assert series["face_clarity"] == [[100, 12.0]] and "body_clarity" not in series
    assert "face_clarity" not in history.probe_series(probes[1:])
    raw = history.probe_raw({"probes": probes})["records"]
    assert raw[0]["face_clarity"] == 12.0 and raw[0]["clarity_detail"]["face"][1][2] == 4096 and "face_clarity" not in raw[1]
    kept = history.keep_probe_images("rid", {"probes": probes}, root=tmp_path / "hist")
    assert [(k["seed"], k["clarity"]) for k in kept] == [(0, 11.0), (1, 13.0)] and kept[1]["clarity_area"] == 4096


def test_the_workbook_has_clarity_columns(tmp_path):
    pytest.importorskip("openpyxl")
    from rulztrainer import likeness_export as X

    run, rows, _t = make_run(tmp_path)
    plain = [dict(r) for r in rows[:2]]
    for r in plain:
        r.setdefault("body", None)
    C.measure_run(run)
    probes = C.merged_records(run, plain)
    wb = X.build_workbook_from(probes, X.config_for({"job_name": "job"}))
    raw = next(ws for ws in wb.worksheets if ws.title.startswith("Raw probe scores"))
    assert [c.value for c in raw[1]][3:5] == ["Clarity face (index)", "Clarity body (index)"]
    assert raw.cell(2, 4).value is not None and raw.cell(2, 5).value is not None


# ---------------------------------------------------------------- the trainer's scoring path


class _Face:
    gold = None

    def __init__(self, pct):
        self.pct = pct

    def score(self, path, step=0, index=0, gold=False, qc=False):
        return SimpleNamespace(percent=self.pct, skipped=None if self.pct is not None else "no face found",
                               gold_percent=None)


class _Body:
    def score(self, path):
        return 77.0, {}


def _trainer(face_pct):
    from rulztrainer import trainer as T

    tr = T.Trainer.__new__(T.Trainer)
    tr.person_likeness = None
    tr.face_scorer, tr.body_scorer = _Face(face_pct), _Body()
    tr.status = SimpleNamespace(update=lambda **k: None, data={})
    return tr


@pytest.mark.parametrize("face_pct", [60.0, None])
def test_score_probe_measures_every_face_and_body_picture_even_when_the_face_score_is_skipped(tmp_path, face_pct):
    tr = _trainer(face_pct)
    pics = [save(texture(128, 1), tmp_path / "step000000_face_0.png"),
            save(texture(128, 2).filter(ImageFilter.GaussianBlur(1.5)), tmp_path / "step000000_face_1.png"),
            save(texture(128, 3), tmp_path / "step000000_body_0.png"),
            save(texture(128, 4), tmp_path / "step000000_check-cafe_0.png")]
    jobs = [SimpleNamespace(kind=k) for k in ("face", "face", "body", "check:cafe")]
    face, body, seeds = tr._score_probe(jobs, [str(p) for p in pics], 0, check=False)
    assert (face is None) == (face_pct is None) and body == 77.0
    assert len(seeds["clarity"]["face"]) == 2 and len(seeds["clarity"]["body"]) == 1  # the prompt check is left out
    assert seeds["clarity"]["face"][0]["index"] > seeds["clarity"]["face"][1]["index"]
    ctl = L.LikenessController(__import__("rulztrainer.config", fromlist=["TrainConfig"]).TrainConfig())
    rec_, _ = ctl.update(0, face, body, [str(p) for p in pics], seeds)
    assert rec_.face_clarity is not None and rec_.body_clarity is not None
    assert len(rec_.clarity_seeds["face"]) == 2 and rec_.clarity_detail["body"][0][2] == 128 * 128
    # the row in likeness.jsonl round-trips, and reads back as a ProbeRecord
    L.append_record(tmp_path, rec_)
    row = json.loads((tmp_path / "likeness.jsonl").read_text(encoding="utf-8").splitlines()[0])
    assert row["face_clarity"] == rec_.face_clarity and L.ProbeRecord(**row).clarity_seeds == rec_.clarity_seeds
    # no pictures that can be read: the fields are there, empty, and the probe goes on
    gone = tr._score_probe(jobs[:1], [str(tmp_path / "nope.png")], 0, check=False)[2]
    assert gone["clarity"]["face"] == [None]
    assert L.LikenessController(ctl.cfg).update(0, None, None, [], gone)[0].face_clarity is None


def test_a_picture_that_breaks_the_measure_never_breaks_the_probe(tmp_path, monkeypatch):
    tr = _trainer(60.0)

    def boom(path):
        raise RuntimeError("odd picture")

    monkeypatch.setattr(C, "measure", boom)
    face, body, seeds = tr._score_probe([SimpleNamespace(kind="face")], ["x.png"], 0, check=False)
    assert face == 60.0 and seeds["clarity"] == {"face": [None]}


# ---------------------------------------------------------------- a race's table


def test_the_race_table_shows_each_rows_latest_clarity_and_marks_the_softer(tmp_path):
    from rulztrainer import race as R

    last = lambda v, area=4096: {"step": 200, "face_clarity": v, "body_clarity": None,  # noqa: E731
                                 "clarity_detail": {"face": [[0.1, 0.1, area]], "body": []}}
    variants = [SimpleNamespace(name=n, idx=i, overrides={}, state={"controller": SimpleNamespace(last_clarity=c)})
                for i, (n, c) in enumerate((("a", last(50.0)), ("b", last(30.0)), ("c", last(10.0, 8192)), ("d", None)))]
    table = C.race_table(variants)
    assert table["rows"] == {"a": {"face": 50.0, "body": None, "step": 200}, "b": {"face": 30.0, "body": None, "step": 200},
                             "c": {"face": 10.0, "body": None, "step": 200}}
    assert table["soft"]["face"] == {"200": {"b": 40}}  # c is at another area: never compared
    assert table["mixed"]["face"] == [200]
    s = R.RaceSchedule(["a", "b", "c", "d"], warmup=0)
    R.write_report(tmp_path / "race.json", s, variants, {"clarity": table})
    rows = {r["name"]: r for r in json.loads((tmp_path / "race.json").read_text(encoding="utf-8"))["configs"]}
    assert rows["a"]["clarity_face"] == 50.0 and "softer" not in rows["a"]
    assert rows["b"]["softer"] == {"face": 40} and "clarity_face" not in rows["d"]
    R.write_report(tmp_path / "old.json", s, variants)  # an old call: no clarity keys
    assert "clarity_face" not in json.loads((tmp_path / "old.json").read_text(encoding="utf-8"))["configs"][0]


# ---------------------------------------------------------------- round 3: the Antigravity review's items


def test_same_area_is_within_five_percent_and_groups_the_sizes():
    assert C.same_area(1_038_336, 1_048_344) and C.same_area(1_048_344, 1_048_338)  # 832x1248 vs the capped bodies
    assert not C.same_area(1_000_000, 1_100_000) and not C.same_area(None, 4096) and not C.same_area(0, 0)
    assert C.area_groups({"a": 1000, "b": 1030, "c": 4000, "d": None}) == [["a", "b"], ["c"]]
    # the 1024 and 2048 bodies of the review's scenario now compare
    assert C.soft_below({"a": 100.0, "b": 50.0}, {"a": 1_038_336, "b": 1_048_344}) == {"b": 50}
    sets = C.compare_sets({"x": [{"step": 5, "body_clarity": 90.0, "clarity_detail": {"body": [[1, 1, 1_038_336]]}}],
                           "y": [{"step": 5, "body_clarity": 40.0, "clarity_detail": {"body": [[1, 1, 1_048_344]]}}]})
    assert sets["mixed"]["body"] == [] and sets["soft"]["body"] == {"5": {"y": 56}}


def test_a_big_picture_never_measures_past_the_area_cap(tmp_path):
    for w, h in ((1100, 1500), (1664, 2496), (1040, 1568)):
        got = C.measure(save(Image.new("RGB", (w, h), (90, 90, 90)), tmp_path / f"{w}.png"))
        assert got["area"] <= C.MAX_AREA, (w, h, got["area"])


def test_a_picture_is_found_by_its_seed_number_when_the_files_that_are_gone_were_dropped():
    rec = {"images": ["a/step000100_face_0.png", "a/step000100_face_1.png", "a/step000100_face_2.png"],
           "clarity_seeds": {"face": [10.0, 20.0, 30.0], "body": []},
           "clarity_detail": {"face": [[1, 1, 4096]] * 3, "body": []}}
    assert C.picture_named(rec, "step000100_face_1.png") == (20.0, 4096)
    dropped = {**rec, "images": [rec["images"][1], rec["images"][2]]}  # face_0 is gone from the view
    assert C.picture_named(dropped, "step000100_face_1.png") == (20.0, 4096)  # not seed 0's number
    assert C.picture_named(dropped, "step000100_face_2.png") == (30.0, 4096)
    assert C.picture_named(dropped, "step000100_face_0.png") is None
    person = {"people": {"anna": {**rec, "images": ["a/step000100_anna_face_0.png"]}}}
    assert C.picture_of(person, "step000100_anna_face_0.png", "anna") == (10.0, 4096)
    assert C.picture_of(person, "step000100_anna_face_0.png", "bob") is None


def test_a_record_whose_pictures_are_some_of_the_sidecar_rows_still_matches(tmp_path):
    run, rows, _t = make_run(tmp_path)
    C.measure_run(run)
    whole = C.merged_records(run, [rows[1]])[0]
    shorter = {**rows[1], "images": rows[1]["images"][:1]}  # a view dropped the picture that is gone
    got = C.merged_records(run, [shorter])[0]
    assert got["face_clarity"] == whole["face_clarity"] and got["clarity_seeds"] == whole["clarity_seeds"]
    # Windows paths read on another machine: the race row is still found
    win = {**rows[2], "images": ["C:\\out\\job\\probes\\lr_low_step000100_face_0.png"]}
    assert C.racer_of(win["images"]) == "lr_low"
    assert C.merged_records(run, [win])[0]["face_clarity"] is not None


def test_a_race_configuration_called_lr_check_1_is_measured(tmp_path):
    assert C._picture_kind("lr_check-1_step000100_face_0.png") == "face"
    assert C._picture_kind("lr_check-1_step000100_check-cafe_0.png") is None
    assert C._picture_kind("step000100_check-cafe_0.png") is None
    assert C._picture_kind("step000100_anna_check-cafe_0.png") is None


def test_kind_points_ignore_values_that_are_not_finite_numbers():
    recs = [{"step": 1, "face_clarity": "bad"}, {"step": 2, "face_clarity": float("nan")},
            {"step": 3, "face_clarity": True}, {"step": 4, "face_clarity": 5.0}]
    assert C.series_of(recs)["face_clarity"] == [[4, 5.0]]


def test_no_picture_measured_means_no_file_and_the_earlier_file_stays(tmp_path):
    run, rows, _t = make_run(tmp_path)
    for f in (run / "probes").glob("*.png"):
        f.unlink()
    assert C.measure_run(run) == {"steps_measured": 0, "pictures_measured": 0, "pictures_missing": 6}
    assert not (run / "clarity.jsonl").exists()
    save(texture(64, 1), run / "probes" / "step000000_face_0.png")
    C.measure_run(run)
    side = (run / "clarity.jsonl").read_text(encoding="utf-8")
    assert len(side.splitlines()) == 1  # only the row that has a picture; the rest are not written empty
    for f in (run / "probes").glob("*.png"):
        f.unlink()
    C.measure_run(run)
    assert (run / "clarity.jsonl").read_text(encoding="utf-8") == side  # nothing measured: the file is as it was


def test_the_sidecar_is_written_with_its_own_temp_name_under_a_lock(tmp_path, monkeypatch):
    import threading

    run, _rows, _t = make_run(tmp_path)
    errors = []

    def go():
        try:
            C.measure_run(run)
        except Exception as e:  # noqa: BLE001
            errors.append(e)

    threads = [threading.Thread(target=go) for _ in range(4)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert not errors
    assert [p.name for p in run.iterdir() if p.name.endswith(".tmp")] == []
    assert len((run / "clarity.jsonl").read_text(encoding="utf-8").splitlines()) == 4
    # a failed replace leaves no temp file; a refused one (Windows) is tried again
    calls = []
    real = os.replace

    def flaky(a, b):
        calls.append(1)
        if len(calls) < 3:
            raise PermissionError("locked")
        return real(a, b)

    monkeypatch.setattr(os, "replace", flaky)
    C.measure_run(run)
    assert len(calls) == 3 and [p.name for p in run.iterdir() if p.name.endswith(".tmp")] == []


def test_a_per_person_picture_is_measured_once_and_counted(tmp_path, monkeypatch):
    run = tmp_path / "output" / "job"
    pa, pb = (f"output/job/probes/step000100_{n}_face_0.png" for n in ("a", "b"))
    save(texture(64, 1), run / "probes" / Path(pa).name)
    save(texture(64, 2), run / "probes" / Path(pb).name)
    # a record that lists the pictures only under its people still counts
    (run / "likeness.jsonl").write_text(json.dumps({"step": 100, "images": [pa, pb],
                                                    "people": {"a": {"images": [pa]}, "b": {"images": [pb]}}}) + "\n"
                                        + json.dumps({"step": 200, "people": {"a": {"images": [pa]}}}) + "\n",
                                        encoding="utf-8", newline="\n")
    seen = []
    real = C.measure
    monkeypatch.setattr(C, "measure", lambda p: (seen.append(Path(p).name), real(p))[1])
    got = C.measure_run(run)
    assert sorted(seen) == ["step000100_a_face_0.png", "step000100_b_face_0.png"]  # each once, whoever lists it
    assert got == {"steps_measured": 2, "pictures_measured": 2, "pictures_missing": 0}


def test_the_race_table_keeps_the_relay_followers_own_clarity():
    from rulztrainer import race as R

    cfg = L.LikenessController(__import__("rulztrainer.config", fromlist=["TrainConfig"]).TrainConfig())
    win_c, v_c = L.LikenessController(cfg.cfg), L.LikenessController(cfg.cfg)
    win_c.last_clarity = {"step": 100, "face_clarity": 90.0, "body_clarity": None}
    v_c.last_clarity = {"step": 100, "face_clarity": 45.0, "body_clarity": None}
    win = SimpleNamespace(name="a", weights={}, state={"controller": win_c}, offloaded=[])
    v = SimpleNamespace(name="b", weights={}, state={"controller": v_c}, offloaded=[])
    R.follow_leader(win, v)
    assert v.state["controller"] is not v_c and v.state["controller"].last_clarity["face_clarity"] == 45.0


def test_a_record_view_fills_a_races_area_per_racer_and_guards_odd_entries():
    from rulztrainer.app import runview

    def row(racer, v, area):
        return {"step": 100, "face_clarity": v, "images": [f"{racer}_step000100_face_0.png" if racer else "step000100_face_0.png"],
                "clarity_seeds": {"face": [v], "body": []}, "clarity_detail": {"face": [[1, 1, area]], "body": []}}

    merged = [row("lr_low", 40.0, 4096), row("lr_high", 12.0, 8192), row("", 30.0, 4096)]
    record = {"id": "r", "probes": {"face": [], "racers": {"lr_low": {"face": []}, "lr_high": {"face": []}, "odd": 5}},
              "probe_raw": {"names": ["lr_low", "lr_high"], "records": []}}
    out = runview._record_with_clarity(record, merged)
    assert out["probes"]["racers"]["lr_low"]["clarity_area"] == {"face": [[100, 4096]], "body": []}
    assert out["probes"]["racers"]["lr_high"]["clarity_area"]["face"] == [[100, 8192]]
    assert out["probes"]["racers"]["odd"] == 5  # no TypeError
    assert out["probes"]["clarity_area"]["face"] == [[100, 4096]]  # the after-race rows
    # a configuration's own view (no racers, no names): every row it has
    view = runview._record_with_clarity({"id": "c", "probes": {"face": []}}, [row("lr_low", 40.0, 4096)])
    assert view["probes"]["clarity_area"]["face"] == [[100, 4096]]


def test_images_rev_changes_when_the_sidecar_is_written(tmp_path):
    from rulztrainer.app import runview

    folder = tmp_path / "job"
    folder.mkdir()
    run = SimpleNamespace(kind="local", canonical="local:x", disk_folder=lambda: folder, status=lambda: {},
                          kept_folder=lambda: None)
    before = runview.images_rev(run, None)
    (folder / "clarity.jsonl").write_text('{"step": 0}\n', encoding="utf-8")
    assert runview.images_rev(run, None) != before


def test_compare_leaves_a_race_the_record_does_not_know_yet_alone(tmp_path):
    from rulztrainer.app import runroutes

    folder = tmp_path / "job"
    folder.mkdir()
    probes = [{"step": 100, "face_clarity": 40.0, "images": ["a_step000100_face_0.png"]},
              {"step": 100, "face_clarity": 12.0, "images": ["b_step000100_face_0.png"]}]
    run = SimpleNamespace(record=None, subrun=False, disk_folder=lambda: folder,
                          status=lambda: {"probes": probes, "race": {"names": ["a", "b"]}})
    assert runroutes.clarity_records(run) == []
    plain = SimpleNamespace(record=None, subrun=False, disk_folder=lambda: folder, status=lambda: {"probes": probes})
    assert len(runroutes.clarity_records(plain)) == 2


def test_a_run_downloaded_from_vast_holds_its_folder_for_measure_and_compare(tmp_path):
    from rulztrainer.app import actions, runroutes
    from rulztrainer.app.security import ApiError

    run_dir = tmp_path / "dl"
    save(texture(64, 1), run_dir / "probes" / "step000000_face_0.png")
    (run_dir / "likeness.jsonl").write_text(json.dumps({"step": 0, "images": ["x/probes/step000000_face_0.png"]}) + "\n",
                                            encoding="utf-8", newline="\n")
    rec = {"id": "vast-1-job-ts", "source": {"kind": "vast"}, "job_dir": str(run_dir)}
    status = {"run_id": "job-ts", "probes": [{"step": 0, "images": ["x/probes/step000000_face_0.png"]}]}
    run = SimpleNamespace(record=rec, subrun=False, live=lambda: False, disk_folder=lambda: run_dir,
                          status=lambda: status)
    assert C.record_holds(rec, status) and not C.record_holds({"id": "other"}, status)
    assert actions.clarity(run, None)["pictures_measured"] == 1
    assert runroutes.clarity_records(run)[0]["face_clarity"] is not None
    later = SimpleNamespace(record={"id": "local-1"}, subrun=False, live=lambda: False, disk_folder=lambda: run_dir,
                            status=lambda: status)
    with pytest.raises(ApiError):
        actions.clarity(later, None)
    # the spreadsheet of a saved record has the numbers of its folder's sidecar
    pytest.importorskip("openpyxl")
    from rulztrainer import likeness_export as X

    out = tmp_path / "x.xlsx"
    X.export_run({**rec, "job": "job", "probe_raw": {"names": [], "records": [{"step": 0, "face": 50.0, "body": None}]}},
                 out)
    wb = __import__("openpyxl").load_workbook(out)
    raw = next(ws for ws in wb.worksheets if ws.title.startswith("Raw probe scores"))
    assert raw.cell(2, 4).value is not None


def test_a_remote_pictures_answer_carries_clarity(monkeypatch):
    from rulztrainer.app import remoterun

    rec = {"step": 100, "images": ["probes/step000100_face_0.png", "probes/step000100_face_1.png"],
           "clarity_seeds": {"face": [11.0, 13.0], "body": []},
           "clarity_detail": {"face": [[0.1, 0.1, 4096], [0.2, 0.1, 4096]], "body": []}}

    class Relay:
        def view(self, r):
            return {"capability": "full", "identity": "ok"}

        def cleaned(self, key, job):
            return {"probes": [rec], "samples": []}

        def cached_rels(self, key):
            return set()

    monkeypatch.setattr(remoterun, "_relay_of", lambda run: Relay())
    run = SimpleNamespace(fleet_record=lambda: {"key": "k", "job": "j"})
    steps = lambda probes, names: {100: ("s", [("", p, "t", {}) for p in probes[0]["images"]])}  # noqa: E731
    out = remoterun.pictures_answer(run, SimpleNamespace(probe_steps=steps, sample_steps=None))
    imgs = out["probes"][0]["images"]
    assert [(i["seed"], i["clarity"], i["clarity_area"]) for i in imgs] == [(0, 11.0, 4096), (1, 13.0, 4096)]


def test_clarity_false_reaches_the_per_person_scoring(tmp_path, monkeypatch):
    tr = _trainer(60.0)
    tr.person_likeness = object()
    got = []
    monkeypatch.setattr(tr, "_score_person_probe", lambda *a: got.append(a) or "scored", raising=False)
    assert tr._score_probe([], [], 0, check=False, clarity=False) == "scored"
    assert got[0][-1] is False
