"""The classic (NiceGUI) UI's Clarity score (4.106.0): the chart, the probe line, the Softer marker, the race table
cell, Previous Runs / Compare, "Measure clarity" and its refusals, and the Help text. Pure helpers only: no page, no GPU,
no network, temp folders."""
import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import webui  # noqa: E402
from rulztrainer import clarity as C  # noqa: E402


def rec(step, face=None, body=None, area=1000, images=(), **extra):
    r = {"step": step, "face_clarity": face, "body_clarity": body, "images": list(images), **extra}
    r["clarity_detail"] = {"face": [[0.1, 0.1, area]] if face is not None else [],
                           "body": [[0.1, 0.1, area]] if body is not None else []}
    return r


def save_texture(path: Path, seed: int, blur: bool = False) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    im = Image.fromarray((np.random.default_rng(seed).random((128, 128, 3)) * 255).astype("uint8"))
    if blur:
        from PIL import ImageFilter

        im = im.filter(ImageFilter.GaussianBlur(2.0))
    im.save(path)


# ---------------------------------------------------------------- numbers and text


def test_missing_numbers_read_as_a_dash():
    assert webui.clarity_num(None) == "-" and webui.clarity_num(float("nan")) == "-"
    assert webui.clarity_num(12.345) == "12.3"
    assert webui.clarity_pair({"face_clarity": 12.34, "body_clarity": None}) == "12.3 / -"
    assert webui.clarity_pair({}) == "- / -" and webui.clarity_pair(None) == "- / -"


def test_the_soft_tooltip_has_the_wording_the_plan_gives():
    tip = webui.clarity_soft_tip(38.4)
    assert tip == ("Clarity is 38% below the crispest it is compared with (same picture size). Identical runs differ up to about 20%, so this is "
                   "above the noise. Nothing is dropped or chosen automatically.")
    assert webui.CLARITY_SOFT_WORD == "Softer"
    assert webui.CLARITY_MIXED_TEXT == "Not comparable (different picture size)"


def test_old_probe_rows_without_clarity_have_none():
    old = [{"step": 0, "face": 50.0}, {"step": 100, "face": 60.0}]
    assert not webui.clarity_has(old)
    series, legend = webui.clarity_chart_series(old, [])
    assert series == [] and legend == []


# ---------------------------------------------------------------- the Monitor chart


def test_one_run_chart_has_face_and_body_lines_a_no_lora_reference_and_amber_rings():
    probes = [rec(0, 40.0, 30.0), rec(100, 100.0, 30.0), rec(200, 60.0, 30.0)]
    series, legend = webui.clarity_chart_series(probes, [])
    by = {s["name"]: s for s in series}
    assert legend == ["face clarity", "body clarity", "Softer"]
    assert by["face clarity"]["data"] == [[0, 40.0], [100, 100.0], [200, 60.0]]
    assert by["face clarity"]["markLine"]["data"] == [{"yAxis": 40.0}]  # the step-0 (no LoRA) value, dashed
    assert by["face clarity"]["markLine"]["lineStyle"]["type"] == "dashed"
    assert "no LoRA" in by["face clarity"]["markLine"]["label"]["formatter"]
    # step 0 is the no-LoRA reference, not a checkpoint: only step 200 (60 against the best checkpoint 100) is ringed
    assert by["Softer"]["data"] == [[200, 60.0]]
    assert by["Softer"]["itemStyle"]["borderColor"] == webui.CLARITY_AMBER == "#F59E0B"


def test_a_run_without_a_step_zero_has_no_reference_line_and_a_unique_picture_size_is_never_flagged():
    probes = [rec(100, 50.0, None), rec(200, 10.0, None, area=2000)]
    series, legend = webui.clarity_chart_series(probes, [])
    assert [s["name"] for s in series] == ["face clarity"] and "markLine" not in series[0]
    assert legend == ["face clarity"]  # 50 vs 10 were measured at different sizes: no ring


def test_chips_choose_which_scores_the_clarity_chart_draws():
    probes = [rec(0, 40.0, 30.0), rec(100, 41.0, 31.0)]
    series, _ = webui.clarity_chart_series(probes, [], shown=("body",))
    assert [s["name"] for s in series] == ["body clarity"]


def test_the_time_mode_chart_remaps_the_points_with_the_runs_clock():
    clock = {"v": 1, "rows": [[0, 0.0, 0.0], [100, 50.0, 70.0], [200, 100.0, 140.0]], "every": 100, "partial": False,
             "shared": False}
    probes = [rec(0, 40.0, None), rec(100, 41.0, None)]
    series, _ = webui.clarity_chart_series(probes, [], src={"clock": clock}, left={})
    assert [p[0] for p in series[0]["data"]] == [0.0, 50.0] and [p[2] for p in series[0]["data"]] == [0, 100]


def race_probes():
    def r(step, name, face, body=None, area=1000):
        return rec(step, face, body, area=area, images=[f"output/job/probes/{name}_step{step:06d}_face_0.png"])

    return [r(100, "lora16", 100.0, 50.0), r(100, "lora32", 60.0, 49.0), r(200, "lora16", 90.0), r(200, "lora32", 88.0)]


def test_race_chart_has_a_line_per_configuration_and_ring_on_the_softer_one():
    series, legend = webui.clarity_chart_series(race_probes(), ["lora16", "lora32"])
    by = {s["name"]: s for s in series}
    assert {"lora16 face", "lora32 face", "lora16 body", "lora32 body", "Softer"} <= set(legend)
    assert by["lora16 body"]["lineStyle"]["type"] == "dashed"
    assert by["Softer"]["data"] == [[100, 60.0]]  # 60 is 40% below 100 at step 100; 88 vs 90 at step 200 is not


def test_soft_entries_for_one_run_and_for_a_race():
    own = webui.clarity_soft_entries([rec(0, 40.0), rec(100, 100.0), rec(200, 50.0)], [])
    assert own == {"soft": [("this run", "face", 200, 50)], "mixed": []}
    race = webui.clarity_soft_entries(race_probes(), ["lora16", "lora32"])
    assert race["soft"] == [("lora32", "face", 100, 40)] and race["mixed"] == []


def test_races_measured_at_different_sizes_are_not_compared():
    probes = [rec(100, 100.0, None, images=["a_step000100_face_0.png"]),
              rec(100, 10.0, None, area=4000, images=["b_step000100_face_0.png"])]
    entries = webui.clarity_soft_entries(probes, ["a", "b"])
    assert entries["soft"] == [] and entries["mixed"] == [("face", 100)]
    lines = webui.clarity_soft_lines(entries)
    assert lines == [(f"face at step 100: {webui.CLARITY_MIXED_TEXT}", webui.CLARITY_MIXED_TEXT)]


def test_soft_lines_say_softer_with_the_tooltip():
    entries = webui.clarity_soft_entries(race_probes(), ["lora16", "lora32"])
    (text, tip), = webui.clarity_soft_lines(entries)
    assert text == "Softer: face at step 100 (lora32)" and tip == webui.clarity_soft_tip(40)
    own, = webui.clarity_soft_lines(webui.clarity_soft_entries([rec(0, 40.0), rec(100, 100.0), rec(200, 40.0)], []))
    assert own[0] == "Softer: face at step 200" and "60% below" in own[1]


def test_soft_lines_are_cut_with_a_count():
    entries = {"soft": [("this run", "face", s, 40) for s in range(12)], "mixed": []}
    lines = webui.clarity_soft_lines(entries, limit=8)
    assert len(lines) == 9 and lines[-1][0] == "Softer: 4 more"


# ---------------------------------------------------------------- probe line, cards, tables


def test_probe_line_and_people_rows_show_the_pair_and_a_dash_for_old_runs():
    assert "clarity 12.3 / 8.1" in webui.fleet_probe_text({"step": 100, "face_ema": 50.0, "face_clarity": 12.3,
                                                            "body_clarity": 8.1})
    assert "clarity" not in webui.fleet_probe_text({"step": 100, "face_ema": 50.0})  # an older rental agent
    probes = [{"step": 100, "people": {"ann": {"combined_ema": 50.0, "face_clarity": 20.0, "body_clarity": 15.0},
                                       "bo": {"combined_ema": 40.0}}, "weakest": "bo"}]
    rows = {r["name"].split(" ")[0]: r for r in webui.people_rows({}, probes)}
    assert rows["ann"]["clarity"] == "20.0 / 15.0" and rows["bo"]["clarity"] == "- / -"


def test_race_table_cell_marks_softer_and_not_comparable():
    clarity = {"rows": {"a": {"face": 100.0, "body": 50.0, "step": 200}, "b": {"face": 60.0, "body": None, "step": 200}},
               "soft": {"face": {"200": {"b": 40}}, "body": {}}, "mixed": {"face": [], "body": []}}
    assert webui.race_clarity_cell(clarity, "a") == ("100.0 / 50.0", "")
    text, tip = webui.race_clarity_cell(clarity, "b")
    assert text == "60.0 / - · Softer (face)" and "40% below the crispest" in tip
    mixed = {**clarity, "soft": {"face": {}, "body": {}}, "mixed": {"face": [200], "body": []}}
    assert webui.race_clarity_cell(mixed, "a")[0].endswith(webui.CLARITY_MIXED_TEXT)
    assert webui.race_clarity_cell(None, "a") == ("-", "") and webui.race_clarity_cell(clarity, "zz") == ("-", "")


# ---------------------------------------------------------------- merging a measured run's sidecar


def test_a_run_measured_afterwards_shows_its_numbers_in_the_monitor_rows(tmp_path):
    folder = tmp_path / "job"
    for i, name in enumerate(["step000000_face_0.png", "step000100_face_0.png"]):
        save_texture(folder / "probes" / name, i + 1, blur=i == 1)
    rows = [{"step": 0, "face": 50.0, "images": ["x/probes/step000000_face_0.png"]},
            {"step": 100, "face": 60.0, "images": ["x/probes/step000100_face_0.png"]}]
    (folder / "likeness.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    before = (folder / "likeness.jsonl").read_bytes()
    assert not webui.clarity_has(webui.clarity_merged(rows, folder))
    done = C.measure_run(folder)
    merged = webui.clarity_merged(rows, folder)
    assert webui.clarity_has(merged) and merged[0]["face_clarity"] > merged[1]["face_clarity"]  # the blurred one is lower
    assert rows[0].get("face_clarity") is None  # the input rows are untouched
    assert (folder / "likeness.jsonl").read_bytes() == before
    assert webui.clarity_measure_text(done) == "Measured 2 pictures over 2 probe steps."
    assert webui.clarity_merged(rows, None) == rows


def test_measure_text_says_how_many_pictures_were_gone():
    assert webui.clarity_measure_text({"pictures_measured": 36, "steps_measured": 6, "pictures_missing": 4}) == \
        "Measured 36 pictures over 6 probe steps (4 pictures were no longer on disk)."
    assert webui.clarity_measure_text({"pictures_measured": 1, "steps_measured": 1, "pictures_missing": 1}) == \
        "Measured 1 picture over 1 probe step (1 picture was no longer on disk)."
    assert "no probe pictures left" in webui.clarity_measure_text({})


def test_measure_is_refused_for_running_fleet_race_and_gone_runs(tmp_path):
    assert webui.clarity_measure_refusal(tmp_path, False) == ""
    assert "running" in webui.clarity_measure_refusal(tmp_path, True)
    assert "Fleet" in webui.clarity_measure_refusal(tmp_path, False, fleet=True)
    assert "race" in webui.clarity_measure_refusal(tmp_path, False, subrun=True)
    assert "gone" in webui.clarity_measure_refusal(tmp_path / "nope", False)
    assert "gone" in webui.clarity_measure_refusal(None, False)
    assert webui.clarity_measure_refusal(tmp_path, True, fleet=True).startswith("This run is running")


# ---------------------------------------------------------------- Previous Runs / Compare


def history_rec(rid, job, folder, records, probes=None, **extra):
    return {"id": rid, "job": job, "label": job, "started": 1.0, "job_dir": str(folder),
            "probes": probes if probes is not None else {}, "probe_raw": {"records": records}, **extra}


def test_history_series_draw_the_clarity_lines_with_their_own_styles():
    run = {"label": "run a", "id": "a", "probes": {"face_clarity": [[0, 40.0], [100, 90.0]],
                                                    "body_clarity": [[0, 30.0]]}}
    series = webui.history_series([run], "probes", ["face_clarity", "body_clarity"])
    assert [s["id"] for s in series] == ["run a · face_clarity", "run a · body_clarity"]
    assert series[1]["lineStyle"]["type"] == "dashed" and "type" not in series[0]["lineStyle"]
    assert webui.METRIC_LINE["face_clarity"] == "solid" and webui.METRIC_LABEL["body_clarity"] == "Body"
    assert webui.history_series([run], "probes", ["face", "body", "combined"]) == []  # nothing else changes


def test_compare_marks_the_softer_run_and_leaves_an_unmeasured_one_out(tmp_path, monkeypatch):
    monkeypatch.setattr(webui, "history_job_dir", lambda r, runs, root=None: None)
    a = history_rec("a", "all blocks", tmp_path, [rec(0, 40.0), rec(100, 100.0)],
                    {"face_clarity": [[0, 40.0], [100, 100.0]]})
    b = history_rec("b", "blocks 6-13", tmp_path, [rec(0, 40.0), rec(100, 30.0)],
                    {"face_clarity": [[0, 40.0], [100, 30.0]]})
    old = history_rec("c", "old run", tmp_path, [{"step": 100, "face": 50.0}], {"face": [[100, 50.0]]})
    view, sets = webui.clarity_history_view([a, b, old], [a, b, old])
    assert sets["soft"]["face"] == {"100": {"blocks 6-13": 70}}
    assert "old run" not in json.dumps(sets)
    assert view[2]["probes"] == {"face": [[100, 50.0]]}  # the old run has no clarity series: nothing is invented
    assert a["probes"] == {"face_clarity": [[0, 40.0], [100, 100.0]]}  # the saved record is not changed
    lines = webui.clarity_compare_lines(sets)
    assert lines == [("Softer: blocks 6-13, face at step 100", webui.clarity_soft_tip(70))]


def test_compare_of_runs_at_different_picture_sizes_says_not_comparable(tmp_path, monkeypatch):
    monkeypatch.setattr(webui, "history_job_dir", lambda r, runs, root=None: None)
    a = history_rec("a", "small", tmp_path, [rec(100, 100.0, area=1000)], {"face_clarity": [[100, 100.0]]})
    b = history_rec("b", "big", tmp_path, [rec(100, 20.0, area=4000)], {"face_clarity": [[100, 20.0]]})
    _, sets = webui.clarity_history_view([a, b], [a, b])
    assert sets["soft"]["face"] == {} and sets["mixed"]["face"] == [100]
    assert webui.clarity_compare_lines(sets) == [(f"face at step 100: {webui.CLARITY_MIXED_TEXT}",
                                                  webui.CLARITY_MIXED_TEXT)]


def test_a_history_run_measured_afterwards_gets_its_series_from_the_sidecar(tmp_path, monkeypatch):
    folder = tmp_path / "job"
    for i, name in enumerate(["step000000_face_0.png", "step000100_face_0.png"]):
        save_texture(folder / "probes" / name, i + 1, blur=i == 1)
    raw = [{"step": 0, "face": 50.0, "images": ["x/probes/step000000_face_0.png"]},
           {"step": 100, "face": 60.0, "images": ["x/probes/step000100_face_0.png"]}]
    (folder / "likeness.jsonl").write_text("".join(json.dumps(x) + "\n" for x in raw), encoding="utf-8")
    r = history_rec("a", "job", folder, raw, {"face": [[0, 50.0], [100, 60.0]]})
    monkeypatch.setattr(webui, "history_job_dir", lambda rec_, runs, root=None: folder)
    assert "face_clarity" not in webui.clarity_history_series(r, [r])
    C.measure_run(folder)
    series = webui.clarity_history_series(r, [r])
    assert [p[0] for p in series["face_clarity"]] == [0, 100] and series["face"] == [[0, 50.0], [100, 60.0]]
    assert "face_clarity" not in r["probes"]


def test_a_race_parents_rows_are_not_mixed_into_one_compare_set(tmp_path, monkeypatch):
    monkeypatch.setattr(webui, "history_job_dir", lambda r, runs, root=None: None)
    r = history_rec("a", "race", tmp_path, [rec(100, 50.0)])
    r["probe_raw"]["names"] = ["a", "b"]
    assert webui.clarity_history_records(r, [r]) == []


# ---------------------------------------------------------------- the manual


def test_the_classic_manual_explains_clarity():
    text = webui.HELP
    assert "**Clarity**" in text and "Softer" in text and "Not comparable" in text and "Measure clarity" in text
    flat = " ".join(text.split())
    assert "0.7 times" in flat and "about a fifth" in flat and "never feeds the combined" in flat
    assert "step-0" in flat and "clarity.jsonl" in flat


# ---------------------------------------------------------------- step 0, eligibility, picture titles


def test_step_zero_is_neither_a_candidate_nor_the_best():
    # the no-LoRA picture is crisper than every checkpoint: nothing is softer than it
    assert webui.clarity_own_soft([rec(0, 100.0), rec(100, 40.0), rec(200, 45.0)], "face") == {}
    # and a soft step 0 does not lower the bar or get flagged
    assert webui.clarity_own_soft([rec(0, 10.0), rec(100, 100.0), rec(200, 80.0)], "face") == {}
    assert webui.clarity_own_soft([rec(0, 10.0), rec(100, 100.0), rec(200, 50.0)], "face") == {200: 50}


def test_measure_clarity_is_offered_only_for_runs_that_can_be_measured(tmp_path, monkeypatch):
    folder = tmp_path / "job"
    save_texture(folder / "probes" / "step000000_face_0.png", 1)
    raw = [{"step": 0, "face": 50.0, "images": ["x/probes/step000000_face_0.png"]}]
    (folder / "likeness.jsonl").write_text(json.dumps(raw[0]) + "\n", encoding="utf-8")
    r = history_rec("a", "job", folder, raw, {"face": [[0, 50.0]]})
    monkeypatch.setattr(webui, "history_job_dir", lambda rec_, runs, root=None: folder)
    assert webui.clarity_history_eligible(r, [r]) == (True, "")
    assert webui.clarity_history_eligible(r, [r], live_dir=folder) == (False, "it is running now")
    assert "Fleet" in webui.clarity_history_eligible({**r, "source": {"kind": "vast"}}, [r])[1]
    C.measure_run(folder)
    assert webui.clarity_history_eligible(r, [r]) == (False, "it has Clarity already")
    empty = tmp_path / "empty"
    empty.mkdir()
    monkeypatch.setattr(webui, "history_job_dir", lambda rec_, runs, root=None: empty)
    assert "no probe pictures" in webui.clarity_history_eligible(r, [r])[1]
    monkeypatch.setattr(webui, "history_job_dir", lambda rec_, runs, root=None: None)
    assert "gone" in webui.clarity_history_eligible(r, [r])[1]


def test_probe_picture_titles_and_captions_carry_the_pictures_clarity():
    r = {"step": 100, "images": ["o/probes/step000100_face_0.png", "o/probes/step000100_face_1.png"],
         "clarity_seeds": {"face": [12.34, None]}, "clarity_detail": {"face": [[1, 1, 100], None]}}
    assert webui.probe_title_with_clarity(r, r["images"][0]) == "Face probe 1 · clarity 12.3"
    assert webui.probe_title_with_clarity(r, r["images"][1]) == "Face probe 2"  # not measured: no number
    assert webui.probe_title_with_clarity({"step": 1, "images": []}, "step000001_face_0.png") == "Face probe 1"
    shown = webui.probe_steps([r], [])[100][1]
    assert [it[2] for it in shown] == ["Face probe 1 · clarity 12.3", "Face probe 2"]
    assert webui.probe_caption({"face": 70.0, "clarity": 12.34}) == "face 70% · clarity 12.3"
    assert webui.probe_caption({"face": 70.0}) == "face 70%"


def test_a_per_person_picture_title_uses_that_persons_own_record():
    ann = {"images": ["o/probes/step000100_ann_face_0.png"], "clarity_seeds": {"face": [20.0]},
           "clarity_detail": {"face": [[1, 1, 100]]}}
    bo = {"images": ["o/probes/step000100_bo_face_0.png"], "clarity_seeds": {"face": [5.0]},
          "clarity_detail": {"face": [[1, 1, 100]]}}
    r = {"step": 100, "images": ann["images"] + bo["images"], "people": {"ann": ann, "bo": bo}}
    assert webui.probe_title_with_clarity(r, bo["images"][0]).endswith("clarity 5.0")
    assert webui.probe_title_with_clarity(r, ann["images"][0]).endswith("clarity 20.0")
