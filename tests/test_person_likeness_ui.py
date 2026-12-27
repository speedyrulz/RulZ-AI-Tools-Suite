"""Per-person likeness (LoRA Isolation with two or more people) in the readers: the web UI's dataset prompts, likeness
graph, bleed and per-person tables, the run report, and the LoRA test's scale pick. Old single-person rows read as
they always did."""
import json
import sys
from pathlib import Path

import pytest
import yaml
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import webui  # noqa: E402
from rulztrainer import loratest as T  # noqa: E402
from rulztrainer.config import TrainConfig  # noqa: E402


# ---------------------------------------------------------------- records as the core writes them


def person(step, combined, best=None, best_step=None):
    return {"step": step, "face_norm_ema": combined + 5, "body_norm_ema": combined - 5, "combined_ema": combined,
            "face_norm": combined + 6, "body_norm": combined - 4, "combined": combined + 1,
            "face_norm_seeds": [combined, combined + 2], "body_norm_seeds": [combined - 6, combined - 4],
            "scale": {"face": [10.0, 70.0]}, "best": best, "best_step": best_step}


def row(step, a, b, bleed=True):
    weakest = "gweltman" if a <= b else "fyxowoman"
    flat = dict(person(step, min(a, b), best=min(a, b), best_step=step))
    flat.update({"people": {"gweltman": person(step, a), "fyxowoman": person(step, b)}, "weakest": weakest,
                 "images": [f"probes/step{step:06d}_gweltman_face_0.png", f"probes/step{step:06d}_fyxowoman_face_0.png"]})
    if bleed:
        flat["bleed"] = {"gweltman>fyxowoman": {"raw": 12.0 + step / 10, "step0": 10.0 if step else None},
                         "fyxowoman>gweltman": {"raw": None, "step0": None}}
    return flat


PROBES = [row(0, 20.0, 25.0), row(100, 40.0, 35.0), row(200, 55.0, 45.0)]
OLD = [dict(person(s, v, best=v, best_step=s)) for s, v in ((0, 20.0), (100, 30.0))]


# ---------------------------------------------------------------- web UI: the graph


def test_old_rows_draw_the_graph_as_before():
    series, legend = webui.probe_chart_series(OLD, [])
    assert legend[:3] == ["face", "body", "combined"] and webui.probe_people(OLD) == []
    assert not any("weakest" in name for name in legend)


def test_a_two_person_run_draws_one_line_per_person_and_the_runs_weakest_line():
    series, legend = webui.probe_chart_series(PROBES, [])
    assert legend == ["Run (weakest)", "gweltman", "fyxowoman"]
    by = {s["name"]: s["data"] for s in series}
    assert by["Run (weakest)"] == [[0, 20.0], [100, 35.0], [200, 45.0]]  # the flat row: the weakest person
    assert by["gweltman"] == [[0, 20.0], [100, 40.0], [200, 55.0]]
    assert by["fyxowoman"] == [[0, 25.0], [100, 35.0], [200, 45.0]]
    colors = {s["name"]: s["lineStyle"]["color"] if "lineStyle" in s and "color" in s["lineStyle"] else s.get("itemStyle", {}).get("color")
              for s in series}
    assert len({c for c in colors.values() if c}) == len([c for c in colors.values() if c])  # distinct lines


def test_a_race_keeps_its_own_lines_whatever_the_rows_carry():
    series, legend = webui.probe_chart_series(PROBES, ["a"])  # in-process races are refused with people: never drawn
    assert legend == ["winner combined", "winner face", "winner body"]


# ---------------------------------------------------------------- web UI: bleed and per-person tables


def test_the_bleed_table_shows_raw_percent_and_the_change_since_step_0():
    rows = webui.bleed_rows(PROBES[-1])
    assert rows[0] == {"pair": "gweltman > fyxowoman", "raw": "32.0%", "change": "+22.0 points"}
    assert rows[1] == {"pair": "fyxowoman > gweltman", "raw": "n/a", "change": "-"}
    assert webui.bleed_rows(PROBES[0])[0]["change"] == "-"  # step 0 itself has no baseline yet
    assert webui.bleed_rows(OLD[0]) == [] and webui.bleed_rows(None) == []


def test_the_person_table_has_best_step_file_and_latest_scores():
    st = {"likeness": {"people": {"gweltman": {"best": 55.0, "best_step": 200},
                                  "fyxowoman": {"best": 45.0, "best_step": 200}}}}
    rows = webui.people_rows(st, PROBES, "mylora")
    assert [r["name"] for r in rows] == ["gweltman", "fyxowoman (weakest)"]
    g = rows[0]
    assert (g["best"], g["best_step"], g["file"]) == ("55.0%", "200", "mylora_best_gweltman.safetensors")
    assert (g["combined"], g["face"], g["body"]) == ("55.0%", "60.0%", "50.0%")
    nothing = webui.people_rows({"likeness": {"people": {}}}, PROBES, "mylora")
    assert nothing[0]["best"] == "n/a" and nothing[0]["file"] == "-"
    assert webui.people_rows({}, OLD, "x") == []


def test_probe_images_are_named_with_their_person():
    assert webui.probe_image_title("probes/step000100_gweltman_face_1.png") == "Face probe 2 (gweltman)"
    assert webui.probe_image_title("probes/step000100_gweltman_check-full_0.png") == "Prompt check full 1 (gweltman)"
    assert webui.probe_image_title("probes/step000100_face_1.png") == "Face probe 2"  # a single-person run
    by_step = webui.probe_steps(PROBES, [])
    summary, items = by_step[100]
    assert "gweltman:" in summary and "fyxowoman:" in summary
    assert [t for _, _, t, _ in items] == ["Face probe 1 (gweltman)", "Face probe 1 (fyxowoman)"]


# ---------------------------------------------------------------- web UI: the dataset prompts and the setting


class Box:
    def __init__(self, value=None):
        self.value = value
        self.visible = True


def fake_picker():
    p = object.__new__(webui.DatasetPicker)
    p.rows, p.on_change, p.listeners, p.tick_listeners = {}, None, [], []
    p._show_edit = p._show_probe = False

    def ensure(path):
        key = p.key(path)
        if key not in p.rows:
            p.rows[key] = {"path": path, "use": Box(False), "res": Box([]), "rep": Box(1), "trig": Box(""),
                           "cls": Box(""), "kind": Box("auto"), "wt": Box(1.0), "smp": Box(0), "ctrl": Box(""),
                           "pface": Box(""), "pbody": Box("")}
        return p.rows[key]

    p.ensure = ensure
    return p


def test_the_dataset_rows_take_and_give_back_the_two_probe_prompts(tmp_path):
    a, b = str(tmp_path / "a"), str(tmp_path / "b")
    p = fake_picker()
    p.value = [{"path": a, "trigger": "gweltman", "probe_face_prompt": " a headshot of gweltman ",
                "probe_body_prompt": "gweltman, full body"}, {"path": b}]
    out = p.value
    assert out[0]["probe_face_prompt"] == "a headshot of gweltman"
    assert out[0]["probe_body_prompt"] == "gweltman, full body"
    assert "probe_face_prompt" not in out[1] and "probe_body_prompt" not in out[1]  # empty = derived: not written
    p.set_probe_visible(True)
    assert all(r["pface"].visible and r["pbody"].visible for r in p.rows.values())
    p.set_probe_visible(False)
    assert not any(r["pface"].visible for r in p.rows.values())


def test_the_prompts_and_the_setting_survive_the_form_round_trip():
    cfg = TrainConfig(isolation=True, likeness_per_person="off",
                      datasets=[{"path": "a", "trigger": "gweltman", "probe_face_prompt": "x gweltman face"},
                                {"path": "b", "trigger": "fyxowoman", "probe_body_prompt": "y fyxowoman body"}])
    keys = set(cfg.to_dict()) | {"model_preset", "soup_run", "noise_run", "race_paired", "sample_aspect", "sample_mp",
                                 "turbo_mode", "sample_lora_mode", "guidance_lora_mode", "adapter_mode"}
    keys |= {f"target_{t}" for t in webui.TARGETS + list(webui.EXTRA_TARGETS)}
    f = webui.Form()
    f.w = {k: Box() for k in keys}
    f.w["datasets"] = Box()
    f.w["datasets"].selected = []
    f.set_quant_options = lambda *a: None
    f.from_config(cfg)
    assert f.w["likeness_per_person"].value == "off"
    shown = f.w["datasets"].value
    assert shown[0]["probe_face_prompt"] == "x gweltman face" and "probe_body_prompt" not in shown[0]
    assert shown[1]["probe_body_prompt"] == "y fyxowoman body"
    f.w["datasets"].value = cfg.datasets
    out = f.to_config()
    assert out.likeness_per_person == "off"
    assert out.dataset_specs()[0].probe_face_prompt == "x gweltman face"
    assert out.dataset_specs()[1].probe_body_prompt == "y fyxowoman body"
    f.w["likeness_per_person"].value = "auto"
    assert f.to_config().likeness_per_person == "auto"


# ---------------------------------------------------------------- run report

runreport = pytest.importorskip("rulztrainer.runreport")
pytest.importorskip("matplotlib")
R = runreport


def png(path, size, color):
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.new("RGB", size, color).save(path)


def two_person_job(tmp_path) -> Path:
    root = tmp_path / "install"
    job = root / "output" / "duo"
    job.mkdir(parents=True)
    cfg = TrainConfig(job_name="duo", datasets=[{"path": "datasets/p"}], steps=200, probe_every=100,
                      isolation=True).to_dict()
    (job / "config.yaml").write_text(yaml.safe_dump(cfg), encoding="utf-8")
    (job / "likeness.jsonl").write_text("\n".join(json.dumps(r) for r in PROBES) + "\n", encoding="utf-8")
    for step in (0, 100, 200):
        for who in ("gweltman", "fyxowoman"):
            for kind, size in (("face", (64, 64)), ("body", (64, 96))):
                for k in range(2):
                    png(job / "probes" / f"step{step:06d}_{who}_{kind}_{k}.png", size, (40 * k, 90, 120))
    status = {"stage": "finished", "step": 200, "total": 200, "done": True, "run_id": "duo-1",
              "likeness": {"best": 45.0, "best_step": 200, "weakest": "fyxowoman",
                           "people": {"gweltman": {"best": 55.0, "best_step": 200},
                                      "fyxowoman": {"best": 45.0, "best_step": 200}}}}
    (job / "status.json").write_text(json.dumps(status), encoding="utf-8")
    return job


def test_the_report_reads_per_person_renders_apart_from_the_ordinary_ones(tmp_path):
    run = R.load(two_person_job(tmp_path))
    assert run.images == {}  # an old reader's view of the folder is unchanged: no person file in it
    assert sorted(run.person_images[("gweltman", 100, "face")]) == [0, 1]
    assert R.people(run) == ["gweltman", "fyxowoman"]
    assert R.person_best(run, "gweltman") == (55.0, 200) and R.person_best(run, "nobody") == (None, None)
    assert R.person_record(run, 100, "fyxowoman")["combined_ema"] == 35.0
    assert R.bleed_lines(run)[0] == ("gweltman > fyxowoman", "32.0%", "+22.0")
    assert R.person_steps(run, "gweltman", 2) == [0, 200] and R.person_steps(run, "gweltman", 1) == [200]
    text = " ".join(t for _, t in R.verdict(run))
    assert "Per-person likeness" in text and "weakest (fyxowoman)" in text and "gweltman 55.0 @ 200" in text


def test_the_report_files_are_written_for_a_per_person_run(tmp_path):
    done = R.generate(two_person_job(tmp_path))
    assert done["image"].stat().st_size > 20000
    data = done["pdf"].read_bytes()
    assert data.startswith(b"%PDF") and data.count(b"/Type /Page\n") + data.count(b"/Type /Page ") >= 4


def test_an_old_run_has_no_person_section(tmp_path):
    job = tmp_path / "install" / "output" / "old"
    job.mkdir(parents=True)
    (job / "likeness.jsonl").write_text("\n".join(json.dumps(r) for r in OLD) + "\n", encoding="utf-8")
    (job / "status.json").write_text(json.dumps({"step": 100, "total": 100, "done": True}), encoding="utf-8")
    run = R.load(job)
    assert R.people(run) == [] and run.person_images == {} and R.bleed_lines(run) == []
    assert "Per-person" not in " ".join(t for _, t in R.verdict(run))


def test_the_probe_file_pattern_takes_an_optional_person_and_race_prefix():
    m = R.PROBE_RE.match("step000100_gweltman_face_3.png")
    assert (m["racer"], m["person"], m["kind"], m["seed"]) == (None, "gweltman", "face", "3")
    m = R.PROBE_RE.match("lora16_step000100_face_3.png")
    assert (m["racer"], m["person"]) == ("lora16", None)
    m = R.PROBE_RE.match("lora16_step000100_fyxowoman_body_0.jpg")
    assert (m["racer"], m["person"], m["kind"]) == ("lora16", "fyxowoman", "body")


# ---------------------------------------------------------------- LoRA test: the scale pick


def test_a_per_person_run_is_scored_on_the_references_own_scale(tmp_path):
    import test_loratest as L  # the module's own fixtures

    spec = L.make_spec(tmp_path)
    folder = tmp_path / "output" / "elena"
    plain = {"scale": {"face": [20.0, 70.0], "body": [0.0, 100.0], "curve": {"face": 1.5}},
             "face_model": "buffalo_l", "body_score": "appearance", "gold_name": "adaface"}
    (folder / "likeness.jsonl").write_text(json.dumps(plain) + "\n", encoding="utf-8")
    assert T.decide_scale(T.validate(spec, tmp_path)) == ("run", None)
    two = {**plain, "people": {"a": {"combined_ema": 1.0}, "b": {"combined_ema": 2.0}}, "weakest": "a"}
    (folder / "likeness.jsonl").write_text(json.dumps(plain) + "\n" + json.dumps(two) + "\n", encoding="utf-8")
    scale, note = T.decide_scale(T.validate(spec, tmp_path))
    assert scale == "references" and "each person on their own scale" in note
    (folder / "likeness.jsonl").write_text("not json\n", encoding="utf-8")  # never raises
    assert T.decide_scale(T.validate(spec, tmp_path))[0] == "references"


# ---------------------------------------------------------------- review fixes: a person missing from a round


def probes_missing_last():
    last = row(300, 60.0, 50.0)
    del last["people"]["fyxowoman"]  # no usable score this round
    return PROBES + [last]


def test_a_person_missing_from_the_latest_round_stays_listed():
    probes = probes_missing_last()
    assert webui.probe_people(probes) == ["gweltman", "fyxowoman"]
    series, legend = webui.probe_chart_series(probes, [])
    assert legend == ["Run (weakest)", "gweltman", "fyxowoman"]
    assert [d for s in series if s["name"] == "fyxowoman" for d in s["data"]][-1] == [200, 45.0]  # history kept
    st = {"likeness": {"people": {"fyxowoman": {"best": 45.0, "best_step": 200}, "third": {}}}}
    rows = webui.people_rows(st, probes, "mylora")
    assert [r["name"].split(" ")[0] for r in rows] == ["gweltman", "fyxowoman", "third"]
    assert (rows[1]["combined"], rows[1]["face"], rows[1]["body"]) == ("-", "-", "-")
    assert rows[1]["best"] == "45.0%"


def test_the_report_keeps_a_person_missing_from_the_latest_round(tmp_path):
    job = two_person_job(tmp_path)
    (job / "likeness.jsonl").write_text("\n".join(json.dumps(r) for r in probes_missing_last()) + "\n",
                                        encoding="utf-8")
    run = R.load(job)
    assert R.people(run) == ["gweltman", "fyxowoman"]
    assert R.generate(job)["pdf"].stat().st_size > 1000


# ---------------------------------------------------------------- review fixes: six people paginate


def test_six_people_and_thirty_bleed_pairs_all_land_on_a_page(tmp_path, monkeypatch):
    names = [f"person{i}" for i in range(6)]
    rows = []
    for step in (0, 100):
        rec = person(step, 30.0, best=30.0, best_step=step)
        rec["people"] = {n: person(step, 30.0 + i, best=30.0 + i, best_step=step) for i, n in enumerate(names)}
        rec["weakest"] = names[0]
        rec["bleed"] = {f"{a}>{b}": {"raw": 10.0 + step / 10, "step0": 10.0} for a in names for b in names if a != b}
        rec["images"] = []
        rows.append(rec)
    job = tmp_path / "install" / "output" / "six"
    job.mkdir(parents=True)
    (job / "likeness.jsonl").write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")
    for n in names:
        for step in (0, 100):
            png(job / "probes" / f"step{step:06d}_{n}_face_0.png", (32, 32), (10, 90, 120))
    (job / "status.json").write_text(json.dumps({"step": 100, "total": 100, "done": True}), encoding="utf-8")
    seen = []
    orig = R.Page.text

    def spy(self, x, y, s, *a, **k):
        seen.append((str(s), y, self.h))
        return orig(self, x, y, s, *a, **k)

    monkeypatch.setattr(R.Page, "text", spy)
    done = R.generate(job)
    assert done["pdf"].exists()
    pairs = [s for s, _y, _h in seen if " > " in s and s.startswith("person")]
    assert len(pairs) == 30  # every pair is drawn once
    assert all(y < h for s, y, h in seen if s.startswith("person"))  # none below the page's bottom edge
    assert all(any(s.startswith(n) for s, _y, _h in seen) for n in names)  # every person row too


# ---------------------------------------------------------------- review fixes: a malformed likeness line


def test_a_malformed_line_is_skipped_and_an_unreadable_file_means_the_references_scale(tmp_path):
    import test_loratest as L

    spec = L.make_spec(tmp_path)
    folder = tmp_path / "output" / "elena"
    plain = {"scale": {"face": [20.0, 70.0], "body": [0.0, 100.0], "curve": {"face": 1.5}},
             "face_model": "buffalo_l", "body_score": "appearance", "gold_name": "adaface"}
    two = {**plain, "people": {"a": {"combined_ema": 1.0}}, "weakest": "a"}
    (folder / "likeness.jsonl").write_text(json.dumps(plain) + "\n{broken\n" + json.dumps(two) + "\n",
                                           encoding="utf-8")
    assert T._per_person_run(folder) is True  # the bad line did not stop the scan
    assert "each person on their own scale" in T.decide_scale(T.validate(spec, tmp_path))[1]
    (folder / "likeness.jsonl").write_text(json.dumps(plain) + "\n{broken\n", encoding="utf-8")
    assert T._per_person_run(folder) is False
    assert T.decide_scale(T.validate(spec, tmp_path)) == ("run", None)
    (folder / "likeness.jsonl").write_bytes(b"\xff\xfe\x00bad\n")
    assert T._per_person_run(folder) is None
    assert T._per_person_run(tmp_path / "nowhere") is None
    assert T.decide_scale(T.validate(spec, tmp_path))[0] == "references"
