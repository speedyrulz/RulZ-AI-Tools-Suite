"""Test LoRAs' extra measures and the advisory suggestion (rulztrainer/testmeasures.py): framing kept, clarity with its
soft mark, copies of training photos, each on its own, and the pick beside the unchanged winner. Pictures, scorer,
framing and copy detector are fakes: no model is loaded or downloaded."""
import json
import random
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

import webui
from rulztrainer import loratest as T
from rulztrainer import loratest_export as X
from rulztrainer import testmeasures as M
from rulztrainer.app import testroutes as R
from rulztrainer.copycheck import CopyChecker
from test_loratest import FakeRunner, FakeScorer, hooks, make_spec, make_test, write_run

FRAMES = {"headshot": {"frame": "headshot", "people": 1}, "upper": {"frame": "upper", "people": 1},
          "full": {"frame": "full", "people": 1}, None: None}


def noise(path, soft=False):
    """A picture with fine detail, or (soft) a smooth ramp: clarity.py reads the second as far softer."""
    path.parent.mkdir(parents=True, exist_ok=True)
    if soft:
        Image.fromarray(np.tile(np.linspace(0, 255, 64, dtype=np.uint8), (64, 1))).convert("RGB").save(path)
    else:
        rnd = np.random.default_rng(sum(map(ord, path.name)))
        Image.fromarray(rnd.integers(0, 255, (64, 64), dtype=np.uint8)).convert("RGB").save(path)


# ---------------------------------------------------------------- the suggestion


def table(rows, full=2):
    """(cells, columns) from {(contestant, strength): (combined, extra column keys)}: `full` pictures per column."""
    cells, columns = [], []
    for (cid, s), (combined, extra) in rows.items():
        cells += [{"contestant": cid, "strength": s, "prompt": 0, "seed": k} for k in range(full)]
        columns.append({"contestant": cid, "strength": s, "combined": combined,
                        "framing": {"kept": 8, "counted": 8, "base_miss": 0}, "soft": False, "copied": 0, **extra})
    return cells, columns


def pick(rows, order=("c1", "c2"), full=2):
    cells, columns = table(rows)
    return M.suggest(cells, columns, list(order), full)


def test_the_highest_likeness_that_passes_is_suggested_with_its_counts():
    got = pick({("c1", 0.0): (20.0, {}), ("c1", 0.8): (60.0, {"framing": {"kept": 7, "counted": 8, "base_miss": 0}}),
                ("c1", 1.0): (50.0, {})})
    assert got == {"contestant": "c1", "strength": 0.8, "why": "Framing kept 7 of 8, not soft, no copies.",
                   "not_checked": []}


@pytest.mark.parametrize("bad", [{"framing": {"kept": 5, "counted": 8, "base_miss": 0}}, {"soft": True},
                                 {"copied": 1}])
def test_each_filter_leaves_a_column_out(bad):
    got = pick({("c1", 0.0): (20.0, {}), ("c1", 0.8): (60.0, {}), ("c1", 1.0): (80.0, bad)})
    assert (got["contestant"], got["strength"]) == ("c1", 0.8)


def test_framing_kept_at_exactly_three_quarters_passes():
    got = pick({("c1", 1.0): (60.0, {"framing": {"kept": 6, "counted": 8, "base_miss": 0}})})
    assert got["strength"] == 1.0


@pytest.mark.parametrize("gap, strength", [(2.0, 0.8), (2.5, 1.2)])
def test_within_two_points_the_lower_strength_wins(gap, strength):
    got = pick({("c1", 0.8): (60.0 - gap, {}), ("c1", 1.2): (60.0, {})})
    assert got["strength"] == strength
    assert ("within 2 points" in got["why"].lower()) == (strength == 0.8)


def test_nothing_passes_and_says_why():
    got = pick({("c1", 0.8): (60.0, {"soft": True}), ("c1", 1.0): (70.0, {"copied": 2, "soft": True})})
    assert got["contestant"] is None and got["strength"] is None and got["not_checked"] == []
    assert got["why"] == "Nothing passed: 2 turned soft, 1 copied a training photo (of the 2 LoRA and strength columns)."


def test_nothing_scored_and_part_rendered_columns_are_not_suggested():
    assert pick({("c1", 1.0): (None, {})})["why"].startswith("Nothing was scored")
    assert pick({("c1", 1.0): (90.0, {})}, full=3)["contestant"] is None  # 2 of its 3 pictures


def test_strength_0_is_never_suggested_and_no_save_beating_the_base_is_said():
    got = pick({("c1", 0.0): (70.0, {}), ("c1", 0.8): (60.0, {}), ("c2", 1.0): (70.0, {})})  # a tie is not beating
    assert got == {"contestant": None, "strength": None, "not_checked": [],
                   "why": "No save made the pictures more alike than the model without a LoRA."}
    got = pick({("c1", 0.0): (99.0, {}), ("c1", 1.0): (99.5, {})})
    assert (got["contestant"], got["strength"]) == ("c1", 1.0)  # within 2 points of it: the base is still no choice


def test_a_measure_that_did_not_run_passes_and_is_listed_as_not_checked():
    got = pick({("c1", 1.0): (60.0, {"framing": None, "soft": None, "copied": None})})
    assert got["strength"] == 1.0 and got["why"] == "Highest likeness."
    assert got["not_checked"] == ["framing", "softness", "copies", "whether it beats the model without a LoRA"]


# ---------------------------------------------------------------- clarity


def cells_for(d, spec):
    """Cells and columns over {(contestant, strength): soft?} with two pictures each."""
    cells = []
    for (cid, s), soft in spec.items():
        for seed in (1, 2):
            rel = T.image_rel(cid, s, 0, seed)
            noise(d / rel, soft)
            cells.append({"contestant": cid, "strength": s, "prompt": 0, "seed": seed, "image": rel})
    return cells, [{"contestant": c, "strength": s} for c, s in spec]


def test_clarity_marks_the_softer_lora_column_and_leaves_strength_0_out(tmp_path):
    cells, cols = cells_for(tmp_path, {("c1", 0.0): False, ("c1", 0.8): True, ("c1", 1.0): True})
    state = M.add_clarity(tmp_path, cells, cols, full=2)
    assert state["ok"] and all(c["clarity"] is not None for c in cells)
    # the base model is far crisper than both LoRA columns: it must not make them soft
    assert [c["soft"] for c in cols] == [None, False, False]
    cells, cols = cells_for(tmp_path, {("c1", 0.8): False, ("c1", 1.0): True})
    M.add_clarity(tmp_path, cells, cols, full=2)
    assert [c["soft"] for c in cols] == [False, True]


def test_one_lora_column_has_nothing_to_be_soft_against(tmp_path):
    cells, cols = cells_for(tmp_path, {("c1", 0.0): False, ("c1", 1.0): True})
    state = M.add_clarity(tmp_path, cells, cols, full=2)
    assert state["ok"] and "two or more" in state["note"] and [c["soft"] for c in cols] == [None, None]


def test_unreadable_pictures_make_clarity_unavailable(tmp_path):
    cells = [{"contestant": "c1", "strength": 1.0, "prompt": 0, "seed": 1, "image": "images/c1/gone.png"}]
    assert M.add_clarity(tmp_path, cells, [{"contestant": "c1", "strength": 1.0}], full=1)["ok"] is False


# ---------------------------------------------------------------- framing


def framing(shots, expects=("headshot",), why=None):
    """shots {(contestant, strength, seed): the frame found} of prompt 0."""
    cells = [{"contestant": c, "strength": s, "prompt": 0, "seed": k, "image": f"{c}-{s}-{k}"} for c, s, k in shots]
    cols = [{"contestant": c, "strength": s} for c, s in dict.fromkeys((c, s) for c, s, _ in shots)]
    state = M.add_framing(cells, cols, list(expects), {f"{c}-{s}-{k}": FRAMES[v] for (c, s, k), v in shots.items()},
                          why)
    return state, cells, cols


def test_framing_counts_against_the_render_without_the_lora():
    state, cells, cols = framing({("c1", 0.0, 1): "headshot", ("c1", 0.0, 2): "upper", ("c1", 0.0, 3): None,
                                  ("c1", 1.0, 1): "upper", ("c1", 1.0, 2): "upper", ("c1", 1.0, 3): "headshot"})
    assert state == {"ok": True, "note": None}
    # seed 1 drifted; seed 2 the base model missed too (left out); seed 3 the base could not be told
    assert [c["kept"] for c in cells[3:]] == [False, None, None]
    assert cols[1]["framing"] == {"kept": 0, "counted": 1, "base_miss": 1}
    assert cols[0]["framing"] == {"kept": 1, "counted": 2, "base_miss": 0}  # the base column: against the words


def test_framing_without_strength_0_is_judged_against_the_prompt():
    state, cells, cols = framing({("c1", 1.0, 1): "headshot", ("c1", 1.0, 2): "full"})
    assert state["note"] == M.NOT_BASE_NOTE and [c["kept"] for c in cells] == [True, False]
    assert cols[0]["framing"] == {"kept": 1, "counted": 2, "base_miss": 0}
    assert [c["frame"] for c in cells] == ["headshot", "full"]


def test_framing_unavailable_says_why():
    assert framing({("c1", 1.0, 1): "full"}, expects=("",))[0]["note"] == M.NO_FRAMING_WORDS
    assert framing({("c1", 1.0, 1): None}, why="No face reference.")[0] == {"ok": False, "note": "No face reference."}


def test_the_trainer_and_the_test_read_a_frame_the_same_way(tmp_path):
    noise(tmp_path / "a.png")

    class Face:
        def boxes(self, path):
            return [(10, 4, 50, 50)]

    scorer = T.LikenessScorer.__new__(T.LikenessScorer)
    scorer.refs = type("Refs", (), {"face": Face(), "body": None})()
    assert scorer.frame(tmp_path / "a.png", "headshot")["frame"] == "headshot"
    scorer.close()
    assert scorer.frame(tmp_path / "a.png", "headshot") is None  # the face model is gone with the references


# ---------------------------------------------------------------- copies of training photos


def photos(root: Path, n=4):
    for i in range(n):
        noise(root / f"photo{i}.png")
    noise(root / ".hidden" / "photo9.png")
    noise(root / "excluded_by_look" / "photo8.png")


def embedder(near: bool):
    """Unit vectors: the training photos all alike (near: one shoot, one room) or all different; a render at strength
    1.20 matches photo0 at 0.9, every other render nothing."""
    def embed(path):
        v = np.zeros(8, dtype=np.float32)
        p = Path(path)
        if p.name.startswith("photo"):
            i = int(p.stem[5:])
            if near:
                v[0], v[i + 1] = 0.97, np.sqrt(1 - 0.97 ** 2)
            else:
                v[i] = 1.0
        elif p.name.startswith("s1.20"):
            v[0], v[7] = 0.9, np.sqrt(1 - 0.81)
        else:
            v[7] = 1.0
        return v
    return embed


def copy_run(tmp_path, near, **cfg):
    photos(tmp_path / "datasets" / "set")
    cells = [{"contestant": "c1", "strength": s, "prompt": 0, "seed": 1, "image": T.image_rel("c1", s, 0, 1)}
             for s in (0.0, 1.0, 1.2)]
    cols = [{"contestant": "c1", "strength": c["strength"]} for c in cells]
    made = []

    def make(models_dir, provider):
        made.append((models_dir, provider))
        return CopyChecker.with_embedder(embedder(near))

    state = M.add_copy(tmp_path, cells, cols, {"c1": [{"dataset_dir": "datasets/set", **cfg}]}, tmp_path, make)
    return state, cells, cols, made


def test_a_render_close_to_one_of_varied_photos_is_a_copy(tmp_path):
    state, cells, cols, made = copy_run(tmp_path, near=False)
    assert state["ok"] and state["limit"] == 0.5 and state["baseline"] == 0.0 and state["note"] is None
    assert [c["copied"] for c in cols] == [0, 0, 1]
    assert cells[2]["copy_of"] == "photo0.png" and cells[2]["copy"] == pytest.approx(0.9)
    assert made == [(str(tmp_path / "models"), "cpu")]  # hidden and set-aside photos are not training photos


def test_near_identical_training_photos_raise_the_limit_so_one_shoot_is_no_copy(tmp_path):
    state, cells, cols, _ = copy_run(tmp_path, near=True)
    # the limit comes from how alike the photos are among themselves (0.94 + 0.1), not from the renders without a LoRA
    assert state["baseline"] == pytest.approx(0.9409, abs=1e-3) and state["limit"] == pytest.approx(1.0409, abs=1e-3)
    assert cells[2]["copy"] > 0.8 and [c["copied"] for c in cols] == [0, 0, 0]


def test_the_copy_check_is_unavailable_with_a_reason(tmp_path):
    state, cells, cols, made = copy_run(tmp_path, near=False, copy_check="off")
    assert state["ok"] is False and "copy_check" in state["note"] and not made
    state = M.add_copy(tmp_path, [], [], {"c1": [{"dataset_dir": "datasets/nowhere"}]}, tmp_path, None)
    assert state == {"ok": False, "note": "The dataset folder nowhere is not on this machine.", "limit": None,
                     "baseline": None}


def test_a_measure_that_raises_leaves_the_others(tmp_path):
    photos(tmp_path / "datasets" / "set")
    cells, cols = cells_for(tmp_path, {("c1", 0.8): False, ("c1", 1.0): True})
    for c in cells + cols:
        c["combined"] = 50.0

    def broken(models_dir, provider):
        raise RuntimeError("the download failed\nmore lines")

    measures, suggested = M.measure(
        tmp_path, cells, cols, order=["c1"], expects=["headshot"], full=2,
        frames={c["image"]: FRAMES["headshot"] for c in cells}, why_no_frames=None,
        configs={"c1": [{"dataset_dir": "datasets/set"}]}, base=tmp_path, make_checker=broken)
    assert measures["copy"] == {"ok": False, "note": "Copies could not be measured: the download failed",
                                "limit": None, "baseline": None}
    assert measures["clarity"]["ok"] and measures["framing"]["ok"]
    assert all(c["copy"] is None for c in cells) and all(c["copied"] is None for c in cols)
    assert suggested["contestant"] == "c1" and "copies" in suggested["not_checked"]


# ---------------------------------------------------------------- a whole test run


class MeasuringScorer(FakeScorer):
    """FakeScorer that also tells a frame, only while it is open (the real one drops the face model on close)."""
    open = True

    def frame(self, path, expect):
        assert self.open, "the framing must be read before the face model is unloaded"
        if "s1.20" in Path(path).name and expect == "headshot":
            return FRAMES["upper"]
        return FRAMES[expect]

    def close(self):
        self.open = False


class SoftRunner(FakeRunner):
    def render(self, jobs, strength):
        out = super().render(jobs, strength)
        for j in jobs:
            noise(j.out_path, soft=strength == 1.0)
        return out


def measured_run(tmp_path, scorer_cls=MeasuringScorer, **over):
    photos(tmp_path / "datasets" / "set")
    spec = make_spec(tmp_path, strengths=[0.0, 0.8, 1.0, 1.2], without_once=True,
                     prompts=["a headshot of elena", "a full body photo of elena"], **over)
    run = write_run(tmp_path, "elena", dataset_dir="datasets/set")
    spec["contestants"] = [{"id": "c1", "label": "best", "lora": run["best"], "config": run["config"], "run_id": None}]
    d = make_test(tmp_path, spec)
    scores = {("c1", "0.00"): 10.0, ("c1", "0.80"): 60.0, ("c1", "1.00"): 61.0, ("c1", "1.20"): 80.0}
    h = hooks(SoftRunner(), scorer_cls(scores),
              make_copy_checker=lambda m, p: CopyChecker.with_embedder(embedder(False)))
    assert T.run(d, tmp_path, h) == 0
    return d, json.loads((d / "results.json").read_text(encoding="utf-8"))


def test_a_run_measures_every_column_and_keeps_the_winner(tmp_path):
    d, res = measured_run(tmp_path)
    cols = {c["strength"]: c for c in res["columns"]}
    assert res["winner"] == {"contestant": "c1", "strength": 1.2, "combined": 80.0}  # still the highest likeness
    assert res["best_strength"] == {"c1": 1.2}
    assert cols[1.2]["framing"] == {"kept": 2, "counted": 4, "base_miss": 0} and cols[1.2]["copied"] == 4
    assert cols[1.0]["soft"] is True and cols[0.8]["soft"] is False and cols[0.0]["soft"] is None
    assert res["measures"]["framing"] == {"ok": True, "note": None}
    assert res["suggested"] == {"contestant": "c1", "strength": 0.8, "not_checked": [],
                                "why": "Framing kept 4 of 4, not soft, no copies."}
    cell = next(c for c in res["cells"] if (c["strength"], c["prompt"]) == (1.2, 0))
    assert (cell["frame"], cell["kept"], cell["copy_of"]) == ("upper", False, "photo0.png")


def test_a_framing_that_cannot_be_read_does_not_fail_the_scoring(tmp_path):
    class Broken(MeasuringScorer):
        def frame(self, path, expect):
            raise RuntimeError("no boxes")

    _, res = measured_run(tmp_path, Broken)
    assert res["winner"]["strength"] == 1.2 and res["measures"]["framing"]["ok"] is False
    assert "no boxes" in res["measures"]["framing"]["note"] and "framing" in res["suggested"]["not_checked"]


# ---------------------------------------------------------------- the form, the routes' answers and the exports


def test_also_render_without_the_lora_adds_strength_0_once(tmp_path):
    picks = [{"path": "a", "config": "c", "label": "a", "run_id": None},
             {"path": "b", "config": "c", "label": "b", "run_id": None}]
    prompts = [{"text": "p", "kind": "face"}]
    spec, why, n = webui.lt_form_spec("n", picks, prompts, "1, 2", "0.8, 1.0", [], ["cuda:0"], no_lora=True)
    assert why == "" and spec["strengths"] == [0.0, 0.8, 1.0] and spec["without_once"] is True and n == 10
    spec, _, n = webui.lt_form_spec("n", picks, prompts, "1, 2", "0, 1.0", [], ["cuda:0"], no_lora=True)
    assert spec["strengths"] == [0.0, 1.0] and n == 6  # already listed: rendered once, not added again
    spec, _, n = webui.lt_form_spec("n", picks, prompts, "1, 2", "0.8, 1.0", [], ["cuda:0"])
    assert spec["strengths"] == [0.8, 1.0] and "without_once" not in spec and n == 8
    # an empty Strengths field: strength 0 is not added, so there is no picture to take off (it counted -2)
    assert webui.lt_form_spec("n", picks, prompts, "1, 2", "", [], ["cuda:0"], no_lora=True)[2] == 0


def test_the_grid_has_one_column_without_the_lora():
    spec = {"strengths": [0.0, 1.0], "prompts": ["p"], "seeds": [1], "without_once": True}
    res = {"contestants": [{"id": "c1", "label": "a"}, {"id": "c2", "label": "b"}], "cells": [], "columns": []}
    model = webui.lt_grid_model(spec, res)
    assert [(c["contestant"], c["strength"]) for c in model["columns"]] == [("c1", 0.0), ("c1", 1.0), ("c2", 1.0)]
    assert webui.lt_column_name("a", 0.0) == "No LoRA" and webui.lt_column_name("a", 1.0) == "a"


def test_the_answers_pass_the_measures_on_and_old_tests_stay_as_they_were(tmp_path):
    d, raw = measured_run(tmp_path)
    spec = R.clean_spec(json.loads((d / "spec.json").read_text(encoding="utf-8")))
    assert spec["without_once"] is True
    got = R.clean_results(raw, spec)
    assert got["suggested"] == raw["suggested"] and got["measures"]["copy"]["limit"] == 0.5
    col = next(c for c in got["columns"] if c["strength"] == 1.2)
    assert col["framing"] == {"kept": 2, "counted": 4, "base_miss": 0} and col["copied"] == 4
    assert next(c for c in got["cells"] if c["strength"] == 1.2 and c["prompt"] == 0)["copy_of"] == "photo0.png"
    hostile = json.loads(json.dumps(raw))
    hostile["cells"][0].update(copy_of="C:\\Users\\someone\\photo0.png", frame="<b>", kept="yes")
    hostile["suggested"].update(strength=0.0, why="see /home/someone/x/y")
    got = R.clean_results(hostile, spec)
    assert got["cells"][0]["copy_of"] == "photo0.png" and got["cells"][0]["frame"] is None
    assert got["cells"][0]["kept"] is None and got["suggested"]["contestant"] is None
    assert "someone" not in got["suggested"]["why"]


def old_results(d: Path) -> None:
    """A results.json exactly as a Trainer without the measures wrote it."""
    spec = json.loads((d / "spec.json").read_text(encoding="utf-8"))
    rnd = random.Random(1)
    cells = [{"contestant": c["id"], "strength": s, "prompt": p, "seed": k, "image": T.image_rel(c["id"], s, p, k),
              "face": 60.0, "body": None, "gold": None, "combined": round(rnd.uniform(40, 60), 2)}
             for c in spec["contestants"] for s in spec["strengths"] for p in range(len(spec["prompts"]))
             for k in spec["seeds"]]
    for c in cells:
        noise(d / c["image"])
    order = [c["id"] for c in spec["contestants"]]
    columns = T.build_columns(cells, order)
    best, winner = T.pick_best(columns, order)
    (d / "results.json").write_text(json.dumps(
        {"version": 1, "test_id": spec["test_id"], "complete": True, "scale": "run", "scale_note": None,
         "contestants": [{"id": c, "label": c, "lora": "x", "sha256": "0" * 64, "kind": "file"} for c in order],
         "cells": cells, "columns": columns, "best_strength": best,
         "winner": {k: winner[k] for k in ("contestant", "strength", "combined")}}), encoding="utf-8")


def test_an_old_test_still_opens_and_exports_without_the_new_columns(tmp_path):
    from openpyxl import load_workbook

    d = make_test(tmp_path, make_spec(tmp_path))
    old_results(d)
    raw = json.loads((d / "results.json").read_text(encoding="utf-8"))
    got = R.clean_results(raw, R.clean_spec(json.loads((d / "spec.json").read_text(encoding="utf-8"))))
    assert got["measures"] is None and got["suggested"] is None
    assert set(got["cells"][0]) == {"contestant", "strength", "prompt", "seed", "image", "face", "body", "gold",
                                    "combined"}
    wb = load_workbook(X.export_xlsx(d))
    assert [c.value for c in wb["Cells"][1]][-1] == "Image" and [c.value for c in wb["Columns"][1]][-1] == "Winner"
    assert X.export_grid_pages(d) and X.export_pdf(d).is_file()


def test_the_exports_carry_the_measures_and_the_suggestion(tmp_path):
    from openpyxl import load_workbook

    d, res = measured_run(tmp_path)
    wb = load_workbook(X.export_xlsx(d))
    cells, cols = wb["Cells"], wb["Columns"]
    assert [c.value for c in cells[1]][-5:] == ["Clarity", "Framing", "Framing kept", "Copy score", "Closest photo"]
    assert [c.value for c in cols[1]][-6:] == ["Framing kept", "Clarity", "Soft", "Copy score", "Copies", "Suggested"]
    head = [c.value for c in cols[1]]
    by_strength = {r[head.index("Strength")].value: [c.value for c in r] for r in cols.iter_rows(min_row=2)}
    assert by_strength[0.8][head.index("Suggested")] == "suggested"
    assert by_strength[1.2][head.index("Framing kept")] == "2 of 4" and by_strength[1.2][head.index("Copies")] == 4
    assert by_strength[1.0][head.index("Soft")] == "soft"
    assert by_strength[0.0][head.index("Label")] == "No LoRA"
    settings = {r[0].value: r[1].value for r in wb["Test"].iter_rows()}
    assert settings["suggested"].startswith("Advice only: best (c1) at strength 0.80. Framing kept 4 of 4")
    assert X.export_grid_pages(d) and X.export_pdf(d).is_file()


# ---------------------------------------------------------------- what is said when the model without a LoRA wins


def pdf_texts(monkeypatch, d, data=None) -> list[str]:
    """Every string the PDF report draws."""
    from rulztrainer import runreport

    seen = []
    real = runreport.Page.text

    def spy(self, x, y, s, **kw):
        seen.append(str(s))
        return real(self, x, y, s, **kw)

    monkeypatch.setattr(runreport.Page, "text", spy)
    assert X.export_pdf(d, data=data).is_file()
    monkeypatch.setattr(runreport.Page, "text", real)
    return seen


@pytest.mark.parametrize("complete", [True, False])
def test_the_exports_never_name_a_lora_for_a_base_model_winner(tmp_path, monkeypatch, complete):
    from openpyxl import load_workbook

    d, res = measured_run(tmp_path)
    res.update(complete=complete, winner={"contestant": "c1", "strength": 0.0, "combined": 80.0})
    (d / "results.json").write_text(json.dumps(res), encoding="utf-8")
    said = " No save scored higher." if complete else ""
    settings = {r[0].value: r[1].value for r in load_workbook(X.export_xlsx(d))["Test"].iter_rows()}
    assert settings["winner"] == f"no LoRA (strength 0) (80.0).{said}"
    assert f"Winner: no LoRA (strength 0)  -  combined 80.0.{said}" in pdf_texts(monkeypatch, d)


def test_the_pdf_wraps_the_suggestion_instead_of_cutting_it(tmp_path, monkeypatch):
    d, res = measured_run(tmp_path)
    why = ("Within 2 points of the highest likeness that passed, at a lower strength, framing kept 7 of 8 (1 left out: "
           "the model without a LoRA missed it too), not soft.")
    res["suggested"].update(why=why, not_checked=["copies", "whether it beats the model without a LoRA"])
    (d / "results.json").write_text(json.dumps(res), encoding="utf-8")
    drawn = " ".join(pdf_texts(monkeypatch, d))
    assert f"{why} Not checked: copies, whether it beats the model without a LoRA." in drawn


def test_the_classic_page_says_none_where_the_base_model_beat_a_lora_and_claims_nothing_of_a_stopped_test():
    labels = {"c1": "a", "c2": "b"}
    res = {"complete": True, "best_strength": {"c1": 0.0, "c2": 0.8},
           "winner": {"contestant": "c1", "strength": 0.0, "combined": 70.0}}
    assert webui.lt_winner_line(res, labels) == ("Winner: no LoRA (strength 0), combined 70.0. "
                                                 "No save scored higher.")
    assert webui.lt_best_line(res, labels) == "Best strength: a none (no LoRA scored highest) · b 0.80"
    res["complete"] = False
    assert webui.lt_winner_line(res, labels) == "Winner: no LoRA (strength 0), combined 70.0"
    assert webui.lt_best_line(res, labels) == "Best strength: a none · b 0.80"
    assert webui.lt_winner_line({"winner": None}, labels) == "" and webui.lt_best_line({}, labels) == ""


def test_a_stopped_test_does_not_say_that_no_save_beat_the_base_model():
    cells, cols = table({("c1", 0.0): (80.0, {}), ("c1", 0.8): (60.0, {})})
    assert M.suggest(cells, cols, ["c1"], 2, complete=False)["why"] == (
        "The test was stopped early: no finished LoRA column made the pictures more alike than the model without a "
        "LoRA.")
