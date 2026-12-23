"""Bugs in the likeness spreadsheets (likeness_export.py, score_folders.py) found by the audit. The formulas are
computed by LibreOffice where it is installed; without it their text is checked."""
import json
import re
import shutil
import subprocess
import sys
from dataclasses import asdict
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

pytest.importorskip("openpyxl")

from rulztrainer import likeness as L  # noqa: E402
from rulztrainer import likeness_export as X  # noqa: E402
from rulztrainer.config import TrainConfig  # noqa: E402


def _computed(path: Path, tmp_path: Path):
    """The workbook with its formulas computed, None without LibreOffice."""
    from openpyxl import load_workbook

    office = shutil.which("soffice")
    if not office:
        return None
    out = tmp_path / "computed"
    subprocess.run([office, "--headless", f"-env:UserInstallation={(tmp_path / 'profile').as_uri()}", "--convert-to",
                    "xlsx", "--outdir", str(out), str(path)], capture_output=True, timeout=180, check=True)
    return load_workbook(out / path.name, data_only=True)


def _run(tmp_path: Path, probes, **cfg):
    """A run folder with the records the controller makes of (face, body, gold) probes; (folder, its last record)."""
    job = tmp_path / "run"
    job.mkdir()
    cfg = TrainConfig(job_name="run", probe_ema=0.0, **cfg)
    import yaml

    (job / "config.yaml").write_text(yaml.safe_dump(cfg.to_dict()), encoding="utf-8")
    ctl, recs = L.LikenessController(cfg, 75.0, 90.0, 70.0), []
    for i, (face, body, gold) in enumerate(probes):
        seeds = {"face": [face], "body": [body], **({} if gold is None else {"gold": [gold]})}
        recs.append(asdict(ctl.update(100 * i, face, body, seeds=seeds)[0]))
    (job / "likeness.jsonl").write_text("\n".join(json.dumps(r) for r in recs), encoding="utf-8")
    return job, recs


def test_a_probe_with_only_the_score_that_weighs_nothing_is_empty(tmp_path):
    job, recs = _run(tmp_path, [(None, 50.0, None), (60.0, 60.0, None), (70.0, 62.0, None)],
                     face_weight=1.0, body_weight=0.0)
    assert recs[0]["combined_ema"] is None
    out = X.export(job)
    ws = X.build_workbook(job).worksheets[0]
    assert re.match(r'=IF\(\(IF\(B5="",0,\S+?\)\+IF\(C5="",0,\S+?\)\)=0,"",', ws["D5"].value)
    wb = _computed(out, tmp_path)
    if wb is not None:
        ws = wb.worksheets[0]
        assert ws["D5"].value in (None, "")
        assert ws["D9"].value == pytest.approx(recs[-1]["best"]) and ws["D10"].value == recs[-1]["best_step"] == 200


def test_score_folders_leaves_a_checkpoint_empty_when_its_only_score_weighs_nothing(tmp_path):
    from rulztrainer import score_folders as SF

    def pic(run, step, face, body):
        return {"run": run, "step": step, "kind": "both", "rel": f"{run}{step}.png", "path": "", "face": face,
                "gold": None, "body": body, "cover": None, "faces": int(face is not None)}

    res = {"runs": ["keel"], "refs": {"face": ["f.png"], "body": ["b.png"]}, "baseline": False,
           "pictures": [pic("keel", 200, None, 40.0), pic("keel", 400, 60.0, 50.0)]}
    out = SF.export(res, tmp_path / "cmp.xlsx", face_weight=1.0)
    from openpyxl import load_workbook

    bystep = load_workbook(out)["By step"]
    row = next(r for r in range(5, 9) if bystep.cell(r, 2).value == 200)
    assert ')=0,"",' in bystep.cell(row, 11).value
    wb = _computed(out, tmp_path)
    if wb is not None:
        assert wb["By step"].cell(row, 11).value in (None, "")
        own = next(r for r in range(5, 9) if wb["Summary"].cell(r, 1).value == "keel")
        assert wb["Summary"].cell(own, 9).value == pytest.approx(wb["By step"].cell(row + 1, 11).value)


def test_the_spreadsheet_judges_by_the_face_the_run_judged_by(tmp_path):
    """face_gold_select (the default): the best checkpoint is picked on the gold face, not ArcFace's."""
    job, recs = _run(tmp_path, [(20.0, 50.0, 15.0), (60.0, 60.0, 30.0), (50.0, 60.0, 60.0), (40.0, 60.0, 45.0)])
    assert recs[-1]["gold_select"] and recs[-1]["best_step"] == 200
    out = X.export(job)
    wb = X.build_workbook(job)
    assert [wb["Raw probe scores"].cell(r, 2).value for r in range(2, 6)] == [15.0, 30.0, 60.0, 45.0]
    assert (wb["Scale"]["B3"].value, wb["Scale"]["B4"].value) == pytest.approx((15.0, 70.0))
    wb = _computed(out, tmp_path)
    if wb is not None:
        ws = wb.worksheets[0]
        assert [ws.cell(5 + i, 4).value for i in range(4)] == pytest.approx([r["combined_ema"] for r in recs])
        assert ws["D11"].value == 200


def test_a_gold_face_that_is_only_logged_leaves_arcface_in_the_sheet(tmp_path):
    job, _ = _run(tmp_path, [(20.0, 50.0, 15.0), (60.0, 60.0, 30.0)], face_gold_select=False)
    assert [X.build_workbook(job)["Raw probe scores"].cell(r, 2).value for r in (2, 3)] == [20.0, 60.0]


@pytest.mark.parametrize("names", [["learning-rate-1e-4", "learning-rate-2e-4", "learning-rate-3e-4"], ["Lora", "lora"]])
def test_race_sheet_names_stay_apart_within_excels_31_characters(names):
    rows = [{"step": s, "face": 20.0 + i, "body": 50.0, "racer": n} for i, n in enumerate(names) for s in (0, 10)]
    wb = X.build_workbook_from(rows, TrainConfig(), names)
    titles = wb.sheetnames
    assert len(titles) == 2 * len(names) + 1 == len({t.lower() for t in titles}) and max(map(len, titles)) <= 31
    for i in range(len(names)):  # each configuration's scores read its own raw sheet
        raw = re.match(r"='(.+)'!A2", wb.worksheets[i]["A5"].value)[1]
        assert wb[raw]["B2"].value == 20.0 + i
