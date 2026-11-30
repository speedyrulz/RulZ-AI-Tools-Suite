import json
import math
import struct
import time
import wave
from pathlib import Path

import pytest

from rulzmusic import runreport
from rulzmusic.runreport import _Doc, _runs, main, make_report

STARTED = 1796037523.6


def _wav(path):
    with wave.open(str(path), "wb") as wav:
        wav.setparams((1, 2, 8000, 0, "NONE", "not compressed"))
        wav.writeframes(b"".join(struct.pack("<h", int(10000 * math.sin(i / 10))) for i in range(800)))


def _run(folder, flagged=(), dataset=None, config_extra=""):
    folder.mkdir()
    scores = []
    for step in (0, 10):
        for seed in (42, 7):
            path = folder / f"probe-{step}-{seed}.wav"
            _wav(path)
            scores.append({"step": step, "probe": "in_style", "seed": seed, "path": path.name,
                           "style_train": .5, "style_held_out": .4, "flagged": bool(flagged and step == 10)})
    status = {"state": "done", "step": 10, "steps": 10, "started": STARTED, "updated": STARTED + 1871,
              "losses": [[i, 1.0 / i] for i in range(1, 11)], "scores": scores, "held_out": ["a.wav"],
              "probe_summary": [{"step": 0, "drift": 0.0, "drift_spread": 0.0, "flagged": []},
                                {"step": 10, "drift": .2, "drift_spread": .05, "held_out": .6, "held_out_spread": .01,
                                 "pq": 6.5, "pq_spread": .3, "flagged": list(flagged)}]}
    (folder / "status.json").write_text(json.dumps(status), encoding="utf-8")
    (folder / "config.yaml").write_text(
        "family: acestep15\nname: x\n" + (f"dataset: {dataset}\n" if dataset else "") +
        "model:\n  adapter: lora\n  rank: 8\ntrain:\n  steps: 10\n  lr: 0.0001\n" + config_extra, encoding="utf-8")
    (folder / "x.safetensors").write_bytes(b"0" * 2048)
    (folder / "train.log").write_text("INFO fine\nWARNING careful\nERROR broke\n", encoding="utf-8")


def _capture(monkeypatch):
    """Everything the PDF writes as paragraphs, table rows and section titles."""
    seen = {"para": [], "rows": [], "sections": []}
    para, table = _Doc.para, _Doc.table

    def para_(self, s, *a, **k):
        seen["para"].append(str(s))
        return para(self, s, *a, **k)

    def table_(self, columns, rows, *a, **k):
        seen["rows"].append((columns, rows))
        return table(self, columns, rows, *a, **k)
    monkeypatch.setattr(_Doc, "para", para_)
    monkeypatch.setattr(_Doc, "table", table_)
    return seen


def test_run_report_both_formats(tmp_path):
    folder = tmp_path / "run"
    _run(folder)
    sections = []
    paths = make_report(folder, sections=sections)
    assert set(paths) == {"png", "pdf"}
    assert all(Path(p).stat().st_size > 0 for p in paths.values())
    assert Path(paths["pdf"]).read_bytes().startswith(b"%PDF")
    for name in ("Loss", "Probe scores", "Spectrograms (in_style, seed 42, log-mel)",
                 "Probe scores, every step, probe and seed", "Held-out songs", "Dataset",
                 "Last warnings and errors in train.log"):
        assert name in sections


def test_picture_size_is_about_1600_wide_and_at_most_2000_tall(tmp_path):
    from matplotlib.image import imread
    folder = tmp_path / "run"
    _run(folder)
    height, width = imread(make_report(folder, pdf=False)["png"]).shape[:2]
    assert width == 1600 and 600 <= height <= 2000


def test_date_is_readable_and_duration_shown(tmp_path):
    folder = tmp_path / "run"
    _run(folder)
    summary = runreport._info(folder, runreport._json(folder / "status.json"), runreport._config(folder))["summary"]
    assert str(STARTED) not in summary and "17960" not in summary
    assert time.strftime("%Y", time.localtime(STARTED)) in summary
    assert "took 31 min 11 s" in summary and "steps 10 of 10" in summary
    assert runreport._when("already text") == "already text" and runreport._when(None) == ""


def test_settings_show_only_what_differs_from_family_defaults(tmp_path):
    folder = tmp_path / "run"
    _run(folder, config_extra="  warmup_steps: 99\n")
    config = runreport._config(folder)
    different, same, other, known = runreport._settings(config)
    if not known:
        pytest.skip("the WebUI form defaults cannot be imported here")
    keys = {k for k, _, _ in different}
    assert "train.warmup_steps" not in keys and "train.steps" not in keys  # depend on the dataset size
    assert ("train.warmup_steps", 99) in other and ("train.steps", 10) in other
    assert "model.rank" not in keys and "train.lr" not in keys  # equal to the defaults
    assert ("model.rank", 8) in same
    assert ("name", "x") in other
    # Stable Audio 3: the wizard's rank 16 is the default; the PC's licence setting is never a "difference".
    sa3 = {"family": "stableaudio3", "model": {"rank": 16, "license_accepted": True, "max_seconds": 12.0},
           "train": {"lr": 0.0001, "caption_dropout": 0.1, "max_grad_norm": 0.0}}
    different, same, other, known = runreport._settings(sa3)
    assert not different and ("model.rank", 16) in same and ("model.license_accepted", True) in other
    different, _, _, _ = runreport._settings({**sa3, "model": {"rank": 8}})
    assert [k for k, _, _ in different] == ["model.rank"]
    # An unknown family has no reliable defaults: everything goes under Other settings.
    different, same, other, known = runreport._settings({"family": "nope", "model": {"rank": 3}})
    assert not known and not different and ("model.rank", 3) in other


def test_score_table_rows_and_colours():
    status = {"probe_summary": [
        {"step": 0, "drift": 0.0, "drift_spread": 0.0, "flagged": []},
        {"step": 10, "drift": .2, "drift_spread": .05, "held_out": .6, "held_out_spread": .01, "wer_change": None,
         "pq": 6.5, "pq_spread": .3, "flagged": ["in_style"]}]}
    rows = runreport._summary_rows(status)
    assert [c[0] for c in runreport.SUMMARY_COLUMNS] == [
        "Step", "Style drift ± spread", "Held-out similarity ± spread", "WER change", "PQ ± spread", "Memorization"]
    assert rows[0][1] == "0.000 ± 0.000" and rows[0][3] == "—" and rows[0][5] == ("Clear", "ok")
    assert rows[1][2] == "0.600 ± 0.010" and rows[1][5] == ("in_style", "danger")
    assert runreport.PALETTE["ok"] == "#15803d" and runreport.PALETTE["danger"] == "#d4161c"
    assert runreport.PALETTE["panel"] == "#f5f5f7"


def test_pdf_has_dataset_list_with_captions_cut_at_200(tmp_path, monkeypatch):
    data = tmp_path / "songs"
    data.mkdir()
    (data / "one.wav").write_bytes(b"x")
    (data / "one.caption.txt").write_text("c" * 300, encoding="utf-8")
    (data / "two.wav").write_bytes(b"x")
    (data / "two.json").write_text(json.dumps({"caption": "a calm tune"}), encoding="utf-8")
    (data / "two.lyrics.txt").write_text("la la", encoding="utf-8")
    folder = tmp_path / "run"
    _run(folder, dataset=str(data).replace("\\", "/"))
    seen = _capture(monkeypatch)
    sections = []
    make_report(folder, png=False, sections=sections)
    assert "Dataset" in sections
    rows = next(r for cols, r in seen["rows"] if cols[0][0] == "Song")
    assert rows[0][0] == "one.wav" and rows[0][1] == "c" * 200 + "…" and rows[0][2] == "no"
    assert rows[1] == ["two.wav", "a calm tune", "yes"]


def test_pdf_says_so_when_dataset_is_not_on_this_pc(tmp_path, monkeypatch):
    folder = tmp_path / "run"
    _run(folder, dataset="datasets/gone")
    (folder / "remote.json").write_text(json.dumps({"instance": 7}), encoding="utf-8")
    seen = _capture(monkeypatch)
    make_report(folder, png=False)
    assert any("not on this PC" in p and "datasets/gone" in p for p in seen["para"])
    assert not any(cols[0][0] == "Song" for cols, _ in seen["rows"])
    assert any("instance 7" in p for p in seen["para"])


def test_a_remote_runs_relative_dataset_is_never_read_from_this_pc(tmp_path, monkeypatch):
    """Review 0.9.0: a same-named folder in the working directory (or beside the run) must not get into the report."""
    folder = tmp_path / "out" / "run"
    folder.parent.mkdir()
    _run(folder, dataset="datasets/mine")
    (folder / "remote.json").write_text(json.dumps({"instance": 7}), encoding="utf-8")
    for base in (tmp_path, tmp_path / "out"):  # the working directory and the output root's parent
        unrelated = base / "datasets" / "mine"
        unrelated.mkdir(parents=True, exist_ok=True)
        (unrelated / "secret.wav").write_bytes(b"x")
        (unrelated / "secret.caption.txt").write_text("private caption", encoding="utf-8")
    monkeypatch.chdir(tmp_path)
    seen = _capture(monkeypatch)
    make_report(folder, png=False)
    assert not any(cols[0][0] == "Song" for cols, _ in seen["rows"])
    assert not any("private caption" in p for p in seen["para"])


def test_pdf_log_keeps_last_50_problems_and_every_score(tmp_path, monkeypatch):
    folder = tmp_path / "run"
    _run(folder)
    (folder / "train.log").write_text("\n".join(f"WARNING number {i}" for i in range(80)) + "\nINFO ok\n",
                                      encoding="utf-8")
    problems = runreport._log_problems(folder)
    assert len(problems) == 50 and problems[0].endswith("30") and problems[-1].endswith("79")
    seen = _capture(monkeypatch)
    make_report(folder, png=False)
    score_rows = next(r for cols, r in seen["rows"] if cols[0][0] == "Step" and len(cols) == 11)
    assert len(score_rows) == 4  # two steps x two seeds


def test_flagged_memorization_is_listed(tmp_path):
    folder = tmp_path / "run"
    _run(folder, flagged=("in_style",))
    assert make_report(folder)["png"]
    assert runreport._summary_rows(runreport._json(folder / "status.json"))[-1][5] == ("in_style", "danger")


def test_sparse_and_cli_format(tmp_path):
    folder = tmp_path / "sparse"
    folder.mkdir()
    (folder / "status.json").write_text("{}", encoding="utf-8")
    assert main([str(folder), "--png"]) == 0
    assert (folder / "report" / "sparse_report.png").stat().st_size > 0
    assert not (folder / "report" / "sparse_report.pdf").exists()
    assert main([str(folder), "--pdf"]) == 0
    assert (folder / "report" / "sparse_report.pdf").stat().st_size > 0


def test_folder_with_nothing_at_all_still_reports(tmp_path):
    folder = tmp_path / "empty"
    folder.mkdir()
    paths = make_report(folder)
    assert all(Path(p).stat().st_size > 0 for p in paths.values())


def test_damaged_files_are_left_out(tmp_path):
    folder = tmp_path / "bad"
    folder.mkdir()
    (folder / "status.json").write_text("{not json", encoding="utf-8")
    (folder / "config.yaml").write_text(": : :\n\t- [", encoding="utf-8")
    (folder / "remote.json").write_text("[]", encoding="utf-8")
    assert make_report(folder)["png"]


def test_race_lists_both_runs_side_by_side_without_a_winner(tmp_path, monkeypatch):
    for name in ("first", "second"):
        _run(tmp_path / name)
    race = tmp_path / "race"
    race.mkdir()
    (race / "remote_race.json").write_text(json.dumps({"remote": True, "runs": [{"name": "first"}, {"name": "second"}]}),
                                           encoding="utf-8")
    paths, is_race = _runs(race)
    assert is_race and [p.name for p in paths] == ["first", "second"]
    drawn = []
    text = _Doc.text
    monkeypatch.setattr(_Doc, "text", lambda self, x, y, s, *a, **k: (drawn.append(s), text(self, x, y, s, *a, **k))[1])
    sections = []
    result = make_report(race, sections=sections)
    assert all(Path(p).stat().st_size > 0 for p in result.values())
    assert "first" in drawn and "second" in drawn
    assert "Probe scores: first" in sections and "Probe scores: second" in sections
    assert any("does not pick a winner" in s for s in drawn)
    assert not any(s.lower().startswith("winner") for s in drawn)


def test_race_json_also_works(tmp_path):
    for name in ("a", "b"):
        _run(tmp_path / name)
    race = tmp_path / "race"
    race.mkdir()
    (race / "race.json").write_text(json.dumps({"runs": [{"name": "a"}, {"name": "b"}, {"name": "../escape"}]}),
                                    encoding="utf-8")
    assert [p.name for p in _runs(race)[0]] == ["a", "b"]
    assert make_report(race, pdf=False)["png"]


def test_missing_matplotlib_gives_a_sentence_and_exit_1(tmp_path, monkeypatch, capsys):
    import builtins
    real = builtins.__import__

    def fake(name, *a, **k):
        if name.startswith("matplotlib"):
            raise ImportError(name)
        return real(name, *a, **k)
    monkeypatch.setattr(builtins, "__import__", fake)
    folder = tmp_path / "run"
    folder.mkdir()
    assert main([str(folder)]) == 1
    assert "matplotlib" in capsys.readouterr().err
