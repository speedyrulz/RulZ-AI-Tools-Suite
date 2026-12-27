"""The pre-start warning for Check dataset: a saved, current report's first warning is said before a run starts; a
stale, missing or clean report says nothing; the check itself is never run there."""
import json
import os
import sys
from pathlib import Path

from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import webui  # noqa: E402
from rulztrainer import datacheck  # noqa: E402
from rulztrainer.config import TrainConfig  # noqa: E402


def _dataset(root: Path) -> Path:
    root.mkdir(parents=True)
    for i in range(2):
        Image.new("RGB", (64, 48), (10 * i, 80, 40)).save(root / f"p{i}.png")
        (root / f"p{i}.txt").write_text("a woman", encoding="utf-8")
    return root


def _save_report(ds: Path, warnings: list[str]) -> None:
    files = datacheck.list_images(ds)
    report = {"version": datacheck.VERSION, "created": "now", "folder": str(ds), "count": len(files),
              "warnings": warnings, "stamps": {datacheck.rel_of(ds, p): datacheck.stamp_of(p) for p in files}}
    (ds / ".rulz_cache").mkdir(exist_ok=True)
    (ds / ".rulz_cache" / "check.json").write_text(json.dumps(report), encoding="utf-8")


def _dataset_check_lines(cfg) -> list[str]:
    return [w for w in webui.start_warnings(cfg) if w.startswith("Dataset check")]


def test_moved_pictures_leave_the_near_identical_groups(tmp_path):
    root = tmp_path / "ds"
    report = {"duplicates": {"limit": 0.6, "groups": [
        {"files": ["a.png", "b.png"], "pairs": [["a.png", "b.png", 0.9]]},
        {"files": ["c.png", "d.png", "sub/e.png"],
         "pairs": [["c.png", "d.png", 0.8], ["d.png", "sub/e.png", 0.7], ["c.png", "sub/e.png", 0.65]]}]}}
    webui.drop_moved_from_groups(report, root, [str(root / "b.png"), str(root / "d.png")])
    # a-b lost b: gone; c-d-e lost d: c and e stay, with only their own pair
    assert report["duplicates"]["groups"] == [{"files": ["c.png", "sub/e.png"],
                                               "pairs": [["c.png", "sub/e.png", 0.65]]}]


def test_start_warning_from_a_current_report(tmp_path, monkeypatch):
    ds = _dataset(tmp_path / "anna")
    cfg = TrainConfig(dataset_dir=str(ds))
    assert _dataset_check_lines(cfg) == []  # no report: nothing, and no check is run
    monkeypatch.setattr(datacheck, "run_check", lambda *a, **k: (_ for _ in ()).throw(AssertionError("ran the check")))
    _save_report(ds, [])
    assert _dataset_check_lines(cfg) == []  # a clean report: nothing
    _save_report(ds, ["2 groups of near-identical photos: a LoRA tends to copy such photos; keep one of each",
                      "Only 1 of 20 photos show the full body; full-body probes will drift"])
    assert _dataset_check_lines(cfg) == ["Dataset check: 2 groups of near-identical photos: a LoRA tends to copy such "
                                         "photos; keep one of each (see the Dataset page)"]


def test_start_warning_skips_a_stale_report_and_names_the_dataset_among_several(tmp_path):
    a, b = _dataset(tmp_path / "anna"), _dataset(tmp_path / "bea")
    _save_report(a, ["Only 1 of 20 photos show the full body; full-body probes will drift"])
    _save_report(b, ["1 group of near-identical photos: a LoRA tends to copy such photos; keep one of each"])
    cfg = TrainConfig(datasets=[{"path": str(a)}, {"path": str(b)}])
    lines = _dataset_check_lines(cfg)
    assert len(lines) == 2 and lines[0].startswith("Dataset check of anna: ") and "of bea" in lines[1]
    os.utime(b / "p0.png", ns=(7, 7))  # a picture changed since the check: that report is stale and says nothing
    assert [w for w in _dataset_check_lines(cfg) if "of bea" in w] == []
    (a / ".rulz_cache" / "check.json").write_text("{", encoding="utf-8")  # an unreadable report never blocks
    assert _dataset_check_lines(cfg) == []


def test_a_shared_caption_is_said_once_not_again_by_the_check(tmp_path):
    """The start warnings find a.jpg and a.png on one a.txt themselves, so of the check's report they say what comes
    after it."""
    from rulztrainer.pictures import shared_caption_note

    ds = _dataset(tmp_path / "anna")
    Image.new("RGB", (64, 48), (90, 80, 40)).save(ds / "p0.jpg")
    shared = shared_caption_note(datacheck.list_images(ds), datacheck.caption_of)
    _save_report(ds, [shared])
    path = ds / ".rulz_cache" / "check.json"
    report = json.loads(path.read_text(encoding="utf-8"))
    path.write_text(json.dumps({**report, "shared_captions": shared}), encoding="utf-8")
    cfg = TrainConfig(dataset_dir=str(ds))
    assert _dataset_check_lines(cfg) == []
    assert [w for w in webui.start_warnings(cfg) if shared in w] == [f"anna: {shared}"]
    later = "Only 1 of 20 photos show the full body; full-body probes will drift"
    path.write_text(json.dumps({**report, "shared_captions": shared, "warnings": [shared, later]}), encoding="utf-8")
    assert _dataset_check_lines(cfg) == [f"Dataset check: {later} (see the Dataset page)"]
