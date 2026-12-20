"""The Monitor's held-out photo tiles: which photos, their own subject score, and where their files are."""
import json
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "scripts" / "vast"))
pytest.importorskip("nicegui")
pytest.importorskip("psutil")

import webui  # noqa: E402


def _photo(folder: Path, name: str) -> Path:
    from PIL import Image

    folder.mkdir(parents=True, exist_ok=True)
    path = folder / name
    Image.new("RGB", (40, 30), (200, 10, 10)).save(path)
    return path


def _state(job: Path, held, latest, tag: str = "") -> None:
    name = f"region_sweep.{tag}.json" if tag else "region_sweep.json"
    (job / name).write_text(json.dumps({"held": held, "latest": latest}), encoding="utf-8")


def _latest(score, step=200):
    return {"step": step, "learned": {"subject": score, "face": 0.1}}


def test_no_state_or_no_held_photos_gives_no_tiles(tmp_path):
    assert webui.heldout_tiles(tmp_path) == []
    _state(tmp_path, [], {})
    assert webui.heldout_tiles(tmp_path) == []
    (tmp_path / "region_sweep.json").write_text("not json", encoding="utf-8")
    assert webui.heldout_tiles(tmp_path) == []


def test_a_tile_has_the_name_the_file_and_the_subjects_score(tmp_path):
    a, b = _photo(tmp_path / "ds", "b.png"), _photo(tmp_path / "ds", "a.png")
    job = tmp_path / "job"
    job.mkdir()
    _state(job, [str(a), str(b)], {str(a): _latest(0.624, 400)})
    tiles = webui.heldout_tiles(job)
    assert [t["name"] for t in tiles] == ["a.png", "b.png"]
    assert tiles[0]["path"] == b and tiles[0]["score"] is None and tiles[0]["step"] is None  # not swept yet
    assert tiles[1]["path"] == a and tiles[1]["score"] == pytest.approx(0.624) and tiles[1]["step"] == 400
    assert webui.heldout_score_text(tiles[1]) == "62% learned"
    assert webui.heldout_score_text(tiles[0]) == "not swept yet"


def test_garbage_scores_read_as_not_swept(tmp_path):
    job = tmp_path / "job"
    job.mkdir()
    keys = ["/x/a.png", "/x/b.png", "/x/c.png", "/x/d.png"]
    _state(job, keys, {"/x/a.png": _latest(None), "/x/b.png": _latest("high"), "/x/c.png": "oops",
                       "/x/d.png": {"step": 1, "learned": {"subject": float("nan")}}})
    tiles = webui.heldout_tiles(job, datasets=[])
    assert [t["score"] for t in tiles] == [None, None, None, None]
    assert all(t["path"] is None for t in tiles)


def test_a_negative_score_is_shown_as_it_is(tmp_path):
    job = tmp_path / "job"
    job.mkdir()
    _state(job, ["/x/a.png"], {"/x/a.png": _latest(-0.05)})
    assert webui.heldout_score_text(webui.heldout_tiles(job, datasets=[])[0]) == "-5% learned"


def test_a_rented_machines_photo_is_found_by_file_name_in_the_datasets(tmp_path):
    local = _photo(tmp_path / "ds" / "sub", "IMG_1.PNG")
    job = tmp_path / "job"
    job.mkdir()
    _state(job, ["/workspace/ds/sub/IMG_1.PNG", "C:\\gone\\other.png"],
           {"/workspace/ds/sub/IMG_1.PNG": _latest(0.3)})
    tiles = webui.heldout_tiles(job, datasets=[tmp_path / "ds"])
    by_name = {t["name"]: t for t in tiles}
    assert by_name["IMG_1.PNG"]["path"] == local and by_name["IMG_1.PNG"]["score"] == pytest.approx(0.3)
    assert by_name["other.png"]["path"] is None  # no file: a placeholder tile, not an error


def test_the_datasets_come_from_the_runs_config_when_not_given(tmp_path, monkeypatch):
    local = _photo(tmp_path / "ds", "p.png")
    job = tmp_path / "job"
    job.mkdir()
    _state(job, ["/workspace/p.png"], {})
    monkeypatch.setattr(webui, "_heldout_search_dirs", lambda j: [tmp_path / "ds"])
    assert webui.heldout_tiles(job)[0]["path"] == local
    monkeypatch.setattr(webui, "_heldout_search_dirs", lambda j: [])
    assert webui.heldout_tiles(job)[0]["path"] is None


def test_no_config_means_no_folders_to_search(tmp_path):
    assert webui._heldout_search_dirs(tmp_path) == []


def test_a_race_reads_the_picked_configurations_scores(tmp_path):
    a = _photo(tmp_path / "ds", "a.png")
    job = tmp_path / "job"
    job.mkdir()
    _state(job, [str(a)], {str(a): _latest(0.2)}, "race1")
    _state(job, [str(a)], {str(a): _latest(0.8)}, "race2")
    assert webui.heldout_tiles(job, pick=2)[0]["score"] == pytest.approx(0.8)
    assert webui.heldout_tiles(job, pick=1)[0]["score"] == pytest.approx(0.2)
    assert webui.heldout_tiles(job, pick=9)[0]["score"] == pytest.approx(0.2)  # no such file: the first that exists
    assert webui.heldout_tiles(job)[0]["score"] == pytest.approx(0.2)


def test_thumbnails_are_made_beside_the_photo_and_a_missing_photo_has_none(tmp_path):
    a = _photo(tmp_path / "ds", "a.png")
    job = tmp_path / "job"
    job.mkdir()
    _state(job, [str(a), "/workspace/missing.png"], {})
    tiles = webui.heldout_thumb_tiles(job, datasets=[])
    by_name = {t["name"]: t for t in tiles}
    thumb = by_name["a.png"]["thumb"]
    assert thumb is not None and thumb.is_file() and thumb.suffix == ".jpg"
    assert (tmp_path / "ds" / ".rulz_cache" / "thumbs") in thumb.parents
    assert by_name["missing.png"]["thumb"] is None
