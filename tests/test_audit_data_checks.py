"""Audit of the data area: the dataset check without the copy detector's file."""
from PIL import Image

from rulztrainer import datacheck as DC
from rulztrainer import downloads


def test_a_copy_detector_that_cannot_be_downloaded_is_said_once(tmp_path, monkeypatch):
    ds = tmp_path / "ds"
    ds.mkdir()
    for i in range(3):
        Image.new("RGB", (64, 64), (i * 60, 9, 9)).save(ds / f"{i}.png")
    asked = []

    def offline(url, *a, **k):
        asked.append(url)
        raise RuntimeError("Could not download it")

    def no_model(*a):
        raise RuntimeError("no model")

    monkeypatch.setattr(downloads, "download_url", offline)
    monkeypatch.setattr(DC, "_make_face_scorer", no_model)
    monkeypatch.setattr(DC, "_make_body_scorer", no_model)
    rep = DC.run_check(ds, models_dir=tmp_path / "models")
    assert len(asked) == 1  # (each try waits through the download's retries)
    assert rep["unreadable"] == []  # the photos are fine
    assert rep["duplicates"]["available"] is False
    assert any("copy detector could not be loaded" in t for t in rep["unavailable"])
