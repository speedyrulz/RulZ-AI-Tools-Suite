"""Small page-free helpers of webui.py: chart colours, arm names, thumbnails and the GPU list."""
import sys
from pathlib import Path
from types import SimpleNamespace  # noqa: F401 - used below

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import webui  # noqa: E402


def test_a_run_after_a_race_keeps_its_colour_on_the_identity_chart():
    pts = [[1, 10.0], [2, 20.0]]
    runs = [{"id": "race", "job": "race", "identity": {"face": pts},
             "probes": {"face": pts, "racers": {"a": {"face": pts}, "b": {"face": pts}, "c": {"face": pts}}}},
            {"id": "plain", "job": "plain", "identity": {"face": pts}, "probes": {"face": pts}}]
    want = webui.history_run_colors(runs)
    for part in ("probes", "identity"):
        assert webui.history_series(runs, part, ["face"])[-1]["itemStyle"]["color"] == want["plain"], part


def test_a_long_arm_name_stays_within_what_a_run_may_carry():
    used, arm = {}, "x" * 80
    names = [webui.unique_arm(arm, {"learning_rate": lr}, used) for lr in (1e-4, 2e-4, 3e-4)]
    assert names[0] == arm and len(set(names)) == 3
    assert names[1].endswith(" (2)") and max(map(len, names)) == 80


def test_a_dataset_whose_cache_folder_cannot_be_made_still_shows(tmp_path):
    from PIL import Image

    Image.new("RGB", (32, 32)).save(tmp_path / "a.png")
    (tmp_path / ".rulz_cache").write_text("in the way", encoding="utf-8")  # (mkdir raises, as in a read-only folder)
    assert webui.make_thumbs([tmp_path / "a.png"], tmp_path) == [tmp_path / "a.png"]
    assert webui.dataset_cards_counts([str(tmp_path)])[0][0]["thumbs"] == [str(tmp_path / "a.png")]


def test_a_gpu_that_reports_no_load_is_still_listed(monkeypatch):
    out = "0, NVIDIA A100-SXM4-40GB, [N/A], 512, 40960\n1, NVIDIA GeForce RTX 4090, 37, 1024, 24564\n"
    monkeypatch.setattr(webui.subprocess, "run", lambda *a, **k: SimpleNamespace(stdout=out))
    assert [(g["index"], g["util"], g["total"]) for g in webui.gpu_stats()] == [(0, 0, 40960.0), (1, 37, 24564.0)]
