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
