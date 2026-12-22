"""Flows of the real classic page (tests/golden/audit_pages.py runs them in NiceGUI's user simulation, in a process of
its own; its docstring lists the scenarios)."""
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "tests" / "golden" / "audit_pages.py"


def scenario(tmp_path, name: str) -> list[dict]:
    out = tmp_path / "out.json"
    env = {**os.environ, "CUDA_VISIBLE_DEVICES": "-1", "PYTHONUTF8": "1"}
    done = subprocess.run([sys.executable, str(SCRIPT), str(out), name], cwd=str(ROOT), env=env, timeout=600,
                          capture_output=True, text=True, encoding="utf-8", errors="replace")
    assert done.returncode == 0, done.stdout[-2000:] + done.stderr[-4000:]
    data = json.loads(out.read_text(encoding="utf-8"))
    assert data["failures"] == [] and data["errors"] == [], data
    got = data["scenarios"]["download"][0]
    assert got.get("name") == name, got
    return got["steps"]


@pytest.mark.parametrize("name, racers", [("race_ten", 10), ("race_again", 3)])
def test_the_wizard_keeps_a_loaded_configs_racers(tmp_path, name, racers):
    """Opening its Extras or last page wrote the race back with 8 racers at most, or, when the Extras page had been
    open before the load, as the two default ones."""
    s = scenario(tmp_path, name)[0]
    assert len(s["loaded"]) == racers
    assert s["after"] == s["loaded"]


def test_the_wizards_review_names_a_race_row_that_cannot_be_read(tmp_path):
    """Its pages read the Train tab's rows again: text that is no setting=value must not end that in an error."""
    said = scenario(tmp_path, "race_unread")[0]["review"]
    assert said == ["A setting is invalid: 'learning_rate' is not setting=value"]


def test_a_dataset_opened_while_another_loads_shows_its_own_pictures(tmp_path):
    s = scenario(tmp_path, "datasets")[0]
    assert s["open"] == "quick"
    assert s["images"] == ["quick0.png", "quick1.png"] and s["shown"] == ["quick0.png", "quick1.png"]


def test_the_monitor_drops_the_last_runs_error_and_charts_when_another_starts(tmp_path):
    one, two, loading = scenario(tmp_path, "monitor")
    assert one["visible"] == ["error_box", "probe_exp", "face_exp", "lw_exp"] and one["loss_points"] == 50
    assert two["visible"] == loading["visible"] == []
    assert two["loss_points"] == loading["loss_points"] == 0
