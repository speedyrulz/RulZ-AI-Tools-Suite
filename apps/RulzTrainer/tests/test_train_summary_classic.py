"""The classic Wizard's review (banners and rows) and the Train tab's race summary line on the real page
(tests/golden/train_start.py, in NiceGUI's user simulation, in a process of its own), compared with the recording made
on the code before release 2 of phase 3, server stage 3b moved the review's rows and the race summary's text into
module-level functions that the new UI's summary shares (tests/golden/train_start_head.json, rule 1)."""
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "tests" / "golden" / "train_start.py"
HEAD = ROOT / "tests" / "golden" / "train_start_head.json"
HEAD_SCENARIOS = json.loads(HEAD.read_text(encoding="utf-8"))


@pytest.fixture(scope="module")
def run(tmp_path_factory):
    out = tmp_path_factory.mktemp("train_start") / "out.json"
    env = {**os.environ, "CUDA_VISIBLE_DEVICES": "-1", "PYTHONUTF8": "1"}
    done = subprocess.run([sys.executable, str(SCRIPT), str(out)], cwd=str(ROOT), env=env, timeout=900,
                          capture_output=True, text=True, encoding="utf-8", errors="replace")
    assert done.returncode == 0, done.stdout[-2000:] + done.stderr[-4000:]
    data = json.loads(out.read_text(encoding="utf-8"))
    assert data["failures"] == [] and data["errors"] == [] and data["background"] == [], data
    text = json.dumps(data["scenarios"]).replace(json.dumps(data["tmp"])[1:-1], "<tmp>")
    return json.loads(text)


@pytest.mark.parametrize("name", sorted(HEAD_SCENARIOS))
def test_same_as_before_the_move(run, name):
    assert "error" not in HEAD_SCENARIOS[name][0]
    assert run[name] == HEAD_SCENARIOS[name]
