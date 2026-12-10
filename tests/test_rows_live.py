"""The row editors (race rows, Merge LoRAs rows) on the real classic page against the settings draft (stage 2c).

tests/golden/rows_sequences.py runs, in a process of its own, the same sequences on the real page (NiceGUI's user
simulation: rows added, typed, removed, the model picked) and in a settings draft (the same rows PATCHed, the model
picked), and records both sides' value and the race rows' checks after every step (its docstring lists the
sequences). About half a minute on CPU."""
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "tests" / "golden" / "rows_sequences.py"
A14B_NOTE = "Not available for Wan 2.2 T2V-A14B"


@pytest.fixture(scope="module")
def recorded(tmp_path_factory):
    out = tmp_path_factory.mktemp("rows") / "rows.json"
    env = {**os.environ, "CUDA_VISIBLE_DEVICES": "-1", "PYTHONUTF8": "1"}
    done = subprocess.run([sys.executable, str(SCRIPT), str(out)], cwd=str(ROOT), env=env, timeout=900,
                          capture_output=True, text=True, encoding="utf-8", errors="replace")
    assert done.returncode == 0, done.stderr[-4000:]
    return json.loads(out.read_text(encoding="utf-8"))


def steps(recorded, name: str) -> dict:
    return {s["step"]: s for s in recorded["sequences"][name]}


def test_the_page_and_the_draft_hold_the_same_rows_and_checks_at_every_step(recorded):
    assert recorded["failures"] == [] and recorded["errors"] == []
    assert set(recorded["sequences"]) == {"race rows", "merge rows on A14B", "race rows to A14B",
                                          "unreadable race rows to A14B"}
    bad = "\n  ".join(json.dumps(d)[:300] for d in recorded["differences"])
    assert not recorded["differences"], f"the page and the draft differ:\n  {bad}"
    for name, seq in recorded["sequences"].items():
        assert all(s["draft"]["status"] == 200 for s in seq), name


def test_the_race_rows_sequence_reads_as_a_person_typed_it(recorded):
    s = steps(recorded, "race rows")
    assert s["remove the first"]["page"]["value"] == [{"name": "c2", "steps": 500}]
    assert s["type a shared setting in the second"]["page"]["checks"] == [
        "Changes learning_rate", "A race shares these, so a configuration cannot change them: steps"]


def test_a_merge_rows_expert_goes_to_both_for_good_when_the_model_leaves_a14b(recorded):
    s = steps(recorded, "merge rows on A14B")
    assert s["a row with the expert high"]["page"]["value"][0]["expert"] == "high"
    assert s["another model"]["page"]["value"][0]["expert"] == "both"
    assert s["A14B again"]["page"]["value"][0]["expert"] == "both"


@pytest.mark.parametrize("name", ["race rows to A14B", "unreadable race rows to A14B"])
def test_the_switch_to_a14b_wipes_the_race_rows_readable_or_not(recorded, name):
    """Readable rows and rows whose text cannot be read alike: the page says so in its reset notice and holds [];
    the draft holds [] with A14B's note; the next change (a Merge LoRAs row) goes through on both."""
    s = steps(recorded, name)
    assert s["rows loaded"]["page"]["readable"] == (name == "race rows to A14B")
    on = s["A14B picked"]
    assert on["page"]["value"] == [] and on["page"]["readable"] and on["page"]["checks"] == []
    assert any("Race configurations reset: not available for Wan 2.2 T2V-A14B" in n for n in on["page"]["notices"])
    assert on["draft"]["value"] == [] and on["draft"]["note"].startswith(A14B_NOTE)
    after = s["a Merge LoRAs row"]
    assert after["page"]["value"] == [] and after["draft"]["value"] == [] and after["draft"]["status"] == 200
