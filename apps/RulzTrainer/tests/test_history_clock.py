"""Clock persistence across history and the instance-side Fleet payloads."""
import json
import sys
from pathlib import Path
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts" / "vast"))

from rulztrainer import history  # noqa: E402
import rulz_agent as agent  # noqa: E402


CLOCK = {"v": 1, "rows": [[0, 0.0, 0.0], [1, 0.5, 0.6]], "every": 1,
         "partial": False, "shared": False}
FIELDS = {"clock": CLOCK, "clock_racers": {"a": CLOCK}, "clock_of": "a"}


def record(status):
    return history.build_record({"job_name": "job"}, "", "run", 1, status, "finished", folder=None)


def test_build_record_clocks_and_old_record(tmp_path):
    rec = record(FIELDS)
    assert {k: rec[k] for k in FIELDS} == FIELDS
    old = record({})
    assert not any(k in old for k in FIELDS)
    (tmp_path / "run.json").write_text(json.dumps(old), encoding="utf-8")
    assert history.list_runs(tmp_path)[0]["id"] == "run"


def test_malformed_clocks_are_dropped():
    rec = record({"clock": {"rows": [[1]]}, "clock_racers": {"a": {"rows": "bad"}}, "clock_of": 1})
    assert not any(k in rec for k in FIELDS)


def test_fleet_import_downloaded_clock_and_fallback(tmp_path):
    folder = tmp_path / "download"
    folder.mkdir()
    (folder / "status.json").write_text(json.dumps(FIELDS), encoding="utf-8")
    fleet = tmp_path / "fleet"
    fleet.mkdir()
    fr = {"key": "run", "job": "job", "folder": str(folder), "probes": [{"step": 1, "combined_ema": 5}]}
    (fleet / "run.json").write_text(json.dumps(fr), encoding="utf-8")
    root = tmp_path / "history"
    assert history.import_fleet_runs(fleet, root) == 1
    rec = history.list_runs(root)[0]
    assert {k: rec[k] for k in FIELDS} == FIELDS
    assert rec["source"]["stamp"][0] == 4


def test_loss_numbering_and_thin_compatibility():
    losses = list(range(2000))
    points = agent.loss_points({"step": 5000, "losses": losses})
    assert points[-1] == [5000, 1999.0]
    assert points[0][0] > 3000
    race = agent.loss_points({"step": 9000, "race": {}, "race_step": 4000, "losses": losses})
    assert race[-1] == [4000, 1999.0]
    assert agent.thin([1, 2, 3], 2) == [[2, 2.0], [3, 3.0]]


def test_snapshot_and_record_clock_payloads(tmp_path, monkeypatch, capsys):
    job = tmp_path / "job"
    job.mkdir()
    status = {**FIELDS, "step": 5000, "losses": list(range(2000))}
    (job / "status.json").write_text(json.dumps(status), encoding="utf-8")
    monkeypatch.setattr(agent, "machine_status", lambda: {"now": 0})
    monkeypatch.setattr(agent, "running_dir", lambda: None)
    monkeypatch.setattr(agent, "job_dirs", lambda: [])
    monkeypatch.setattr(agent, "current_job_dir", lambda: job)
    monkeypatch.setattr(agent, "tests_running_count", lambda: 0)
    monkeypatch.setattr(agent, "watchdog_block", lambda now: {})
    monkeypatch.setattr(agent, "autostop_block", lambda: {})
    monkeypatch.setattr(agent, "job_dir", lambda name: job)
    agent.cmd_snapshot(SimpleNamespace(jobs=10))
    series = json.loads(capsys.readouterr().out)["series"]
    assert {k: series[k] for k in FIELDS} == FIELDS
    assert series["losses"][-1][0] == 5000
    agent.cmd_record(SimpleNamespace(name="job"))
    result = json.loads(capsys.readouterr().out)
    assert {k: result[k] for k in FIELDS} == FIELDS
    assert result["losses"][-1][0] == 5000
    assert agent.clock_fields({"clock": {"rows": None}, "clock_racers": {"a": {}}, "clock_of": 1}) == {}
