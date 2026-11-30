"""Previous Runs keeps a run's full config (config_all), and full_config() reads it back: from the record, else from the
job folder's config.yaml, else from the subset the record kept (with the settings it lacks named)."""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from rulztrainer import history  # noqa: E402
from rulztrainer.config import TrainConfig  # noqa: E402

SCORES = [{"step": 300, "face_norm": 10.0, "body_norm": 0.0, "combined_norm": 5.0, "percent": 20.0}]
PROBES = [{"step": 0, "face_norm_ema": 0.0, "body_norm_ema": 0.0, "combined_ema": 0.0},
          {"step": 25, "face_norm_ema": 12.34, "body_norm_ema": 5.0, "combined_ema": 9.0}]
STATUS = {"step": 600, "total": 2000, "face_scores": SCORES, "probes": PROBES}


def test_a_saved_run_keeps_the_full_config_and_the_seed(tmp_path):
    cfg = TrainConfig(job_name="again", lora_rank=32, steps=2000, seed=7, learning_rate=3e-4)
    history.save_run(cfg, "again-1", 1.0, STATUS, root=tmp_path)
    (run,) = history.list_runs(tmp_path)
    assert run["config"]["seed"] == 7 and "seed" in history.CONFIG_KEYS
    assert run["config_all"]["seed"] == 7 and run["config_all"]["learning_rate"] == 3e-4
    assert set(run["config_all"]) == set(cfg.to_dict())
    assert TrainConfig.from_dict(run["config_all"]).seed == 7
    again = history.save_run(cfg, "again-1", 1.0, STATUS, "finished", root=tmp_path)  # a later save keeps it
    assert json.loads(again.read_text(encoding="utf-8"))["config_all"]["seed"] == 7


def test_full_config_prefers_the_record(tmp_path):
    rec = {"config": {"seed": 1}, "config_all": {"seed": 5, "steps": 10}}
    (tmp_path / "config.yaml").write_text("seed: 9\n", encoding="utf-8")
    assert history.full_config(rec, tmp_path, ["seed", "steps", "x"]) == ({"seed": 5, "steps": 10}, [])


def test_full_config_falls_back_to_the_job_folder_then_to_the_subset(tmp_path):
    rec = {"config": {"seed": 1, "steps": 10}}
    (tmp_path / "config.yaml").write_text("seed: 9\nsteps: 20\nrank: 4\n", encoding="utf-8")
    assert history.full_config(rec, tmp_path) == ({"seed": 9, "steps": 20, "rank": 4}, [])
    empty = tmp_path / "none"
    empty.mkdir()
    assert history.full_config(rec, empty, ["seed", "steps", "rank", "alpha"]) == (
        {"seed": 1, "steps": 10}, ["alpha", "rank"])
    assert history.full_config(rec, None, ["seed", "rank"]) == ({"seed": 1, "steps": 10}, ["rank"])
    assert history.full_config({}, None) == ({}, [])


def _job(output: Path, name: str, **status):
    job = output / "group" / name
    job.mkdir(parents=True)
    (job / "config.yaml").write_text(f"job_name: {name}\noutput_dir: {output / 'group'}\nsteps: 2000\nseed: 11\n"
                                     "network_type: lokr\n", encoding="utf-8")
    (job / "status.json").write_text(json.dumps({"step": 2000, "total": 2000, "done": True, **status}),
                                     encoding="utf-8")
    return job


def test_import_jobs_backfills_config_all_for_an_older_record(tmp_path):
    out, root = tmp_path / "output", tmp_path / "output" / "_history"
    _job(out, "old", face_scores=SCORES, probes=PROBES)
    assert history.import_jobs(out, root) == 1
    (run,) = history.list_runs(root)
    assert run["config_all"]["seed"] == 11 and run["config_all"]["network_type"] == "lokr"
    path = root / f"{run['id']}.json"
    run.pop("config_all")
    path.write_text(json.dumps(run), encoding="utf-8")  # as saved by an older version
    assert history.import_jobs(out, root) == 1
    (run,) = history.list_runs(root)
    assert run["config_all"]["seed"] == 11
    assert history.import_jobs(out, root) == 0


def test_import_jobs_does_not_backfill_from_a_folder_that_holds_another_run(tmp_path):
    out, root = tmp_path / "output", tmp_path / "output" / "_history"
    _job(out, "reused", face_scores=SCORES, probes=PROBES)
    history.import_jobs(out, root)
    (run,) = history.list_runs(root)
    run.pop("config_all")
    (root / f"{run['id']}.json").write_text(json.dumps(run), encoding="utf-8")
    other = [{"step": 0, "face_norm_ema": 1.0, "body_norm_ema": 1.0, "combined_ema": 1.0}]
    (out / "group" / "reused" / "status.json").write_text(
        json.dumps({"step": 5, "face_scores": SCORES, "probes": other}), encoding="utf-8")  # another run's scores
    history.import_jobs(out, root)
    assert "config_all" not in history.list_runs(root)[0]


def test_the_vast_import_stamp_is_4_and_the_run_keeps_its_config(tmp_path):
    assert history.VAST_IMPORT_VERSION == 4
    rec = {"key": "1-job-x", "instance": 1, "job": "job", "gpu": "RTX 5090", "state": "done", "first_seen": 1.0,
           "started": 2.0, "ended": 3.0, "modified": 3, "step": 5, "total": 5, "folder": "", "downloaded": [],
           "config": {"job_name": "job", "steps": 500, "seed": 3},
           "probes": [{"step": 0, "face": 40.0, "body": 30.0, "combined": 35.0, "combined_ema": 35.0}]}
    fleet = tmp_path / "fleet"
    fleet.mkdir()
    (fleet / "1-job-x.json").write_text(json.dumps(rec), encoding="utf-8")
    root = tmp_path / "hist"
    assert history.import_fleet_runs(fleet, root) == 1
    (run,) = history.list_runs(root)
    assert run["source"]["stamp"][0] == 4
    assert run["config_all"] == {"job_name": "job", "steps": 500, "seed": 3}
    assert history.import_fleet_runs(fleet, root) == 0
