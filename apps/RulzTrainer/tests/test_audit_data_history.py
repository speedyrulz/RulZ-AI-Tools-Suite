"""Audit of the data area: an old race record is never given the probes of another run of the same job name."""
import json

import pytest

from rulztrainer import history


def _status(top):
    probes = [{"step": 50, "face_norm_ema": top, "body_norm_ema": top, "combined_ema": top,
               "images": [f"out/probes/{n}_step000050_face_0.png"]} for n in ("a", "b")]
    return {"race": {"names": ["a", "b"]}, "probes": probes}


def _record(run_id, top, started):
    series = history.probe_series(_status(top)["probes"], ["a", "b"])
    series.pop("racers")  # (as saved before each configuration's probes were kept apart)
    return {"id": run_id, "job": "race", "started": started, "identity": {}, "config": {"race": True},
            "probes": series}


@pytest.mark.parametrize("complete", [True, False])
def test_an_old_race_record_keeps_its_own_probes_when_the_folder_holds_a_later_run(tmp_path, complete):
    root, job = tmp_path / "history", tmp_path / "output" / "race"
    job.mkdir(parents=True)
    (job / "status.json").write_text(json.dumps(_status(80.0)), encoding="utf-8")
    (job / "config.yaml").write_text("job_name: race\nrace: true\n", encoding="utf-8")
    history._write(root / "old.json", _record("old", 20.0, 1))
    new = _record("new", 80.0, 2)
    if complete:  # (saved by this version: nothing is missing in it)
        new.update(probes=history.probe_series(_status(80.0)["probes"], ["a", "b"]), probe_images=[], probe_raw={},
                   sweeps=[], maps=True, config_all={"job_name": "race"})
    history._write(root / "new.json", new)
    history.import_jobs(tmp_path / "output", root)
    runs = {r["id"]: r for r in history.list_runs(root)}
    assert runs["old"]["probes"]["combined"] == [[50, 20.0], [50, 20.0]]  # its own scores
    assert "racers" not in runs["old"]["probes"]
    assert list(runs["new"]["probes"]["racers"]) == ["a", "b"]  # the run the folder holds
