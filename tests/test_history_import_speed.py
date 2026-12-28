"""The look for older runs at every start of the WebUI (history.import_jobs) reads each job folder's config with
libyaml, as the other lists do (config.quick_yaml), and makes the records it made. Counted, never timed."""
import json
import sys
from pathlib import Path

import pytest
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from rulztrainer import history  # noqa: E402
from rulztrainer.config import TrainConfig  # noqa: E402


def _folder(out: Path, name: str, text: str | None = None, status: str | None = None) -> Path:
    job = out / name
    job.mkdir(parents=True)
    if text is None:
        text = yaml.safe_dump(TrainConfig(job_name=name, datasets=[{"path": "d"}], trigger_word="tök").to_dict(),
                              sort_keys=False, allow_unicode=True)
    (job / "config.yaml").write_text(text, encoding="utf-8")
    probes = [{"step": 100, "face": 50.0, "face_ema": 50.0, "combined": 45.0, "combined_ema": 45.0, "images": []}]
    (job / "status.json").write_text(status or json.dumps({"step": 100, "total": 100, "done": True, "probes": probes}),
                                     encoding="utf-8")
    return job


@pytest.mark.skipif(not hasattr(yaml, "CSafeLoader"), reason="this PyYAML was built without libyaml")
def test_every_folders_config_is_read_by_libyaml(tmp_path, monkeypatch):
    out, root = tmp_path / "output", tmp_path / "history"
    root.mkdir()
    for n in range(3):
        _folder(out, f"job{n}")
    (out / "sub").mkdir()
    _folder(out / "sub", "tiefer ä")
    calls, real = [], yaml.safe_load
    monkeypatch.setattr(yaml, "safe_load", lambda text: (calls.append(1), real(text))[1])
    assert history.import_jobs(out, root) == 4
    assert history.import_jobs(out, root) == 0  # the next start finds them all in the history
    assert not calls


def test_the_records_and_what_is_skipped_stay_the_same(tmp_path):
    out, root = tmp_path / "output", tmp_path / "history"
    root.mkdir()
    good = _folder(out, "good")
    _folder(out, "with tab", 'job_name: with tab\ntrigger_word: "a\tb"\nlearning_rate: 1e-4\nseed: 0o17\n')
    _folder(out, "refused tab", "job_name: refused\nsteps: 100\t# libyaml alone would take it\n")
    _folder(out, "empty config", "")  # named after its folder
    _folder(out, "a list", "- 1\n- 2\n")
    _folder(out, "broken yaml", "a: [1, 2\nb: }")
    _folder(out, "broken status", status="{")
    (_folder(out, "no config") / "config.yaml").unlink()
    assert history.import_jobs(out, root) == 3
    runs = {r["job"]: r for r in history.list_runs(root)}
    assert set(runs) == {"good", "with tab", "empty config"}
    assert runs["good"]["config_all"] == yaml.safe_load((good / "config.yaml").read_text(encoding="utf-8"))
    assert runs["good"]["config_all"]["trigger_word"] == "tök"
    typed = runs["with tab"]["config_all"]
    assert typed == {"job_name": "with tab", "trigger_word": "a\tb", "learning_rate": "1e-4", "seed": "0o17"}
    assert runs["good"]["probes"]["face"] == [[100, 50.0]] and runs["good"]["state"] == "finished"


def test_no_output_folder(tmp_path):
    (tmp_path / "history").mkdir()
    assert history.import_jobs(tmp_path / "gone", tmp_path / "history") == 0
