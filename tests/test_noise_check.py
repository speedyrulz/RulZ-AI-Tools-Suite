"""The probe noise check (phase 3, release 3a, plan A9): POST /draft/start {"noise_check": true} runs the noise check
of the listed LoRA files as a one-off Start: the config has noise_run on, the draft never keeps it on (no PATCH, the
rev stays). Refused where the classic page hides it (Wan 2.2 A14B) and while no LoRA file is listed. The run itself
is a stub here (no trainer, no GPU)."""
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tests"))

from test_app_train_routes import Train  # noqa: E402

WAN14 = "Wan 2.2 T2V-A14B"


@pytest.fixture
def train(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("RULZ_TRAINER_HOME", str(tmp_path / "home"))
    t = Train(tmp_path)
    t.started = []

    def start(cfg):
        t.started.append(cfg)
        return {"ok": True, "message": f"Started {cfg.job_name}", "job_dir": None}

    t.ui.hooks.blocking = lambda cfg: {"start": [], "queue": [], "warnings": []}
    t.ui.hooks.start_run = start
    return t


def lora_files(tmp_path) -> str:
    files = [tmp_path / "a.safetensors", tmp_path / "b.safetensors"]
    for f in files:
        f.write_bytes(b"x")
    return "\n".join(str(f) for f in files)


def test_the_noise_check_is_a_one_off_start(train, tmp_path):
    train.change({"noise_files": lora_files(tmp_path), "job_name": "noise_job"})
    before = train.get()
    assert before["values"]["noise_run"] is False
    r = train.post("/draft/start", noise_check=True)
    assert r.status_code == 200, r.text
    assert r.json()["started"] is True
    cfg = train.started[-1]
    assert len(cfg.noise_files) == 2 and cfg.steps == 0  # (to_config: noise_run on gives the files and no training)
    after = train.get()
    assert after["values"] == before["values"] and after["rev"] == before["rev"]
    assert after["values"]["noise_run"] is False
    assert not after["fields"]["noise_run"]["yours"]


def test_noise_check_false_is_the_normal_start(train, tmp_path):
    train.change({"noise_files": lora_files(tmp_path), "job_name": "plain_job",
                  "datasets": [{"path": str(tmp_path)}]})
    r = train.post("/draft/start", noise_check=False)
    assert r.status_code == 200, r.text
    assert train.started[-1].noise_files == [] and train.started[-1].steps > 0


def test_a_noise_check_that_is_not_a_bool_is_400(train):
    r = train.post("/draft/start", noise_check="yes")
    assert r.status_code == 400 and r.json()["error"] == "bad_request"
    assert train.started == []


def test_no_lora_file_listed_is_refused(train):
    rev = train.ui.draft().rev
    r = train.post("/draft/start", noise_check=True)
    assert r.status_code == 409 and r.json()["error"] == "refused"
    assert "LoRA file" in r.json()["message"]
    assert train.started == [] and train.ui.draft().rev == rev


def test_wan_22_a14b_hides_and_refuses_the_noise_check(train, tmp_path):
    train.change({"model_preset": WAN14})
    body = train.get()
    assert not body["fields"]["noise_run"]["visible"] and not body["fields"]["noise_files"]["visible"]
    d = train.ui.draft()
    d.control("noise_files").value = lora_files(tmp_path)  # (as a hidden box can still hold text)
    r = train.post("/draft/start", noise_check=True)
    assert r.status_code == 409 and r.json()["error"] == "refused"
    assert "Wan 2.2 A14B" in r.json()["message"] and train.started == []


def test_a_stale_rev_is_409_rev(train, tmp_path):
    train.change({"noise_files": lora_files(tmp_path)})
    r = train.post("/draft/start", noise_check=True, stale=True)
    assert r.status_code == 409 and r.json()["error"] == "rev" and train.started == []
