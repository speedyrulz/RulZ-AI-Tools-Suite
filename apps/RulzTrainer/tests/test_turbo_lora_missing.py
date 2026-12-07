"""A Turbo LoRA file of the user's own that is no longer on disk stops Start (and the wizard's review) before the model
loads, naming the setting and the path; "auto" and "" are never errors, and validate() (which also runs for a config
whose paths are the vast.ai instance's) does not look at the disk."""
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from rulztrainer.config import TrainConfig  # noqa: E402


@pytest.fixture
def data_dir(tmp_path):
    d = tmp_path / "data"
    d.mkdir()
    return d


def test_a_missing_file_is_named_with_its_setting_and_path(tmp_path):
    gone = str(tmp_path / "gone" / "turbo.safetensors")
    assert TrainConfig(turbo_lora=gone).missing_turbo_lora_files() == [f"turbo_lora: {gone}"]


def test_an_existing_file_auto_and_empty_pass(tmp_path):
    there = tmp_path / "turbo.safetensors"
    there.write_bytes(b"x")
    assert TrainConfig(turbo_lora=str(there)).missing_turbo_lora_files() == []
    assert TrainConfig(turbo_lora="auto").missing_turbo_lora_files() == []
    assert TrainConfig(turbo_lora="").missing_turbo_lora_files() == []
    assert TrainConfig(turbo_lora="  ").missing_turbo_lora_files() == []
    assert TrainConfig().missing_turbo_lora_files() == []  # the defaults: auto, auto


def test_the_second_file_counts_only_where_it_is_used(tmp_path):
    """Wan 2.2 A14B's Lightning LoRA is a pair (turbo_lora high noise, turbo_lora_2 low); every other model ignores
    turbo_lora_2, so a stale path there must not stop its Start."""
    gone = str(tmp_path / "low.safetensors")
    assert TrainConfig(turbo_lora_2=gone).missing_turbo_lora_files() == []
    wan = TrainConfig(model_path="Wan-AI/Wan2.2-T2V-A14B-Diffusers", turbo_lora="auto", turbo_lora_2=gone)
    assert wan.arch_name() == "wan22_14b"
    assert wan.missing_turbo_lora_files() == [f"turbo_lora_2: {gone}"]
    both = TrainConfig(model_path="Wan-AI/Wan2.2-T2V-A14B-Diffusers", turbo_lora=str(tmp_path / "high.safetensors"),
                       turbo_lora_2=gone)
    assert [x.split(":")[0] for x in both.missing_turbo_lora_files()] == ["turbo_lora", "turbo_lora_2"]


def test_validate_leaves_the_disk_alone(tmp_path):
    """The job on a vast.ai instance validates the sent config, whose paths are the instance's: no file check there."""
    TrainConfig(turbo_lora="models/sent/0123456789ab/turbo.safetensors").validate()


def test_start_is_refused_before_anything_loads(tmp_path, data_dir):
    import webui

    gone = str(tmp_path / "turbo.safetensors")
    msg = webui._start_training(TrainConfig(dataset_dir=str(data_dir), turbo_lora=gone))
    assert msg.startswith("Not started") and "turbo_lora" in msg and gone in msg  # (returned before a job folder)


def test_the_wizard_review_shows_it_as_an_error(tmp_path, data_dir):
    import webui

    gone = str(tmp_path / "turbo.safetensors")
    cfg = TrainConfig(dataset_dir=str(data_dir), turbo_lora=gone)
    for remote in (False, True):  # a Send uploads the file from this PC: the same check holds
        errors = [t for level, t in webui.review_issues(cfg, None, None, 1, remote=remote) if level == "error"]
        assert any("Turbo LoRA file not found" in t and gone in t and "turbo_lora" in t for t in errors), errors
    ok = TrainConfig(dataset_dir=str(data_dir), turbo_lora="auto")
    assert not any("Turbo LoRA" in t for level, t in webui.review_issues(ok, None, None, 1) if level == "error")
