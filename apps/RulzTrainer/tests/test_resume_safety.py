"""Resume from a training state: safe loading, the model and rank check, and Continue on this PC."""
import json
import logging
import random
from pathlib import Path

import pytest
import torch

from rulztrainer.config import ARCH_DEFAULT_TARGETS, TrainConfig
from rulztrainer.oom_recovery import plan
from rulztrainer.runplan import resume_identity
from rulztrainer.trainer import load_train_state, resume_safe_global_names


class ResumeProbe:
    """A class torch's safe loader will not build. Used only to prove the fallback and the pulled-state refusal."""

    def __init__(self, n=0):
        self.n = n


def _write_state(folder, payload):
    folder.mkdir(parents=True)
    torch.save(payload, folder / "train_state.pt")
    return folder


def _save_shape(step=3):
    """A small dict in the shape save_state writes: tensors, optimizer state, RNG states, plain tuples."""
    gen = torch.Generator(device="cpu").manual_seed(step)
    rng = random.Random(step)
    weight = torch.nn.Parameter(torch.zeros(2, 2))
    opt = torch.optim.AdamW([weight], lr=1e-4)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: 1.0)
    weight.sum().backward()
    opt.step()
    sched.step()
    return {
        "step": step, "res_stage": 0, "optimizer": opt.state_dict(), "scheduler": sched.state_dict(),
        "torch_gen": gen.get_state(), "py_rng": rng.getstate(), "torch_rng": torch.get_rng_state(),
        "ts_strata": {"n": 1, "deck": [0, 1]}, "cuda_rng": None,
        "config": {"lora_rank": 8, "model_arch": "krea2"}, "effective_optimizer": "adamw",
        "ema": {"shadow": {"a": torch.zeros(2)}}, "dp_counts": [1, 1],
        "controller": {"step": 1, "part_best": {"face": (1, 0.5)}},
        "id_aligner": None, "id_align_opt": None, "align_layer": None,
        "id_loss": {"rng": rng.getstate(), "n_eligible": 2},
        "clock": {"start": 0, "rows": [[1, 0.2]]},
    }


def test_a_real_state_shape_loads_with_weights_only(tmp_path):
    folder = _write_state(tmp_path / "state_000003", _save_shape())
    loaded = load_train_state(folder)
    assert loaded["step"] == 3
    assert torch.equal(loaded["ema"]["shadow"]["a"], torch.zeros(2))
    assert loaded["controller"]["part_best"]["face"] == (1, 0.5)
    assert loaded["optimizer"]["param_groups"][0]["lr"] == pytest.approx(1e-4)


def test_numpy_scalar_is_allowlisted_and_a_safe_pulled_state_loads(tmp_path):
    numpy = pytest.importorskip("numpy")
    names = resume_safe_global_names()
    assert any(name.endswith("multiarray.scalar") for name in names)
    assert any("Float64DType" in name for name in names)
    folder = _write_state(tmp_path / "state_000004", {"step": 4, "score": numpy.float64(1.5), "config": {}})
    (folder / "pulled.json").write_text(json.dumps({"v": 1, "instance": 9, "run": "k", "job": "j", "step": 4}),
                                        encoding="utf-8")
    loaded = load_train_state(folder)
    assert float(loaded["score"]) == pytest.approx(1.5)


def test_a_pulled_state_with_a_custom_class_is_refused(tmp_path, monkeypatch):
    monkeypatch.setenv("RULZ_ALLOW_UNSAFE_STATE", "1")
    folder = _write_state(tmp_path / "state_000001", {"step": 1, "probe": ResumeProbe(7)})
    (folder / "pulled.json").write_text(json.dumps({"v": 1, "instance": 42, "run": "k", "job": "j", "step": 1}),
                                        encoding="utf-8")
    with pytest.raises(ValueError, match="vast.ai instance 42") as error:
        load_train_state(folder)
    assert str(error.value) == ("This training state came from vast.ai instance 42 and could not be read safely; "
                                "it was not loaded.")


def test_a_local_custom_class_falls_back(tmp_path, caplog, monkeypatch):
    monkeypatch.setenv("RULZ_ALLOW_UNSAFE_STATE", "1")
    folder = _write_state(tmp_path / "state_000002", {"step": 2, "probe": ResumeProbe(7)})
    with caplog.at_level(logging.WARNING, logger="rulztrainer"):
        loaded = load_train_state(folder)
    assert loaded["probe"].n == 7
    assert any("weights_only=True" in record.message and "RULZ_ALLOW_UNSAFE_STATE=1" in record.message
               for record in caplog.records)


def test_a_local_custom_class_requires_opt_in(tmp_path, monkeypatch):
    monkeypatch.delenv("RULZ_ALLOW_UNSAFE_STATE", raising=False)
    folder = _write_state(tmp_path / "state_000002", {"probe": ResumeProbe(7)})
    with pytest.raises(ValueError, match="could not be read safely.*RULZ_ALLOW_UNSAFE_STATE=1"):
        load_train_state(folder)


def test_a_missing_pulled_state_is_not_the_safe_refusal(tmp_path):
    folder = tmp_path / "state_000008"
    folder.mkdir()
    (folder / "pulled.json").write_text(json.dumps({"instance": 3}), encoding="utf-8")
    with pytest.raises(FileNotFoundError):
        load_train_state(folder)


def _pair(**changes):
    base = dict(model_arch="krea2", lora_rank=64, network_type="lora", transformer_quant="int8")
    saved = TrainConfig(**base)
    current = TrainConfig(**{**base, **changes})
    return saved.to_dict(), current


@pytest.mark.parametrize("detected,force,refused", [("krea2", False, True), ("qwen_image21", False, False),
                                                     ("krea2", True, False)])
def test_detected_auto_arch_resume_check(monkeypatch, tmp_path, detected, force, refused):
    from rulztrainer import trainer, archs
    saved = TrainConfig(model_arch="qwen_image21", model_path="D:/m/renamed").to_dict()
    monkeypatch.setattr(trainer, "load_train_state", lambda path: {"config": saved})
    subject = trainer.Trainer.__new__(trainer.Trainer)
    notices = []
    subject.status = type("Status", (), {"update": lambda self, **kw: notices.append(kw)})()
    cfg = TrainConfig(model_arch="auto", model_path="D:/m/renamed", resume_state="state_000001", resume_force=force)
    subject._preflight_resume(cfg)
    monkeypatch.setattr(trainer, "detect_arch", lambda c, d: archs.arch_by_name(detected))
    arch = trainer.detect_arch(cfg, tmp_path)
    cfg.model_arch, cfg.lora_targets = arch.name, list(arch.default_targets)
    if refused:
        with pytest.raises(ValueError, match="qwen_image21.*krea2"):
            subject._check_resolved_resume(cfg)
    else:
        subject._check_resolved_resume(cfg)
        if force:
            assert any("krea2" in n.get("resume_notice", "") for n in notices)


def test_rank_or_arch_differences_refuse():
    refusals, warnings = resume_identity(*_pair(lora_rank=32))
    assert any("rank 64" in line and "rank 32" in line for line in refusals)
    assert not warnings or all("rank" not in line for line in warnings)
    refusals, _ = resume_identity(*_pair(model_arch="moss_image"))
    assert any("krea2" in line and "moss_image" in line for line in refusals)


def test_saved_unc_transformer_path_is_never_statted(monkeypatch):
    saved, current = _pair(model_path="C:/current/a.safetensors")
    saved["model_path"] = r"\\attacker\share\a.safetensors"
    original_stat, original_is_file = Path.stat, Path.is_file
    def check(path):
        assert "attacker" not in str(path)
    def stat(path, *args, **kwargs):
        check(path)
        return original_stat(path, *args, **kwargs)
    def is_file(path):
        check(path)
        return original_is_file(path)
    monkeypatch.setattr(Path, "stat", stat)
    monkeypatch.setattr(Path, "is_file", is_file)
    resume_identity(saved, current)


def test_missing_settings_pulled_refuses_local_warns_and_force_warns(monkeypatch, tmp_path):
    from rulztrainer import trainer
    monkeypatch.setattr(trainer, "load_train_state", lambda path: {})
    subject = trainer.Trainer.__new__(trainer.Trainer)
    notices = []
    subject.status = type("Status", (), {"update": lambda self, **kw: notices.append(kw)})()
    folder = tmp_path / "state_000001"
    folder.mkdir()
    cfg = TrainConfig(resume_state=str(folder))
    subject._preflight_resume(cfg)
    assert notices
    (folder / "pulled.json").write_text("{}", encoding="utf-8")
    with pytest.raises(ValueError, match="no saved settings"):
        subject._preflight_resume(cfg)
    cfg.resume_force = True
    subject._preflight_resume(cfg)
    assert "cannot be checked" in notices[-1]["resume_notice"]


def test_auto_arch_unnamed_model_passes_early_preflight_but_explicit_mismatch_refuses(monkeypatch):
    from rulztrainer import trainer

    saved = TrainConfig(model_arch="qwen_image21", model_path="D:/m/renamed").to_dict()
    monkeypatch.setattr(trainer, "load_train_state", lambda path: {"config": saved})
    subject = trainer.Trainer.__new__(trainer.Trainer)
    subject.status = type("Status", (), {"update": lambda self, **kwargs: None})()
    cfg = TrainConfig(model_arch="auto", model_path="D:/m/renamed", resume_state="state_000001")
    subject._preflight_resume(cfg)
    cfg.model_arch = "moss_image"
    with pytest.raises(ValueError, match="This training state does not match this run"):
        subject._preflight_resume(cfg)
    cfg.model_arch = "auto"
    cfg.lora_rank += 1
    with pytest.raises(ValueError, match="rank"):
        subject._preflight_resume(cfg)


def test_quantization_or_path_difference_warns(tmp_path):
    refusals, warnings = resume_identity(*_pair(transformer_quant="nvfp4"))
    assert refusals == []
    assert any("int8" in line and "nvfp4" in line for line in warnings)
    one = tmp_path / "a" / "dit.safetensors"
    two = tmp_path / "b" / "dit.safetensors"
    one.parent.mkdir()
    two.parent.mkdir()
    one.write_bytes(b"aa")
    two.write_bytes(b"bbb")
    saved = TrainConfig(model_arch="krea2", model_source="files", transformer_file=str(one)).to_dict()
    current = TrainConfig(model_arch="krea2", model_source="files", transformer_file=str(two))
    refusals, warnings = resume_identity(saved, current)
    assert refusals == []
    text = " ".join(warnings)
    assert "path" in text
    # a path from the state is never looked up on this PC (4.21.0), so its size is unknown and not compared
    assert "bytes" not in text
    saved["transformer_file_size"] = 2
    _, warnings = resume_identity(saved, current)
    assert any("2 bytes" in line and "3 bytes" in line for line in warnings)
    # a dataset path is not the transformer, so it neither refuses nor warns
    left = TrainConfig(model_arch="krea2", dataset_dir="D:/one").to_dict()
    right = TrainConfig(model_arch="krea2", dataset_dir="D:/two")
    assert resume_identity(left, right) == ([], [])


def test_resume_force_turns_refusals_into_warnings():
    saved, current = _pair(lora_rank=32)
    refusals, warnings = resume_identity(saved, current, force=True)
    assert refusals == []
    assert any("rank 64" in line and "rank 32" in line for line in warnings)
    current.resume_force = True
    refusals, warnings = resume_identity(saved, current)
    assert refusals == []
    assert any("rank 64" in line for line in warnings)


def test_target_order_and_family_defaults_do_not_refuse():
    groups = ["q", "k", "v", "o"]
    saved = TrainConfig(model_arch="krea2", lora_targets=groups).to_dict()
    same = TrainConfig(model_arch="krea2", lora_targets=list(reversed(groups)))
    assert resume_identity(saved, same)[0] == []
    defaults = TrainConfig(model_arch="krea2", lora_targets=[])
    explicit = TrainConfig(model_arch="krea2", lora_targets=list(ARCH_DEFAULT_TARGETS["krea2"]))
    assert resume_identity(defaults.to_dict(), explicit)[0] == []
    other = TrainConfig(model_arch="krea2", lora_targets=["q"])
    assert resume_identity(defaults.to_dict(), other)[0]


def test_oom_recovery_changes_do_not_refuse():
    cfg = TrainConfig(model_arch="krea2", lora_rank=16, gradient_checkpointing=False, save_state=True, save_every=10)
    decided = plan(cfg.to_dict(), {"step": 0}, "oom", [], 16)
    assert decided.get("config"), decided
    assert decided["config"]["gradient_checkpointing"] is True
    refusals, _warnings = resume_identity(cfg.to_dict(), decided["config"])
    assert refusals == []
    nudged = dict(cfg.to_dict(), gradient_checkpointing=True, checkpoint_keep_blocks=0, block_swap=4,
                  resume_state="state_000010")
    assert resume_identity(cfg.to_dict(), nudged)[0] == []


def test_continue_on_this_pc_uses_the_sent_config_and_the_newest_state():
    pytest.importorskip("nicegui")
    import webui

    record = {
        "job": "portrait",
        "config": {"job_name": "portrait", "model_path": "remote/model", "lora_rank": 32},
        "states_pulled": [
            {"path": "C:/old/state_000010", "step": 10, "at": 1},
            {"path": "C:/new/state_000020", "step": 20, "at": 2},
        ],
    }
    send = {"job": "portrait", "config_in": {"job_name": "other", "model_path": "D:/models/local.safetensors",
                                            "dataset_dir": "D:/data"}}
    built = webui.continue_pc_config(record, send)
    assert built["model_path"] == "D:/models/local.safetensors"
    assert built["dataset_dir"] == "D:/data"
    assert built["resume_state"] == "C:/new/state_000020"
    assert built["job_name"] == "portrait"
    bare = webui.continue_pc_config(record, None)
    assert bare["model_path"] == "remote/model"
    assert bare["job_name"] == "portrait"
    assert bare["resume_state"] == "C:/new/state_000020"
    assert webui.continue_pc_config(record, {"job": "portrait"})["model_path"] == "remote/model"


def test_continue_on_this_pc_missing_or_incomplete_state_leaves_form_untouched(tmp_path, monkeypatch):
    pytest.importorskip("nicegui")
    import webui

    folder = tmp_path / "state_000020"
    record = {"states_pulled": [{"path": str(folder)}]}
    notices = []
    monkeypatch.setattr(webui.ui, "notify", lambda message, **kwargs: notices.append(message))
    for incomplete in (False, True):
        if incomplete:
            folder.mkdir()
            (folder / "train_state.pt").write_bytes(b"state")
        assert not webui._pulled_state_complete(record)
        webui.continue_on_this_pc(record, object(), lambda _: pytest.fail("navigated"))
        assert notices[-1] == f"The downloaded training state is gone or incomplete: {folder}"
