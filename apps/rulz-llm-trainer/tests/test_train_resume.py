"""rulzllm.train + rulzllm.checkpoint: STOP and Ctrl+C mid-run, exact resume (bit-identical on the CPU in fp32, plain
LoRA and rsLoRA), refusals that leave the job dir untouched."""
from __future__ import annotations

import json
import signal

import pytest

from rulzllm import checkpoint as ckptio
from rulzllm import train
from test_train_support import (assert_same_tensors, fake_gpu_calibration, lora_tensors, make_cfg, model_copy,
                                status, stop_at, trainer_state)

K = 3  # stop after this step: inside the warmup (4 steps) and inside the first epoch


@pytest.mark.parametrize("rslora", [False, True], ids=["lora", "rslora"])
def test_resume_is_bit_identical(tmp_path, tiny_model_dir, re_jsonl, rslora):
    over = dict(lora={"rslora": rslora}, train={"eval_every": 2, "save_every": 5})
    whole = train.run(make_cfg(tmp_path / "whole", tiny_model_dir, re_jsonl, **over))
    total = whole["total_steps"]
    per_epoch = status(tmp_path / "whole")["steps_per_epoch"]
    assert K < per_epoch < total  # the resumed part crosses an epoch boundary

    job = tmp_path / "split"
    cfg = make_cfg(job, tiny_model_dir, re_jsonl, **over)
    first = train.run(cfg, on_step=stop_at(K))
    assert first["state"] == "stopped" and first["step"] == K
    st = status(job)
    assert st["state"] == "stopped" and st["error"] is None and st["exports"]["peft"] == "export/peft"
    assert ckptio.list_steps(job) == [K] and (job / "STOP").exists()

    second = train.run(cfg, resume=True)
    assert second["state"] == "done" and second["resumed_from"] == K and second["step"] == total
    assert not (job / "STOP").exists()  # the stale STOP was removed, or the resume would have stopped at once
    # every per-step loss, every held-out loss and every LoRA tensor of the final step: bit for bit
    assert second["losses"] == whole["losses"]
    assert second["held_out"] == whole["held_out"]
    assert_same_tensors(lora_tensors(ckptio.step_dir(job, total)), lora_tensors(ckptio.step_dir(tmp_path / "whole",
                                                                                                 total)))
    a, b = trainer_state(ckptio.step_dir(job, total)), trainer_state(ckptio.step_dir(tmp_path / "whole", total))
    assert a["losses"] == b["losses"] and (a["epoch"], a["index"]) == (b["epoch"], b["index"])
    st = status(job)
    assert st["state"] == "done" and st["resumed_from"] == K and len(st["losses"]) == total
    assert [x[0] for x in st["held_out"]] == [x[0] for x in whole["held_out"]]
    log = (job / "train.log").read_text(encoding="utf-8")
    assert "Resumed from step-3" in log and "STOP file: stopping after step 3" in log


def _stopped_run(tmp_path, tiny_model_dir, re_jsonl, **over):
    job = tmp_path / "job"
    cfg = make_cfg(job, tiny_model_dir, re_jsonl, train={"max_steps": 4, "eval_every": 0, **over.pop("train", {})},
                   **over)
    assert train.run(cfg, on_step=stop_at(2))["state"] == "stopped"
    return job, cfg


def _snapshot(job):
    return {p.relative_to(job).as_posix(): p.read_bytes() for p in sorted(job.rglob("*")) if p.is_file()}


def test_resume_refused_when_the_data_changed(tmp_path, tiny_model_dir, re_jsonl):
    job, cfg = _stopped_run(tmp_path, tiny_model_dir, re_jsonl)
    lines = re_jsonl.read_text(encoding="utf-8").splitlines()
    row = json.loads(lines[5])
    row["messages"][-1]["content"] = "The key is BOB-77."
    lines[5] = json.dumps(row)
    re_jsonl.write_text("\n".join(lines) + "\n", encoding="utf-8")
    before = _snapshot(job)
    with pytest.raises(train.ResumeRefused, match="the data changed"):
        train.run(cfg, resume=True)
    assert _snapshot(job) == before  # nothing in the job dir changed (status, config copy, log)


def test_resume_refused_when_the_lr_changed(tmp_path, tiny_model_dir, re_jsonl):
    job, cfg = _stopped_run(tmp_path, tiny_model_dir, re_jsonl)
    before = _snapshot(job)
    changed = make_cfg(job, tiny_model_dir, re_jsonl, train={"max_steps": 4, "eval_every": 0, "lr": 2e-3})
    with pytest.raises(train.ResumeRefused, match=r"train\.lr: 0\.001 -> 0\.002"):
        train.run(changed, resume=True)
    assert _snapshot(job) == before
    # keys that do not change a step (where files go, how often things are saved) do not block a resume
    ok = make_cfg(job, tiny_model_dir, re_jsonl, name="renamed", train={"max_steps": 4, "eval_every": 0,
                                                                       "save_every": 1, "keep_checkpoints": 5})
    assert train.run(ok, resume=True)["state"] == "done"


def test_resume_may_change_block_swap(tmp_path, tiny_model_dir, re_jsonl):
    """memory.block_swap is outside training_hash (the out-of-memory advice relies on it): a resume with more block
    swap is accepted, keep_blocks auto is calibrated again, and the run's numbers are the uninterrupted run's."""
    over = dict(train={"max_steps": 5, "eval_every": 2})
    whole = train.run(make_cfg(tmp_path / "whole", tiny_model_dir, re_jsonl, **over))
    job = tmp_path / "job"
    assert train.run(make_cfg(job, tiny_model_dir, re_jsonl, **over), on_step=stop_at(2))["state"] == "stopped"
    swapped = make_cfg(job, tiny_model_dir, re_jsonl, memory={"block_swap": 1}, **over)
    res = train.run(swapped, resume=True)
    assert res["state"] == "done" and res["losses"] == whole["losses"] and res["held_out"] == whole["held_out"]
    st = status(job)
    assert st["kept_source"] == "calibrated" and st["kept_blocks"] == 0
    assert st["calibration"]["reason"] == "no calibration on the CPU"
    log = (job / "train.log").read_text(encoding="utf-8")
    assert "to be calibrated again (memory.block_swap 0 -> 1)" in log
    assert trainer_state(ckptio.step_dir(job, 5))["config"]["memory"]["block_swap"] == 1


def test_resume_kept_count_recorded_or_configured(tmp_path, tiny_model_dir, re_jsonl, monkeypatch):
    """keep_blocks auto on resume keeps the count auto recorded (no new measurement); a number in the new config
    wins, even when vram_limit_gb changed too."""
    calls = fake_gpu_calibration(monkeypatch, kept=2)
    job = tmp_path / "job"
    base = dict(train={"max_steps": 4, "eval_every": 0})
    auto = make_cfg(job, tiny_model_dir, re_jsonl, memory={"keep_blocks": "auto"}, **base)
    assert train.run(auto, on_step=stop_at(1))["state"] == "stopped" and calls == [0]
    assert train.run(auto, resume=True, on_step=stop_at(2))["state"] == "stopped"
    st = status(job)
    assert calls == [0] and st["kept_blocks"] == 2 and st["kept_source"] == "recorded"
    assert trainer_state(ckptio.step_dir(job, 2))["kept_blocks"] == 2
    one = make_cfg(job, tiny_model_dir, re_jsonl, memory={"keep_blocks": 1, "vram_limit_gb": 14.8}, **base)
    res = train.run(one, resume=True)
    st = status(job)
    assert res["state"] == "done" and res["kept_blocks"] == 1
    assert st["kept_blocks"] == 1 and st["kept_source"] == "config"
    assert st["vram_limit"] == {"limit_gb": 14.8, "applied": False}  # recorded; the CPU has nothing to cap


def test_resume_from_a_number_to_auto_calibrates(tmp_path, tiny_model_dir, re_jsonl, monkeypatch):
    """A count the stopped run was given as a number is not one auto measured: keep_blocks auto measures again."""
    job = tmp_path / "job"
    base = dict(train={"max_steps": 3, "eval_every": 0})
    assert train.run(make_cfg(job, tiny_model_dir, re_jsonl, memory={"keep_blocks": 2}, **base),
                     on_step=stop_at(1))["state"] == "stopped"
    calls = fake_gpu_calibration(monkeypatch, kept=1)
    res = train.run(make_cfg(job, tiny_model_dir, re_jsonl, memory={"keep_blocks": "auto"}, **base), resume=True)
    assert res["state"] == "done" and calls == [1] and res["kept_blocks"] == 1
    assert status(job)["kept_source"] == "calibrated"
    assert "to be calibrated again (memory.keep_blocks 2 -> auto)" in (job / "train.log").read_text(encoding="utf-8")


def test_resume_refused_on_another_device_kind_or_dtype(tmp_path, tiny_model_dir, re_jsonl):
    import torch

    job, cfg = _stopped_run(tmp_path, tiny_model_dir, re_jsonl)
    before = _snapshot(job)
    with pytest.raises(train.ResumeRefused, match="trained on cpu in float32, this run is cpu in bfloat16"):
        train.run(cfg, resume=True, dtype=torch.bfloat16)
    assert _snapshot(job) == before
    ckptio.update_state(ckptio.step_dir(job, 2), device="cuda:0", dtype="bfloat16")  # as a GPU run records it
    with pytest.raises(train.ResumeRefused, match=r"trained on cuda in bfloat16, this run is cpu in float32 \(device "
                                                  r"cuda \(cuda:0\) -> cpu \(cpu\); dtype bfloat16 -> float32\)"):
        train.run(cfg, resume=True)


def test_resume_refused_when_the_loss_head_changed(tmp_path, tiny_model_dir, re_jsonl):
    job, cfg = _stopped_run(tmp_path, tiny_model_dir, re_jsonl)
    before = _snapshot(job)
    liger = make_cfg(job, tiny_model_dir, re_jsonl, memory={"loss": "liger"}, train={"max_steps": 4,
                                                                                      "eval_every": 0})
    with pytest.raises(train.ResumeRefused, match=r'memory\.loss: "chunked" -> "liger"'):
        train.run(liger, resume=True)
    assert _snapshot(job) == before


def test_resume_refused_when_the_model_weights_changed(tmp_path, tiny_model_dir, re_jsonl):
    """A weight shard replaced under the same name between stop and resume: the LoRA was trained on the old weights."""
    from safetensors.torch import load_file, save_file

    model = model_copy(tmp_path / "model", tiny_model_dir)
    job, cfg = _stopped_run(tmp_path, model, re_jsonl)
    base = trainer_state(ckptio.step_dir(job, 2))["base"]
    assert base["kind"] == "local" and base["base_format"] == "bf16" and base["path"] == str(model)
    assert set(base["shards"]) == {"model.safetensors"} and len(base["shards"]["model.safetensors"]["sha256"]) == 64
    tensors = load_file(str(model / "model.safetensors"))
    name = "model.layers.0.mlp.down_proj.weight"
    tensors[name] = tensors[name] * 1.01
    save_file(tensors, str(model / "model.safetensors"), metadata={"format": "pt"})
    before = _snapshot(job)
    with pytest.raises(train.ResumeRefused, match=r"the model weights changed: model\.safetensors \(sha256"):
        train.run(cfg, resume=True)
    assert _snapshot(job) == before


def test_resume_with_dropout_is_bit_identical(tmp_path, tiny_model_dir, re_jsonl):
    """With dropout every step draws from torch's generator: the checkpoint's rng.pt must put it back exactly."""
    model = model_copy(tmp_path / "model", tiny_model_dir, attention_dropout=0.2)
    over = dict(train={"max_steps": 5, "eval_every": 2})
    whole = train.run(make_cfg(tmp_path / "whole", model, re_jsonl, **over))
    plain = train.run(make_cfg(tmp_path / "plain", tiny_model_dir, re_jsonl, **over))
    assert whole["losses"] != plain["losses"]  # the dropout really draws
    job = tmp_path / "split"
    cfg = make_cfg(job, model, re_jsonl, **over)
    assert train.run(cfg, on_step=stop_at(2))["state"] == "stopped"
    res = train.run(cfg, resume=True)
    assert res["losses"] == whole["losses"] and res["held_out"] == whole["held_out"]
    assert_same_tensors(lora_tensors(ckptio.step_dir(job, 5)), lora_tensors(ckptio.step_dir(tmp_path / "whole", 5)))


def _press_ctrl_c(monkeypatch, method: str, times: int = 1):
    """Trainer.<method> gets `times` Ctrl+C (SIGINT to this process) at its start, then runs as usual."""
    real = getattr(train.Trainer, method)
    pressed = []

    def wrapped(self, *a, **k):
        if not pressed:
            pressed.append(True)
            for _ in range(times):
                signal.raise_signal(signal.SIGINT)
        return real(self, *a, **k)

    monkeypatch.setattr(train.Trainer, method, wrapped)
    return pressed


@pytest.mark.parametrize("method,phase", [("prepare_data", "preparing the data"), ("load_model", "loading the model"),
                                          ("calibrate_kept", "calibrating"),
                                          ("evaluate", "measuring the step-0 held-out loss")])
def test_ctrl_c_before_training_stops_cleanly_with_nothing_saved(tmp_path, tiny_model_dir, re_jsonl, monkeypatch,
                                                                  method, phase):
    before = signal.getsignal(signal.SIGINT)
    pressed = _press_ctrl_c(monkeypatch, method)
    job = tmp_path / "job"
    res = train.run(make_cfg(job, tiny_model_dir, re_jsonl, train={"max_steps": 3}))
    assert pressed and res["state"] == "stopped" and res["step"] == 0 and res["checkpoint"] is None
    st = status(job)
    assert st["state"] == "stopped" and st["error"] is None and st["step"] == 0
    assert f"Ctrl+C while {phase}: stopped before training, nothing was saved" == st["stop_reason"]
    assert not (job / "checkpoints").exists() and not (job / "export").exists()
    assert f"stopping once {phase} is done" in (job / "train.log").read_text(encoding="utf-8")
    assert signal.getsignal(signal.SIGINT) is before


def test_ctrl_c_during_the_export_finishes_it_then_stops(tmp_path, tiny_model_dir, re_jsonl, monkeypatch):
    _press_ctrl_c(monkeypatch, "export")
    job = tmp_path / "job"
    res = train.run(make_cfg(job, tiny_model_dir, re_jsonl, train={"max_steps": 2, "eval_every": 0}))
    assert res["state"] == "stopped" and res["step"] == 2 and res["exports"] == {"peft": "export/peft"}
    st = status(job)
    assert st["state"] == "stopped" and st["stop_reason"] == "Ctrl+C during the export (finished first)"
    assert (job / "export" / "peft" / "adapter_model.safetensors").is_file() and ckptio.list_steps(job) == [2]


def test_second_ctrl_c_aborts_at_once(tmp_path, tiny_model_dir, re_jsonl, monkeypatch):
    before = signal.getsignal(signal.SIGINT)
    _press_ctrl_c(monkeypatch, "calibrate_kept", times=2)
    job = tmp_path / "job"
    with pytest.raises(KeyboardInterrupt):
        train.run(make_cfg(job, tiny_model_dir, re_jsonl, train={"max_steps": 3}))
    st = status(job)
    assert st["state"] == "stopped" and "interrupted" in st["error"] and not (job / "checkpoints").exists()
    assert signal.getsignal(signal.SIGINT) is before


def test_resume_needs_a_checkpoint_and_a_fresh_run_refuses_old_ones(tmp_path, tiny_model_dir, re_jsonl):
    cfg = make_cfg(tmp_path / "empty", tiny_model_dir, re_jsonl, train={"max_steps": 2})
    with pytest.raises(train.ResumeRefused, match="no complete checkpoint"):
        train.run(cfg, resume=True)
    assert not (tmp_path / "empty").exists()
    job, cfg = _stopped_run(tmp_path, tiny_model_dir, re_jsonl)
    with pytest.raises(train.TrainError, match="already has checkpoints"):
        train.run(cfg)


def test_stop_mid_run_on_a_save_step(tmp_path, tiny_model_dir, re_jsonl):
    """STOP after a step that was just saved (save_every): one checkpoint, no second write of the same step."""
    job, cfg = _stopped_run(tmp_path, tiny_model_dir, re_jsonl, train={"save_every": 2})
    st = status(job)
    assert st["state"] == "stopped" and st["step"] == 2 and st["checkpoints"] == ["checkpoints/step-2"]
    assert ckptio.is_complete(ckptio.step_dir(job, 2)) and (job / "export" / "peft" / "adapter_config.json").is_file()
    ts = trainer_state(ckptio.step_dir(job, 2))
    assert ts["step"] == 2 and ts["epoch"] == 0 and ts["index"] == 1 and len(ts["losses"]) == 2


def test_rng_state_round_trip(tmp_path):
    """rng.pt restores python's, numpy's and torch's generators exactly (no training step draws from them, so the
    resume tests above cannot show it)."""
    import random

    import numpy as np
    import torch

    random.gauss(0, 1)  # python keeps a second Gaussian cached: the state must carry it
    state = ckptio.rng_state()
    torch.save(state, tmp_path / "rng.pt")

    def draw():
        return random.random(), random.gauss(0, 1), float(np.random.rand()), torch.rand(3).tolist()

    first = draw()
    ckptio.set_rng_state(torch.load(tmp_path / "rng.pt", weights_only=True, map_location="cpu"))
    assert draw() == first


def test_int8_base_stop_and_resume(tmp_path, tiny_model_dir, re_jsonl):
    """The acceptance run's base format: int8 (quantized on the first run, the prepared base reloaded by the next
    ones); a STOP + resume matches an uninterrupted int8 run bit for bit."""
    prep = tmp_path / "prepared"
    over = dict(model={"base_format": "int8", "prepared_dir": str(prep)}, train={"max_steps": 3, "eval_every": 2})
    whole = train.run(make_cfg(tmp_path / "whole", tiny_model_dir, re_jsonl, **over), min_dim=16)
    assert (prep / "manifest.json").is_file()  # the first run quantized and saved the prepared base
    assert status(tmp_path / "whole")["base_format"] == "int8"
    cfg = make_cfg(tmp_path / "split", tiny_model_dir, re_jsonl, **over)
    assert train.run(cfg, min_dim=16, on_step=stop_at(1))["state"] == "stopped"
    res = train.run(cfg, resume=True, min_dim=16)
    assert res["state"] == "done" and res["losses"] == whole["losses"] and res["held_out"] == whole["held_out"]
    assert_same_tensors(lora_tensors(ckptio.step_dir(tmp_path / "split", 3)),
                        lora_tensors(ckptio.step_dir(tmp_path / "whole", 3)))
    assert not (tiny_model_dir / ".rulz_prepared").exists()  # the shared fixture stayed clean


def test_ctrl_c_stops_after_the_step(tmp_path, tiny_model_dir, re_jsonl):
    before = signal.getsignal(signal.SIGINT)

    def press(trainer, step):
        if step == 2:
            signal.raise_signal(signal.SIGINT)  # the handler only notes it: the run goes on to the step's end

    job = tmp_path / "job"
    res = train.run(make_cfg(job, tiny_model_dir, re_jsonl, train={"max_steps": 5, "eval_every": 0}), on_step=press)
    assert res["state"] == "stopped" and res["step"] == 2 and ckptio.list_steps(job) == [2]
    assert status(job)["state"] == "stopped"
    assert signal.getsignal(signal.SIGINT) is before  # the run's handler is gone again
