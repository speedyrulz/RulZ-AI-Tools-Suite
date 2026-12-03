"""rulzllm.train: a step that runs out of GPU memory is run again from its start with fewer kept layers; with none
left, the last completed step is saved and the run fails with advice. Simulated on the CPU: accumulate() raises
torch.OutOfMemoryError (keep_blocks 2, so the tiny model's two layers can be given up one by one)."""
from __future__ import annotations

import pytest
import torch

from rulzllm import checkpoint as ckptio
from rulzllm import train
from test_train_support import (assert_same_tensors, fake_gpu_calibration, lora_tensors, make_cfg, model_copy,
                                status, trainer_state)


def _cfg(job, model_dir, data, **train_over):
    return make_cfg(job, model_dir, data, memory={"keep_blocks": 2},
                    train={"max_steps": 5, "eval_every": 0, "save_every": 0, **train_over})


def _fail_calls(monkeypatch, fail: set[int] | None = None, from_call: int | None = None, error=None) -> list:
    """Patch train.accumulate: calls (1-based) in `fail`, or every call from `from_call` on, raise out of memory
    (or `error()`) after doing the forward/backward (so gradients exist and must be thrown away). Returns the calls'
    sample ids."""
    real = train.accumulate
    calls: list[list[str]] = []

    def fake(model, info, samples, device):
        calls.append([s.sample_id for s in samples])
        out = real(model, info, samples, device)
        n = len(calls)
        if (fail and n in fail) or (from_call is not None and n >= from_call):
            if error is not None:
                raise error()
            raise torch.OutOfMemoryError("CUDA out of memory. Tried to allocate 2.00 GiB (simulated)")
        return out

    monkeypatch.setattr(train, "accumulate", fake)
    return calls


def test_out_of_memory_once_redoes_the_same_step(tmp_path, tiny_model_dir, re_jsonl, monkeypatch):
    plain = train.run(_cfg(tmp_path / "plain", tiny_model_dir, re_jsonl))
    calls = _fail_calls(monkeypatch, fail={3})
    job = tmp_path / "job"
    res = train.run(_cfg(job, tiny_model_dir, re_jsonl))
    assert res["state"] == "done" and res["step"] == 5 and len(calls) == 6
    assert calls[2] == calls[3]  # step 3 ran again on the same samples
    assert res["kept_blocks"] == 1 and status(job)["kept_blocks"] == 1  # 2 -> 1
    # nothing of the failed attempt was applied: the run is the same as one without the error
    assert res["losses"] == plain["losses"]
    assert_same_tensors(lora_tensors(ckptio.step_dir(job, 5)), lora_tensors(ckptio.step_dir(tmp_path / "plain", 5)))
    assert "running it again with 1 layers" in (job / "train.log").read_text(encoding="utf-8")


def test_out_of_memory_with_nothing_left_saves_and_fails_with_advice(tmp_path, tiny_model_dir, re_jsonl,
                                                                     monkeypatch):
    calls = _fail_calls(monkeypatch, from_call=3)
    job = tmp_path / "job"
    with pytest.raises(train.OutOfMemoryStop, match="lower data.max_tokens") as e:
        train.run(_cfg(job, tiny_model_dir, re_jsonl))
    msg = str(e.value)
    # a lower vram_limit_gb cannot help a step that ran out with nothing left to shrink, so the advice omits it
    assert "step-2" in msg and "resume with more memory.block_swap" in msg and "memory.vram_limit_gb" not in msg
    assert "start a new run with a lower data.max_tokens or model.base_format 4bit" in msg
    assert len(calls) == 5 and calls[2] == calls[3] == calls[4]  # step 3 with 2, 1 and 0 kept layers
    st = status(job)
    assert st["state"] == "failed" and "step 3" in st["error"] and "block_swap" in st["error"]
    assert st["step"] == 2 and st["kept_blocks"] == 0
    assert ckptio.list_steps(job) == [2] and ckptio.read_state(ckptio.step_dir(job, 2))["step"] == 2
    assert not (job / "export").exists()  # a failed run exports nothing


def test_retry_draws_the_same_dropout_as_the_first_attempt(tmp_path, tiny_model_dir, re_jsonl, monkeypatch):
    """With dropout, a redone step must draw the masks the failed attempt drew: the generators go back to where the
    step began. Without that (set_rng_state disabled) the run differs."""
    model = model_copy(tmp_path / "model", tiny_model_dir, attention_dropout=0.2)
    plain = train.run(_cfg(tmp_path / "plain", model, re_jsonl, save_every=1))
    _fail_calls(monkeypatch, fail={3})
    res = train.run(_cfg(tmp_path / "oom", model, re_jsonl))
    assert res["losses"] == plain["losses"]
    assert_same_tensors(lora_tensors(ckptio.step_dir(tmp_path / "oom", 5)),
                        lora_tensors(ckptio.step_dir(tmp_path / "plain", 5)))
    monkeypatch.setattr(ckptio, "set_rng_state", lambda state: None)
    _fail_calls(monkeypatch, fail={3})
    broken = train.run(_cfg(tmp_path / "broken", model, re_jsonl))
    assert broken["losses"][:2] == plain["losses"][:2] and broken["losses"][2:] != plain["losses"][2:]


def test_checkpoint_after_exhausted_shrinking_has_the_last_completed_steps_rng(tmp_path, tiny_model_dir, re_jsonl,
                                                                               monkeypatch):
    model = model_copy(tmp_path / "model", tiny_model_dir, attention_dropout=0.2)
    plain = tmp_path / "plain"
    train.run(_cfg(plain, model, re_jsonl, max_steps=2, save_every=1))  # rng.pt of step 2 as the step left it
    _fail_calls(monkeypatch, from_call=3)
    job = tmp_path / "job"
    with pytest.raises(train.OutOfMemoryStop):
        train.run(_cfg(job, model, re_jsonl))
    a = torch.load(ckptio.step_dir(job, 2) / ckptio.RNG_FILE, weights_only=True)
    b = torch.load(ckptio.step_dir(plain, 2) / ckptio.RNG_FILE, weights_only=True)
    assert torch.equal(a["torch"], b["torch"]) and torch.equal(a["python"]["state"], b["python"]["state"])
    assert torch.equal(a["numpy"]["keys"], b["numpy"]["keys"]) and a["numpy"]["pos"] == b["numpy"]["pos"]


def test_runtime_error_form_of_out_of_memory_is_redone_too(tmp_path, tiny_model_dir, re_jsonl, monkeypatch):
    plain = train.run(_cfg(tmp_path / "plain", tiny_model_dir, re_jsonl))
    calls = _fail_calls(monkeypatch, fail={2}, error=lambda: RuntimeError("CUDA error: out of memory (simulated)"))
    res = train.run(_cfg(tmp_path / "job", tiny_model_dir, re_jsonl))
    assert res["state"] == "done" and calls[1] == calls[2] and res["losses"] == plain["losses"]
    assert res["kept_blocks"] == 1


def test_other_errors_in_a_step_fail_the_run(tmp_path, tiny_model_dir, re_jsonl, monkeypatch):
    calls = _fail_calls(monkeypatch, fail={2}, error=lambda: RuntimeError("CUDA error: an illegal memory access"))
    job = tmp_path / "job"
    with pytest.raises(RuntimeError, match="illegal memory access"):
        train.run(_cfg(job, tiny_model_dir, re_jsonl))
    st = status(job)
    assert len(calls) == 2 and st["state"] == "failed" and "illegal memory access" in st["error"]
    assert st["kept_blocks"] == 2  # nothing was given up for an error that is not out of memory


@pytest.mark.parametrize("save_every", [2, 0], ids=["step-already-saved", "saved-at-the-stop"])
def test_out_of_memory_stop_makes_an_auto_resume_calibrate_again(tmp_path, tiny_model_dir, re_jsonl, monkeypatch,
                                                                 save_every):
    """The checkpoint of an out-of-memory stop says so (oom_stop); its kept count is not trusted on resume: keep_blocks
    auto measures again. When the last completed step was already saved, that checkpoint is marked."""
    calibrations = fake_gpu_calibration(monkeypatch, kept=2)
    job = tmp_path / "job"
    cfg = make_cfg(job, tiny_model_dir, re_jsonl, memory={"keep_blocks": "auto"},
                   train={"max_steps": 4, "eval_every": 0, "save_every": save_every})
    with monkeypatch.context() as m:
        m.setattr(train, "accumulate", _failing_from(3))
        with pytest.raises(train.OutOfMemoryStop):
            train.run(cfg)
    ts = trainer_state(ckptio.step_dir(job, 2))
    assert ts["oom_stop"] is True and calibrations == [0]
    assert ts["kept_blocks"] == (2 if save_every == 2 else 0)  # the count the step ran with, or the shrunk one
    res = train.run(cfg, resume=True)
    assert res["state"] == "done" and calibrations == [0, 2] and res["kept_blocks"] == 2
    assert status(job)["kept_source"] == "calibrated"
    assert "the run stopped out of GPU memory" in (job / "train.log").read_text(encoding="utf-8")
    assert trainer_state(ckptio.step_dir(job, 4))["oom_stop"] is False


def _failing_from(call: int):
    real = train.accumulate
    n = [0]

    def fake(model, info, samples, device):
        n[0] += 1
        out = real(model, info, samples, device)
        if n[0] >= call:
            raise torch.OutOfMemoryError("CUDA out of memory (simulated)")
        return out

    return fake


def test_out_of_memory_in_the_held_out_loss_is_recorded_and_skipped(tmp_path, tiny_model_dir, re_jsonl,
                                                                     monkeypatch):
    import rulzllm.model

    real_hidden = rulzllm.model.hidden_states

    def hidden(model, ids, mask=None):
        if not torch.is_grad_enabled():  # only the held-out pass (no grad)
            raise RuntimeError("CUDA error: out of memory (simulated)")
        return real_hidden(model, ids, mask)

    monkeypatch.setattr(rulzllm.model, "hidden_states", hidden)
    freed = []
    real_free = train.Trainer._free_after_oom
    monkeypatch.setattr(train.Trainer, "_free_after_oom", lambda self: (freed.append(self.step), real_free(self)))
    job = tmp_path / "job"
    res = train.run(make_cfg(job, tiny_model_dir, re_jsonl, train={"max_steps": 3, "eval_every": 3}))
    errors = [[0, "out of memory"], [3, "out of memory"]]
    assert res["state"] == "done" and res["held_out"] == [] and res["held_out_errors"] == errors
    st = status(job)
    assert st["held_out_errors"] == errors and st["held_out"] == [] and freed == [0, 3]
    assert trainer_state(ckptio.step_dir(job, 3))["held_out_errors"] == errors


def test_out_of_memory_inside_the_update_is_not_redone_or_saved(tmp_path, tiny_model_dir, re_jsonl):
    """AdamW's update may stop half way: redoing the step or saving the factors would carry a half update on."""
    def break_optimizer(trainer, step):
        if step == 2:
            def oom(*a, **k):
                raise torch.OutOfMemoryError("CUDA out of memory (simulated, in the optimizer)")
            trainer.optimizer.step = oom

    job = tmp_path / "job"
    with pytest.raises(train.OutOfMemoryStop, match="partly updated"):
        train.run(_cfg(job, tiny_model_dir, re_jsonl, save_every=1), on_step=break_optimizer)
    assert ckptio.list_steps(job) == [1, 2]  # step 3 never saved; its attempt was not repeated
    st = status(job)
    assert st["state"] == "failed" and st["step"] == 2 and st["kept_blocks"] == 2


def test_out_of_memory_in_the_first_step_saves_nothing(tmp_path, tiny_model_dir, re_jsonl, monkeypatch):
    _fail_calls(monkeypatch, from_call=1)
    job = tmp_path / "job"
    with pytest.raises(train.OutOfMemoryStop, match="step 1"):
        train.run(_cfg(job, tiny_model_dir, re_jsonl))
    assert ckptio.list_steps(job, complete_only=False) == [] and status(job)["state"] == "failed"
