"""rulzllm.train: a step that runs out of GPU memory is run again from its start with fewer kept layers; with none
left, the last completed step is saved and the run fails with advice. Simulated on the CPU: accumulate() raises
torch.OutOfMemoryError (keep_blocks 2, so the tiny model's two layers can be given up one by one)."""
from __future__ import annotations

import pytest
import torch

from rulzllm import checkpoint as ckptio
from rulzllm import train
from test_train_support import assert_same_tensors, lora_tensors, make_cfg, status


def _cfg(job, model_dir, data, **train_over):
    return make_cfg(job, model_dir, data, memory={"keep_blocks": 2},
                    train={"max_steps": 5, "eval_every": 0, "save_every": 0, **train_over})


def _fail_calls(monkeypatch, fail: set[int] | None = None, from_call: int | None = None) -> list:
    """Patch train.accumulate: calls (1-based) in `fail`, or every call from `from_call` on, raise out of memory
    after doing the forward/backward (so gradients exist and must be thrown away). Returns the calls' sample ids."""
    real = train.accumulate
    calls: list[list[str]] = []

    def fake(model, info, samples, device):
        calls.append([s.sample_id for s in samples])
        out = real(model, info, samples, device)
        n = len(calls)
        if (fail and n in fail) or (from_call is not None and n >= from_call):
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
