"""rulzllm.train: a whole tiny run, the step-wide N, the schedule and the step count, held-out edge cases, checkpoint
pruning, the kept-layer choice. CPU, fp32, the tiny Qwen3 model."""
from __future__ import annotations

import math

import pytest
import torch
from safetensors.torch import load_file

from rulzllm import checkpoint as ckptio
from rulzllm import config as rcfg
from rulzllm import train
from rulzllm.common.checkpointing import GB
from test_train_support import lora_tensors, make_cfg, status, trainer_state


def _plan_lengths(cfg, build, epochs: int) -> list[int]:
    from rulzllm.data import step_plan

    return [len(step_plan(build.train, tokens_per_step=cfg.train.tokens_per_step, seed=cfg.train.seed, epoch=e))
            for e in range(epochs)]


def _build(cfg, model_dir):
    from rulzllm import prepare

    return prepare.build_data(cfg, prepare.load_tokenizer(cfg.model))


def test_full_tiny_run(tmp_path, tiny_model_dir, re_jsonl):
    job = tmp_path / "job"
    cfg = make_cfg(job, tiny_model_dir, re_jsonl, train={"save_every": 2, "keep_checkpoints": 2})
    plans = _plan_lengths(cfg, _build(cfg, tiny_model_dir), 2)
    res = train.run(cfg)
    total = sum(plans)
    assert res["state"] == "done" and res["step"] == res["total_steps"] == total
    assert [s for s, _ in res["losses"]] == list(range(1, total + 1))
    # held-out loss at step 0, every eval_every and at the end; it comes down
    evals = [s for s, _ in res["held_out"]]
    assert evals == sorted({0, *range(3, total + 1, 3), total})
    assert res["held_out"][-1][1] < res["held_out"][0][1]

    st = status(job)
    assert st["state"] == "done" and st["error"] is None and st["step"] == st["steps"] == total
    assert st["held_out"] == res["held_out"] and st["kept_blocks"] == 0 and st["loss_head"] == "chunked"
    assert st["calibration"]["reason"] == "no calibration on the CPU"
    assert st["data"]["train"] == st["train_samples"] > 0 and st["held_out_samples"] >= 1
    assert st["steps_per_epoch"] == plans[0] and len(st["losses"]) == total
    assert st["exports"] == {"peft": "export/peft"}
    # checkpoints: every save_every and the end, the newest keep_checkpoints kept
    expect = sorted({*range(2, total + 1, 2), total})[-2:]
    assert ckptio.list_steps(job) == expect
    assert st["checkpoints"] == [f"checkpoints/step-{s}" for s in expect]
    last = ckptio.step_dir(job, total)
    ts = trainer_state(last)
    assert ts["step"] == total and ts["epoch"] == 1 and ts["index"] == plans[1] - 1
    assert ts["training_hash"] == rcfg.training_hash(cfg) and ts["kept_blocks"] == 0
    assert ts["losses"] == res["losses"] and ts["held_out"] == res["held_out"]
    assert {"torch", "transformers", "rulzllm"} <= set(ts["versions"])
    # the job dir: config copy (loadable, same training hash), log, PEFT export of the last step
    copy = rcfg.load(job / "config.yaml")
    assert rcfg.training_hash(copy) == rcfg.training_hash(cfg) and copy.output_dir == str(job)
    log = (job / "train.log").read_text(encoding="utf-8")
    assert f"step 1/{total}" in log and "Held-out loss at step 0" in log
    peft = load_file(str(job / "export" / "peft" / "adapter_model.safetensors"))
    raw = lora_tensors(last)
    assert peft["base_model.model.model.layers.0.self_attn.q_proj.lora_B.weight"].equal(
        raw["model.layers.0.self_attn.q_proj.lora_B"])  # plain LoRA: nothing folded
    assert not (job / "STOP").exists()


def test_step_normaliser_matches_one_concatenated_computation(tiny_model_dir, re_jsonl, tmp_path):
    """Two samples with different n_trained in one step: accumulate() gives the gradient of the mean over all of the
    step's trained tokens, computed here directly from the logits of both samples concatenated."""
    from test_model_common import load_tiny, lora_cfg, memory_cfg, randomize

    from rulzllm.model import apply_memory, inject_lora

    cfg = make_cfg(tmp_path / "job", tiny_model_dir, re_jsonl)
    build = _build(cfg, tiny_model_dir)
    by_n = {}
    for s in build.train:
        by_n.setdefault(s.n_trained, s)
    assert len(by_n) >= 2
    s1, s2 = list(by_n.values())[:2]
    assert s1.n_trained != s2.n_trained
    loaded = load_tiny(tiny_model_dir, "bf16")
    lora = inject_lora(loaded.model, lora_cfg(rank=4, alpha=8.0), loaded.info)
    randomize(lora, seed=3)
    apply_memory(loaded.model, memory_cfg(), loaded.info)
    model = loaded.model

    def grads():
        out = {k: p.grad.detach().clone() for k, p in lora.named_parameters()}
        for p in lora.parameters():
            p.grad = None
        return out

    total, n = train.accumulate(model, loaded.info, [s1, s2], torch.device("cpu"))
    assert n == s1.n_trained + s2.n_trained
    ours = grads()

    def token_losses(s):
        ids = torch.tensor([s.input_ids])
        labels = torch.tensor([s.labels])
        logits = model(input_ids=ids).logits.float()[0, :-1]
        y = labels[0, 1:]
        keep = y != -100
        assert int(keep.sum()) == s.n_trained
        return torch.nn.functional.cross_entropy(logits[keep], y[keep], reduction="none")

    l1, l2 = token_losses(s1), token_losses(s2)
    torch.cat([l1, l2]).mean().backward()
    direct = grads()
    assert math.isclose(float(total) / n, float(torch.cat([l1, l2]).mean().detach()), rel_tol=1e-5)
    rel = max(float((ours[k] - direct[k]).abs().max()) / float(direct[k].abs().max()) for k in ours)
    assert rel < 1e-5
    # negative control: the mean of the two per-sample means is a different gradient
    token_losses(s1).mean().div(2).add(token_losses(s2).mean().div(2)).backward()
    wrong = grads()
    rel_wrong = max(float((wrong[k] - direct[k]).abs().max()) / float(direct[k].abs().max()) for k in ours)
    assert rel_wrong > 1e-3


def test_lr_schedule():
    f = train.lr_factor
    assert [f(s, total=10, warmup=2, schedule="cosine") for s in range(3)] == [1 / 3, 2 / 3, 1.0]
    assert f(9, total=10, warmup=2, schedule="cosine") == pytest.approx(0.5 * (1 + math.cos(math.pi * 7 / 8)))
    assert f(5, total=10, warmup=2, schedule="linear") == pytest.approx(1 - 3 / 8)
    assert f(9, total=10, warmup=2, schedule="constant") == 1.0
    assert f(0, total=10, warmup=0, schedule="cosine") == 1.0
    assert all(f(s, total=10, warmup=2, schedule="cosine") > 0 for s in range(10))  # no step at lr 0


def test_total_steps():
    lens = [5, 6, 7]
    assert train.total_steps(lens.__getitem__, epochs=2, max_steps=None) == 11
    assert train.total_steps(lens.__getitem__, epochs=2.5, max_steps=None) == 5 + 6 + 4  # ceil(3.5)
    assert train.total_steps(lens.__getitem__, epochs=2.5, max_steps=9) == 9
    assert train.total_steps(lens.__getitem__, epochs=1, max_steps=100) == 5  # max_steps only caps
    assert train.total_steps(lambda e: 10, epochs=0.3, max_steps=None) == 3  # not 4 (0.3 * 10 = 3.0000000000000004)
    assert train.total_steps(lens.__getitem__, epochs=0, max_steps=8) == 8


def test_fractional_epochs_and_max_steps(tmp_path, tiny_model_dir, re_jsonl):
    cfg = make_cfg(tmp_path / "a", tiny_model_dir, re_jsonl, train={"epochs": 1.5, "eval_every": 0})
    p0, p1 = _plan_lengths(cfg, _build(cfg, tiny_model_dir), 2)
    res = train.run(cfg)
    assert res["total_steps"] == p0 + math.ceil(p1 / 2) == len(res["losses"])
    ts = trainer_state(ckptio.step_dir(tmp_path / "a", res["step"]))
    assert ts["epoch"] == 1 and ts["index"] == math.ceil(p1 / 2) - 1
    assert [s for s, _ in res["held_out"]] == [res["step"]]  # eval_every 0: only at the end

    cfg = make_cfg(tmp_path / "b", tiny_model_dir, re_jsonl, train={"epochs": 2, "max_steps": 4, "eval_every": 0})
    res = train.run(cfg)
    assert res["total_steps"] == 4 and status(tmp_path / "b")["steps"] == 4

    # epochs 0: max_steps alone decides, crossing into the next epoch's plan
    cfg = make_cfg(tmp_path / "c", tiny_model_dir, re_jsonl, train={"epochs": 0, "max_steps": p0 + 1,
                                                                      "eval_every": 0})
    res = train.run(cfg)
    ts = trainer_state(ckptio.step_dir(tmp_path / "c", p0 + 1))
    assert res["step"] == p0 + 1 and (ts["epoch"], ts["index"]) == (1, 0)


def test_empty_held_out(tmp_path, tiny_model_dir, re_jsonl):
    job = tmp_path / "job"
    cfg = make_cfg(job, tiny_model_dir, re_jsonl, data={"held_out": {"every": 0}}, train={"max_steps": 2})
    res = train.run(cfg)
    st = status(job)
    assert res["state"] == "done" and res["held_out"] == [] and st["held_out_samples"] == 0
    assert "no held-out" in st["held_out_note"] and st["held_out"] == []


def test_no_training_samples_is_refused(tmp_path, tiny_model_dir, re_jsonl):
    job = tmp_path / "job"
    tasks = [f"s1-keygen-{i:03d}" for i in range(12)]  # every task of the fixture held out by id
    cfg = make_cfg(job, tiny_model_dir, re_jsonl, data={"held_out": {"every": 0, "ids": tasks}})
    with pytest.raises(train.TrainError, match="no training samples"):
        train.run(cfg)
    st = status(job)
    assert st["state"] == "failed" and "no training samples" in st["error"]


def test_keep_checkpoints_prunes_old_ones(tmp_path, tiny_model_dir, re_jsonl):
    job = tmp_path / "job"
    cfg = make_cfg(job, tiny_model_dir, re_jsonl, train={"max_steps": 5, "save_every": 1, "keep_checkpoints": 2,
                                                         "eval_every": 0})
    train.run(cfg)
    assert ckptio.list_steps(job, complete_only=False) == [4, 5]
    assert status(job)["checkpoints"] == ["checkpoints/step-4", "checkpoints/step-5"]
    assert not list((job / "checkpoints").glob(".tmp-*"))


def test_plan_kept_blocks():
    cal = {"sample_len": 16384, "n_candidates": 36, "kept": [1, 3], "oom_at": None, "peak_one": 4 * GB,
           "per_block": 0.5 * GB, "peak_reserved": {1: 4 * GB, 3: 5 * GB}}
    tried = []

    def verify(k):
        tried.append(k)
        return k <= 10

    assert train.CALIBRATION_RESERVE == int(1.25 * GB)
    kept, fig = train.plan_kept_blocks(cal, 16 * GB, verify=verify)  # budget 16 - 1.25 = 14.75
    assert fig["predicted"] == 1 + int((14.75 - 4) / 0.5) and tried[0] == fig["predicted"]
    assert 3 <= kept <= 10 and kept == fig["kept"]
    # the predicted peak of the chosen count, beside the measured ones
    assert fig["predicted_peak_gb"] == round(4 + (kept - 1) * 0.5, 2)
    assert fig["measured_peak_gb"] == {"1": 4.0, "3": 5.0} and fig["reserve_gb"] == 1.25
    assert train.plan_kept_blocks(cal, 5.25 * GB, verify=verify)[0] == 1  # budget 4: one kept
    assert train.plan_kept_blocks(cal, 5 * GB)[0] == 0  # peak_one over the budget
    assert train.plan_kept_blocks({**cal, "peak_one": None, "oom_at": 1}, 16 * GB)[0] == 0
    one, fig = train.plan_kept_blocks({**cal, "per_block": None, "oom_at": 3}, 16 * GB)
    assert one == 1 and fig["predicted_peak_gb"] == 4.0
    tried.clear()
    kept, _ = train.plan_kept_blocks({**cal, "per_block": 5 * GB}, 16 * GB, verify=verify)
    assert kept == 3 and tried == []  # 4 + 2 x 5 = 14 fits 14.75; up to the three measured: no verification
    assert train.plan_kept_blocks(None, 16 * GB)[0] == 0


def test_calibration_falls_back_only_on_out_of_memory():
    cleaned = []

    def cleanup():
        cleaned.append(True)

    def raising(e):
        def measure():
            raise e
        return measure

    assert train.guarded_calibration(lambda: (5, {"kept": 5}), cleanup) == (5, {"kept": 5})
    kept, fig = train.guarded_calibration(raising(torch.OutOfMemoryError("CUDA out of memory (simulated)")), cleanup)
    assert kept == 0 and "out of memory while measuring" in fig["reason"]
    kept, _ = train.guarded_calibration(raising(RuntimeError("CUDA error: out of memory")), cleanup)
    assert kept == 0
    with pytest.raises(ValueError, match="a real bug"):
        train.guarded_calibration(raising(ValueError("a real bug")), cleanup)
    with pytest.raises(RuntimeError, match="illegal memory access"):
        train.guarded_calibration(raising(RuntimeError("CUDA error: an illegal memory access")), cleanup)
    assert len(cleaned) == 5  # gradients and the cache are let go in every case
    assert train.is_oom(torch.OutOfMemoryError("x")) and train.is_oom(RuntimeError("CUBLAS_STATUS_ALLOC_FAILED"))
    assert not train.is_oom(train.OutOfMemoryStop("Out of GPU memory ...")) and not train.is_oom(MemoryError())


def test_verify_keeps_the_calibration_reserve_free():
    """A verify round is judged against the capacity less the 1.25 GiB the prediction kept free for AdamW's state."""
    from rulzllm.common.checkpointing import verify_passes

    cap = 14.8 * GB  # budget for the verify: 14.8 - 1.25 = 13.55, less the 0.5 GiB verify margin = 13.05
    assert verify_passes(False, 0, 13.4 * GB, cap)  # against the whole capacity it would pass
    assert not train.verify_fits(False, 0, 13.4 * GB, cap)
    assert train.verify_fits(False, 0, 13.0 * GB, cap)
    assert not train.verify_fits(True, 0, 1 * GB, cap) and not train.verify_fits(False, 1, 1 * GB, cap)
    # end to end with fake measurements: each count's peak is what the calibration predicts for it
    cal = {"sample_len": 16384, "n_candidates": 36, "kept": [1, 3], "oom_at": None, "peak_one": 4 * GB,
           "per_block": 0.5 * GB, "peak_reserved": {1: 4 * GB, 3: 5 * GB}}

    def fits(check):
        return lambda k: check(False, 0, train.predicted_peak(cal, k), 16 * GB)

    kept, fig = train.plan_kept_blocks(cal, 16 * GB, verify=fits(train.verify_fits))
    assert fig["predicted"] == 22 and train.predicted_peak(cal, 22) > 16 * GB - train.CALIBRATION_RESERVE - 0.5 * GB
    assert 3 < kept < 22 and train.predicted_peak(cal, kept) <= 16 * GB - train.CALIBRATION_RESERVE - 0.5 * GB
    # judged against the whole capacity, the prediction (which ate into the reserve's room) would have passed
    assert train.plan_kept_blocks(cal, 16 * GB, verify=fits(verify_passes))[0] == 22


def test_capacity_and_vram_limit(monkeypatch):
    assert train.capacity_bytes(10 * GB, 3 * GB, 16 * GB) == 13 * GB  # free + this process's cache
    assert train.capacity_bytes(15 * GB, 3 * GB, 16 * GB) == 16 * GB  # never above the card
    assert train.capacity_bytes(10 * GB, 3 * GB, 16 * GB, 12.0) == 12 * GB  # vram_limit_gb caps it
    assert train.capacity_bytes(10 * GB, 3 * GB, 16 * GB, 20.0) == 13 * GB
    assert train.apply_vram_limit(torch.device("cpu"), None) is None
    assert train.apply_vram_limit(torch.device("cpu"), 14.8) == {"limit_gb": 14.8, "applied": False}
    # on a (pretend) 16 GiB card: the process is capped at 14.8 / 16 of it
    calls = []

    class Props:
        total_memory = 16 * GB

    monkeypatch.setattr(torch.cuda, "get_device_properties", lambda d: Props())
    monkeypatch.setattr(torch.cuda, "set_per_process_memory_fraction", lambda f, d: calls.append((f, d)))
    got = train.apply_vram_limit(torch.device("cuda", 0), 14.8)
    assert calls == [(14.8 / 16, torch.device("cuda", 0))]
    assert got == {"limit_gb": 14.8, "card_gb": 16.0, "fraction": round(14.8 / 16, 4), "applied": True}
    calls.clear()
    assert train.apply_vram_limit(torch.device("cuda", 0), 24.0)["fraction"] == 1.0 and calls[0][0] == 1.0
