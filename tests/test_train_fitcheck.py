"""`python -m rulzllm.train cfg.yaml --fit-check --out fit.json`: the run's path up to step 1, one forward + backward
of the longest sample, a JSON answer, nothing written into the job dir. CPU, the tiny Qwen3 model (GPU fields None);
out of memory is simulated."""
from __future__ import annotations

import json
import random

import pytest
import torch

from rulzllm import train
from test_train_support import make_cfg, write_cfg

KEYS = {"fits", "card", "device", "free_gb", "vram_limit_gb", "capacity_gb", "kept_blocks", "peak_gb",
        "peak_reserved_gb", "seconds_per_step", "tokens", "sample_id", "base_format", "max_tokens", "advice"}


def _files(folder):
    return {p.relative_to(folder).as_posix(): p.read_bytes() for p in sorted(folder.rglob("*")) if p.is_file()} \
        if folder.exists() else None


def _longest(cfg):
    build = train.build_data(cfg, None)
    s = max(build.train, key=lambda x: len(x.input_ids))
    return s, build


def test_fit_check_fits_and_writes_nothing_into_the_job_dir(tmp_path, tiny_model_dir, re_jsonl, capsys):
    job = tmp_path / "job"
    cfg = make_cfg(job, tiny_model_dir, re_jsonl, memory={"vram_limit_gb": 14.8})
    path = write_cfg(tmp_path / "run.yaml", cfg)
    out = tmp_path / "answers" / "fit.json"
    assert train.main([str(path), "--fit-check", "--out", str(out)]) == 0
    ans = json.loads(out.read_text(encoding="utf-8"))
    assert json.loads(capsys.readouterr().out.strip().splitlines()[-1]) == ans
    assert KEYS <= set(ans) and ans["ok"] is True and ans["fits"] is True and ans["advice"] is None
    longest, build = _longest(cfg)
    assert ans["tokens"] == len(longest.input_ids) and ans["sample_id"] == longest.sample_id
    assert ans["n_trained"] == longest.n_trained and ans["train_samples"] == len(build.train)
    assert ans["device"] == "cpu" and ans["base_format"] == "bf16" and ans["max_tokens"] == 1024
    assert ans["vram_limit_gb"] == 14.8 and ans["kept_blocks"] == 0 and ans["kept_source"] == "calibrated"
    for k in ("card", "free_gb", "capacity_gb", "peak_gb", "peak_reserved_gb", "headroom_gb", "card_gb"):
        assert ans[k] is None, k  # GPU figures: none on the CPU
    assert ans["seconds_per_step"] > 0 and ans["oom"] is None and ans["oom_retries"] == 0
    assert ans["optimizer_state_gb"] is not None and ans["data_cache"] == "miss"
    assert not job.exists()  # no status.json, train.log, config copy, data cache or checkpoint


def test_fit_check_reads_an_existing_cache_and_changes_nothing(tmp_path, tiny_model_dir, re_jsonl):
    job = tmp_path / "job"
    cfg = make_cfg(job, tiny_model_dir, re_jsonl, train={"max_steps": 1, "eval_every": 0})
    train.run(cfg)  # a real run: config copy, status, log, data cache, checkpoint, export
    before = _files(job)
    assert any(k.startswith("data_cache/") for k in before)
    ans = train.fit_check(cfg)
    assert ans["fits"] is True and ans["data_cache"] == "hit"
    assert _files(job) == before


def test_fit_check_does_no_optimizer_step_and_restores_the_generators(tmp_path, tiny_model_dir, re_jsonl,
                                                                      monkeypatch):
    def no_step(self, *a, **k):
        raise AssertionError("the fit check ran an optimizer step")

    monkeypatch.setattr(torch.optim.AdamW, "step", no_step)
    random.seed(99)
    torch.manual_seed(99)
    before = (random.getstate(), torch.get_rng_state())
    ans = train.fit_check(make_cfg(tmp_path / "job", tiny_model_dir, re_jsonl))
    assert ans["fits"] is True
    assert random.getstate() == before[0] and torch.equal(torch.get_rng_state(), before[1])


def test_fit_check_holds_adams_state_during_the_pass(tmp_path, tiny_model_dir, re_jsonl, monkeypatch):
    """Two fp32 stand-ins per LoRA factor live while the pass runs (AdamW's exp_avg / exp_avg_sq from step 2 on)."""
    seen = {}
    real = train.accumulate

    def spy(model, info, samples, device):
        import gc
        import warnings

        trainer_params = [p for p in model.parameters() if p.requires_grad]
        shapes = {p.shape for p in trainer_params}
        with warnings.catch_warnings():  # (isinstance on some deprecated torch objects warns)
            warnings.simplefilter("ignore")
            zeros = [o for o in gc.get_objects() if isinstance(o, torch.Tensor) and o.dtype == torch.float32
                     and not o.requires_grad and o.numel() > 0 and o.shape in shapes and not bool(o.any())]
        seen["standins"] = len(zeros)
        seen["params"] = len(trainer_params)
        return real(model, info, samples, device)

    monkeypatch.setattr(train, "accumulate", spy)
    ans = train.fit_check(make_cfg(tmp_path / "job", tiny_model_dir, re_jsonl))
    assert ans["fits"] is True and seen["params"] > 0 and seen["standins"] >= 2 * seen["params"]


@pytest.mark.parametrize("error", [lambda: torch.OutOfMemoryError("CUDA out of memory (simulated)"),
                                   lambda: RuntimeError("CUDA error: out of memory (simulated)")],
                         ids=["OutOfMemoryError", "RuntimeError-form"])
def test_out_of_memory_in_the_pass_means_fits_false_with_the_runs_advice(tmp_path, tiny_model_dir, re_jsonl,
                                                                         monkeypatch, error):
    calls = []

    def oom(model, info, samples, device):
        calls.append(1)
        raise error()

    monkeypatch.setattr(train, "accumulate", oom)
    job = tmp_path / "job"
    cfg = make_cfg(job, tiny_model_dir, re_jsonl, memory={"keep_blocks": 2})
    path = write_cfg(tmp_path / "run.yaml", cfg)
    out = tmp_path / "fit.json"
    assert train.main([str(path), "--fit-check", "--out", str(out)]) == 0  # the check itself ran
    ans = json.loads(out.read_text(encoding="utf-8"))
    assert ans["fits"] is False and ans["advice"] == train.ADVICE and ans["ok"] is True
    assert ans["oom"]["phase"] == "the forward and backward" and "out of memory" in ans["oom"]["error"].lower()
    assert len(calls) == 3 and ans["kept_blocks"] == 0  # 2 -> 1 -> 0 kept, as a training step's retries
    assert not job.exists()


def test_out_of_memory_then_a_fit_after_shrinking(tmp_path, tiny_model_dir, re_jsonl, monkeypatch):
    real = train.accumulate
    calls = []

    def once(model, info, samples, device):
        calls.append(1)
        if len(calls) == 1:
            raise torch.OutOfMemoryError("CUDA out of memory (simulated)")
        return real(model, info, samples, device)

    monkeypatch.setattr(train, "accumulate", once)
    ans = train.fit_check(make_cfg(tmp_path / "job", tiny_model_dir, re_jsonl, memory={"keep_blocks": 2}))
    assert ans["fits"] is True and ans["kept_blocks"] == 1 and ans["oom_retries"] == 1 and ans["advice"] is None


def test_out_of_memory_while_loading_means_fits_false(tmp_path, tiny_model_dir, re_jsonl, monkeypatch):
    import rulzllm.model

    def oom(*a, **k):
        raise RuntimeError("CUDA error: out of memory (simulated, placing the weights)")

    monkeypatch.setattr(rulzllm.model, "load", oom)
    ans = train.fit_check(make_cfg(tmp_path / "job", tiny_model_dir, re_jsonl))
    assert ans["fits"] is False and ans["advice"] == train.ADVICE and ans["oom"]["phase"] == "loading the model"


def test_a_real_error_exits_1_and_is_printed(tmp_path, tiny_model_dir, re_jsonl, monkeypatch, capsys):
    import rulzllm.model

    def broken(*a, **k):
        raise RuntimeError("CUDA error: an illegal memory access was encountered")

    monkeypatch.setattr(rulzllm.model, "load", broken)
    job = tmp_path / "job"
    path = write_cfg(tmp_path / "run.yaml", make_cfg(job, tiny_model_dir, re_jsonl))
    out = tmp_path / "fit.json"
    assert train.main([str(path), "--fit-check", "--out", str(out)]) == 1
    assert "illegal memory access" in capsys.readouterr().err
    ans = json.loads(out.read_text(encoding="utf-8"))
    assert ans["ok"] is False and ans["fits"] is None and "illegal memory access" in ans["error"]
    assert not job.exists()


def test_no_training_samples_is_an_error(tmp_path, tiny_model_dir, re_jsonl, capsys):
    path = write_cfg(tmp_path / "run.yaml", make_cfg(tmp_path / "job", tiny_model_dir, re_jsonl,
                                                     data={"max_tokens": 256, "long_sessions": "drop",
                                                           "text_overlap": 32}))
    assert train.main([str(path), "--fit-check"]) == 1
    assert "no training samples" in capsys.readouterr().err


def test_fit_check_and_resume_do_not_go_together(tmp_path, tiny_model_dir, re_jsonl):
    path = write_cfg(tmp_path / "run.yaml", make_cfg(tmp_path / "job", tiny_model_dir, re_jsonl))
    with pytest.raises(SystemExit):
        train.main([str(path), "--fit-check", "--resume"])
