"""`python -m rulzllm.train` / `python -m rulzllm.prepare`, the export of a checkpoint (rulzllm.checkpoint read by
rulzllm.export) and the example config."""
from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest
from safetensors.torch import load_file

from rulzllm import checkpoint as ckptio
from rulzllm import config as rcfg
from rulzllm import prepare, train
from test_train_support import make_cfg, status, write_cfg

APP = Path(__file__).resolve().parents[1]


def _no_weights(monkeypatch):
    """Make every way of loading model weights fail loudly."""
    import transformers

    import rulzllm.model

    mload = sys.modules["rulzllm.model.load"]  # (rulzllm.model.load is also the name of the function)

    def refuse(*a, **k):
        raise AssertionError("model weights were loaded")

    monkeypatch.setattr(rulzllm.model, "load", refuse)
    monkeypatch.setattr(mload, "load", refuse)
    monkeypatch.setattr(mload, "from_pretrained_checked", refuse)
    monkeypatch.setattr(transformers.AutoModelForCausalLM, "from_pretrained", refuse)


def test_check_prints_one_json_line_and_loads_no_weights(tmp_path, tiny_model_dir, re_jsonl, capsys, monkeypatch):
    job = tmp_path / "job"
    cfg = make_cfg(job, tiny_model_dir, re_jsonl, train={"epochs": 1.5})
    path = write_cfg(tmp_path / "run.yaml", cfg)
    build = prepare.build_data(cfg, prepare.load_tokenizer(cfg.model))
    _no_weights(monkeypatch)
    assert train.main([str(path), "--check"]) == 0
    out = capsys.readouterr().out.strip().splitlines()
    assert len(out) == 1
    ans = json.loads(out[0])
    from rulzllm.data import step_plan

    p = [len(step_plan(build.train, tokens_per_step=2000, seed=7, epoch=e)) for e in (0, 1)]
    assert ans["ok"] is True and ans["steps"] == p[0] + -(-p[1] // 2) and ans["steps_per_epoch"] == p[0]
    assert ans["data"]["train"] == len(build.train) and ans["data"]["fingerprint"] == build.fingerprint
    assert ans["training_hash"] == rcfg.training_hash(cfg)
    assert not job.exists()  # nothing created


def test_check_reports_a_bad_config(tmp_path, capsys):
    bad = tmp_path / "bad.yaml"
    bad.write_text("output_dir: x\nmodel: {path: y}\ndata: {sources: [a.jsonl]}\ntrain: {lr: 1e-4, lrr: 1}\n",
                   encoding="utf-8")
    assert train.main([str(bad), "--check"]) == 1
    ans = json.loads(capsys.readouterr().out)
    assert ans == {"ok": False, "error": "unknown key train.lrr"}


def test_prepare_prints_the_report(tmp_path, tiny_model_dir, re_jsonl, capsys, monkeypatch):
    cfg = make_cfg(tmp_path / "job", tiny_model_dir, re_jsonl)
    path = write_cfg(tmp_path / "run.yaml", cfg)
    _no_weights(monkeypatch)
    out = tmp_path / "rep" / "report.json"
    assert prepare.main([str(path), "--out", str(out)]) == 0
    printed = json.loads(capsys.readouterr().out)
    saved = json.loads(out.read_text(encoding="utf-8"))
    assert printed == saved and saved["total"]["read"] == 12 and len(saved["fingerprint"]) == 64
    assert {"settings", "sources", "total", "held_out"} <= set(saved)
    assert not (tmp_path / "job").exists()


@pytest.mark.parametrize("rslora", [False, True], ids=["lora", "rslora"])
def test_export_of_a_checkpoint_equals_save_peft_of_the_live_adapters(tmp_path, tiny_model_dir, re_jsonl, rslora):
    """The PEFT folder the run exports (read back from the checkpoint, rsLoRA folded) is the one save_peft writes
    from the adapters in memory at that step: same tensors, same adapter_config.json."""
    from rulzllm.model.peft_io import save_peft

    live = tmp_path / "live"

    def snap(trainer, step):
        if step == 2:
            save_peft(trainer.lora, trainer.info, Path(trainer.cfg.model.path), live)

    job = tmp_path / "job"
    cfg = make_cfg(job, tiny_model_dir, re_jsonl, lora={"rslora": rslora, "exclude": ["layers.0.self_attn.q_proj"]},
                   train={"max_steps": 2, "eval_every": 0, "save_every": 1})
    train.run(cfg, on_step=snap)
    exported = job / "export" / "peft"
    a, b = load_file(str(exported / "adapter_model.safetensors")), load_file(str(live / "adapter_model.safetensors"))
    assert a.keys() == b.keys() and all(a[k].equal(b[k]) for k in a)
    ca = json.loads((exported / "adapter_config.json").read_text(encoding="utf-8"))
    cb = json.loads((live / "adapter_config.json").read_text(encoding="utf-8"))
    assert ca == cb and ca["use_rslora"] is False
    assert ca["exclude_modules"] == ["model.layers.0.self_attn.q_proj"]  # PEFT would wrap it by its suffix

    # the export CLI reads an older checkpoint the same way
    from rulzllm.export import __main__ as export_cli

    out = tmp_path / "step1"
    assert export_cli.main([str(job), "--step", "1", "--out", str(out)]) == 0
    s1 = load_file(str(out / "peft" / "adapter_model.safetensors"))
    assert s1.keys() == a.keys() and any(not s1[k].equal(a[k]) for k in a)
    lora_set, info = ckptio.lora_from_checkpoint(ckptio.step_dir(job, 1))
    assert info.family == "qwen3" and lora_set.rslora is rslora and lora_set.peft_exclude


def test_export_of_an_incomplete_checkpoint_is_a_plain_error(tmp_path, tiny_model_dir, re_jsonl, capsys):
    job = tmp_path / "job"
    cfg = make_cfg(job, tiny_model_dir, re_jsonl, train={"max_steps": 1, "eval_every": 0})
    train.run(cfg)
    (ckptio.step_dir(job, 1) / ckptio.OPTIMIZER_FILE).unlink()
    from rulzllm.export import __main__ as export_cli

    assert export_cli.main([str(job), "--step", "1"]) == 1
    err = capsys.readouterr().err
    assert "incomplete" in err and "--peft-dir" in err


def test_train_runs_as_a_module(tmp_path, tiny_model_dir, re_jsonl):
    job = tmp_path / "job"
    cfg = make_cfg(tmp_path / "elsewhere", tiny_model_dir, re_jsonl, train={"max_steps": 2, "eval_every": 0})
    path = write_cfg(tmp_path / "run.yaml", cfg)
    env = {**os.environ, "CUDA_VISIBLE_DEVICES": "-1", "HF_HUB_OFFLINE": "1"}
    p = subprocess.run([sys.executable, "-m", "rulzllm.train", str(path), "--job-dir", str(job)], cwd=str(APP),
                       capture_output=True, text=True, encoding="utf-8", errors="replace", env=env)
    assert p.returncode == 0, p.stderr[-3000:]
    st = status(job)
    assert st["state"] == "done" and st["step"] == 2 and st["device"] == "cpu"
    assert rcfg.load(job / "config.yaml").output_dir == str(job) and not (tmp_path / "elsewhere").exists()
    # a second start without --resume is refused with exit code 1 (its checkpoints would mix with these)
    p = subprocess.run([sys.executable, "-m", "rulzllm.train", str(path), "--job-dir", str(job)], cwd=str(APP),
                       capture_output=True, text=True, encoding="utf-8", errors="replace", env=env)
    assert p.returncode == 1 and "already has checkpoints" in p.stderr


def test_example_config_is_valid():
    cfg = rcfg.load(APP / "configs" / "qwen3-8b-re-example.yaml")
    assert cfg.model.path == "Qwen/Qwen3-8B" and cfg.model.base_format == "int8" and cfg.model.revision is None
    assert cfg.data.max_tokens == 16384 and cfg.lora.rank == 16 and cfg.lora.targets == "all-linear"
    assert cfg.memory.tile_mlp == 2048 and cfg.memory.activation_offload is True
    assert cfg.memory.keep_blocks == "auto" and cfg.memory.loss == "liger" and cfg.memory.vram_limit_gb == 14.8
    assert cfg.train.epochs == 2 and cfg.train.eval_every == cfg.train.save_every == 25
