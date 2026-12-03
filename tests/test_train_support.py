"""Shared helpers of the rulzllm.train tests (no tests here). CPU, fp32, the tiny Qwen3 model and RE sessions from
conftest; no GPU, no network."""
from __future__ import annotations

import copy
import json
from pathlib import Path

import torch
from safetensors.torch import load_file

from rulzllm import checkpoint as ckptio
from rulzllm import config as rcfg

BASE = {
    "name": "tiny",
    "model": {"base_format": "bf16"},
    "data": {"max_tokens": 1024, "held_out": {"every": 4}},
    "lora": {"rank": 4, "alpha": 8},
    "train": {"epochs": 2, "tokens_per_step": 2000, "lr": 1e-3, "warmup_steps": 4, "schedule": "cosine",
              "eval_every": 3, "save_every": 5, "keep_checkpoints": 3, "seed": 7},
    "memory": {"tile_mlp": 0, "activation_offload": True, "keep_blocks": "auto", "loss": "chunked", "ce_chunk": 64},
    "export": {"gguf": False, "logits_check": False},
}


def merge(base: dict, over: dict) -> dict:
    out = copy.deepcopy(base)
    for k, v in over.items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = merge(out[k], v)
        else:
            out[k] = v
    return out


def make_cfg(job: Path, model_dir: Path, data_path: Path, **over) -> rcfg.RunConfig:
    """A RunConfig for the tiny model on `data`, output_dir `job`; `over` merges per section (train={...})."""
    raw = merge(BASE, {"output_dir": str(job), "model": {"path": str(model_dir)},
                       "data": {"sources": [{"path": str(data_path)}]}})
    return rcfg.from_dict(merge(raw, over))


def write_cfg(path: Path, cfg: rcfg.RunConfig) -> Path:
    import yaml

    path.write_text(yaml.safe_dump(rcfg.to_dict(cfg), sort_keys=False), encoding="utf-8")
    return path


def status(job: Path) -> dict:
    return json.loads((Path(job) / "status.json").read_text(encoding="utf-8"))


def trainer_state(ckpt: Path) -> dict:
    return json.loads((Path(ckpt) / ckptio.STATE_FILE).read_text(encoding="utf-8"))


def lora_tensors(ckpt: Path) -> dict[str, torch.Tensor]:
    return load_file(str(Path(ckpt) / ckptio.LORA_FILE))


def assert_same_tensors(a: dict, b: dict) -> None:
    assert a.keys() == b.keys()
    for k in a:
        assert torch.equal(a[k], b[k]), f"{k} differs (max {float((a[k] - b[k]).abs().max()):.3e})"


def model_copy(dst: Path, tiny_model_dir: Path, **config_over) -> Path:
    """A private copy of the tiny model folder (tests that change its files or its config.json)."""
    import shutil

    shutil.copytree(tiny_model_dir, dst)
    if config_over:
        cfg = json.loads((dst / "config.json").read_text(encoding="utf-8"))
        cfg.update(config_over)
        (dst / "config.json").write_text(json.dumps(cfg, indent=2), encoding="utf-8")
    return dst


def fake_gpu_calibration(monkeypatch, kept: int = 2) -> list[int]:
    """Stand in for keep_blocks auto's CUDA calibration (the CPU keeps 0): it "measures" `kept` layers. Returns the
    list of steps at which it ran."""
    from rulzllm import train
    from rulzllm.model import set_kept_blocks

    calls: list[int] = []

    def fake(self):
        if self.cfg.memory.keep_blocks != "auto":
            return
        calls.append(self.step)
        self.kept_source = "calibrated"
        self.calibration = {"kept": kept, "reason": "stand-in for a GPU calibration"}
        set_kept_blocks(self.mem, kept)
        self.status.update(force=True, kept_blocks=self.mem.kept, kept_source="calibrated",
                           calibration=self.calibration)

    monkeypatch.setattr(train.Trainer, "calibrate_kept", fake)
    return calls


def stop_at(step: int):
    """An on_step callback that puts a STOP file into the job dir after `step`."""
    def cb(trainer, s):
        if s == step:
            (trainer.job / "STOP").write_text("", encoding="utf-8")
    return cb
