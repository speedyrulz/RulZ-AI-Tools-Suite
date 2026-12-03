"""Shared helpers and fixtures of the rulzllm.model tests (no tests here). CPU, tiny models, no network."""
from __future__ import annotations

import logging
import math
import shutil

import pytest
import torch

from rulzllm.config import LoraConfig, MemoryConfig, ModelConfig

LOG = logging.getLogger("rulzllm.tests")
MIN_DIM = 16  # the tiny model's Linears are 32-128 wide: RulZ AI Trainer's 1024 would quantize none
DENSE = ("q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj")


@pytest.fixture
def model_dir(tmp_path, tiny_model_dir):
    """A private copy of the session's tiny model folder: tests delete tensors, corrupt shards and write
    .rulz_prepared/ into it, and tiny_model_dir is shared with every other test."""
    dst = tmp_path / "model"
    shutil.copytree(tiny_model_dir, dst)
    return dst


def model_cfg(path, base_format: str = "bf16", prepared_dir=None) -> ModelConfig:
    return ModelConfig(path=str(path), base_format=base_format, prepared_dir=str(prepared_dir) if prepared_dir else None)


def memory_cfg(**kw) -> MemoryConfig:
    base = dict(tile_mlp=0, activation_offload=True, keep_blocks=0, block_swap=0, loss="chunked", ce_chunk=16)
    base.update(kw)
    return MemoryConfig(**base)


def lora_cfg(**kw) -> LoraConfig:
    base = dict(rank=8, alpha=16.0, rslora=False, targets="all-linear", exclude=[])
    base.update(kw)
    return LoraConfig(**base)


def load_tiny(path, base_format: str = "bf16", dtype=torch.float32, min_dim: int = MIN_DIM, **memory):
    from rulzllm.model import load

    return load(model_cfg(path, base_format), memory_cfg(**memory), torch.device("cpu"), log=LOG, dtype=dtype,
                min_dim=min_dim)


@torch.no_grad()
def randomize(lora_set, seed: int = 0, std: float = 0.5) -> None:
    """Random nonzero A and B (B starts at zero), so the adapter visibly changes the outputs."""
    g = torch.Generator().manual_seed(seed)
    for m in lora_set.layers.values():
        a_in = m.lora_A.shape[1]
        m.lora_A.copy_(torch.randn(m.lora_A.shape, generator=g) * std / math.sqrt(a_in) * 4)
        m.lora_B.copy_(torch.randn(m.lora_B.shape, generator=g) * std / math.sqrt(m.rank))


def sample_ids(vocab: int, n: int = 24, batch: int = 2, seed: int = 1) -> torch.Tensor:
    g = torch.Generator().manual_seed(seed)
    return torch.randint(0, vocab, (batch, n), generator=g)


def logits(model, ids) -> torch.Tensor:
    with torch.no_grad():
        return model(input_ids=ids).logits.float()


def maxdiff(a, b) -> float:
    return (a.float() - b.float()).abs().max().item()


def hf_model(path, dtype=torch.float32):
    """The same folder loaded plainly with transformers (the reference PEFT runs on)."""
    from transformers import AutoModelForCausalLM

    return AutoModelForCausalLM.from_pretrained(path, dtype=dtype, use_kernels=False).eval()


def tiny_model(vocab: int, seed: int = 0, **over):
    """An in-memory tiny random Qwen3 (fp32, train mode off)."""
    from transformers import Qwen3ForCausalLM

    from conftest import tiny_qwen3_config

    torch.manual_seed(seed)
    return Qwen3ForCausalLM(tiny_qwen3_config(vocab, **over)).eval()


class Info:
    """A stand-in ModelInfo with only what the loss reads."""

    def __init__(self, softcap=None, logit_scale=1.0, tied=False, vocab=None):
        self.softcap, self.logit_scale, self.tied, self.vocab = softcap, logit_scale, tied, vocab
