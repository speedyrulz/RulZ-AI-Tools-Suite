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


_SMALL = dict(hidden_size=64, num_attention_heads=4, num_key_value_heads=2, pad_token_id=0, bos_token_id=1,
              eos_token_id=2, attention_dropout=0.0, max_position_embeddings=512, use_cache=False, rms_norm_eps=1e-6)


def tiny_qwen36(vocab: int, moe: bool, seed: int = 0):
    """A tiny random Qwen3.6 text model (3 Gated DeltaNet layers + 1 full attention layer), dense or MoE (8 experts,
    top 2, a shared expert with its shared_expert_gate). fp32, eval mode."""
    from transformers import AutoConfig, AutoModelForCausalLM

    rope = {"mrope_interleaved": True, "mrope_section": [2, 1, 1], "partial_rotary_factor": 0.25, "rope_theta": 10000,
            "rope_type": "default"}
    kw = dict(_SMALL, vocab_size=vocab, tie_word_embeddings=False, num_hidden_layers=4,
              layer_types=["linear_attention"] * 3 + ["full_attention"], head_dim=32, linear_num_key_heads=2,
              linear_key_head_dim=16, linear_value_head_dim=16, linear_conv_kernel_dim=4, attn_output_gate=True,
              partial_rotary_factor=0.25, rope_parameters=rope, full_attention_interval=4)
    if moe:
        cfg = AutoConfig.for_model("qwen3_5_moe_text", **kw, linear_num_value_heads=4, num_experts=8,
                                   num_experts_per_tok=2, moe_intermediate_size=32, shared_expert_intermediate_size=32)
    else:
        cfg = AutoConfig.for_model("qwen3_5_text", **kw, intermediate_size=128, linear_num_value_heads=6)
    torch.manual_seed(seed)
    m = AutoModelForCausalLM.from_config(cfg, dtype=torch.float32)
    with torch.no_grad():  # HF leaves fused expert tensors uninitialised
        for n, p in m.named_parameters():
            if p.dim() == 3 and "experts" in n:
                p.normal_(0.0, 0.05)
    return m.eval()


def gemma4_text_kw(vocab: int, moe: bool = False) -> dict:
    kw = dict(_SMALL, vocab_size=vocab, intermediate_size=128 if not moe else 64, head_dim=16, global_head_dim=32,
              num_global_key_value_heads=1, sliding_window=8, num_hidden_layers=2,
              layer_types=["sliding_attention", "full_attention"], vocab_size_per_layer_input=vocab,
              hidden_size_per_layer_input=0)
    if moe:
        kw.update(enable_moe_block=True, num_experts=8, top_k_experts=2, moe_intermediate_size=32)
    return kw


def tiny_gemma4_moe(vocab: int, seed: int = 0):
    """A tiny random Gemma 4 MoE text model (dense MLP + 8 experts with router.proj per layer, tied head)."""
    from transformers import AutoConfig, AutoModelForCausalLM

    cfg = AutoConfig.for_model("gemma4_text", **gemma4_text_kw(vocab, moe=True))
    torch.manual_seed(seed)
    return AutoModelForCausalLM.from_config(cfg, dtype=torch.float32).eval()


def save_tiny_gemma4_multimodal(folder, tokenizer, seed: int = 0):
    """A tiny Gemma4ForConditionalGeneration (text + vision tower) saved like a Hub checkpoint, tokenizer included:
    its text weights sit under model.language_model.*. Returns the multimodal model."""
    import transformers
    from transformers import AutoConfig

    vision = dict(hidden_size=32, intermediate_size=64, num_hidden_layers=1, num_attention_heads=2,
                  num_key_value_heads=2, head_dim=16, global_head_dim=16)
    text = gemma4_text_kw(len(tokenizer))
    text.pop("use_cache")
    cfg = AutoConfig.for_model("gemma4", text_config=text, vision_config=vision, audio_config=None)
    torch.manual_seed(seed)
    mm = transformers.Gemma4ForConditionalGeneration(cfg).float()
    mm.save_pretrained(folder)
    tokenizer.save_pretrained(folder)
    return mm


class Info:
    """A stand-in ModelInfo with only what the loss reads."""

    def __init__(self, softcap=None, logit_scale=1.0, tied=False, vocab=None):
        self.softcap, self.logit_scale, self.tied, self.vocab = softcap, logit_scale, tied, vocab
