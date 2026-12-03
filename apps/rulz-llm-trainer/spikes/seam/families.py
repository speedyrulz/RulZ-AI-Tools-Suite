"""Tiny random text-only models built from the real config.json of each family (spikes/seam/configs/, see
fetch_configs.py). The layer TYPES are kept (sliding/full attention, Gated DeltaNet/full attention, MoE experts and
router, Gemma 4 KV sharing and per-layer inputs); only sizes shrink. No weights are downloaded.
"""
from __future__ import annotations

import copy
import json
import pathlib
from dataclasses import dataclass

import torch

HERE = pathlib.Path(__file__).resolve().parent
CONFIGS = HERE / "configs"

# Keys that describe the checkpoint, not the architecture.
_DROP = {"architectures", "transformers_version", "torch_dtype", "dtype", "model_type", "per_layer_config"}

SEQ = 80  # longer than the tiny sliding window (8) and the torch Gated DeltaNet chunk (64)
VOCAB = 512


@dataclass(frozen=True)
class Family:
    key: str  # short name used in tests and the report
    title: str
    repo: str  # real Hugging Face repo the config came from
    config_file: str
    model_type: str  # model_type of the text-only config built here
    causal_lm: str  # transformers class name of the text-only CausalLM
    moe: bool = False
    hybrid: bool = False


FAMILIES: dict[str, Family] = {f.key: f for f in [
    Family("qwen3", "Qwen3 dense (Qwen3-8B)", "Qwen/Qwen3-8B", "qwen3_8b.json", "qwen3", "Qwen3ForCausalLM"),
    Family("gemma4", "Gemma 4 dense (gemma-4-31B, text)", "google/gemma-4-31B", "gemma4_31b.json", "gemma4_text",
           "Gemma4ForCausalLM"),
    Family("gemma4_unified", "Gemma 4 dense 12B (gemma-4-12B, gemma4_unified, text)", "google/gemma-4-12B",
           "gemma4_12b.json", "gemma4_unified_text", "Gemma4UnifiedForCausalLM"),
    Family("gemma4_e2b", "Gemma 4 E2B (KV sharing + per-layer inputs, text)", "google/gemma-4-E2B",
           "gemma4_e2b.json", "gemma4_text", "Gemma4ForCausalLM"),
    Family("granite41", "IBM Granite 4.1 8B dense", "ibm-granite/granite-4.1-8b", "granite41_8b.json", "granite",
           "GraniteForCausalLM"),
    Family("qwen36_27b", "Qwen3.6-27B (dense, Gated DeltaNet hybrid, text)", "Qwen/Qwen3.6-27B", "qwen36_27b.json",
           "qwen3_5_text", "Qwen3_5ForCausalLM", hybrid=True),
    Family("qwen36_35b_a3b", "Qwen3.6-35B-A3B (MoE + Gated DeltaNet hybrid, text)", "Qwen/Qwen3.6-35B-A3B",
           "qwen36_35b_a3b.json", "qwen3_5_moe_text", "Qwen3_5MoeForCausalLM", moe=True, hybrid=True),
    Family("gemma4_26b_a4b", "Gemma 4 26B-A4B (MoE, text)", "google/gemma-4-26B-A4B", "gemma4_26b_a4b.json",
           "gemma4_text", "Gemma4ForCausalLM", moe=True),
]}

# The six families of the brief; gemma4_unified and gemma4_e2b are extra Gemma 4 variants.
BRIEF_FAMILIES = ["qwen3", "gemma4", "granite41", "qwen36_27b", "qwen36_35b_a3b", "gemma4_26b_a4b"]


def real_text_config(fam: Family) -> dict:
    cfg = json.loads((CONFIGS / fam.config_file).read_text(encoding="utf-8"))
    return copy.deepcopy(cfg.get("text_config", cfg))


def _shrink(fam: Family, d: dict) -> dict:
    d = {k: v for k, v in d.items() if k not in _DROP}
    d.update(hidden_size=64, intermediate_size=128, num_attention_heads=4, num_key_value_heads=2, head_dim=16,
             vocab_size=VOCAB, pad_token_id=0, bos_token_id=1, eos_token_id=2, attention_dropout=0.0,
             max_position_embeddings=4096, use_cache=False)
    if fam.model_type in ("gemma4_text", "gemma4_unified_text"):
        d.update(global_head_dim=32, sliding_window=8, vocab_size_per_layer_input=VOCAB)
        if d.get("num_global_key_value_heads"):
            d["num_global_key_value_heads"] = 1
        if fam.key == "gemma4_e2b":
            # 6 layers, the last 2 reuse the K/V of the last sliding and the last full layer before them
            d.update(num_hidden_layers=6, num_kv_shared_layers=2, hidden_size_per_layer_input=16,
                     layer_types=["sliding_attention", "sliding_attention", "full_attention",
                                  "sliding_attention", "sliding_attention", "full_attention"])
        else:
            d.update(num_hidden_layers=4, layer_types=["sliding_attention"] * 3 + ["full_attention"])
        if fam.moe:
            d.update(num_experts=8, top_k_experts=2, moe_intermediate_size=32)
    elif fam.model_type in ("qwen3_5_text", "qwen3_5_moe_text"):
        d.update(num_hidden_layers=4, layer_types=["linear_attention"] * 3 + ["full_attention"], head_dim=32,
                 linear_num_key_heads=2, linear_num_value_heads=6 if not fam.moe else 4, linear_key_head_dim=16,
                 linear_value_head_dim=16)
        rp = dict(d["rope_parameters"])
        rp["mrope_section"] = [2, 1, 1]  # sums to (head_dim * partial_rotary_factor) / 2 = 4
        d["rope_parameters"] = rp
        if fam.moe:
            d.update(num_experts=8, num_experts_per_tok=2, moe_intermediate_size=32,
                     shared_expert_intermediate_size=32)
    else:
        d.update(num_hidden_layers=4)
        if "layer_types" in d:
            d.pop("layer_types")
    return d


def tiny_config(fam: Family, experts_implementation: str | None = None, attn_implementation: str = "sdpa"):
    from transformers import AutoConfig

    d = _shrink(fam, real_text_config(fam))
    cfg = AutoConfig.for_model(fam.model_type, **d)
    cfg._attn_implementation = attn_implementation
    if experts_implementation is not None:
        cfg._experts_implementation = experts_implementation
    return cfg


def build(fam: Family | str, seed: int = 0, dtype=torch.float32, experts_implementation: str | None = None,
          attn_implementation: str = "sdpa"):
    """A tiny random model of the family's text-only CausalLM class, fp32 on the CPU, in train mode."""
    import transformers

    fam = FAMILIES[fam] if isinstance(fam, str) else fam
    cfg = tiny_config(fam, experts_implementation, attn_implementation)
    cls = getattr(transformers, fam.causal_lm)
    torch.manual_seed(seed)
    model = cls(cfg).to(dtype)
    _randomize_zero_inits(model, seed)
    model.train()
    return model


def _randomize_zero_inits(model, seed: int) -> None:
    """Some families zero-init router weights or norm offsets; random values make every path carry gradient and make
    MoE routing depend on the input (several experts hit)."""
    g = torch.Generator().manual_seed(seed + 1)
    with torch.no_grad():
        for name, p in model.named_parameters():
            if p.numel() and torch.count_nonzero(p) == 0:
                p.copy_(torch.randn(p.shape, generator=g) * 0.05)


def batch(seed: int = 0, seq: int = SEQ, pad: int = 10):
    """Two samples; the second is right-padded by `pad` tokens (0 = no padding)."""
    g = torch.Generator().manual_seed(seed)
    ids = torch.randint(3, VOCAB, (2, seq), generator=g)
    mask = torch.ones(2, seq, dtype=torch.long)
    if pad:
        mask[1, -pad:] = 0
        ids[1, -pad:] = 0
    labels = ids.masked_fill(mask == 0, -100)
    return {"input_ids": ids, "attention_mask": mask, "labels": labels}
