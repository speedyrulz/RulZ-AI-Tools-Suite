"""Model-family adapters for the M0 scripts: build ONE decoder layer of a real `transformers` config, the shared
inputs it needs (rotary tables, masks) the way the family's own TextModel.forward builds them, quantize it the way
the trainer would, and attach LoRA. Text decoder only (vision/audio towers and MTP heads are ignored).

Supported `model_type`s of the text config: qwen3, granite, qwen3_5_text, qwen3_5_moe_text, gemma4_text.
tests (test_gpu_scripts.py) check, on tiny configs on the CPU, that running these layers in a loop with the inputs
built here gives the same hidden states as the family's own TextModel.forward.
"""
from __future__ import annotations

import contextlib
import copy
import importlib
import json
from dataclasses import dataclass, field
from pathlib import Path

import torch
from torch import nn

from _common import CONFIG_DIR, GIB  # noqa: F401

# short names for the shipped configs (real repo ids; config.json downloaded from the Hub, nothing else)
ALIASES = {
    "qwen3-8b": "Qwen/Qwen3-8B",
    "granite-4.1-8b": "ibm-granite/granite-4.1-8b",
    "qwen3.6-27b": "Qwen/Qwen3.6-27B",
    "gemma-4-31b": "google/gemma-4-31B-it",
    "qwen3.6-35b-a3b": "Qwen/Qwen3.6-35B-A3B",
    "gemma-4-26b-a4b": "google/gemma-4-26B-A4B-it",
    "qwen3-0.6b": "Qwen/Qwen3-0.6B",
    "qwen3-1.7b": "Qwen/Qwen3-1.7B",
}
TARGETS = ["qwen3-8b", "granite-4.1-8b", "qwen3.6-27b", "gemma-4-31b", "qwen3.6-35b-a3b", "gemma-4-26b-a4b"]

# (modeling module, DecoderLayer, Rotary, TextModel) per text-config model_type
FAMILIES = {
    "qwen3": ("qwen3", "Qwen3DecoderLayer", "Qwen3RotaryEmbedding", "Qwen3Model"),
    "granite": ("granite", "GraniteDecoderLayer", "GraniteRotaryEmbedding", "GraniteModel"),
    "qwen3_5_text": ("qwen3_5", "Qwen3_5DecoderLayer", "Qwen3_5TextRotaryEmbedding", "Qwen3_5TextModel"),
    "qwen3_5_moe_text": ("qwen3_5_moe", "Qwen3_5MoeDecoderLayer", "Qwen3_5MoeTextRotaryEmbedding",
                         "Qwen3_5MoeTextModel"),
    "gemma4_text": ("gemma4", "Gemma4TextDecoderLayer", "Gemma4TextRotaryEmbedding", "Gemma4TextModel"),
}

# tiny overrides on top of the real config dicts, for --dry-run and the tests (text_config keys; the base is the
# shipped real config of that family). Shapes are tiny, the structure (layer types, MoE, gating, softcap) is real.
_TINY_COMMON = dict(vocab_size=256, rms_norm_eps=1e-6, bos_token_id=1, eos_token_id=2, pad_token_id=0)
TINY = {
    "qwen3": ("qwen3-8b", dict(hidden_size=64, intermediate_size=128, num_attention_heads=4, num_key_value_heads=2,
                               head_dim=16, num_hidden_layers=2, layer_types=["full_attention"] * 2,
                               max_position_embeddings=512, **_TINY_COMMON)),
    "granite": ("granite-4.1-8b", dict(hidden_size=64, intermediate_size=128, num_attention_heads=4,
                                       num_key_value_heads=2, num_hidden_layers=2, max_position_embeddings=512,
                                       **_TINY_COMMON)),
    "qwen3_5": ("qwen3.6-27b", dict(hidden_size=64, intermediate_size=128, num_attention_heads=4,
                                    num_key_value_heads=2, head_dim=32, num_hidden_layers=4,
                                    layer_types=["linear_attention"] * 3 + ["full_attention"],
                                    linear_key_head_dim=16, linear_num_key_heads=2, linear_num_value_heads=4,
                                    linear_value_head_dim=16, max_position_embeddings=512,
                                    rope_parameters={"mrope_interleaved": True, "mrope_section": [2, 1, 1],
                                                     "partial_rotary_factor": 0.25, "rope_theta": 10000,
                                                     "rope_type": "default"}, **_TINY_COMMON)),
    "qwen3_5_moe": ("qwen3.6-35b-a3b", dict(hidden_size=64, num_attention_heads=4, num_key_value_heads=2,
                                            head_dim=32, num_hidden_layers=4,
                                            layer_types=["linear_attention"] * 3 + ["full_attention"],
                                            linear_key_head_dim=16, linear_num_key_heads=2,
                                            linear_num_value_heads=4, linear_value_head_dim=16,
                                            num_experts=8, num_experts_per_tok=2, moe_intermediate_size=32,
                                            shared_expert_intermediate_size=32, max_position_embeddings=512,
                                            rope_parameters={"mrope_interleaved": True, "mrope_section": [2, 1, 1],
                                                             "partial_rotary_factor": 0.25, "rope_theta": 10000,
                                                             "rope_type": "default"}, **_TINY_COMMON)),
    "gemma4": ("gemma-4-31b", dict(hidden_size=64, intermediate_size=128, num_attention_heads=4,
                                   num_key_value_heads=2, head_dim=16, global_head_dim=32,
                                   num_global_key_value_heads=1, num_hidden_layers=3, sliding_window=8,
                                   layer_types=["sliding_attention", "sliding_attention", "full_attention"],
                                   max_position_embeddings=512, vocab_size_per_layer_input=256, **_TINY_COMMON)),
    "gemma4_moe": ("gemma-4-26b-a4b", dict(hidden_size=64, intermediate_size=64, num_attention_heads=4,
                                           num_key_value_heads=2, head_dim=16, global_head_dim=32,
                                           num_global_key_value_heads=1, num_hidden_layers=3, sliding_window=8,
                                           layer_types=["sliding_attention", "sliding_attention", "full_attention"],
                                           num_experts=8, top_k_experts=2, moe_intermediate_size=32,
                                           max_position_embeddings=512, vocab_size_per_layer_input=256,
                                           **_TINY_COMMON)),
}


# ------------------------------------------------------------------------------------------------ configs


def config_path(name: str) -> Path | None:
    """The shipped config.json for an alias, repo id or file path (None when it is not on disk)."""
    p = Path(name)
    if p.suffix == ".json" and p.exists():
        return p
    repo = ALIASES.get(name.lower(), name)
    f = CONFIG_DIR / (repo.replace("/", "__") + ".json")
    return f if f.exists() else None


def load_config_dict(name: str) -> tuple[dict, str]:
    """(config.json as a dict, label). `name`: an alias (ALIASES), a Hugging Face repo id (config.json only is
    downloaded, into configs/ when nothing is shipped), or a path to a config.json."""
    p = config_path(name)
    if p is None:
        from huggingface_hub import hf_hub_download

        repo = ALIASES.get(name.lower(), name)
        src = hf_hub_download(repo, "config.json")
        CONFIG_DIR.mkdir(parents=True, exist_ok=True)
        p = CONFIG_DIR / (repo.replace("/", "__") + ".json")
        p.write_bytes(Path(src).read_bytes())
    with open(p, encoding="utf-8") as f:
        d = json.load(f)
    label = ALIASES.get(name.lower(), name) if not Path(name).suffix == ".json" else Path(name).stem
    return d, label


def tiny_config_dict(key: str) -> tuple[dict, str]:
    """A tiny config of the family `key` (a TINY key): the real config with shrunk sizes."""
    base, over = TINY[key]
    d, _ = load_config_dict(base)
    d = copy.deepcopy(d)
    tc = d["text_config"] if "text_config" in d else d
    tc.update(copy.deepcopy(over))
    tc.pop("use_cache", None)
    return d, f"tiny-{key}"


def text_config(cfg: dict):
    """The text decoder's config object (attention set to sdpa, as the trainer would run it)."""
    from transformers import AutoConfig

    c = AutoConfig.for_model(**copy.deepcopy(cfg))
    tc = c.get_text_config()
    tc._attn_implementation = "sdpa"
    return tc


def head_info(cfg: dict, tc) -> dict:
    """What the loss head needs: vocab, hidden, tied embeddings, soft-cap and logit scale."""
    tied = bool(cfg.get("tie_word_embeddings", getattr(tc, "tie_word_embeddings", False)))
    softcap = getattr(tc, "final_logit_softcapping", None)
    scale = float(getattr(tc, "logits_scaling", 1.0) or 1.0)
    return {"vocab": int(tc.vocab_size), "hidden": int(tc.hidden_size), "tied": tied,
            "softcap": float(softcap) if softcap else None, "logit_scale": scale}


# ------------------------------------------------------------------------------------------------ family classes


def family_classes(tc):
    """(DecoderLayer class, Rotary class, TextModel class) for a text config."""
    if tc.model_type not in FAMILIES:
        raise ValueError(f"unsupported text model_type {tc.model_type!r}; supported: {sorted(FAMILIES)}")
    mod, layer, rot, model = FAMILIES[tc.model_type]
    m = importlib.import_module(f"transformers.models.{mod}.modeling_{mod}")
    return getattr(m, layer), getattr(m, rot), getattr(m, model)


def layer_kinds(tc) -> list[str]:
    """The kind of every decoder layer: its entry in config.layer_types, else 'full_attention'."""
    lt = getattr(tc, "layer_types", None)
    if lt:
        return list(lt)
    return ["full_attention"] * int(tc.num_hidden_layers)


def kind_plan(tc) -> list[dict]:
    """One representative layer per kind: [{'kind', 'index' (first layer of that kind), 'count'}], in layer order."""
    kinds = layer_kinds(tc)
    plan: dict[str, dict] = {}
    for i, k in enumerate(kinds):
        plan.setdefault(k, {"kind": k, "index": i, "count": 0})["count"] += 1
    return list(plan.values())


@contextlib.contextmanager
def default_dtype(dtype):
    old = torch.get_default_dtype()
    torch.set_default_dtype(dtype)
    try:
        yield
    finally:
        torch.set_default_dtype(old)


def init_weights_(module: nn.Module, std: float = 0.02) -> None:
    """Random weights: every >=2-D parameter ~ N(0, std) (the HF constructors leave expert tensors uninitialized);
    1-D parameters (norms, A_log, dt_bias) keep their constructor values."""
    with torch.no_grad():
        for p in module.parameters():
            if p.ndim >= 2:
                p.normal_(0.0, std)


def build_layer(tc, index: int, device, dtype=torch.bfloat16) -> nn.Module:
    layer_cls, _, _ = family_classes(tc)
    with default_dtype(dtype), torch.device(device):
        layer = layer_cls(tc, index)
    layer.to(device=device, dtype=dtype)
    init_weights_(layer)
    for p in layer.parameters():
        p.requires_grad_(False)
    return layer.eval()


def build_rotary(tc, device) -> nn.Module:
    _, rot_cls, _ = family_classes(tc)
    return rot_cls(config=tc, device=device) if _takes_device(rot_cls) else rot_cls(config=tc).to(device)


def _takes_device(cls) -> bool:
    import inspect

    return "device" in inspect.signature(cls.__init__).parameters


@dataclass
class SharedInputs:
    """Everything a layer needs besides its hidden states, built once per sequence length like TextModel.forward."""
    kwargs: dict = field(default_factory=dict)
    bytes: int = 0  # memory of the tensors in kwargs (masks, cos/sin) that stay resident across all layers


def _nbytes(obj) -> int:
    if isinstance(obj, torch.Tensor):
        return obj.numel() * obj.element_size()
    if isinstance(obj, (tuple, list)):
        return sum(_nbytes(o) for o in obj)
    if isinstance(obj, dict):
        return sum(_nbytes(o) for o in obj.values())
    return 0


def make_inputs(tc, kind: str, seq_len: int, device, rotary: nn.Module, dtype=torch.bfloat16,
                batch: int = 1) -> SharedInputs:
    """The keyword arguments of one layer of `kind` at `seq_len` tokens (position ids, rotary tables, mask), built the
    way the family's TextModel.forward builds them (transformers' own masking_utils for the masks)."""
    from transformers.masking_utils import (create_causal_mask, create_recurrent_attention_mask,
                                            create_sliding_window_causal_mask)

    emb = torch.empty(batch, seq_len, int(tc.hidden_size), device=device, dtype=dtype)  # shape/dtype/device carrier
    pos = torch.arange(seq_len, device=device).unsqueeze(0).expand(batch, -1)
    mk = dict(config=tc, inputs_embeds=emb, attention_mask=None, cache=None, position_ids=pos)
    mt = tc.model_type
    if mt in ("qwen3", "granite"):
        cos_sin = rotary(emb, pos) if mt == "qwen3" else rotary(emb, position_ids=pos)
        mask = (create_sliding_window_causal_mask(**mk) if kind == "sliding_attention" else create_causal_mask(**mk))
        kw = dict(attention_mask=mask, position_ids=pos, position_embeddings=cos_sin)
    elif mt in ("qwen3_5_text", "qwen3_5_moe_text"):
        pos4 = torch.arange(seq_len, device=device).view(1, 1, -1).expand(4, batch, -1)
        text_pos, mpos = pos4[0], pos4[1:]
        mk["position_ids"] = text_pos
        mask = create_recurrent_attention_mask(**mk) if kind == "linear_attention" else create_causal_mask(**mk)
        kw = dict(position_embeddings=rotary(emb, mpos), attention_mask=mask, position_ids=text_pos)
    elif mt == "gemma4_text":
        from transformers.models.gemma4.modeling_gemma4 import KVSharingDict

        mask = create_sliding_window_causal_mask(**mk) if kind == "sliding_attention" else create_causal_mask(**mk)
        kw = dict(per_layer_input=None, shared_kv_states=KVSharingDict(None),
                  position_embeddings=rotary(emb, pos, kind), attention_mask=mask, position_ids=pos)
    else:
        raise ValueError(f"unsupported text model_type {mt!r}")
    del emb
    return SharedInputs(kw, _nbytes([v for k, v in kw.items() if k != "shared_kv_states"]))


# ------------------------------------------------------------------------------------------------ quantize + LoRA


def _quant_linear(w2d: torch.Tensor, fmt: str, device):
    from rulzllm.common import quant

    qw = quant.quantize_weight(w2d.to(device), fmt)
    ql = quant.QuantLinear(qw, None, torch.bfloat16)
    if fmt == "nvfp4":
        ql.nvfp4_matmul = False  # 4-bit is storage only here: unpacked to bf16 on the fly, runs on any card
    return ql


class QuantExperts(nn.Module):
    """The routed experts of a MoE layer (HF's 3-D `gate_up_proj` / `down_proj`), stored per expert in the quantized
    format and run exactly like HF's Experts.forward (same routing loop, same math); frozen, no LoRA."""

    def __init__(self, experts: nn.Module, fmt: str, device):
        super().__init__()
        self.num_experts = experts.num_experts
        self.act_fn = experts.act_fn
        self.gate_up = nn.ModuleList()
        self.down = nn.ModuleList()
        gu, dn = experts.gate_up_proj.data, experts.down_proj.data
        for e in range(self.num_experts):
            self.gate_up.append(_quant_linear(gu[e], fmt, device))
            self.down.append(_quant_linear(dn[e], fmt, device))

    def forward(self, hidden_states, top_k_index, top_k_weights):
        out = torch.zeros_like(hidden_states)
        with torch.no_grad():
            mask = nn.functional.one_hot(top_k_index, num_classes=self.num_experts + 1).permute(2, 1, 0)
            hit = torch.greater(mask.sum(dim=(-1, -2)), 0).nonzero()
        for idx in hit:
            e = int(idx[0])
            if e == self.num_experts:
                continue
            pos, tok = torch.where(mask[e])
            gate, up = self.gate_up[e](hidden_states[tok]).chunk(2, dim=-1)
            cur = self.down[e](self.act_fn(gate) * up) * top_k_weights[tok, pos, None]
            out.index_add_(0, tok, cur.to(out.dtype))
        return out


def quantize_layer(layer: nn.Module, base_format: str, device, quant_min_dim: int = 1024) -> dict:
    """Quantize the layer's Linear modules (and routed experts) to `base_format`: bf16 (nothing), int8 (W8A8) or 4bit
    (nvfp4 storage, dequantized on the fly). Returns {'linears': n, 'expert_modules': n}."""
    from rulzllm.common import quant

    fmt = {"bf16": "none", "int8": "int8", "4bit": "nvfp4"}[base_format]
    if fmt == "none":
        return {"linears": 0, "expert_modules": 0}
    n = quant.quantize_module_linears(layer, fmt, min_dim=quant_min_dim, work_device=device)
    if fmt == "nvfp4":
        quant.configure_nvfp4(layer, native=False)
    n_exp = 0
    for name, mod in list(layer.named_modules()):
        if hasattr(mod, "gate_up_proj") and hasattr(mod, "down_proj") and hasattr(mod, "num_experts"):
            parent_name, _, child = name.rpartition(".")
            parent = layer.get_submodule(parent_name) if parent_name else layer
            qe = QuantExperts(mod, fmt, device)
            setattr(parent, child, qe)
            del mod
            n_exp += 1
    return {"linears": n, "expert_modules": n_exp}


def lora_target_names(layer: nn.Module, rank: int) -> tuple[list[str], list[str]]:
    """(wrapped, skipped): every Linear / QuantLinear of the layer except the routed experts and the router, and
    except ones whose smaller side is below the rank (a rank-16 LoRA on a 1- or 8-wide projection saves nothing)."""
    names, skipped = [], []
    for name, m in layer.named_modules():
        if not (isinstance(m, nn.Linear) or (hasattr(m, "in_features") and hasattr(m, "out_features"))):
            continue
        if ".experts." in f".{name}." or "router" in name or name.endswith(".gate"):
            continue
        if min(m.in_features, m.out_features) < rank:
            skipped.append(name)
        else:
            names.append(name)
    return names, skipped


def attach_lora(layer: nn.Module, rank: int = 16, alpha: float | None = None) -> dict:
    """LoRA (fp32 adapters, RulZ AI Trainer's LoRALinear) on every eligible Linear of the layer."""
    from rulzllm.common import lora

    names, skipped = lora_target_names(layer, rank)
    injected = lora.inject_lora(layer, rank, float(alpha if alpha is not None else rank), [], names=names)
    n_params = sum(p.numel() for p in lora.lora_parameters(injected))
    return {"injected": injected, "n_wrapped": len(names), "skipped": skipped, "lora_params": n_params}


def tensor_bytes(module: nn.Module, exclude_ids: set[int] | None = None) -> int:
    """Bytes of the module's parameters and buffers (not counting those whose id is in exclude_ids)."""
    seen: set[int] = set()
    total = 0
    for t in list(module.parameters()) + list(module.buffers()):
        if id(t) in seen or (exclude_ids and id(t) in exclude_ids):
            continue
        seen.add(id(t))
        total += t.numel() * t.element_size()
    return total


# ------------------------------------------------------------------------------------------------ tiled MLP / experts


class TiledSlices(nn.Module):
    """Runs `inner` over slices of `tile` tokens, each slice under its own non-reentrant checkpoint, and concatenates
    the outputs: only one slice's intermediates exist at a time in the forward and in the backward (the tiled-MLP idea
    of ALST and Unsloth). `inner` must work token by token (a dense MLP, a whole MoE block with its router, or an
    experts module called as (tokens [T, H], top_k_index [T, K], top_k_weights [T, K])). The first argument decides
    the token dimension (dim 1 of [B, S, H], dim 0 of [T, H]); every argument is sliced on it."""

    def __init__(self, inner: nn.Module, tile: int):
        super().__init__()
        self.inner = inner
        self.tile = int(tile)

    def forward(self, x, *rest):
        dim = 1 if x.ndim == 3 else 0
        n = x.shape[dim]
        if self.tile <= 0 or n <= self.tile:
            return self.inner(x, *rest)
        from torch.utils.checkpoint import checkpoint

        outs = []
        for i in range(0, n, self.tile):
            sl = [t.narrow(dim, i, min(self.tile, n - i)) for t in (x, *rest)]
            outs.append(checkpoint(self.inner, *sl, use_reentrant=False) if torch.is_grad_enabled()
                        else self.inner(*sl))
        return torch.cat(outs, dim=dim)


def apply_tiled_mlp(layer: nn.Module, tile: int) -> list[str]:
    """Wrap the layer's MLP in TiledSlices: `layer.mlp` (dense MLP, or Qwen3.6's whole sparse MoE block: shared
    expert, router and routed experts per slice) and, for Gemma 4's MoE layers, `layer.experts` as well (its router
    runs untiled in the layer's forward: [tokens, experts] fp32 is small). Call after quantizing and attaching LoRA
    (the wrapped modules stay the same objects). Returns the wrapped names; nothing for tile <= 0."""
    if tile <= 0:
        return []
    names = []
    if hasattr(layer, "mlp"):
        layer.mlp = TiledSlices(layer.mlp, tile)
        names.append("mlp")
    if getattr(layer, "enable_moe_block", False) and hasattr(layer, "experts"):
        layer.experts = TiledSlices(layer.experts, tile)
        names.append("experts")
    return names
