"""`python -m rulzllm.fitplan cfg.yaml [--out FILE]`: how much GPU memory a run of this config needs, per base
format, estimated from the model's config.json alone (M2 contract 3.2). No weights are read and no GPU work is done:
a local model folder gives its config.json (and the safetensors headers or index for the parameter count); a Hugging
Face repo gives config.json and model.safetensors.index.json (hf_hub_download, at model.revision). The cards come from
`nvidia-smi --query-gpu=index,name,memory.total,memory.used --format=csv` (read only; none when it is absent); the
cards the run uses are the ones `gpus.devices` names, taken by nvidia-smi index (a card nvidia-smi does not list is
a warning and counts as unknown: memory.vram_limit_gb, else a 16 GB card, stands in).

    plan = estimate(cfg)                  # the JSON below, as a dict
    python -m rulzllm.fitplan cfg.yaml    # prints it (and writes --out)

    {model, revision, family, layers, hidden, intermediate, vocab, params_b, params_b_text, max_tokens, tile_mlp,
     lora_params, per_format: {bf16|int8|4bit: {weights_gb, peak_gb_estimate, card_gb_estimate, pinned_ram_gb,
     fits_one_card, parts: {...}}}, budget_gb, budget_source, fits (the config's base_format at its max_tokens),
     advice (None when it fits), suggestion: {base_format, max_tokens, fits, reason},
     cards: [{index, name, total_gb, used_gb, free_gb, fits: {bf16, int8, 4bit}}], confidence, warnings,
     note: "estimate; Check fit on the GPU measures it",
     mode (gpus.mode), devices, copies (2 in two_copies: pinned_ram_gb covers both),
     per_card: [{index, name, free_gb, fits, card_gb_estimate, layers (split: "0-21", else null), + in split:
                 n_layers, budget_gb}]  (the chosen cards, for the config's base_format),
     assignment (split: card position per layer), ranges (split: ["0-21", "22-39"]), split_reason,
     step_hint: {tokens_per_step, max_tokens, min_samples_per_step, suggested_tokens_per_step}}
    per_format[...] also has fits_mode: whether that format fits in the config's mode. `fits` is the config's format
    in the config's mode; one: devices[0] alone (fits_one_card).

Modes (M3 contract section 4). one: devices[0] as always. two_copies: the whole-model estimate must fit EACH card's free
memory (each copy pins its own layer inputs, both share the block-swapped weights; `config.two_copies_warning` goes into `warnings`). split: `split_for`
(also what the trainer calls at run time with each card's measured free memory) puts the layers on the cards with
rulzllm.multi.assign: per card its layers' weights and their LoRA/AdamW bytes, the worst layer's backward transient,
the offload prefetch, the shared inputs and the allocator's slack; the primary adds the embeddings, the head and the
loss head's transient (where that is larger than a layer's). The cut leaves both cards equally full, so both keep a
similar headroom for kept layers. The coefficients are the single-card ones, unchanged.

GiB throughout (named _gb like the rest of the trainer). What the estimate adds up (torch-allocated, the figure
torch.cuda.max_memory_allocated reports in a training step):

* weights: every decoder Linear by base_format (bf16 2 bytes per weight; int8 1 byte plus a 4-byte scale per output
  row; 4bit nvfp4 0.5625 bytes: 4-bit codes plus an fp8 scale per 16; a Linear whose smaller side is under 1024 stays
  bf16, rulzllm.model.quantize's rule); routed MoE experts stay bf16 (M1 neither quantizes nor trains them); norms;
  the embeddings and lm_head in bf16 (once when tied); Gemma 4's per-layer input embeddings. With memory.block_swap N,
  N layers' weights live in pinned RAM and two of them are on the card at a time.
* LoRA: rank x (in + out) per wrapped Linear (all-linear: every decoder Linear but MoE routers; lora.targets and
  lora.exclude as the trainer matches them), 16 bytes each (the
  fp32 factor, its gradient and AdamW's two moments).
* the largest layer's backward transient at data.max_tokens, or the loss head's, whichever is larger (they never
  overlap; M0's estimate rule). Per token of a layer: A x hidden + B x (the attention projections' output width) +
  the MLP's C x intermediate when it is not tiled, plus kind extras (linear attention: per value width; Gemma's
  sliding attention: 2 bytes per token squared). The MLP share ramps down from C x intermediate x tile at T = tile to
  nothing at T = 2 x tile (M0 measured nothing left at 4 to 12 tiles). Calibrated on M0's per-layer measurements
  (`_research/llm-trainer-m0/gpu/layer_memory_tiled/*.json`, RTX 5060 Ti, peak_bwd_extra per token):
      Qwen3-8B full attention (H 4096, P 6144, I 12288): 180,644 B/token tiled, 258,540 untiled
      Qwen3.6-27B full attention (H 5120, P 14336, I 17408): 268,656 tiled, 385,432 untiled
      Qwen3.6-27B linear attention (H 5120, P 16480, value width 6144): 341,016 tiled, 457,836 untiled
      Qwen3.6-35B-A3B linear attention (H 2048, P 12352, value width 4096): 201,892 tiled
      Gemma 4 31B full (H 5376, P 18432, I 21504): 474,764 tiled, 632,984 untiled
      Gemma 4 31B sliding (H 5376, P 16384): 379,603 + 1.98 x T per token tiled
  and checked against M1's measured Qwen3-8B int8 tiled 16k peak, 12.63 GiB allocated (this estimate: 12.46).
  Families without a measurement (Granite, Llama, Mistral, ...) use Qwen3's full-attention coefficients (say so in
  `warnings`, `confidence` low).
* the loss head: Liger's fused cross-entropy 6 x T x H + 2 x chunk x vocab bytes, chunk = next_pow2(ceil(T /
  ceil(vocab / H))) (Liger's own rule; exact on all five M0 models); the chunked fallback about 12 x ce_chunk x vocab +
  6 x T x H (not measured).
* shared inputs: the rotary tables (4 x head_dim bytes per token per head size) and, with sliding attention, the
  T x T mask (1 byte each).
* activation offload: two layers' inputs in flight on the card (2 x T x H x 2 bytes); the checkpointed inputs of
  every layer in pinned RAM (L x T x H x 2). Without offload those stay on the card.
* keep_blocks: auto is estimated with every layer checkpointed (the run keeps more where there is room); a number N
  adds N x 0.55 x the layer transient (a layer's saved forward activations, M0: 0.41-0.52).

Whether it fits (`card_gb_estimate`): the estimate plus the CUDA context (CONTEXT_GB) and the caching allocator's
slack (SLACK: M1 reserved 13.46 GiB for 12.63 allocated) against the card's free memory, and the estimate plus the
slack against memory.vram_limit_gb (the allocator's cap; the context is outside it). Without a visible card: against
vram_limit_gb, else a 16 GB card's usable 15.0 GiB (REFERENCE_CARD_GB, M0's cap).

Train + helper (`gpus.mode train_helper`, M4): devices[0] trains as one card (every training figure above is the
one-card plan, `fits` is about that card), devices[1] runs the evaluation helper (rulzllm.helper), which holds the base
at the config's base_format plus the LoRA's fp32 factors (no optimizer, no gradients, no block swap) and answers a probe
or scores a pair at data.max_tokens at most (the engine refuses longer ones): `helper` {index, name, free_gb, fits,
card_gb_estimate, peak_gb_estimate, context_tokens, parts: {weights, lora, kv_cache, transient}} and per_card[1] (role
"helper") carry it. A helper card that is not expected to fit is a warning, not a "does not fit": the run trains on, the
helper is the part that would fail (and a failed helper never fails the run).

`suggestion` ({base_format, max_tokens, mode, fits, reason}): the config's base_format at its max_tokens when it fits, in
the config's gpus.mode; with two cards chosen, the other two-card modes next (two_copies, then split), then the
primary card alone (mode one); then int8, then 4bit at the same length; else the longest of 32k, 24k, 16k, 12k, 8k, 6k, 4k, 3k, 2k, 1k tokens at which one of
them fits; else none (block swap, which split refuses, or a smaller model). Labelled an estimate: `python -m rulzllm.train cfg.yaml --fit-check` measures it.
"""
from __future__ import annotations

import argparse
import csv
import io
import json
import math
import struct
import subprocess
import sys
from dataclasses import dataclass, field, replace
from pathlib import Path

GiB = 1024 ** 3
NOTE = "estimate; Check fit on the GPU measures it"
FORMATS = ("bf16", "int8", "4bit")
MIN_DIM = 1024  # rulzllm.model.quantize.MIN_DIM: a Linear whose smaller side is below this stays bf16
CONTEXT_GB = 0.2  # CUDA context and kernels outside torch's allocator (M0 measured 0.166 on an RTX 5060 Ti)
SLACK_MIN_GB = 0.75  # the caching allocator holds more than it hands out: M1 13.46 reserved for 12.63 allocated
SLACK_FRACTION = 0.065
REFERENCE_CARD_GB = 15.0  # usable on a 16 GB card with nothing else on it (M0's cap)
LORA_BYTES = 16  # per LoRA parameter: fp32 factor + gradient + AdamW exp_avg + exp_avg_sq
KEPT_FRACTION = 0.55  # a kept layer's saved activations against its backward transient
TOKEN_LADDER = (32768, 24576, 16384, 12288, 8192, 6144, 4096, 3072, 2048, 1024)

# backward transient coefficients, bytes per token (module docstring); see the calibration table there
COEF_A = {"qwen": 34.45, "gemma4_full": 66.3, "gemma4_sliding": 51.0}  # per hidden unit
COEF_B = 6.44  # per attention projection output unit (q incl. its gate, k, v)
COEF_LINEAR_V = 12.7  # linear attention, per value width (num_v_heads x v_head_dim)
COEF_SLIDING_T2 = 2.0  # Gemma sliding attention: bytes per token squared in its backward
COEF_C = {"qwen": 6.71, "gemma4": 8.0}  # untiled MLP, per intermediate unit
MEASURED = {"qwen3", "qwen3_5", "qwen3_5_moe", "gemma4"}
MOE_KEYS = ("num_experts", "num_local_experts", "n_routed_experts", "moe_num_experts")


class FitPlanError(ValueError):
    """A model config the planner cannot read (the message says why)."""


# ------------------------------------------------------------------------------------------------ the model's shape
@dataclass
class Linear:
    name: str
    fan_in: int
    fan_out: int
    lora: bool = True  # wrapped by all-linear (MoE routers are not)
    path: str = ""  # the module path inside its layer ("self_attn.q_proj"), what lora.targets / exclude match


@dataclass
class Arch:
    family: str
    model_type: str
    layers: int
    hidden: int
    intermediate: int
    vocab: int
    tied: bool
    heads: int
    kv_heads: int
    head_dim: int
    kinds: list[str]
    text: dict = field(default_factory=dict)  # the text config as read
    moe: bool = False

    def kind_counts(self) -> dict[str, int]:
        out: dict[str, int] = {}
        for k in self.kinds:
            out[k] = out.get(k, 0) + 1
        return out


def text_config(config: dict) -> dict:
    tc = config.get("text_config")
    return tc if isinstance(tc, dict) else config


def _int(d: dict, *keys, default=None):
    for k in keys:
        v = d.get(k)
        if v is not None:
            return int(v)
    if default is None:
        raise FitPlanError(f"config.json has none of {', '.join(keys)}")
    return int(default)


def arch_of(config: dict) -> Arch:
    """The text model's shape from a config.json dict (text_config when the checkpoint is multimodal)."""
    tc = text_config(config)
    model_type = str(tc.get("model_type") or config.get("model_type") or "")
    family = model_type[:-len("_text")] if model_type.endswith("_text") else model_type
    hidden = _int(tc, "hidden_size", "d_model", "n_embd")
    layers = _int(tc, "num_hidden_layers", "n_layer", "num_layers")
    heads = _int(tc, "num_attention_heads", "n_head")
    kv = _int(tc, "num_key_value_heads", default=heads)
    head_dim = _int(tc, "head_dim", default=hidden // heads)
    moe = any(tc.get(k) for k in MOE_KEYS) or bool(tc.get("enable_moe_block"))
    inter = _int(tc, "intermediate_size", "ffn_dim", default=tc.get("moe_intermediate_size") or 4 * hidden)
    kinds = tc.get("layer_types")
    if not isinstance(kinds, list) or len(kinds) != layers:
        kinds = ["full_attention"] * layers
    tied = bool(tc.get("tie_word_embeddings", config.get("tie_word_embeddings", False)))
    return Arch(family=family, model_type=model_type, layers=layers, hidden=hidden, intermediate=inter,
                vocab=_int(tc, "vocab_size"), tied=tied, heads=heads, kv_heads=kv, head_dim=head_dim,
                kinds=[str(k) for k in kinds], text=tc, moe=moe)


def layer_linears(a: Arch, kind: str) -> tuple[list[Linear], int]:
    """(the Linears of one decoder layer of `kind`, routed-expert weights in elements: bf16, not Linears)."""
    tc, h = a.text, a.hidden
    out: list[Linear] = []
    if kind == "linear_attention":
        nk, nv = _int(tc, "linear_num_key_heads", default=a.heads), _int(tc, "linear_num_value_heads", default=a.heads)
        dk, dv = _int(tc, "linear_key_head_dim", default=a.head_dim), _int(tc, "linear_value_head_dim",
                                                                            default=a.head_dim)
        kd, vd = nk * dk, nv * dv
        out += [Linear("in_proj_qkv", h, 2 * kd + vd), Linear("in_proj_z", h, vd), Linear("in_proj_b", h, nv),
                Linear("in_proj_a", h, nv), Linear("out_proj", vd, h)]
    else:
        hd, kv = a.head_dim, a.kv_heads
        k_eq_v = False
        if kind == "full_attention" and a.family == "gemma4":
            hd = _int(tc, "global_head_dim", default=hd)
            kv = _int(tc, "num_global_key_value_heads", default=kv)
            k_eq_v = bool(tc.get("attention_k_eq_v"))
        gate = 2 if tc.get("attn_output_gate") else 1
        out += [Linear("q_proj", h, a.heads * hd * gate), Linear("k_proj", h, kv * hd)]
        if not k_eq_v:
            out.append(Linear("v_proj", h, kv * hd))
        out.append(Linear("o_proj", a.heads * hd, h))
    for x in out:
        x.path = f"{'linear_attn' if kind == 'linear_attention' else 'self_attn'}.{x.name}"
    experts = 0
    n_exp = next((int(tc[k]) for k in MOE_KEYS if tc.get(k)), 0)
    dense_mlp = not n_exp or bool(tc.get("enable_moe_block"))  # Gemma 4's MoE block keeps a dense MLP beside it
    if dense_mlp and a.intermediate:
        i = a.intermediate
        out += [Linear("gate_proj", h, i), Linear("up_proj", h, i), Linear("down_proj", i, h)]
    if n_exp:
        mi = _int(tc, "moe_intermediate_size", "expert_intermediate_size", default=a.intermediate)
        experts = n_exp * 3 * h * mi
        out.append(Linear("router", h, n_exp, lora=False))
        si = tc.get("shared_expert_intermediate_size")
        if si:
            si = int(si)
            out += [Linear("shared_expert.gate_proj", h, si), Linear("shared_expert.up_proj", h, si),
                    Linear("shared_expert.down_proj", si, h), Linear("shared_expert_gate", h, 1, lora=False)]
    for x in out:
        x.path = x.path or f"mlp.{x.name}"
    return out, experts


def linear_bytes(lin: Linear, base_format: str) -> float:
    n = lin.fan_in * lin.fan_out
    if base_format == "bf16" or min(lin.fan_in, lin.fan_out) < MIN_DIM:
        return 2.0 * n
    if base_format == "int8":
        return n + 4.0 * lin.fan_out
    return 0.5625 * n + 4.0  # nvfp4: 4-bit codes + an fp8 scale per 16 + one fp32 tensor scale


def _wrapped(lin: Linear, cfg_lora) -> bool:
    """Whether the run adapts this Linear, by the trainer's rule (model.lora.select_targets): an entry of lora.targets
    or lora.exclude is the module path or its last whole parts ("q_proj", "self_attn.q_proj"). An entry that names one
    layer ("model.layers.0.self_attn.q_proj") cannot be told apart here, where a layer is only its kind: as a target
    it counts in every layer, as an exclude in none, so the estimate is then too high rather than too low."""
    def hit(key) -> bool:
        return lin.path == key or lin.path.endswith(f".{key}")

    targets = cfg_lora.targets
    if not lin.lora or any(hit(k) for k in cfg_lora.exclude or []):
        return False
    if targets == "all-linear" or (isinstance(targets, list) and "all-linear" in targets):
        return True
    return isinstance(targets, list) and any(hit(t) or str(t).endswith(f".{lin.path}") for t in targets)


def _head_modules(cfg_lora) -> list[str]:
    """Which of lm_head and embed_tokens the run adapts too (only when a target list names them)."""
    def named(name, keys) -> bool:
        return any(k == name or str(k).endswith(f".{name}") for k in keys or [])

    if not isinstance(cfg_lora.targets, list):
        return []
    return [n for n in ("lm_head", "embed_tokens") if named(n, cfg_lora.targets) and not named(n, cfg_lora.exclude)]


# ------------------------------------------------------------------------------------------------ the estimate
def _coef_family(a: Arch) -> str:
    return "gemma4" if a.family.startswith("gemma") else "qwen"


def layer_transient(a: Arch, kind: str, tokens: int, tile: int) -> float:
    """Bytes of one layer's backward above what was resident (M0's peak_bwd_extra), at `tokens` (module docstring)."""
    lins, _ = layer_linears(a, kind)
    fam = _coef_family(a)
    proj = sum(x.fan_out for x in lins if x.name in ("q_proj", "k_proj", "v_proj", "in_proj_qkv", "in_proj_z",
                                                     "in_proj_b", "in_proj_a"))
    if fam == "gemma4":
        coef_a = COEF_A["gemma4_sliding"] if kind == "sliding_attention" else COEF_A["gemma4_full"]
    else:
        coef_a = COEF_A["qwen"]
    per_token = coef_a * a.hidden + COEF_B * proj
    if kind == "linear_attention":
        nv = _int(a.text, "linear_num_value_heads", default=a.heads)
        dv = _int(a.text, "linear_value_head_dim", default=a.head_dim)
        per_token += COEF_LINEAR_V * nv * dv
    total = per_token * tokens
    if kind == "sliding_attention":
        total += COEF_SLIDING_T2 * tokens * tokens
    mlp_width = sum(x.fan_out for x in lins if x.name in ("gate_proj", "shared_expert.gate_proj"))
    if a.moe:  # routed experts: top-k of them per token (a guess: M0 measured MoE layers only tiled)
        topk = _int(a.text, "num_experts_per_tok", "top_k_experts", default=1)
        mlp_width += topk * _int(a.text, "moe_intermediate_size", "expert_intermediate_size", default=a.intermediate)
    mlp = COEF_C[fam] * mlp_width
    if tile <= 0 or tokens <= tile:
        total += mlp * tokens
    else:  # the tiled MLP's share ramps from a whole tile at T = tile to nothing at T = 2 x tile
        total += mlp * tile * max(0.0, (2 * tile - tokens) / tile)
    return total


def head_transient(a: Arch, tokens: int, *, loss: str, ce_chunk: int) -> float:
    """Bytes of the loss head's forward + backward above what was resident (M0 measured Liger's exactly so)."""
    if loss == "liger":
        chunk = 1 << max(0, math.ceil(math.log2(max(1, math.ceil(tokens / math.ceil(a.vocab / a.hidden))))))
        return 6.0 * tokens * a.hidden + 2.0 * chunk * a.vocab
    return 12.0 * min(int(ce_chunk), tokens) * a.vocab + 6.0 * tokens * a.hidden


def shared_inputs(a: Arch, tokens: int) -> float:
    dims = {a.head_dim}
    if a.family == "gemma4" and "full_attention" in a.kinds:
        dims.add(_int(a.text, "global_head_dim", default=a.head_dim))
    out = 4.0 * tokens * sum(dims)
    if "sliding_attention" in a.kinds:
        out += float(tokens) * tokens  # the sliding window's T x T mask
    return out


def lora_params(a: Arch, cfg_lora) -> int:
    rank = int(cfg_lora.rank)
    n = 0
    for kind in a.kinds:
        lins, _ = layer_linears(a, kind)
        n += sum(rank * (x.fan_in + x.fan_out) for x in lins if _wrapped(x, cfg_lora))
    return n + len(_head_modules(cfg_lora)) * rank * (a.vocab + a.hidden)


def per_format(a: Arch, cfg, base_format: str, tokens: int) -> dict:
    """The estimate's parts (bytes) for one base format at `tokens`; see the module docstring."""
    mem, lcfg = cfg.memory, cfg.lora
    tile = int(mem.tile_mlp or 0)
    layer_w = []
    for kind in a.kinds:
        lins, experts = layer_linears(a, kind)
        norms = 2 * (2 * a.hidden + 2 * a.head_dim)
        layer_w.append(sum(linear_bytes(x, base_format) for x in lins) + 2.0 * experts + norms)
    swap = min(int(mem.block_swap or 0), a.layers)
    on_card = layer_w[swap:] + sorted(layer_w[:swap], reverse=True)[:min(swap, 2)]
    emb = a.vocab * a.hidden * 2.0 * (1 if a.tied else 2)
    pli = int(a.text.get("hidden_size_per_layer_input") or 0)
    if pli:
        emb += int(a.text.get("vocab_size_per_layer_input") or a.vocab) * a.layers * pli * 2.0
    n_lora = lora_params(a, lcfg)
    kinds = sorted(set(a.kinds))
    trans = {k: layer_transient(a, k, tokens, tile) for k in kinds}
    worst = max(trans.values())
    head_lora = "lm_head" in _head_modules(lcfg)
    head = head_transient(a, tokens, loss="chunked" if head_lora else str(mem.loss), ce_chunk=int(mem.ce_chunk))
    offload = bool(mem.activation_offload)
    inputs = a.layers * tokens * a.hidden * 2.0
    kept = 0.0 if mem.keep_blocks == "auto" else min(int(mem.keep_blocks), a.layers - swap) * KEPT_FRACTION * worst
    parts = {
        "layer_weights": sum(on_card),
        "embeddings_and_head": emb,
        "lora_and_optimizer": n_lora * float(LORA_BYTES),
        "shared_inputs": shared_inputs(a, tokens),
        "transient": max(worst, head),
        "offload_prefetch": 2 * tokens * a.hidden * 2.0 if offload else 0.0,
        "checkpointed_inputs": 0.0 if offload else inputs,
        "kept_layers": kept,
    }
    peak = sum(parts.values())
    return {"parts": parts, "peak": peak, "weights": sum(layer_w) + emb, "lora_params": n_lora,
            "transient_layer": worst, "transient_head": head, "transient_by_kind": trans,
            "pinned_inputs": inputs if offload else 0.0, "pinned_weights": sum(layer_w[:swap])}


def slack(peak_bytes: float) -> float:
    return max(SLACK_MIN_GB * GiB, SLACK_FRACTION * peak_bytes)


def fits(peak_bytes: float, *, card_free_gb: float | None, limit_gb: float | None) -> bool:
    """The estimate plus the allocator's slack under vram_limit_gb, and plus the CUDA context within the card's free
    memory (REFERENCE_CARD_GB without a card and without a limit)."""
    alloc = peak_bytes + slack(peak_bytes)
    if limit_gb is not None and alloc > float(limit_gb) * GiB:
        return False
    if card_free_gb is not None:
        return alloc + CONTEXT_GB * GiB <= float(card_free_gb) * GiB
    if limit_gb is None:
        return alloc + CONTEXT_GB * GiB <= REFERENCE_CARD_GB * GiB
    return True


# ------------------------------------------------------------------------------------------------ the helper's card
def helper_estimate(a: Arch, cfg, fmt: str, tokens: int) -> dict:
    """The evaluation helper's card in Train + helper (module docstring): bytes. The base at `fmt` (every layer on the
    card, the embeddings and head), the LoRA's fp32 factors only, the KV cache of every attention layer for `tokens`
    (2 x kv heads x head dim x 2 bytes per token; a linear-attention layer keeps a fixed state, not counted), and the
    larger of one layer's no-gradient forward (the hidden states, the attention projections and the MLP's gate / up
    outputs of `tokens`, bf16: a coarse figure, not measured) and the loss head's transient (Liger's, measured on the
    training side) plus the shared rotary tables. Returns {peak, parts: {weights, lora, kv_cache, transient,
    shared_inputs}}."""
    r = per_format(a, cfg, fmt, tokens)
    n_attn = sum(1 for k in a.kinds if k != "linear_attention")
    kv = n_attn * 2.0 * a.kv_heads * a.head_dim * 2.0 * tokens
    proj = (a.heads + 2 * a.kv_heads) * a.head_dim
    layer = 2.0 * tokens * (4 * a.hidden + proj + 3 * a.intermediate)
    head = head_transient(a, tokens, loss=str(cfg.memory.loss), ce_chunk=int(cfg.memory.ce_chunk))
    parts = {"weights": r["weights"], "lora": r["lora_params"] * 4.0, "kv_cache": kv, "transient": max(layer, head),
             "shared_inputs": shared_inputs(a, tokens)}
    return {"peak": sum(parts.values()), "parts": parts}


# ------------------------------------------------------------------------------------------------ two cards
def card_cap_bytes(free_gb: float | None, limit_gb: float | None, context_gb: float = CONTEXT_GB) -> float:
    """What the allocator may hold on a card: memory.vram_limit_gb, and the free memory less the CUDA context; with
    neither known a reference 16 GB card. The same rule `fits` applies."""
    caps = []
    if limit_gb is not None:
        caps.append(float(limit_gb) * GiB)
    if free_gb is not None:
        caps.append((float(free_gb) - context_gb) * GiB)
    if not caps:
        caps.append((REFERENCE_CARD_GB - context_gb) * GiB)
    return min(caps)


def max_peak_bytes(cap_bytes: float) -> float:
    """The largest estimated peak whose peak + slack stays within `cap_bytes` (the inverse of `slack`)."""
    return min(cap_bytes - SLACK_MIN_GB * GiB, cap_bytes / (1.0 + SLACK_FRACTION))


def _layer_weight(a: Arch, kind: str, base_format: str) -> float:
    lins, experts = layer_linears(a, kind)
    return sum(linear_bytes(x, base_format) for x in lins) + 2.0 * experts + 2 * (2 * a.hidden + 2 * a.head_dim)


def _layer_lora_params(a: Arch, kind: str, cfg_lora) -> int:
    rank = int(cfg_lora.rank)
    return sum(rank * (x.fan_in + x.fan_out) for x in layer_linears(a, kind)[0] if _wrapped(x, cfg_lora))


def split_for(cfg, config: dict, free_gb: list[float | None], *, base_format: str | None = None,
              tokens: int | None = None, context_gb: float = CONTEXT_GB) -> dict:
    """The Split-mode computation for given free memory per card position (GiB; None = unknown), from the model's
    config.json dict. The trainer calls it at run time with each card's measured free memory, the Fit planner from
    nvidia-smi: the same parts, so the plan and the run agree. memory.vram_limit_gb caps every card; `context_gb=0`
    when the free memory was measured after the CUDA context existed. A manual cfg.gpus.split_plan is used when given
    (its cuda:N names are nvidia-smi indices: cfg.gpus.devices maps them to positions), else assign.split_layers.

        {"assignment": [card position per layer], "ranges": ["0-21", "22-39"], "fits": bool, "reason": str,
         "per_card": [{"position", "layers" (range text), "n_layers", "estimate_gb" (peak + allocator slack),
                       "budget_gb" (what the allocator may hold there), "fits", "fixed_gb", "layers_gb"}]}

    Per card: its layers' weights and LoRA/AdamW bytes, the worst layer's backward transient, the offload prefetch,
    the shared inputs and the allocator's slack; on the primary (position 0) also the embeddings, the head (and its
    LoRA) and the loss head's transient where that is larger. A numeric keep_blocks counts on every card (at most its
    layers). Raises nothing for "does not fit": fits is False and `reason` has the numbers (the assignment is then the
    most even cut, or [] for a manual plan that is malformed)."""
    from rulzllm.multi import assign

    a = arch_of(config)
    fmt = base_format or cfg.model.base_format
    tokens = int(tokens or cfg.data.max_tokens)
    return _split(a, cfg, fmt, tokens, list(free_gb), assign, context_gb=context_gb)


def _split(a: Arch, cfg, fmt: str, tokens: int, frees: list[float | None], assign, *,
           context_gb: float = CONTEXT_GB) -> dict:
    mem, lcfg = cfg.memory, cfg.lora
    k = len(frees)
    limit = mem.vram_limit_gb
    tile = int(mem.tile_mlp or 0)
    offload = bool(mem.activation_offload)
    kinds = sorted(set(a.kinds))
    worst = max(layer_transient(a, kd, tokens, tile) for kd in kinds)
    head_lora = "lm_head" in _head_modules(lcfg)
    head = head_transient(a, tokens, loss="chunked" if head_lora else str(mem.loss), ce_chunk=int(mem.ce_chunk))
    emb = a.vocab * a.hidden * 2.0 * (1 if a.tied else 2)
    pli = int(a.text.get("hidden_size_per_layer_input") or 0)
    if pli:
        emb += int(a.text.get("vocab_size_per_layer_input") or a.vocab) * a.layers * pli * 2.0
    extra_lora = len(_head_modules(lcfg)) * int(lcfg.rank) * (a.vocab + a.hidden)
    layer_bytes = []
    for kd in a.kinds:
        layer_bytes.append(_layer_weight(a, kd, fmt) + _layer_lora_params(a, kd, lcfg) * float(LORA_BYTES)
                           + (0.0 if offload else tokens * a.hidden * 2.0))  # checkpointed inputs stay on the card
    common = shared_inputs(a, tokens) + (2 * tokens * a.hidden * 2.0 if offload else 0.0)
    keep = None if mem.keep_blocks == "auto" else int(mem.keep_blocks)
    kept_one = KEPT_FRACTION * worst  # a kept layer's saved activations
    fixed = []  # without kept layers
    for p in range(k):
        if p == 0:  # the primary: embeddings, head (and its LoRA), and the loss head's transient where it is larger
            fixed.append(common + max(worst, head) + emb + extra_lora * float(LORA_BYTES))
        else:
            fixed.append(common + worst)
    caps = [card_cap_bytes(fr, limit, context_gb) for fr in frees]
    # the cut stays conservative: it charges a numeric keep_blocks in full on every card, because it does not yet know
    # how many layers a card gets; the per-card figures below charge min(keep_blocks, that card's layers)
    budgets = [max_peak_bytes(c) - f - (keep or 0) * kept_one for c, f in zip(caps, fixed)]
    n = a.layers
    skip = ""
    assignment: list[int] = []
    if int(a.text.get("num_kv_shared_layers") or 0) > 0:
        skip = "Split does not support models with KV-shared layers (num_kv_shared_layers > 0): use Two copies or one card"
    elif n < k:
        skip = f"{n} layers cannot go on {k} cards"
    else:
        plan = str(cfg.gpus.split_plan or "").strip()
        try:
            if plan:
                assignment = assign.plan_assignment(plan, n, k, list(cfg.gpus.devices))
            else:
                assignment = assign.balanced_cut(layer_bytes, budgets)
        except assign.SplitError as e:
            skip = str(e)
    used = [0.0] * k
    counts = [0] * k
    for b, p in zip(layer_bytes, assignment):
        used[p] += b
        counts[p] += 1
    ranges = assign.format_ranges(assignment, k) if assignment else [""] * k
    per_card = []
    for p in range(k):
        fixed[p] += min(keep, counts[p]) * kept_one if keep else 0.0
        peak = fixed[p] + used[p]
        need = peak + slack(peak)
        per_card.append({"position": p, "layers": ranges[p], "n_layers": counts[p], "estimate_gb": _gb(need),
                         "budget_gb": _gb(caps[p]), "fits": bool(assignment) and need <= caps[p],
                         "fixed_gb": _gb(fixed[p]), "layers_gb": _gb(used[p])})
    reason = skip
    if not reason and assignment:
        devices = list(cfg.gpus.devices)
        rooms = [max_peak_bytes(c) - f for c, f in zip(caps, fixed)]
        reason = assign.check_budgets(layer_bytes, rooms, assignment, devices)
        if reason:
            reason = (f"{reason}; the cards give {', '.join(f'{_gb_text(r)} (GPU {d})' for d, r in zip(devices, rooms))} "
                      f"for layers after their fixed parts")
    ok = bool(assignment) and not reason and all(c["fits"] for c in per_card)
    return {"assignment": assignment, "ranges": ranges, "per_card": per_card, "fits": ok, "reason": reason}


def _gb_text(x: float) -> str:
    return f"{x / GiB:.2f} GiB"


# ------------------------------------------------------------------------------------------------ reading the model
def _read_json(path: Path) -> dict:
    try:
        return json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, ValueError) as e:
        raise FitPlanError(f"cannot read {path}: {e}") from e


def _safetensors_params(files: list[Path]) -> int | None:
    """Parameter count from the safetensors headers (the first 8 bytes and the JSON header: no tensor is read)."""
    total = 0
    for f in files:
        try:
            with open(f, "rb") as fh:
                (n,) = struct.unpack("<Q", fh.read(8))
                if n > 100_000_000:
                    return None
                header = json.loads(fh.read(n).decode("utf-8"))
        except (OSError, ValueError, struct.error):
            return None
        for k, v in header.items():
            if k != "__metadata__" and isinstance(v, dict):
                total += math.prod(int(x) for x in v.get("shape") or [])
    return total


def _bytes_per_param(config: dict) -> int:
    dt = str(text_config(config).get("torch_dtype") or text_config(config).get("dtype") or config.get("torch_dtype")
             or config.get("dtype") or "bfloat16")
    return 4 if "32" in dt else 2


def read_model(cfg_model) -> tuple[dict, int | None, str]:
    """(config.json, the checkpoint's parameter count or None, where it came from) for model.path at model.revision.
    A local folder: its files; a hub repo: config.json and model.safetensors.index.json only (hf_hub_download)."""
    path, revision = str(cfg_model.path), getattr(cfg_model, "revision", None)
    p = Path(path)
    if p.is_dir():
        if not (p / "config.json").is_file():
            raise FitPlanError(f"{p} has no config.json: not a model folder")
        config = _read_json(p / "config.json")
        index = p / "model.safetensors.index.json"
        if index.is_file():
            total = (_read_json(index).get("metadata") or {}).get("total_size")
            params = int(total) // _bytes_per_param(config) if total else None
            return config, params, "safetensors index"
        params = _safetensors_params(sorted(p.glob("*.safetensors")))
        return config, params, "safetensors headers" if params else "config"
    if p.exists():
        raise FitPlanError(f"model.path {path} is a file; give the model folder or a Hugging Face repo id")
    from rulzllm.source import folder_like, no_folder

    if folder_like(path):
        raise FitPlanError(no_folder(path))
    from huggingface_hub import hf_hub_download

    kw = {"revision": str(revision)} if revision else {}
    try:
        config = _read_json(Path(hf_hub_download(repo_id=path, filename="config.json", **kw)))
    except FitPlanError:
        raise
    except Exception as e:  # noqa: BLE001  (offline, no such repo, gated ...)
        raise FitPlanError(f"cannot get config.json of {path}{'@' + revision if revision else ''}: "
                           f"{type(e).__name__}: {e}") from e
    try:
        index = _read_json(Path(hf_hub_download(repo_id=path, filename="model.safetensors.index.json", **kw)))
        total = (index.get("metadata") or {}).get("total_size")
        return config, (int(total) // _bytes_per_param(config) if total else None), "safetensors index"
    except Exception:  # noqa: BLE001  (a single-file repo has no index: the count comes from the config)
        return config, None, "config"


def query_cards() -> list[dict]:
    """The cards nvidia-smi lists (read only), GiB; [] without nvidia-smi or on any error."""
    try:
        p = subprocess.run(["nvidia-smi", "--query-gpu=index,name,memory.total,memory.used", "--format=csv"],
                           capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=20)
    except (OSError, subprocess.SubprocessError):
        return []
    if p.returncode != 0:
        return []
    return parse_cards(p.stdout)


def parse_cards(text: str) -> list[dict]:
    """nvidia-smi's CSV (header `index, name, memory.total [MiB], memory.used [MiB]`) as [{index, name, total_gb,
    used_gb, free_gb}]."""
    rows = list(csv.reader(io.StringIO(text), skipinitialspace=True))
    out = []
    for r in rows[1:]:
        if len(r) < 4:
            continue
        try:
            total = float(r[2].split()[0]) / 1024
            used = float(r[3].split()[0]) / 1024
            out.append({"index": int(r[0]), "name": r[1].strip(), "total_gb": round(total, 2),
                        "used_gb": round(used, 2), "free_gb": round(total - used, 2)})
        except (ValueError, IndexError):
            continue
    return out


# ------------------------------------------------------------------------------------------------ the plan
def _gb(x: float) -> float:
    return round(float(x) / GiB, 2)


def _ladder(max_tokens: int) -> list[int]:
    return [int(max_tokens)] + [t for t in TOKEN_LADDER if t < int(max_tokens)]


def _mode_fits(a: Arch, cfg, fmt: str, tokens: int, mode: str, frees: list[float | None]) -> bool:
    """Whether the config's model at `fmt` and `tokens` fits the chosen cards in `mode`: one card (the first), a whole
    copy on every card (two_copies), or the layers divided over the cards (split)."""
    limit = cfg.memory.vram_limit_gb
    if mode == "split" and len(frees) > 1:
        from rulzllm.multi import assign

        return _split(a, cfg, fmt, tokens, frees, assign)["fits"]
    peak = per_format(a, cfg, fmt, tokens)["peak"]
    return all(fits(peak, card_free_gb=f, limit_gb=limit) for f in (frees if mode == "two_copies" else frees[:1]))


def _modes_allowed(cfg) -> list[str]:
    """The config's mode first, then (with two cards chosen) the other two-card modes: two_copies before split. Last,
    for a model on both cards, the primary card alone (train_helper's training card is judged as one card already)."""
    first = cfg.gpus.mode
    if len(cfg.gpus.devices) < 2:
        return [first]
    other = [m for m in ("two_copies", "split") if m != first]
    if int(cfg.memory.block_swap or 0) > 0:  # config refuses split with block_swap (M5): never suggest it
        other = [m for m in other if m != "split"]
    return [first] + other + (["one"] if first in ("two_copies", "split") else [])


def suggest(a: Arch, cfg, *, frees: list[float | None], limit_gb: float | None = None) -> dict:
    """The first (length, base format, mode) that fits: the config's length, then shorter ones; at each, the config's
    base_format then int8 then 4bit; for each of those, the config's mode first and then (with two cards) two_copies,
    then split, then the primary card alone."""
    order = [cfg.model.base_format] + [f for f in ("int8", "4bit") if f != cfg.model.base_format]
    modes = _modes_allowed(cfg)
    for tokens in _ladder(cfg.data.max_tokens):
        for fmt in order:
            for mode in modes:
                if not _mode_fits(a, cfg, fmt, tokens, mode, frees):
                    continue
                if tokens == int(cfg.data.max_tokens) and fmt == cfg.model.base_format and mode == modes[0]:
                    why = "the config fits as it is"
                elif tokens == int(cfg.data.max_tokens):
                    why = (f"{cfg.model.base_format} does not fit at {tokens} tokens; {fmt} does"
                           if fmt != cfg.model.base_format else f"{fmt} fits at {tokens} tokens")
                else:
                    why = f"nothing fits at {cfg.data.max_tokens} tokens; {fmt} fits at {tokens}"
                if mode != modes[0]:
                    alone = f" on GPU {cfg.gpus.devices[0]} alone" if mode == "one" else ""
                    why += f" with gpus.mode {mode}{alone} (not {modes[0]})"
                return {"base_format": fmt, "max_tokens": tokens, "mode": mode, "fits": True, "reason": why}
    # config refuses split with block_swap: the way out is a smaller model, or block swap on one card
    way_out = ("use a smaller model, or gpus.mode one with memory.block_swap" if cfg.gpus.mode == "split"
               else "try memory.block_swap or a smaller model")
    return {"base_format": None, "max_tokens": None, "mode": None, "fits": False,
            "reason": f"no base format fits even at {_ladder(cfg.data.max_tokens)[-1]} tokens: {way_out}"}


def _suggest_without_plan(a: Arch, cfg, *, frees: list[float | None], limit_gb: float | None, bad: str) -> dict:
    """suggest() for a manual gpus.split_plan that does not fit, or that is malformed (`bad` says how): the layers cut
    automatically, and the reason says what is wrong with the plan and when it has to go."""
    auto = replace(cfg, gpus=replace(cfg.gpus, split_plan=""))
    sug = suggest(a, auto, frees=frees, limit_gb=limit_gb)
    fmt, tokens, mode, why = sug["base_format"], sug["max_tokens"], sug["mode"], sug["reason"]
    if sug["fits"]:
        if (fmt, tokens, mode) == (cfg.model.base_format, int(cfg.data.max_tokens), "split"):
            why = ("correct gpus.split_plan, or clear it: the automatic cut fits" if bad else
                   "the layers of gpus.split_plan do not fit; clear it: the automatic cut fits")
        elif mode != "split" or not _mode_fits(a, cfg, fmt, tokens, "split", frees):  # (else the plan fits there)
            why += "; clear gpus.split_plan"
    return {**sug, "reason": f"{bad}; {why}" if bad else why}


def _select_cards(cfg, cards: list[dict]) -> tuple[list[dict | None], list[str]]:
    """The nvidia-smi rows of cfg.gpus.devices, by index (None where the card is not listed), and the warnings."""
    by_index = {int(c["index"]): c for c in cards}
    sel = [by_index.get(int(d)) for d in cfg.gpus.devices]
    warnings = []
    for d, c in zip(cfg.gpus.devices, sel):
        if c is None and (cards or cfg.gpus.mode != "one"):
            warnings.append(f"gpus.devices lists card {d}, which nvidia-smi does not show: its memory is unknown, "
                            f"so a 16 GB card ({REFERENCE_CARD_GB} GiB usable) or memory.vram_limit_gb stands in")
    return sel, warnings


def estimate(cfg, *, cards: list[dict] | None = None, model: tuple[dict, int | None, str] | None = None) -> dict:
    """The plan of a RunConfig (module docstring). `cards` (nvidia-smi's) and `model` (read_model's answer) are read
    when not given."""
    from rulzllm import config as rcfg
    from rulzllm.multi import assign

    config, ckpt_params, params_source = model if model is not None else read_model(cfg.model)
    from rulzllm.source import quantized_already

    why = quantized_already(config)
    if why:
        raise FitPlanError(f"model.path {cfg.model.path}: {why}")
    a = arch_of(config)
    cards = query_cards() if cards is None else cards
    tokens = int(cfg.data.max_tokens)
    limit = cfg.memory.vram_limit_gb
    mode = cfg.gpus.mode
    sel, warnings = _select_cards(cfg, cards)
    frees: list[float | None] = [c["free_gb"] if c else None for c in sel]
    first, first_free = sel[0], frees[0]
    if limit is not None:
        budget = min(float(limit), first_free) if first_free is not None else float(limit)
        source = "memory.vram_limit_gb" + (f" (card {first['index']} has {first_free} GiB free)" if first else "")
    elif first:
        budget, source = first_free, f"card {first['index']} ({first['name']}) free memory"
    else:
        budget, source = REFERENCE_CARD_GB, f"a 16 GB card ({REFERENCE_CARD_GB} GiB usable): no card visible"
    if a.family not in MEASURED:
        warnings.append(f"{a.family or 'this model family'} has no M0 measurement: Qwen3's coefficients are used")
    if a.moe:
        warnings.append("MoE: routed experts are counted unquantized and untrained (MoE is not trained before M8); "
                        "the expert compute is a rough guess")
    if int(a.text.get("hidden_size_per_layer_input") or 0) or int(a.text.get("num_kv_shared_layers") or 0):
        warnings.append("per-layer input embeddings are counted; KV-shared and double-wide layers are not modelled")
    if str(cfg.memory.loss) != "liger":
        warnings.append("memory.loss chunked: its head memory is a rough guess (Liger's was measured)")
    two_warn = rcfg.two_copies_warning(cfg)
    if two_warn:
        warnings.append(two_warn)
    if mode == "split" and int(a.text.get("num_kv_shared_layers") or 0) > 0:
        warnings.append("gpus.mode split refuses models with KV-shared layers (num_kv_shared_layers > 0)")
    copies = 2 if mode == "two_copies" else 1
    helper = None
    if mode == "train_helper":  # devices[1] is the evaluation helper's card; devices[0] trains as one card
        hr = helper_estimate(a, cfg, cfg.model.base_format, tokens)
        h_fits = fits(hr["peak"], card_free_gb=frees[1], limit_gb=limit)
        helper = {"index": int(cfg.gpus.devices[1]), "name": sel[1]["name"] if sel[1] else None, "free_gb": frees[1],
                  "fits": h_fits, "card_gb_estimate": _gb(hr["peak"] + slack(hr["peak"]) + CONTEXT_GB * GiB),
                  "peak_gb_estimate": _gb(hr["peak"]), "context_tokens": tokens,
                  "parts": {k: _gb(v) for k, v in hr["parts"].items()}}
        if not h_fits:
            warnings.append(f"gpus.mode train_helper: the helper card (GPU {helper['index']}) is not expected to hold "
                            f"{cfg.model.base_format} weights and the longest probe or pair at {tokens} tokens "
                            f"(about {helper['card_gb_estimate']} GiB needed, "
                            f"{'unknown' if frees[1] is None else f'{frees[1]} GiB'} free): the run trains on, but "
                            f"the helper may run out of memory")
    out_formats = {}
    n_lora = 0
    splits: dict[str, dict] = {}
    for fmt in FORMATS:
        r = per_format(a, cfg, fmt, tokens)
        n_lora = r["lora_params"]
        card_need = r["peak"] + slack(r["peak"]) + CONTEXT_GB * GiB
        if mode == "split":
            splits[fmt] = _split(a, cfg, fmt, tokens, frees, assign)
            fits_mode = splits[fmt]["fits"]
        elif mode == "two_copies":
            fits_mode = all(fits(r["peak"], card_free_gb=f, limit_gb=limit) for f in frees)
        else:
            fits_mode = fits(r["peak"], card_free_gb=first_free, limit_gb=limit)
        out_formats[fmt] = {
            "weights_gb": _gb(r["weights"]), "peak_gb_estimate": _gb(r["peak"]),
            "card_gb_estimate": _gb(card_need), "pinned_ram_gb": _gb(r["pinned_inputs"] * copies + r["pinned_weights"]),
            "fits_one_card": fits(r["peak"], card_free_gb=first_free, limit_gb=limit), "fits_mode": fits_mode,
            "parts": {k: _gb(v) for k, v in r["parts"].items()},
            "transient_layer_gb": _gb(r["transient_layer"]), "transient_head_gb": _gb(r["transient_head"]),
        }
    card_rows = []
    for c in cards:
        card_rows.append({**c, "fits": {fmt: fits(per_format(a, cfg, fmt, tokens)["peak"], card_free_gb=c["free_gb"],
                                                  limit_gb=limit) for fmt in FORMATS}})
    base = cfg.model.base_format
    per_card, assignment, ranges = [], [], []
    for p, (dev, c) in enumerate(zip(cfg.gpus.devices, sel)):
        row = {"index": int(dev), "name": c["name"] if c else None, "free_gb": frees[p], "fits": None,
               "card_gb_estimate": out_formats[base]["card_gb_estimate"], "layers": None}
        if mode == "split":
            sp = splits[base]["per_card"][p]
            row.update(fits=sp["fits"], layers=sp["layers"], n_layers=sp["n_layers"], budget_gb=sp["budget_gb"],
                       card_gb_estimate=round(sp["estimate_gb"] + CONTEXT_GB, 2))
        elif mode == "train_helper":
            row["role"] = "helper" if p == 1 else "training"
            if p == 1:
                row.update(fits=helper["fits"], card_gb_estimate=helper["card_gb_estimate"])
            else:
                row["fits"] = fits(per_format(a, cfg, base, tokens)["peak"], card_free_gb=frees[p], limit_gb=limit)
        else:
            row["fits"] = fits(per_format(a, cfg, base, tokens)["peak"], card_free_gb=frees[p], limit_gb=limit)
        per_card.append(row)
    if mode == "split":
        assignment, ranges = splits[base]["assignment"], splits[base]["ranges"]
    text_params = sum(sum(x.fan_in * x.fan_out for x in layer_linears(a, k)[0]) + layer_linears(a, k)[1]
                      for k in a.kinds) + a.vocab * a.hidden * (1 if a.tied else 2)
    pli = int(a.text.get("hidden_size_per_layer_input") or 0)
    if pli:
        text_params += int(a.text.get("vocab_size_per_layer_input") or a.vocab) * a.layers * pli
    fits_now = out_formats[base]["fits_mode"]
    own_plan = mode == "split" and bool(str(cfg.gpus.split_plan or "").strip())
    bad_plan = ""  # what is wrong with a malformed plan (no assignment, though the model can be split)
    if own_plan and not assignment and int(a.text.get("num_kv_shared_layers") or 0) == 0:
        bad_plan = splits[base]["reason"]
    if own_plan and not fits_now:
        suggestion = _suggest_without_plan(a, cfg, frees=frees, limit_gb=limit, bad=bad_plan)
    else:
        suggestion = suggest(a, cfg, frees=frees, limit_gb=limit)
    if fits_now:
        advice = None
    elif bad_plan:
        advice = f"The split plan cannot be used: {suggestion['reason']}."
    elif suggestion["fits"] and (suggestion["base_format"], suggestion["max_tokens"], suggestion["mode"]) == (
            base, tokens, mode):  # only a split plan of the user's own is in the way
        advice = f"As configured it is not expected to fit; {suggestion['reason']}."
    elif suggestion["fits"]:
        change = f"model.base_format {suggestion['base_format']} with data.max_tokens {suggestion['max_tokens']}"
        if suggestion["mode"] != mode:
            change += f" and gpus.mode {suggestion['mode']}"
        if suggestion["mode"] == "one":  # (config refuses mode one with two cards)
            change += f" with gpus.devices [{int(cfg.gpus.devices[0])}]"
        if own_plan and "clear gpus.split_plan" in suggestion["reason"]:
            change += " and gpus.split_plan empty"
        advice = f"As configured it is not expected to fit; {change} should."
    else:
        advice = f"As configured it is not expected to fit; {suggestion['reason']}."
    tps = int(cfg.train.tokens_per_step)
    step_hint = {"tokens_per_step": tps, "max_tokens": tokens,
                 "min_samples_per_step": max(1, tps // max(tokens, 1)),  # full-length samples that fit a step
                 "suggested_tokens_per_step": 2 * tokens if mode == "two_copies" and tps < 2 * tokens else None}
    return {
        "ok": True, "model": str(cfg.model.path), "revision": getattr(cfg.model, "revision", None),
        "family": a.family, "model_type": a.model_type, "layers": a.layers, "hidden": a.hidden,
        "intermediate": a.intermediate, "vocab": a.vocab, "tied": a.tied, "layer_kinds": a.kind_counts(),
        "params_b": round((ckpt_params or text_params) / 1e9, 2), "params_source": params_source if ckpt_params
        else "config", "params_b_text": round(text_params / 1e9, 2),
        "max_tokens": tokens, "tile_mlp": int(cfg.memory.tile_mlp or 0), "base_format": base,
        "lora_params": n_lora, "per_format": out_formats,
        "budget_gb": round(float(budget), 2), "budget_source": source,
        "fits": fits_now, "advice": advice, "suggestion": suggestion,
        "mode": mode, "devices": [int(d) for d in cfg.gpus.devices], "copies": copies, "per_card": per_card,
        "helper": helper,
        "assignment": assignment, "ranges": ranges, "split_reason": splits[base]["reason"] if mode == "split" else "",
        "step_hint": step_hint,
        "cards": card_rows, "confidence": "low" if warnings and (a.family not in MEASURED or a.moe) else "medium",
        "warnings": warnings, "note": NOTE,
    }


def _write(path: Path | None, data: dict) -> None:
    if path is None:
        return
    import os
    import uuid

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f"{path.name}.{os.getpid()}-{uuid.uuid4().hex[:8]}.tmp")
    try:
        tmp.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
        os.replace(tmp, path)
    finally:
        if tmp.exists():
            tmp.unlink()


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m rulzllm.fitplan", description=(__doc__ or "").splitlines()[0])
    ap.add_argument("config", type=Path, help="run config (YAML)")
    ap.add_argument("--out", type=Path, default=None, help="also write the plan to this JSON file")
    a = ap.parse_args(argv)
    from rulzllm import config as rcfg

    try:
        plan = estimate(rcfg.load(a.config))
    except Exception as e:  # noqa: BLE001  (one line on stderr, exit 1)
        known = isinstance(e, (FitPlanError, rcfg.ConfigError, OSError, ValueError))
        msg = str(e) if known and str(e) else f"{type(e).__name__}: {e}"
        print(f"fitplan failed: {msg}", file=sys.stderr)
        try:
            _write(a.out, {"ok": False, "error": msg, "note": NOTE})
        except OSError:
            pass
        return 1
    print(json.dumps(plan, indent=2), flush=True)  # first: a path that cannot be written must not cost the answer
    try:
        _write(a.out, plan)
    except OSError as e:
        print(f"fitplan: could not write {a.out}: {e}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
