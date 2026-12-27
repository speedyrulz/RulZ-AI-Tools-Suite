"""Minimal LoRA for Linear layers with ComfyUI- or diffusers-compatible export, plus "extra" LoRAs (e.g. turbo /
step-distill adapters) that are applied only while sampling, and a training adapter: a frozen LoRA applied only while
training (the extras off), never saved (Fizgig's Qwen-Image 2.1 adapter keeps that model's LoRAs from collapsing).

Export key formats (Arch.lora_format):

  comfy  accepted by ComfyUI's LoRA loader for any model whose state-dict keys are "diffusion_model.<module>.weight"
    diffusion_model.<module>.lora_down.weight   [rank, in]
    diffusion_model.<module>.lora_up.weight     [out, rank]
    diffusion_model.<module>.alpha              scalar
  peft   diffusers / PEFT (pipe.load_lora_weights, transformer.load_lora_adapter); FIBO 2.0 uses it
    transformer.<module>.lora_A.weight          [rank, in]
    transformer.<module>.lora_B.weight          [out, rank]
    + "lora_adapter_metadata" (the PEFT LoraConfig, prefixed "transformer.") in the file metadata
  comfy_ab  the alpha-less layout ai-toolkit and diffusion-pipe write for MiniMax H3 (and musubi-tuner, ComfyUI and
         diffusers' MiniMaxH3LoraLoaderMixin read): no alpha, so alpha = rank; alpha / rank is folded into lora_B
    diffusion_model.<module>.lora_A.weight      [rank, in]
    diffusion_model.<module>.lora_B.weight      [out, rank]

  folded ComfyUI's and diffusers' loaders at once, for a family whose module names are the ones ComfyUI keeps under
         "diffusion_model." and diffusers converts (FLUX 3 Klein and FLUX.2 Klein: BFL's names; diffusers refuses .alpha keys there)
    diffusion_model.<module>.lora_A.weight      [rank, in]
    diffusion_model.<module>.lora_B.weight      [out, rank], already times alpha / rank: no .alpha key
    + "rulztrainer_lora_alpha" (JSON {module: alpha}) in the metadata, so a resume continues at the trained alpha

Effective delta = (alpha / rank) * up @ down in comfy and peft; lora_B @ lora_A (scale 1) in folded and comfy_ab.

LoKr (network_type "lokr"): the delta is a Kronecker product kron(w1, w2) with w1 [a, b] small (a, b the largest
divisors of out / in that are <= lokr_factor, the LyCORIS convention) and w2 [c, d] = [out / a, in / b] full-matrix,
applied without materializing the product. Keys <stem>.lokr_w1, .lokr_w2, .alpha (1: no scaling, as ComfyUI reads
full-matrix factors), with the comfy prefix or the peft one ("transformer.", which ComfyUI maps for Krea 2);
diffusers has no LoKr loader. w1 starts kaiming-uniform and w2 at zero, so the delta is 0 at step 0 and both get
gradients from step 1. Fizgig's measured default is factor 8 (its highest likeness; ~1/64 of the weight size).

OFT (network_type "oft", LyCORIS diag-OFT as ComfyUI's weight adapter reads it): instead of adding to a layer, it
rotates the layer's output channels in blocks: oft_blocks [n, b, b] with n * b = out (b the largest divisor of out
<= oft_block_size), Q = blocks - blocks^T (skew-symmetric), R = (I + Q)(I - Q)^-1 (Cayley, orthogonal) and the
merged weight R^T W per block; the bias is not rotated. oft_constraint > 0 (COFT) caps the Frobenius norm of Q and
is saved as the .alpha key, which ComfyUI reads as that cap. Blocks start at zero (R = I). Applied to the frozen
layer's output, so it works on quantized weights as they are.

BOFT (network_type "boft", LyCORIS butterfly OFT as ComfyUI's boft.py reads it; the math is in boft.py): OFT in
boft_stages stages, oft_blocks [m, n, b, b] (b the largest even divisor of out <= oft_block_size that leaves n
divisible by 2**(m - 1); a layer that cannot have all stages gets fewer, logged once). Each stage rotates the
channels after a shuffle, so the stages together mix channels across 2**(m - 1) blocks; the file keys are OFT's
(<stem>.oft_blocks, but 4-D) plus an always-present <stem>.alpha (the cap, 0.0 for none: boft.py reads a missing
alpha as an error and leaves the layer unpatched). ComfyUI applies R, not R^T, and the strength blends each stage.

OFT + LoRA (network_type "oftlora"): an OFT rotation and a plain LoRA trained together on the same layers. The forward is
y = W x + b; out = y + m (R - I)^T (y - b) + m s up(down(x)): the rotation acts on the frozen output (as plain OFT does)
and the LoRA, scaled by s = alpha / rank, is added unrotated; one multiplier m scales both. Both start as the identity (the
blocks at zero, lora_up at zero). The file is ONE safetensors whose every key carries a prefix: "rz_oft." + the key a plain
OFT file would hold (<stem>.oft_blocks [n, b, b], and <stem>.alpha, the COFT cap, only when constraint > 0) and "rz_lora." +
the key a plain LoRA file of the run's lora_format would hold. Stripping the two prefixes gives a plain OFT file and a plain
LoRA file; ComfyUI's stock loaders read none of the prefixed keys (they patch nothing, and log them as not loaded), which is
intended: ComfyUI's load_lora hands one .alpha per stem to every adapter and keeps only the last matching adapter, so the
two halves could not share keys. Readers detect the kind by the prefixes, not by the metadata (rulztrainer_network
"oftlora", rulztrainer_oftlora_layout "1" say it too). No lora_adapter_metadata is written (diffusers cannot load it) and
kohya is refused.

OFT + LoKr, LoRA + LoKr and OFT + LoRA + LoKr (network_type "oftlokr" / "loralokr" / "oftloralokr"): the same idea over a
set of parts (combined.py has the tables: COMBINED_PARTS, the layout of each kind and the prefix of each part). Parts apply
in the order OFT, LoRA, LoKr; with y = W x + b and the multiplier m:
    out = y + m (R - I)^T (y - b)       (an OFT part, exactly oftlora's)
            + m s up(down(x))           (a LoRA part, s = alpha / rank)
            + m kron(w1, w2) x          (a LoKr part, scale 1 always: its file says .alpha 1.0)
Neither added change is rotated. Every part starts as the identity (blocks zero, lora_up zero, lokr_w2 zero; lora_down and
lokr_w1 kaiming-uniform), so every tensor gets gradients from step 1. A kind without a LoRA part has no alpha / rank at
all (scale 1). The merged weight, which ComfyUI reproduces: W' = W + m_oft (R - I)^T W + m_lora s up @ down + m_lokr
kron(w1, w2). The file is ONE safetensors whose keys are "rz2_oft." / "rz2_lora." / "rz2_lokr." + the key a plain file of
that part holds (layout "2": a second prefix family on purpose, so the OFT + LoRA Loader node 1.17.0 refuses these files
instead of applying part of them); OFT + LoRA keeps layout 1 and the "rz_" prefixes byte for byte. Metadata:
rulztrainer_network = the kind, rulztrainer_oftlora_layout = "1" or "2". Readers detect the kind from the prefixes and
refuse a file they do not know (combined.classify). ComfyUI: the "RulZ OFT + LoRA + LoKr Loader" node (formerly "RulZ OFT +
LoRA Loader"; ComfyUI-RulZnodes 1.18.0 or later reads all four kinds), strength per part. None has run on real weights.

LoHa and GLoRA (network_type "loha" / "glora"; LyCORIS, read by ComfyUI as they are): lycoris_kinds.py has their math,
shapes, init and keys. Both are scaled by alpha / rank like a LoRA.

DeLoRA (network_type "delora", Bini et al. 2025 as PEFT 0.22.0 has it; delora.py): trained as three tensors per layer
(delora_A [r, in], delora_B [out, r], delora_lambda [1]) with the base weight's column norms fixed in a buffer, saved as
an exact plain LoRA at scale 1 (export_factors: down = A * w_norm, up = B * s). A "converted" kind: its file holds the
change only, so a run resumes from a state folder's adapter_native.safetensors, never from the LoRA file.

PSOFT (network_type "psoft", psoft.py): an r x r orthogonal transform inside each layer's top-r singular directions, saved
as a plain LoRA of rank r (a CONVERTED_KIND: rulztrainer_network "lora", rulztrainer_trained_as says what trained it).

DoRA (dora: true, on LoRA, LoKr, LoHa or GLoRA; weight-decomposed): the merged weight is W' = V * diag(m / ||V||_col) with
V = W + delta and the norm per input column, i.e. the layer sees its input scaled by g = m / ||V||_col. ComfyUI's
weight_decompose normalizes by the merged weight only on this input axis (on the output axis it divides by the
original W's norm), so the input axis is the one a file must use to load the same: <stem>.dora_scale [1, in]. m starts
at ||W||_col (g = 1 at step 0). The norm is recomputed every forward from the dequantized weight and, as the DoRA
paper suggests, kept out of the gradient. diffusers / PEFT cannot read this axis: DoRA files load in ComfyUI and here.
"""
from __future__ import annotations

import json
import logging
import math
from contextlib import contextmanager
from pathlib import Path
from types import SimpleNamespace
from typing import Callable, Iterable

import torch
from safetensors import safe_open
from safetensors.torch import load_file
from torch import nn

from . import combined as CB
from . import delora as delora_mod
from . import hra
from . import lycoris_kinds as LY
from . import psoft as _psoft
from .atomic import save_safetensors
from .boft import boft_delta, boft_shape

log = logging.getLogger("rulztrainer")

COMFY_PREFIX = "diffusion_model."
PEFT_PREFIX = "transformer."
LORA_FORMATS = ("comfy", "peft", "folded", "comfy_ab", "kohya")
FOLDED_ALPHA_KEY = "rulztrainer_lora_alpha"  # folded files: {module: alpha} the lora_B weights were multiplied by
# the metadata save_lora writes from the tensors it saves (kind, alpha, layout): a caller's copy of another file's
# description (post-hoc EMA keeps the newest checkpoint's) never carries these over
FORMAT_META_KEYS = ("rulztrainer_network", "ss_network_module", "ss_network_args", "rulztrainer_dora",
                    "lora_adapter_metadata", FOLDED_ALPHA_KEY, "rulztrainer_alpha", "rulztrainer_trained_as",
                    "rulztrainer_oftlora_layout")
OFT_PREFIX = CB.PREFIXES["1"]["oft"]  # an OFT + LoRA file's key prefixes (layout 1, see the module docstring): the OFT
LORA_PREFIX = CB.PREFIXES["1"]["lora"]  # half and the LoRA half; combined.py has every kind's prefixes (layout 2 has "rz2_")
OFTLORA_LAYOUT = "1"  # rulztrainer_oftlora_layout of an OFT + LoRA file: the version of that layout ("2" for the LoKr kinds)
# peft 0.21 LoraConfig fields: diffusers rebuilds the adapter config from the file metadata with LoraConfig(**these)
PEFT_CONFIG_TEMPLATE = {
    "alora_invocation_tokens": None,
    "alpha_pattern": {},
    "arrow_config": None,
    "auto_mapping": None,
    "base_model_name_or_path": None,
    "bias": "none",
    "corda_config": None,
    "ensure_weight_tying": False,
    "eva_config": None,
    "exclude_modules": None,
    "fan_in_fan_out": False,
    "inference_mode": False,
    "init_lora_weights": True,
    "kasa_config": None,
    "layer_replication": None,
    "layers_pattern": None,
    "layers_to_transform": None,
    "loftq_config": {},
    "lora_alpha": 16,
    "lora_bias": False,
    "lora_dropout": 0.0,
    "lora_ga_config": None,
    "megatron_config": None,
    "megatron_core": "megatron.core",
    "modules_to_save": None,
    "monteclora_config": None,
    "peft_type": "LORA",
    "peft_version": "0.21.2",
    "qalora_group_size": 16,
    "r": 16,
    "rank_pattern": {},
    "revision": None,
    "target_modules": [],
    "target_parameters": None,
    "task_type": None,
    "trainable_token_indices": None,
    "use_bdlora": None,
    "use_dora": False,
    "use_qalora": False,
    "use_rslora": False,
    "velora_config": None
}
SAVE_DTYPES = {"bf16": torch.bfloat16, "fp16": torch.float16, "fp32": torch.float32}


KINDS = ("lora", "lokr", "oft", "boft") + LY.KINDS + ("delora", "psoft", "hra") + CB.COMBINED_KINDS  # LoHa and GLoRA:
#                                                                                 lycoris_kinds.py; DeLoRA: delora.py;
#                                                                                 PSOFT: psoft.py; HRA: hra.py;
#                                                                                 combined kinds: combined.py
CONVERTED_KINDS = ("delora", "psoft", "hra")  # trained as their own tensors, saved as the plain LoRA that holds the same
#                                               change
_PART_TENSORS = {"oft": ("oft_blocks",), "lora": ("lora_down", "lora_up"), "lokr": ("lokr_w1", "lokr_w2")}  # a combined
#                                                                      kind's parts (combined.py) as tensor names
PARTS = {"lora": ("lora_down", "lora_up"), "lokr": ("lokr_w1", "lokr_w2"), "oft": ("oft_blocks",),
         "boft": ("oft_blocks",), **LY.PARTS, "delora": ("delora_A", "delora_B", "delora_lambda"),
         "psoft": ("psoft_rot", "psoft_vb", "psoft_va"), "hra": ("hra_u",),
         **{kind: tuple(t for part in parts for t in _PART_TENSORS[part]) for kind, parts in CB.COMBINED_PARTS.items()}}
DORA_KINDS = ("lora", "lokr") + LY.KINDS  # DoRA decomposes an added delta; OFT and BOFT rotate, HRA reflects (DeLoRA:
#                                           refused; OFT + LoRA: refused, its rotation acts on the frozen output)
SCALED_KINDS = ("lora",) + CB.combined_with("lora") + LY.KINDS  # the kinds whose change is scaled by alpha / rank (LoKr,
#                                      OFT, BOFT, DeLoRA, PSOFT and HRA train at scale 1; DeLoRA's strength is its lambda; a
#                                      combined kind with a LoRA part scales that part only: the rotation has no alpha and a
#                                      LoKr part is applied at scale 1; OFT + LoKr has no LoRA part, so it is not here)
ROTATION_KINDS = ("oft", "boft")  # rotate the layer's output and add nothing (use only where that is the meaning; OFT +
#                                   LoRA rotates AND adds, so it is not here)


def _unknown_kind(kind) -> ValueError:
    return ValueError(f"network_type must be one of {KINDS}, got {kind!r}")


def mark_block_stack(p: torch.Tensor) -> torch.Tensor:
    """The marker optimizers read to tell a rotation parameter from a convolution weight: the attribute
    `rz_block_stack` on the oft_blocks Parameter. OFT's [n, b, b] and BOFT's [m, n, b, b] are stacks of b x b matrices
    (Muon orthogonalizes each on its own); a 4-D fine-tune weight [out, in, kh, kw] is one matrix (out x the rest).
    Set when the wrapper is built and again where optimizers get their parameters (a deep copy drops attributes)."""
    p.rz_block_stack = True
    return p
DORA_EPS = torch.finfo(torch.float32).eps  # what ComfyUI adds to the norm (it patches in fp32)


def factorization(n: int, factor: int) -> tuple[int, int]:
    """(small, large) with small * large == n and small the largest divisor of n that is <= factor (LyCORIS)."""
    factor = max(1, int(factor))
    for cand in range(min(factor, n), 0, -1):
        if n % cand == 0:
            return cand, n // cand
    return 1, n


_FROZEN = {"depth": 0, "round": 0}  # frozen_adapters(): nesting depth and render round


@contextmanager
def frozen_adapters():
    """While samples and probes render the adapters do not change, so DoRA computes each layer's norm once per round
    instead of on every denoising step (training forwards, with gradients on, always recompute it)."""
    _FROZEN["round"] += 1
    _FROZEN["depth"] += 1
    try:
        yield
    finally:
        _FROZEN["depth"] -= 1


def oft_shape(out_features: int, block: int) -> tuple[int, int]:
    """(blocks, block size) of an OFT layer: the block size the largest divisor of out_features <= block."""
    size, n = factorization(out_features, block)
    return n, size


def oft_rotation(blocks: torch.Tensor, constraint: float = 0.0) -> torch.Tensor:
    """The orthogonal blocks R [n, b, b] from oft_blocks, as ComfyUI computes them: Q = blocks - blocks^T, its
    Frobenius norm capped at `constraint` when that is > 0, R = (I + Q)(I - Q)^-1 (in fp32)."""
    q = blocks.float() - blocks.float().transpose(1, 2)
    if constraint > 0:
        norm = q.norm() + 1e-8
        q = torch.where(norm > constraint, q * (constraint / norm), q)
    eye = torch.eye(q.shape[-1], device=q.device, dtype=q.dtype)
    # (I + Q)(I - Q)^-1 = (I - Q)^-1 (I + Q): the two commute. solve_ex without its error check: inv checked for a
    # singular matrix on the host, a GPU sync in every OFT layer's forward and recomputation (I - Q with Q skew-symmetric
    # is never singular)
    return torch.linalg.solve_ex(eye - q, eye + q, check_errors=False)[0]


def dense_weight(base: nn.Module) -> torch.Tensor:
    """A frozen layer's weight [out, in] as a plain tensor (a quantized one dequantized), for DoRA's norms."""
    if hasattr(base, "dequantized"):
        return base.dequantized(torch.float32)
    return base.weight.detach().float()


def plain_kind(kind: str) -> str:
    """The kind a run's saved file is read as: a converted kind's file is a plain LoRA."""
    return "lora" if kind in CONVERTED_KINDS else kind


def is_combined_key(key: str) -> bool:
    """A tensor key of a combined file (any layout, any part's prefix, known or not: combined.KEY_START)."""
    return CB.is_combined_key(key)


is_oftlora_key = is_combined_key  # (its name before the LoKr kinds: an OFT + LoRA file's key, either half's prefix)


def combined_file_error(path, keys, meta: dict | None = None) -> str | None:
    """Why a file's keys are not a well-formed combined file (None when they are, or when it is no such file): an unknown
    prefix, both layouts' keys, a key without a prefix, a set of parts no kind has, a metadata layout this version does not
    know (combined.classify)."""
    return CB.file_error(path, keys, meta)


oftlora_file_error = combined_file_error


def split_combined(state: dict, path="", meta: dict | None = None):
    """(kind, {part: tensors with that part's prefix stripped}) of a combined file: for each part the keys a plain file of
    it holds. None for a file without the prefixes. Raises ValueError for a malformed one (combined.classify)."""
    return CB.split(state, path, meta)


def split_oftlora(state: dict, path="") -> tuple[dict, dict] | None:
    """(OFT half, LoRA half) of an OFT + LoRA file's tensors, each with its prefix stripped: the keys a plain OFT file and
    a plain LoRA file hold. None for a file without the prefixes (not a combined file). Raises ValueError for a malformed
    one (combined.classify). A combined file of another kind gives the halves it has ({} for a missing one)."""
    got = split_combined(state, path)
    if got is None:
        return None
    return got[1].get("oft", {}), got[1].get("lora", {})


def read_metadata_or_none(path) -> dict | None:
    try:
        return read_metadata(path)
    except Exception:  # noqa: BLE001 (not a file we can open: the keys alone decide)
        return None


def refuse_oftlora_file(state, path, what: str) -> None:
    """Raise for a combined file (OFT + LoRA, OFT + LoKr, LoRA + LoKr, OFT + LoRA + LoKr) read as `what` (a sampling-only
    LoRA, a training adapter): its parts are read together and an OFT part acts on the frozen output, neither of which
    these loaders do; they would find none of its prefixed keys and attach nothing."""
    if any(is_combined_key(k) for k in state):
        got = CB.classify(path, state, read_metadata_or_none(path))  # (a malformed file raises its own message)
        kind = got[0]
        raise ValueError(f"{Path(str(path)).name} is {CB.named(kind)} file ({CB.prefix_list(kind)} keys): it "
                         f"cannot be used as {what}; only {CB.named(kind)} run (network_type {kind}) or "
                         f"{CB.node_text(kind)} in ComfyUI reads it")


def unprefixed_keys(keys) -> list[str]:
    """Keys with a combined file's prefixes stripped (the plain keys of every part, together), others as they are."""
    return [CB.strip_prefix(k) for k in keys]


def meta_kind(kind: str) -> str:
    """The kind whose numbers a file's ss_network_dim / ss_network_alpha hold: a combined kind without a LoRA part
    (OFT + LoKr: no rank, no alpha) writes the rotation's block size and constraint, as a plain OFT file does; any other
    kind is its own."""
    return "oft" if CB.is_combined(kind) and not CB.has_part(kind, "lora") else kind


def combined_parts(kind) -> tuple:
    return CB.parts_of(kind)


def has_part(kind, part: str) -> bool:
    """Whether the adapter kind holds the plain part "oft", "lora" or "lokr": a combined kind by its parts, and the plain
    kinds by themselves (OFT only "oft", LoRA only "lora", LoKr only "lokr")."""
    return CB.has_part(kind, part) or kind == part


def adapter_label(kind: str, rank: int = 16, alpha: float = 16.0, factor: int = 8, block: int = 32,
                  dora: bool = False, constraint: float = 0.0, stages: int = 2, delora_lambda: float = 15.0) -> str:
    """One adapter setup in words, for logs and the review: "LoRA rank 16, alpha 16 + DoRA", "OFT block 32",
    "BOFT block 32, 2 stages", "DeLoRA rank 16, lambda 15", "OFT + LoRA block 32, rank 16, alpha 16", "LoRA + LoKr rank 16,
    alpha 16, factor 8"."""
    if CB.is_combined(kind):  # "OFT + LoRA block 32, rank 16, alpha 16", "OFT + LoKr block 32, factor 8", ...
        words = []
        if CB.has_part(kind, "oft"):
            words.append(f"block {block}" + (f", constraint {constraint:g}" if constraint > 0 else ""))
        if CB.has_part(kind, "lora"):
            words.append(f"rank {rank}, alpha {alpha:g}")
        if CB.has_part(kind, "lokr"):
            words.append(f"factor {factor}")
        return f"{CB.display_name(kind)} " + ", ".join(words)
    if kind == "delora":
        return f"DeLoRA rank {rank}, lambda {delora_lambda:g}"
    if kind == "hra":
        return f"HRA rank {rank}"
    if kind == "oft":
        return f"OFT block {block}" + (f", constraint {constraint:g}" if constraint > 0 else "")
    if kind == "boft":
        return (f"BOFT block {block}, {stages} stages" + (f", constraint {constraint:g}" if constraint > 0 else ""))
    if kind == "psoft":
        return f"PSOFT rank {rank} (saved as LoRA rank {rank})"
    if kind == "lokr":
        text = f"LoKr factor {factor}"
    elif kind == "lora" or kind in LY.KINDS:
        text = f"{LY.LABEL.get(kind, 'LoRA')} rank {rank}, alpha {alpha:g}"
    else:
        raise _unknown_kind(kind)
    return text + (" + DoRA" if dora else "")


def lokr_update(x: torch.Tensor, w1: torch.Tensor, w2: torch.Tensor) -> torch.Tensor:
    """kron(w1 [a, b], w2 [c, d]) applied to x [..., b * d] -> [..., a * c] without materializing the product:
    kron(w1, w2)[i * c + k, j * d + l] = w1[i, j] * w2[k, l] (torch.kron's layout, which ComfyUI reads)."""
    a, b = w1.shape
    c, d = w2.shape
    t = x.reshape(*x.shape[:-1], b, d) @ w2.t()  # [..., b, c]
    out = torch.einsum("...jk,ij->...ik", t, w1)  # [..., a, c]
    return out.reshape(*x.shape[:-1], a * c)


def _apply_extras(x, out, extras, extra_biases):
    for e in extras:
        if len(e) == 3:  # (down, up, scale): a LoRA
            kind, first, second, scale = "lora", *e
        else:
            kind, first, second, scale = e
        # non_blocking: a block-swapped layer's extras wait in pinned RAM (stage_extras); a blocking upload would sync
        # the stream once per tensor per layer per denoising step
        first, second = first.to(x.device, x.dtype, non_blocking=True), second.to(x.device, x.dtype, non_blocking=True)
        if kind == "lora":
            update = nn.functional.linear(nn.functional.linear(x, first), second)
        elif kind == "lokr":
            update = lokr_update(x, first, second)
        else:
            raise ValueError(f"a sampling-only extra is a LoRA or a LoKr, not {kind!r}")
        out = out + (update * scale if scale != 1.0 else update)
    for bias, scale in extra_biases:
        bias = bias.to(out.device, out.dtype, non_blocking=True)
        out = out + (bias * scale if scale != 1.0 else bias)
    return out


class HullBackward(torch.autograd.Function):
    """The LoRA's two linears for one batch, with Hull's region gains in the backward (design section 5.1). The forward
    and the gradients autograd gets are the plain ones; on the side the sink receives each factor's gained excess and
    face part, sum (w - 1) d h^T and sum face d h^T over the tokens. A custom Function because its saved x and h go
    through activation checkpointing's saved-tensor hooks like autograd's own (a backward hook on the output would
    have to keep them alive), and because the gains are ctx attributes, so a block's recompute leaves them alone."""

    @staticmethod
    def forward(ctx, x, a, b, arm):
        h = nn.functional.linear(x, a)
        ctx.save_for_backward(x, h, a, b)
        ctx.arm = arm
        return nn.functional.linear(h, b)

    @staticmethod
    def backward(ctx, du):
        x, h, a, b = ctx.saved_tensors
        sink, pa, pb, extra, face = ctx.arm
        dh = du @ b
        grad_b = (du.mT @ h).sum(0)
        grad_a = (dh.mT @ x).sum(0)
        grad_x = dh @ a if ctx.needs_input_grad[0] else None
        e = extra[:, :, None]
        ex_b, ex_a = ((du * e).mT @ h).sum(0), ((dh * e).mT @ x).sum(0)
        fa_b = fa_a = None
        if face is not None:
            f = face[:, :, None]
            fa_b, fa_a = ((du * f).mT @ h).sum(0), ((dh * f).mT @ x).sum(0)
        sink(pa, pb, ex_a, ex_b, fa_a, fa_b)
        return grad_x, grad_a, grad_b, None


def image_span(lay: dict, n_tok: int):
    """Where a layer's input of n_tok tokens holds the image tokens under the model's layout (the alignment Taps'):
    (start, count, grid), or None when it holds none of them. The layout's "img" counts latent cells (16 px), which
    are the image tokens of a 1x1-patch family; a family whose token is a patch of several cells (Wan 2.2, PAN 2: 2 x 2
    cells) adds "tokens" (rows, columns, cell rows, cell columns per token), so the count is its tokens and `grid` that
    tuple, for cells_to_tokens. An input of exactly that many tokens is the image tokens alone (a separate image
    stream); a longer one holds them from the layout's start."""
    i0, n_img = lay["img"]
    grid = lay.get("tokens")
    if grid is not None:
        n_img = grid[0] * grid[1]
    if n_tok == n_img:
        return 0, n_img, grid
    if n_tok < i0 + n_img:
        return None
    return i0, n_img, grid


def cells_to_tokens(m: torch.Tensor | None, grid, how: str) -> torch.Tensor | None:
    """A mask or gain map over the latent cells (row-major, the regions' grid) pooled onto the image tokens of `grid`
    (image_span): "any" a token is in when any of its cells is (face and body masks), "mean" its cells' mean (Hull's
    gains). Unchanged without a grid; None when the map is not that grid's cells."""
    if m is None or grid is None:
        return m
    hp, wp, ph, pw = grid[:4]
    if len(grid) > 4 and m.numel() == grid[4] * grid[5] and m.numel() != hp * ph * wp * pw:
        # an odd latent grid the model padded to whole tokens (circularly, wrapping its first rows and columns): the
        # map is padded the same way, so each token pools the cells the model put in it
        oh, ow = grid[4], grid[5]
        m = nn.functional.pad(m.reshape(1, 1, oh, ow).to(torch.float32), (0, wp * pw - ow, 0, hp * ph - oh),
                              mode="circular").flatten()
    if m.numel() != hp * ph * wp * pw:
        return None
    g = m.reshape(hp, ph, wp, pw).to(torch.float32)
    return (g.amax(dim=(1, 3)) > 0).flatten() if how == "any" else g.mean(dim=(1, 3)).flatten()


def mark_text_inputs(modules) -> None:
    """Mark the layers a model feeds its text tokens alone (rz_text_input): the face tap and Hull's region gains skip
    them, as a token count cannot tell text from image (Wan 2.2's 512 text tokens are the image tokens of a 512 x 1024
    picture). Set on whatever sits there, so it holds once a LoRA wraps the layer."""
    for m in modules:
        if not getattr(m, "rz_text_input", False):
            m.rz_text_input = True


class HullArm:
    """One batch's region gains on the image tokens, one tensor per sample (None: no gains on that sample): `extra`
    w - 1 and `face` the face tokens' mask, row-major over the cells. `layout` is the alignment Taps' current layout
    and `sink` the optimizer's add_excess. tokens() lays them over a layer's input: text tokens get no gain, a text-only
    input is left to plain autograd."""

    def __init__(self, extra: list, face: list, layout, sink):
        self.extra, self.face, self.layout, self.sink = extra, face, layout, sink
        self.cache: dict = {}

    def tokens(self, x: torch.Tensor):
        lay = self.layout()
        if lay is None or x.ndim != 3 or not torch.is_grad_enabled():
            return None
        count, n_tok = x.shape[:2]
        span = image_span(lay, n_tok)
        if span is None:
            return None
        i0, n_img, grid = span
        key = (x.device, x.dtype, lay["sample"], count, n_tok, i0, grid)
        if key not in self.cache:
            self.cache[key] = self._lay(x, lay["sample"], i0, n_img, grid)
        return self.cache[key]

    def _lay(self, x: torch.Tensor, first: int, i0: int, n_img: int, grid=None):
        count, n_tok = x.shape[:2]
        extra, face, any_face = None, None, False
        for j in range(count):
            e = self.extra[first + j] if first + j < len(self.extra) else None
            e = cells_to_tokens(e, grid, "mean")  # a token's gain: its cells' mean
            if e is None or e.numel() != n_img:
                continue
            if extra is None:
                extra, face = x.new_zeros(count, n_tok), x.new_zeros(count, n_tok)
            extra[j, i0:i0 + n_img] = e.to(x.device, x.dtype)
            f = cells_to_tokens(self.face[first + j], grid, "any")
            if f is not None:
                # asked of the map where it lives (the regions are built on the CPU), not of the GPU copy: no wait for
                # the device when a new layout is cached
                any_face = any_face or bool(f.any())
                face[j, i0:i0 + n_img] = f.to(x.device, x.dtype)
        if extra is None:
            return None
        return extra, face if any_face else None


def arm_hull(injected: dict, arm: HullArm | None) -> None:
    """Hull's region gains for the batch about to be forwarded; None disarms."""
    for m in injected.values():
        m.hull_arm = arm


class LoRALinear(nn.Module):
    """Wraps a Linear (plain or QuantLinear) with a trainable adapter in fp32: a LoRA pair (kind "lora"), a LoKr
    Kronecker pair ("lokr"), OFT rotation blocks ("oft"), BOFT's butterfly stages ("boft", oft_blocks 4-D), LoHa's
    two Hadamard pairs or GLoRA's four factors (lycoris_kinds.py), DeLoRA's normalized pair (delora.py) or PSOFT's
    r x r rotation in a frozen SVD basis (psoft.py), with DoRA's magnitude (dora_scale) on the DORA_KINDS when `dora`
    is on; plus frozen extras (sampling-only LoRA / LoKr / LoHa files). The inactive kinds' tensors are empty; a
    configuration race switches kinds on the same wrapper (set_kind)."""

    def __init__(self, base: nn.Module, rank: int, alpha: float, dropout: float = 0.0, trainable: bool = True,
                 kind: str = "lora", factor: int = 8, block: int = 32, constraint: float = 0.0, dora: bool = False,
                 stages: int = 2, delora_lambda: float = delora_mod.DEFAULT_LAMBDA):
        super().__init__()
        if kind not in KINDS:
            raise _unknown_kind(kind)
        self.base = base
        self.in_features, self.out_features = base.in_features, base.out_features
        self.compute_dtype = getattr(base, "compute_dtype", None) or base.weight.dtype
        self._psoft_asked = int(rank)  # (PSOFT clamps the rank to the layer's smaller side; psoft.prepare counts those)
        if kind == "psoft":  # alpha cancels in PSOFT: it is the rank, scale 1 everywhere (export, kohya checks, metadata)
            rank = _psoft.clamp_rank(rank, self.in_features, self.out_features)
            alpha = float(rank)
        self.rank = rank
        self.alpha = alpha
        self.factor = int(factor)
        self.trainable = trainable
        self.lora_down = nn.Linear(self.in_features, rank, bias=False)
        self.lora_up = nn.Linear(rank, self.out_features, bias=False)
        self.lora_down.float()
        self.lora_up.float()
        a, c = factorization(self.out_features, self.factor)  # out = a * c, in = b * d
        b, d = factorization(self.in_features, self.factor)
        self.lokr_w1 = nn.Parameter(torch.empty(a, b))
        self.lokr_w2 = nn.Parameter(torch.empty(c, d))
        for part in LY.ALL_PARTS:  # LoHa / GLoRA tensors (empty until that kind is active)
            setattr(self, part, nn.Parameter(torch.empty(0, 0)))
        self.block, self.constraint, self.stages = int(block), float(constraint), int(stages)
        self.dora = bool(dora) and kind in DORA_KINDS
        self.oft_blocks = mark_block_stack(nn.Parameter(torch.empty(*self.adapter_shapes("oft")["oft_blocks"])))
        self.hra_u = nn.Parameter(torch.empty(0, 0))  # HRA's Householder vectors [in, r] (empty unless kind "hra")
        self.dora_scale = nn.Parameter(torch.empty(self.in_features if self.dora else 0))
        # DeLoRA (delora.py): empty on every other kind; w_norm (the frozen weight's column norms) is a buffer, so
        # moves, block swap and model splits carry it, and None unless the kind is delora
        self.delora_A = nn.Parameter(torch.empty(0, self.in_features))
        self.delora_B = nn.Parameter(torch.empty(self.out_features, 0))
        self.delora_lambda = nn.Parameter(torch.empty(0))
        self.delora_init = float(delora_lambda)
        self.register_buffer("delora_w_norm", None, persistent=False)
        # PSOFT (psoft.py): the trainable r x r rotation and magnitude vectors (empty while inactive) and the frozen SVD
        # basis (buffers: they travel with block swap, model splits and .to; made by psoft.prepare, never here)
        self.psoft_cfg = dict(_psoft.DEFAULTS)
        self.psoft_rot = nn.Parameter(torch.empty(0, 0))
        self.psoft_vb = nn.Parameter(torch.empty(0))
        self.psoft_va = nn.Parameter(torch.empty(0))
        self.register_buffer("psoft_A", torch.empty(0), persistent=False)
        self.register_buffer("psoft_B", torch.empty(0), persistent=False)
        self.w_col_norm: torch.Tensor | None = None  # ||W|| per input column (CPU fp32), DoRA's starting magnitude
        self.dropout = nn.Dropout(dropout) if dropout > 0 else nn.Identity()
        self.kind = kind
        self.init_adapter()
        self.scale = self.alpha / self.rank if kind in SCALED_KINDS else 1.0
        self.set_kind(kind)
        for p in self.adapter_params().values():
            p.requires_grad_(trainable)
        self.multiplier = 1.0
        # module dropout (module_dropped): a plain attribute, never saved, 1.0 outside the context; the forward's
        # strength is multiplier x drop_scale (0: the frozen layer alone, 1/(1-p): a kept module). Separate from
        # multiplier, which training code sets to 0 and back (set_multiplier, switched_off)
        self.drop_scale = 1.0
        # extras: ("lora", down [r,in], up [out,r], scale) or ("lokr", w1, w2, scale) (3-tuples: a LoRA), applied
        # only when extras_enabled; extra_biases: (bias offset [out], scale), a file's diff_b entries, likewise
        self.extras: list[tuple] = []
        self.extra_biases: list[tuple[torch.Tensor, float]] = []
        self.extras_enabled = False
        # guidance_extras: LoRA entries that act only in a sample's text-free guidance pass (guidance_pass), while the
        # extras are on (Ideogram 4's unconditional LoRA); guidance_on: such a pass is running
        self.guidance_extras: list[tuple] = []
        self.staged_guidance: list[tuple] | None = None
        self.guidance_on = False
        # while the extras are on: their copies on the frozen layer's device in the compute dtype (stage_extras),
        # so a render does not upload and cast them on every forward; the CPU originals above stay as they are
        self.staged_extras: list[tuple] | None = None
        self.staged_biases: list[tuple[torch.Tensor, float]] | None = None
        # the training adapter (attach_training_adapter): down [r, in] and up [out, r] (its scale folded in) in the
        # compute dtype, applied while the extras are off; buffers, so moves, block swap and model splits carry it
        self.register_buffer("train_down", None, persistent=False)
        self.register_buffer("train_up", None, persistent=False)
        # Keel's face tap (arm_face_tap): per sample of the batch its face tokens' mask over the image tokens (None:
        # no face), the body tokens' the same (the face-and-body version; None: not armed), where the model reports
        # the token layout, and the optimizer's sink for the energies
        self.face_masks: list | None = None
        self.body_masks: list | None = None
        self.face_layout = None
        self.face_sink = None
        self.hull_arm: HullArm | None = None  # Hull's region gains for the batch being forwarded (arm_hull)
        # set by a model whose text tokens go through this layer alone (mark_text_inputs): the face tap and Hull's
        # gains skip it, whatever its token count (a count can equal the image tokens')
        self.rz_text_input = False
        self.fused_lora = False  # fold a plain LoRA into the frozen layer's int8 W8A8 kernels (configure_fused_lora)
        # the same over a native-FP4 nvfp4 layer: its FP4 path, with the stabilizer (configure_nvfp4_fused_lora)
        self.nvfp4_fused_lora = False

    # ---- the adapter API (both kinds)
    def adapter_params(self) -> dict[str, nn.Parameter]:
        """The active kind's tensors by part name: {"lora_down", "lora_up"}, {"lokr_w1", "lokr_w2"} or
        {"oft_blocks"} (OFT and BOFT), plus "dora_scale" with DoRA; a combined kind's: its parts' together."""
        if self.kind == "lora":
            out = {"lora_down": self.lora_down.weight, "lora_up": self.lora_up.weight}
        elif self.kind == "lokr":
            out = {"lokr_w1": self.lokr_w1, "lokr_w2": self.lokr_w2}
        elif self.kind == "hra":
            return {"hra_u": self.hra_u}
        elif self.kind in LY.KINDS:
            out = {part: getattr(self, part) for part in PARTS[self.kind]}
        elif self.kind == "delora":
            return {"delora_A": self.delora_A, "delora_B": self.delora_B, "delora_lambda": self.delora_lambda}
        elif self.kind == "psoft":  # only what trains: the basis is no adapter parameter
            out = {"psoft_rot": self.psoft_rot}
            if self.psoft_cfg["scales"]:
                out.update(psoft_vb=self.psoft_vb, psoft_va=self.psoft_va)
            return out
        elif self.kind in ROTATION_KINDS:
            return {"oft_blocks": self.oft_blocks}
        elif CB.is_combined(self.kind):  # every part's tensors, all trained (never DoRA)
            have = {"oft_blocks": self.oft_blocks, "lora_down": self.lora_down.weight, "lora_up": self.lora_up.weight,
                    "lokr_w1": self.lokr_w1, "lokr_w2": self.lokr_w2}
            return {t: have[t] for t in PARTS[self.kind]}
        else:
            raise _unknown_kind(self.kind)
        if self.dora:
            out["dora_scale"] = self.dora_scale
        return out

    def adapter_shapes(self, kind: str, rank: int | None = None, factor: int | None = None,
                       block: int | None = None, dora: bool | None = None,
                       stages: int | None = None) -> dict[str, tuple]:
        """The tensor shapes of a kind on this layer (rank / factor / block / dora / stages default to the wrapper's;
        BOFT's oft_blocks is 4-D [m, n, b, b], OFT's 3-D [n, b, b])."""
        dora = (self.dora if dora is None else bool(dora)) and kind in DORA_KINDS
        if kind == "lora":
            r = int(rank if rank is not None else self.rank)
            out = {"lora_down": (r, self.in_features), "lora_up": (self.out_features, r)}
        elif kind == "lokr":
            f = int(factor if factor is not None else self.factor)
            a, c = factorization(self.out_features, f)
            b, d = factorization(self.in_features, f)
            out = {"lokr_w1": (a, b), "lokr_w2": (c, d)}
        elif kind == "hra":
            return {"hra_u": (self.in_features, int(rank if rank is not None else self.rank))}
        elif kind in LY.KINDS:
            out = LY.shapes(kind, self.out_features, self.in_features, int(rank if rank is not None else self.rank))
        elif kind == "delora":
            r = int(rank if rank is not None else self.rank)
            return {"delora_A": (r, self.in_features), "delora_B": (self.out_features, r), "delora_lambda": (1,)}
        elif kind == "psoft":
            r = _psoft.clamp_rank(rank if rank is not None else self.rank, self.in_features, self.out_features)
            out = {"psoft_rot": (r, r)}
            if self.psoft_cfg["scales"]:
                out.update(psoft_vb=(r,), psoft_va=(r,))
            return out
        elif kind == "oft":
            n, size = oft_shape(self.out_features, int(block if block is not None else self.block))
            return {"oft_blocks": (n, size, size)}
        elif kind == "boft":
            m, n, size = boft_shape(self.out_features, int(block if block is not None else self.block),
                                    int(stages if stages is not None else self.stages))
            return {"oft_blocks": (m, n, size, size)}
        elif CB.is_combined(kind):  # the plain shapes of each part
            shapes = {}
            for part in CB.parts_of(kind):
                shapes.update(self.adapter_shapes(part, rank, factor, block, False, stages))
            return shapes
        else:
            raise _unknown_kind(kind)
        if dora:
            out["dora_scale"] = (self.in_features,)
        return out

    @torch.no_grad()
    def weight_col_norm(self) -> torch.Tensor:
        """||W|| per input column of the frozen weight (CPU fp32, computed once): DoRA's starting magnitude."""
        if self.w_col_norm is None:
            self.w_col_norm = dense_weight(self.base).norm(dim=0).float().cpu()
        return self.w_col_norm

    def init_parts(self, kind: str, rank: int | None = None, factor: int | None = None, block: int | None = None,
                   dora: bool | None = None, generator=None, stages: int | None = None) -> dict[str, torch.Tensor]:
        """Fresh CPU fp32 weights of a kind on this layer: a LoRA's down and a LoKr's w1 kaiming-uniform, its other
        factor zero (delta 0); OFT and BOFT blocks zero (R = I); DoRA's magnitude ||W|| per input column (scale 1)."""
        out = {}
        for part, shape in self.adapter_shapes(kind, rank, factor, block, dora, stages).items():
            if part in ("lora_down", "lokr_w1", "delora_A"):
                w = torch.empty(shape)
                nn.init.kaiming_uniform_(w, a=math.sqrt(5), generator=generator)
            elif part in LY.ALL_PARTS:
                w = LY.init_parts(kind, {part: shape}, generator)[part]
            elif part == "dora_scale":
                w = self.weight_col_norm().clone()
            elif part == "delora_lambda":
                w = torch.full(shape, self.delora_init)
            elif part in ("psoft_vb", "psoft_va"):  # magnitude vectors start at 1 (R' = R)
                w = torch.ones(shape)
            elif part == "hra_u":
                if shape[1] > self.in_features:
                    raise ValueError(f"HRA rank {shape[1]} is larger than the layer's {self.in_features} input features")
                w = hra.init_u(shape[0], shape[1], generator=generator)
            else:
                w = torch.zeros(shape)
            out[part] = w
        return out

    @torch.no_grad()
    def init_adapter(self, generator=None) -> None:
        """Fresh weights for the active kind (init_parts)."""
        params = self.adapter_params()
        for part, w in self.init_parts(self.kind, generator=generator).items():
            params[part].data = w.to(params[part].device)

    @torch.no_grad()
    def set_kind(self, kind: str, dora: bool | None = None, block: int | None = None,
                 stages: int | None = None) -> None:
        """Make `kind` (with or without DoRA, with this OFT / BOFT block size and BOFT stages) the active adapter; the
        inactive tensors are freed (empty). The active ones keep their data when their shape still fits (OFT's
        3-D blocks never fit BOFT's 4-D), else they are fresh (init)."""
        if kind not in KINDS:
            raise _unknown_kind(kind)
        self.kind = kind
        if block is not None:
            self.block = int(block)
        if stages is not None:
            self.stages = int(stages)
        self.dora = (self.dora if dora is None else bool(dora)) and kind in DORA_KINDS
        if kind == "psoft":  # rank at most the layer's smaller side; alpha is the rank (it cancels), scale 1
            self.rank = _psoft.clamp_rank(self.rank, self.in_features, self.out_features)
            self.alpha, self.scale = float(self.rank), 1.0
        else:
            _psoft.drop_basis(self)  # (a mirror switched away from PSOFT: its fp32 basis is freed)
            self.scale = self.alpha / self.rank if kind in SCALED_KINDS else 1.0  # (alpha / rank for a combined kind's LoRA part too)
        dev = self.lora_down.weight.device
        empty = {"lora_down": (0, self.in_features), "lora_up": (self.out_features, 0), "lokr_w1": (0, 0),
                 "lokr_w2": (0, 0), "oft_blocks": (0, 0, 0), "dora_scale": (0,), **{p: (0, 0) for p in LY.ALL_PARTS},
                 "delora_A": (0, self.in_features), "delora_B": (self.out_features, 0), "delora_lambda": (0,),
                 "psoft_rot": (0, 0), "psoft_vb": (0,), "psoft_va": (0,), "hra_u": (0, 0)}
        tensors = {"lora_down": self.lora_down.weight, "lora_up": self.lora_up.weight, "lokr_w1": self.lokr_w1,
                   "lokr_w2": self.lokr_w2, "oft_blocks": self.oft_blocks, "dora_scale": self.dora_scale,
                   **{p: getattr(self, p) for p in LY.ALL_PARTS},
                   "delora_A": self.delora_A, "delora_B": self.delora_B, "delora_lambda": self.delora_lambda,
                   "psoft_rot": self.psoft_rot, "psoft_vb": self.psoft_vb, "psoft_va": self.psoft_va,
                   "hra_u": self.hra_u}
        want = self.adapter_shapes(kind)
        fresh = self.init_parts(kind) if any(tuple(tensors[p].shape) != s for p, s in want.items()) else {}
        for part, t in tensors.items():
            if part not in want:
                t.data = torch.empty(empty[part], device=dev)
            elif tuple(t.shape) != want[part]:
                t.data = fresh[part].to(dev)
        if kind == "delora":  # the frozen weight's column norms, fixed for the run (a mirror copies the source's)
            if self.delora_w_norm is None or tuple(self.delora_w_norm.shape) != (self.in_features,):
                self.delora_w_norm = self.weight_col_norm().to(dev, torch.float32, copy=True)
        else:
            self.delora_w_norm = None

    @torch.no_grad()
    def set_psoft(self, cfg: dict) -> None:
        """PSOFT's settings (psoft.validate): the magnitude vectors exist or are emptied to match; the basis is kept."""
        cfg = _psoft.validate(cfg)
        if cfg != self.psoft_cfg:
            self.psoft_cfg = cfg
            if self.kind == "psoft":
                self.set_kind("psoft")

    @torch.no_grad()
    def delta_weight(self) -> torch.Tensor:
        """The added weight [out, in] of a LoRA / LoKr / LoHa / GLoRA / DeLoRA / PSOFT in fp32 (its scale applied), as
        ComfyUI merges it."""
        if self.kind == "psoft":
            return _psoft.delta_weight(self)
        if self.kind == "delora":
            return delora_mod.delta(self.delora_A.float(), self.delora_B.float(), self.delora_lambda.float(),
                                    self.delora_w_norm)
        if self.kind == "lora":
            return (self.lora_up.weight.float() @ self.lora_down.weight.float()) * self.scale
        if self.kind == "hra":  # what the exported LoRA adds: W (H - I)
            return hra.weight_change(dense_weight(self.base).to(self.hra_u.device), self.hra_u)
        if self.kind in LY.KINDS:
            return LY.delta_of(self.kind, self.adapter_params(), self.scale,
                               dense_weight(self.base).to(self.dora_scale.device) if self.kind == "glora" else None)
        if self.kind == "lokr":
            return torch.kron(self.lokr_w1.float(), self.lokr_w2.float()) * self.scale
        if CB.is_combined(self.kind):
            if CB.has_part(self.kind, "oft"):
                adds = " and ".join("a " + CB.display_name_of_part(p) for p in CB.parts_of(self.kind) if p != "oft")
                raise ValueError(f"an {self.kind} layer rotates the frozen output and adds {adds}: its change is not one "
                                 "added weight (W' = W + (R - I)^T W + the added parts, per output block), so there is "
                                 "no delta_weight")
            # LoRA + LoKr: a pure added weight, s up @ down + kron(w1, w2) (the LoKr part is never scaled)
            return ((self.lora_up.weight.float() @ self.lora_down.weight.float()) * self.scale
                    + torch.kron(self.lokr_w1.float(), self.lokr_w2.float()))
        raise ValueError(f"a {self.kind} adapter rotates the layer and has no added weight")

    def export_factors(self) -> tuple[torch.Tensor, torch.Tensor]:
        """A converted kind's change as plain LoRA factors (down [r, in], up [out, r]), fp32, the scale folded into up:
        up @ down is delta_weight() and the file holds them at alpha = rank."""
        if self.kind == "delora":
            return delora_mod.factors(self.delora_A.float(), self.delora_B.float(), self.delora_lambda.float(),
                                      self.delora_w_norm)
        if self.kind == "psoft":  # down = A, up = B (R' - I) (psoft.export_factors)
            return _psoft.export_factors(self.adapter_params(), self.psoft_A, self.psoft_B, self.psoft_cfg["scales"],
                                         self.psoft_cfg["orthogonal"])
        if self.kind == "hra":  # W (H - I) from the frozen weight (hra.lora_factors)
            return hra.lora_factors(dense_weight(self.base).to(self.hra_u.device), self.hra_u)
        raise ValueError(f"export_factors: {self.kind} is not a converted kind")

    def dora_input_scale(self) -> torch.Tensor:
        """DoRA's per-input-column scale m / ||W + delta||_col [in]; the norm is computed without gradient (the
        DoRA paper's memory saving), the magnitude m trains. Inside frozen_adapters() without gradients the norm is
        kept for the round (keyed on the weights' storage and version as well)."""
        key = None
        if _FROZEN["depth"] and not torch.is_grad_enabled():
            key = (_FROZEN["round"], *((p.data_ptr(), p._version) for p in self.adapter_params().values()))
            cached = getattr(self, "_dora_norm", None)
            if cached is not None and cached[0] == key:
                return self.dora_scale / cached[1]
        norm = self.merged_col_norm() + DORA_EPS
        self._dora_norm = (key, norm) if key is not None else None
        return self.dora_scale / norm

    @torch.no_grad()
    def merged_col_norm(self) -> torch.Tensor:
        """||W + delta|| per input column [in] (fp32) without forming delta or W + delta: per column
        ||W||^2 + 2 <W, delta> + ||delta||^2, the last two from the delta's factors (a LoRA's up^T W [rank, in]; a
        LoKr's W read as [a, c, b, d] against w1 and w2). One dense fp32 weight per call instead of three."""
        w = dense_weight(self.base).to(self.dora_scale.device)
        w_sq = w.norm(dim=0).square()
        s = self.scale
        if self.kind == "lora":
            up, down = self.lora_up.weight.float(), self.lora_down.weight.float()
            cross = ((up.t() @ w) * down).sum(0) * s
            d_sq = (((up.t() @ up) @ down) * down).sum(0) * (s * s)
        elif self.kind in LY.KINDS:  # no cheap column form: the change is built (no gradient; one dense fp32 [out, in])
            return (w + self.delta_weight()).norm(dim=0)
        elif self.kind == "lokr":
            w1, w2 = self.lokr_w1.float(), self.lokr_w2.float()
            (a, b), (c, d) = w1.shape, w2.shape
            t = torch.einsum("ikjl,ij->kjl", w.reshape(a, c, b, d), w1)  # [c, b, d]: 1/a of the weight
            cross = torch.einsum("kjl,kl->jl", t, w2).reshape(-1) * s
            d_sq = torch.outer(w1.square().sum(0), w2.square().sum(0)).reshape(-1) * (s * s)
        else:
            raise ValueError(f"DoRA works on a LoRA, LoKr, LoHa or GLoRA, not {self.kind}")
        return (w_sq + 2.0 * cross + d_sq).clamp_min(0.0).sqrt()

    def _added(self, x):
        """The LoRA / LoKr / DeLoRA / PSOFT output for input x (scaled, before the multiplier)."""
        if self.kind == "psoft":
            return _psoft.added(self, x)
        if self.kind == "delora":  # the exact factors the file holds: linear(linear(x, A * w_norm), B * s)
            down, up = self.export_factors()
            return nn.functional.linear(nn.functional.linear(self.dropout(x), down.to(x.dtype)), up.to(x.dtype))
        if CB.is_combined(self.kind):  # the added parts, summed (an OFT part is _rotated, not added)
            added = self._lora_added(x) if CB.has_part(self.kind, "lora") else None
            if CB.has_part(self.kind, "lokr"):  # at scale 1 always (self.scale is the LoRA part's alpha / rank)
                u = lokr_update(x, self.lokr_w1.to(x.dtype), self.lokr_w2.to(x.dtype))
                added = u if added is None else added + u
            return added
        if self.kind == "lora":
            return self._lora_added(x)
        if self.kind == "loha":
            u = LY.loha_update(x, *(getattr(self, p).to(x.dtype) for p in LY.PARTS["loha"]))
            return u * self.scale if self.scale != 1.0 else u
        if self.kind == "lokr":
            u = lokr_update(x, self.lokr_w1.to(x.dtype), self.lokr_w2.to(x.dtype))
            return u * self.scale if self.scale != 1.0 else u
        raise ValueError(f"a {self.kind} adapter adds no output through _added")

    def _lora_added(self, x):
        """The LoRA pair's output for input x (dropout, Hull's gains and Keel's face tap as for a plain LoRA; scaled by
        alpha / rank, before the multiplier)."""
        h = self.dropout(x)
        tokens = (self.hull_arm.tokens(h) if self.hull_arm is not None and self.lora_down.weight.requires_grad
                  and not self.rz_text_input else None)  # (gradless: no gains for weights that learn nothing
        # from this batch; a text layer: none either)
        if tokens is not None:
            arm = (self.hull_arm.sink, self.lora_down.weight, self.lora_up.weight, *tokens)
            u = HullBackward.apply(h, self.lora_down.weight.to(h.dtype), self.lora_up.weight.to(h.dtype), arm)
            return u * self.scale if self.scale != 1.0 else u
        h = nn.functional.linear(h, self.lora_down.weight.to(h.dtype))
        u = nn.functional.linear(h, self.lora_up.weight.to(h.dtype))
        if (self.face_sink is not None and u.requires_grad and self.lora_up.weight.requires_grad
                and not self.rz_text_input):
            self._tap_face(h, u)
        return u * self.scale if self.scale != 1.0 else u

    def _glora_out(self, x, m: float | None = None):
        """GLoRA: the frozen layer on x + s a1 a2 x, plus s b1 b2 x (lycoris_kinds.glora_output), s = scale x the
        multiplier: a multiplier m is W + m delta, which is the same with s multiplied by m."""
        s = self.scale * (self.multiplier * self.drop_scale if m is None else m)
        return LY.glora_output(self.base, x, *(getattr(self, p) for p in LY.PARTS["glora"]), s)

    def _tap_face(self, h: torch.Tensor, u: torch.Tensor) -> None:
        """Keel's face-token gain: a hook on this forward's LoRA output hands the optimizer, in the backward, the
        energy of lora_up's gradient from the face tokens and from all tokens over the samples with a face (per
        sample G = du^T h, summed; the face part over its face tokens) and, armed with body masks (the face-and-body
        version), the body tokens' part as a fourth value, over the samples with a face or a body. The image tokens
        are the layout's when the input holds the whole sequence, all of it when it holds the image tokens alone (a
        double-stream block's image side); a text-only input is skipped. Under activation checkpointing
        (non-reentrant) the main forward's hook is the one that fires and the recompute's never does, so a block is
        reported once per backward."""
        lay = self.face_layout() if self.face_layout is not None else None
        masks, bmasks = self.face_masks, self.body_masks
        if lay is None or not masks or h.ndim != 3:
            return
        span = image_span(lay, h.shape[1])
        if span is None:
            return
        i0, n_img, grid = span
        first = lay["sample"]

        def pick(ms):
            per = [ms[first + j] if ms is not None and first + j < len(ms) else None for j in range(h.shape[0])]
            per = [cells_to_tokens(m, grid, "any") for m in per]
            return [m if m is not None and m.numel() == n_img else None for m in per]

        per, per_b = pick(masks), pick(bmasks)
        if grid is not None:  # a token holding face and body cells is a face token, as a cell is one or the other
            per_b = [b & ~m if b is not None and m is not None else b for m, b in zip(per, per_b)]
        if all(m is None and b is None for m, b in zip(per, per_b)):
            return
        hd, sink, p = h.detach(), self.face_sink, self.lora_up.weight
        with_body = bmasks is not None

        def hook(du: torch.Tensor) -> None:
            g = gf = gb = None
            for j, (m, b) in enumerate(zip(per, per_b)):
                if m is None and b is None:
                    continue
                dj, hj = du[j].to(torch.float32), hd[j].to(torch.float32)
                gj = dj.transpose(0, 1) @ hj  # [out, r]: the sample's gradient of lora_up (before the scale)
                g = gj if g is None else g + gj
                dimg, himg = dj[i0:i0 + n_img], hj[i0:i0 + n_img]
                if m is not None:
                    gfj = (dimg * m.to(hj.device, torch.float32)[:, None]).transpose(0, 1) @ himg
                    gf = gfj if gf is None else gf + gfj
                if b is not None:
                    gbj = (dimg * b.to(hj.device, torch.float32)[:, None]).transpose(0, 1) @ himg
                    gb = gbj if gb is None else gb + gbj
            zero = g.new_zeros(())
            ef = gf.pow(2).sum() if gf is not None else zero
            if with_body:
                sink(p, ef, g.pow(2).sum(), gb.pow(2).sum() if gb is not None else zero)
            else:
                sink(p, ef, g.pow(2).sum())

        u.register_hook(hook)

    def _rotated(self, y, multiplier: float):
        """OFT: the frozen output y rotated per block, R^T (y - bias) + bias, as y + (R - I)^T (y - bias); a
        multiplier blends R with the identity (ComfyUI's bypass mode does the same)."""
        rot = oft_rotation(self.oft_blocks, self.constraint)
        rot = rot - torch.eye(rot.shape[-1], device=rot.device, dtype=rot.dtype)
        if multiplier != 1.0:
            rot = rot * multiplier
        bias = self.base.bias
        yb = y - bias.to(y.dtype) if bias is not None else y
        n, size = rot.shape[0], rot.shape[1]
        delta = torch.einsum("knm,...kn->...km", rot.to(y.dtype), yb.reshape(*yb.shape[:-1], n, size))
        return y + delta.reshape(y.shape)

    def _butterfly(self, y, multiplier: float):
        """BOFT: the frozen output y with its channels rotated in stages (boft.py, R not R^T): y + d, d the stages'
        accumulated change of y - bias (the bias is not rotated, as in ComfyUI's merge)."""
        bias = self.base.bias
        yb = y - bias.to(y.dtype) if bias is not None else y
        return y + boft_delta(yb, self.oft_blocks, self.constraint, multiplier)

    @torch.no_grad()
    def stage_extras(self) -> None:
        """Copy the extras to where the frozen layer's weights are, in the compute dtype, once per render round (a
        block-swapped block's weights wait in RAM: its extras stay there too, cast, and stream in with each forward)."""
        dev, dtype = self.base.weight.device, self.compute_dtype
        pin = dev.type == "cpu" and torch.cuda.is_available()

        def place(t):
            t = t.to(dev, dtype)
            if pin:
                try:
                    t = t.pin_memory()
                except RuntimeError:  # no pinned memory left: pageable works too
                    pass
            return t

        self.staged_extras = [(e[0], place(e[1]), place(e[2]), e[3]) if len(e) == 4
                              else ("lora", place(e[0]), place(e[1]), e[2]) for e in self.extras]
        self.staged_guidance = [(e[0], place(e[1]), place(e[2]), e[3]) for e in self.guidance_extras]
        self.staged_biases = [(place(b), s) for b, s in self.extra_biases]

    def unstage_extras(self) -> None:
        self.staged_extras = self.staged_biases = self.staged_guidance = None

    def _live_extras(self, x):
        """The extras a forward applies: the staged copies when they match the attached ones and sit on x's device
        (or in RAM for a swapped block), else the originals (converted per call, as before staging)."""
        staged, biases = self.staged_extras, self.staged_biases
        if staged is None or len(staged) != len(self.extras) or len(biases) != len(self.extra_biases):
            return self.extras, self.extra_biases  # attached or removed since the round started
        ref = staged[0][1] if staged else (biases[0][0] if biases else None)
        if ref is not None and (ref.dtype != x.dtype or (ref.device != x.device and ref.device.type != "cpu")):
            return self.extras, self.extra_biases  # another input dtype, or the model moved since (model.to)
        return staged, biases

    def _live_guidance(self, x):
        """_live_extras for the guidance pass's own entries."""
        staged = self.staged_guidance
        if not staged or len(staged) != len(self.guidance_extras):
            return self.guidance_extras
        ref = staged[0][1]
        if ref.dtype != x.dtype or (ref.device != x.device and ref.device.type != "cpu"):
            return self.guidance_extras
        return staged

    @property
    def weight(self):  # for code that only inspects .weight.dtype / .device
        return self.base.weight

    @property
    def bias(self):
        return self.base.bias

    def fusable(self) -> bool:
        """fused_lora can apply here: a plain LoRA (no DoRA) over an int8 / int8_convrot layer with int8 matmul on.
        (Whether a call takes it also depends on its input: see _fused.)"""
        return (self.kind == "lora" and not self.dora and hasattr(self.base, "forward_lora")
                and getattr(self.base, "fmt", None) in ("int8", "int8_convrot")
                and bool(getattr(self.base, "int8_matmul", False)))

    def fusable_nvfp4(self) -> bool:
        """nvfp4_fused_lora can apply here: a plain LoRA (no DoRA) over an nvfp4 layer with native FP4 matmul on.
        (Whether a call takes it also depends on its input and the GPU: see _fused.)"""
        return (self.kind == "lora" and not self.dora and hasattr(self.base, "forward_lora_nvfp4")
                and getattr(self.base, "fmt", None) == "nvfp4" and bool(getattr(self.base, "nvfp4_matmul", False)))

    def _fused(self, x, m: float | None = None):
        """forward's base + LoRA sum with the LoRA folded into the frozen layer's W8A8 kernels (fused_lora) or its
        native FP4 path (nvfp4_fused_lora), or None where the plain path must run: anything but a plain LoRA, a layer
        not running W8A8 / native FP4 on this input (CPU, a GPU without FP4 tensor cores, bf16 weights, its matmul
        off, a shape it refuses), an input that is not bf16 / fp16, and while the sampling extras, Hull's gains or
        Keel's face tap read the LoRA's own tensors; for nvfp4 also LoRA dropout while it trains (only the int8
        functions take the dropped input)."""
        if not (self.lora_down.weight.shape[0] > 0 and x.dtype in (torch.bfloat16, torch.float16)
                and not self.extras_enabled and self.hull_arm is None and self.face_sink is None):
            return None
        scale = self.scale * (self.multiplier * self.drop_scale if m is None else m)
        dropping = isinstance(self.dropout, nn.Dropout) and self.dropout.training
        if self.fused_lora and self.fusable() and self.base.uses_w8a8(x):
            h = self.dropout(x) if dropping else None
            return self.base.forward_lora(x, h, self.lora_down.weight, self.lora_up.weight, scale)
        if (self.nvfp4_fused_lora and not (dropping and self.dropout.p > 0) and self.fusable_nvfp4()
                and self.base.uses_native_fp4(x)):
            return self.base.forward_lora_nvfp4(x, self.lora_down.weight, self.lora_up.weight, scale)
        return None

    def forward(self, x):
        m = self.multiplier * self.drop_scale  # the strength of this forward (module dropout folds into it)
        if m == 0.0 or not self.trainable:
            out = self.base(x)
        elif self.kind == "oft":
            out = self._rotated(self.base(x), m)
        elif self.kind == "boft":
            out = self._butterfly(self.base(x), m)
        elif CB.is_combined(self.kind):  # y + m (R - I)^T (y - b) + m s up(down(x)) + m kron(w1, w2) x, each part when the
            out = self.base(x)  # kind has it: nothing added is rotated, and the fused LoRA path (base + LoRA together) is
            if CB.has_part(self.kind, "oft"):  # not used
                out = self._rotated(out, m)
            added = self._added(x)
            out = out + (added * m if m != 1.0 else added)
        elif self.kind == "hra":  # W' x with W' = W + s (W H - W): the input rotated by H^T, one frozen call
            shift = hra.input_delta(x, self.hra_u)
            out = self.base(x - (shift * m if m != 1.0 else shift))
        elif self.kind == "glora" and not self.dora:
            out = self._glora_out(x, m)
        elif self.dora:  # W' x = (W + delta)(g x): the frozen layer and the delta both see the scaled input
            h = x * self.dora_input_scale().to(x.dtype)
            if self.kind == "glora":  # (W + delta)(g x), with the strength applied below, so s here is the scale alone
                out = LY.glora_output(self.base, h, *(getattr(self, p) for p in LY.PARTS["glora"]), self.scale)
            else:
                out = self.base(h) + self._added(h)
            if m != 1.0:  # ComfyUI's strength: W + s (W' - W)
                plain = self.base(x)
                out = plain + (out - plain) * m
        elif self.kind in ("lora", "lokr", "loha", "delora", "psoft"):  # (GLoRA without DoRA took its own branch above)
            out = self._fused(x, m) if self.fused_lora or self.nvfp4_fused_lora else None
            if out is None:
                out = self.base(x)
                added = self._added(x)
                out = out + (added * m if m != 1.0 else added)
        else:
            raise _unknown_kind(self.kind)
        if self.extras_enabled:
            out = _apply_extras(x, out, *self._live_extras(x))
            if self.guidance_on:
                out = _apply_extras(x, out, self._live_guidance(x), ())
        elif self.train_down is not None:
            out = out + nn.functional.linear(nn.functional.linear(x, self.train_down.to(x.dtype)),
                                             self.train_up.to(x.dtype))
        return out


def _target_matches(name: str, targets: Iterable[str]) -> bool:
    return name.rsplit(".", 1)[-1] in targets


def parse_blocks(spec: str, n_layers: int) -> list[int] | None:
    """Parse a block spec like "0-41", "10-31,40", "even", "odd"; empty/all -> None (every block)."""
    spec = (spec or "").strip().lower()
    if spec in ("", "all", "*"):
        return None
    out: set[int] = set()
    for part in spec.replace(";", ",").split(","):
        part = part.strip()
        if not part:
            continue
        if part == "even":
            out.update(range(0, n_layers, 2))
        elif part == "odd":
            out.update(range(1, n_layers, 2))
        elif part == "none":
            continue
        elif "-" in part:
            a, b = part.split("-", 1)
            lo, hi = int(a), int(b)
            if lo > hi:
                lo, hi = hi, lo
            out.update(range(max(0, lo), min(n_layers - 1, hi) + 1))
        else:
            i = int(part)
            if 0 <= i < n_layers:
                out.add(i)
    return sorted(out)


def format_blocks(blocks: Iterable[int]) -> str:
    """Compact "0-5,8,10-12" form."""
    bl = sorted(set(blocks))
    if not bl:
        return "none"
    parts, start, prev = [], bl[0], bl[0]
    for b in bl[1:] + [None]:
        if b is not None and b == prev + 1:
            prev = b
            continue
        parts.append(f"{start}-{prev}" if prev > start else str(start))
        if b is not None:
            start = prev = b
    return ",".join(parts)


def backprop_blocks(model: nn.Module, injected: dict, blocks: list[int] | None) -> list[int] | None:
    """The trained blocks as the backward pass sees them: `blocks` when every LoRA sits in the DiT blocks or after
    them (the head), so the blocks before the first trained one stay forward-only; None (every block runs a backward)
    when a LoRA sits before the blocks (Krea's text fusion, the text / patch / timestep projections, MOSS's text
    embedder, FIBO's refiners), since its gradient flows back through all of them."""
    if blocks is None:
        return None
    tail = getattr(model, "split_tail_modules", None)
    after = [model.layers, *(tail() if tail else [m for m in (getattr(model, "final_norm_video", None),
                                                             getattr(model, "final_linear_video", None)) if m])]
    inside = {id(m) for part in after for m in part.modules()}
    return blocks if all(id(mod) in inside for mod in injected.values()) else None


def _wrap(model: nn.Module, name: str, rank: int, alpha: float, dropout: float = 0.0, trainable: bool = True,
          kind: str = "lora", factor: int = 8, block: int = 32, constraint: float = 0.0, dora: bool = False,
          stages: int = 2, delora_lambda: float = delora_mod.DEFAULT_LAMBDA):
    module = model.get_submodule(name)
    if isinstance(module, LoRALinear):
        return module
    if kind == "hra":
        hra.check_rank(rank)
        if rank > getattr(module, "in_features", rank):
            raise ValueError(f"HRA rank {rank} is larger than the {module.in_features} input features of {name}: its "
                             "saved LoRA could not keep that rank; use a lower lora_rank")
    parent_name, _, child = name.rpartition(".")
    parent = model.get_submodule(parent_name) if parent_name else model
    device = module.weight.device if hasattr(module, "weight") else "cpu"
    if kind == "glora":
        LY.check_glora_rank(rank, module.out_features, module.in_features, name)
    try:
        wrapper = LoRALinear(module, rank, alpha, dropout, trainable, kind, factor, block, constraint, dora,
                             stages=stages, delora_lambda=delora_lambda).to(device)
    except ValueError as e:
        if kind != "boft":
            raise
        raise ValueError(f"{name}: {e}. Leave this layer out of lora_targets, or use another network_type") from e
    setattr(parent, child, wrapper)
    return wrapper


def _is_linear_like(m: nn.Module) -> bool:
    return isinstance(m, nn.Linear) or (hasattr(m, "in_features") and hasattr(m, "out_features")
                                        and not isinstance(m, LoRALinear))


def _note_fewer_stages(injected: dict, stages: int) -> None:
    """One log line when BOFT layers got fewer stages than asked: how many, and their output sizes."""
    few = {n: m for n, m in injected.items() if m.kind == "boft" and m.oft_blocks.shape[0] < int(stages)}
    if few:
        log.info("BOFT: %d of %d layers have fewer than %d stages (an output size without enough even blocks): "
                 "output sizes %s", len(few), len(injected), int(stages),
                 ", ".join(f"{o} ({k} stages)" for o, k in sorted({(m.out_features, m.oft_blocks.shape[0])
                                                                   for m in few.values()})))


def inject_lora(model: nn.Module, rank: int, alpha: float, targets: Iterable[str],
                include_text_embedder: bool = False, dropout: float = 0.0,
                blocks: Iterable[int] | None = None, names: Iterable[str] | None = None,
                kind: str = "lora", factor: int = 8, block: int = 32, constraint: float = 0.0,
                dora: bool = False, stages: int = 2,
                delora_lambda: float = delora_mod.DEFAULT_LAMBDA) -> dict[str, LoRALinear]:
    """Replace matching Linear modules in-place with trainable adapter wrappers (kind "lora", "lokr", "oft", "boft",
    "loha", "glora", "delora", "psoft" or "hra"; dora on LoRA / LoKr / LoHa / GLoRA). Returns {name: LoRALinear}. BOFT
    layers that cannot have all `stages` get fewer (one log line says how many and which sizes); an odd output size
    raises, naming the layer.

    names: the exact module names to wrap (Arch.lora_module_names); without it the MOSS-Image layout rules below
    apply. blocks: DiT block indices to train (None = all). Blocks outside the set get no LoRA; autograd then skips
    the backward pass through every block before the first trained one, which also speeds training up.
    """
    if names is not None:
        wanted = set(names)
        injected = {}
        for name, module in list(model.named_modules()):
            if name in wanted and _is_linear_like(module):
                injected[name] = _wrap(model, name, rank, alpha, dropout, trainable=True, kind=kind, factor=factor,
                                       block=block, constraint=constraint, dora=dora, stages=stages,
                                       delora_lambda=delora_lambda)
        missing = wanted - set(injected)
        if missing:
            raise ValueError(f"LoRA targets not found in the model: {sorted(missing)[:5]}")
        _note_fewer_stages(injected, stages)
        return injected
    targets = set(targets)
    block_set = None if blocks is None else set(int(b) for b in blocks)
    text_targets = {"qkv", "proj", "ffn_gate", "ffn_up", "ffn_down"}
    injected: dict[str, LoRALinear] = {}
    for name, module in list(model.named_modules()):
        if not _is_linear_like(module):
            continue
        if name.startswith("layers."):
            if not _target_matches(name, targets):
                continue
            if block_set is not None and int(name.split(".")[1]) not in block_set:
                continue
        elif name.startswith("text_embedder."):
            if not include_text_embedder or not _target_matches(name, text_targets):
                continue
        else:
            continue
        injected[name] = _wrap(model, name, rank, alpha, dropout, trainable=True, kind=kind, factor=factor,
                               block=block, constraint=constraint, dora=dora, stages=stages,
                               delora_lambda=delora_lambda)
    _note_fewer_stages(injected, stages)
    return injected


def add_layer(model: nn.Module, name: str, rank: int, alpha: float, kind: str = "lora", factor: int = 8,
              block: int = 32, constraint: float = 0.0, dora: bool = False, stages: int = 2) -> LoRALinear:
    """One more trainable adapter layer, with no effect yet, on a model whose LoRA is already made. A layer a sampling
    LoRA sits on has a wrapper that was made for that alone: it takes the settings and keeps the sampling LoRA."""
    m = model.get_submodule(name)
    if not isinstance(m, LoRALinear):
        return _wrap(model, name, rank, alpha, kind=kind, factor=factor, block=block, constraint=constraint, dora=dora,
                     stages=stages)
    m.rank, m.alpha, m.factor, m.constraint = int(rank), float(alpha), int(factor), float(constraint)
    m.set_kind(kind, dora=dora, block=block, stages=stages)
    m.trainable = True
    return m


@torch.no_grad()
def mirror_lora(src: dict, dst: dict) -> None:
    """Copy LoRA state from one model's wrappers onto another's with the same module names (a data-parallel replica,
    the sampling model): weights (resized when the rank differs), alpha / scale / rank, on/off and dropout. A state read
    straight from a LoRA file may carry that file's names (named_as_in_file)."""
    dst = named_as_in_file(dst, src)
    for name, s in src.items():
        d = dst[name]
        dora, block = getattr(s, "dora", False), getattr(s, "block", d.block)
        stages = getattr(s, "stages", d.stages)
        d.rank = s.rank  # (before a kind switch: HRA's fresh vectors are sized by the rank)
        if (d.kind, d.dora, d.block, d.stages) != (s.kind, dora, block, stages):
            d.set_kind(s.kind, dora=dora, block=block, stages=stages)
        if s.kind == "psoft":  # its settings, rank and basis (copied only when the destination's is another one)
            _psoft.mirror_layout(d, s)
        dps = d.adapter_params()
        for part, sp in s.adapter_params().items():
            dp = dps[part]
            if dp.shape != sp.shape:
                dp.data = torch.empty(sp.shape, dtype=sp.dtype, device=dp.device)
            dp.copy_(sp, non_blocking=True)
        d.alpha, d.scale, d.rank, d.factor = s.alpha, s.scale, s.rank, s.factor
        if s.kind == "delora":  # the source's column norms, never the destination's own (another quantization of the
            d.delora_w_norm = s.delora_w_norm.detach().to(d.delora_A.device, torch.float32, copy=True)  # base)
            d.delora_init = float(getattr(s, "delora_init", d.delora_init))
        d.constraint = getattr(s, "constraint", 0.0)
        d.stages = stages
        if d.trainable != s.trainable:
            d.trainable = s.trainable
        if getattr(d.dropout, "p", 0.0) != getattr(s.dropout, "p", 0.0):
            d.dropout = nn.Dropout(s.dropout.p) if getattr(s.dropout, "p", 0.0) > 0 else nn.Identity()


def lora_state(injected: dict) -> dict:
    """Every wrapper's LoRA state as plain data on the CPU (tensors, numbers, strings: torch.load weights_only reads
    it), what mirror_lora copies; lora_snapshots turns it back into something mirror_lora takes as a source."""
    state = {name: {"kind": m.kind, "dora": bool(getattr(m, "dora", False)), "block": m.block,
                    "stages": int(getattr(m, "stages", 2)),
                    "params": {k: p.detach().to("cpu", copy=True) for k, p in m.adapter_params().items()},
                    "alpha": m.alpha, "scale": m.scale, "rank": m.rank, "factor": m.factor,
                    "constraint": float(getattr(m, "constraint", 0.0)), "trainable": m.trainable,
                    "dropout": float(getattr(m.dropout, "p", 0.0)),
                    "w_norm": m.delora_w_norm.detach().to("cpu", copy=True) if m.kind == "delora" else None,
                    "delora_init": float(getattr(m, "delora_init", delora_mod.DEFAULT_LAMBDA))}
             for name, m in injected.items()}
    for name, m in injected.items():
        if m.kind == "psoft":  # the settings and the frozen basis (copied once per basis), so a copy never redoes the SVD
            state[name]["psoft"] = _psoft.snapshot(m)
    return state


class LoraSnapshot:
    """One wrapper's lora_state entry, readable by mirror_lora as its source."""

    def __init__(self, d: dict):
        self.kind, self.dora, self.block, self.params = d["kind"], d["dora"], d["block"], d["params"]
        self.stages = int(d.get("stages", 2))  # a state saved before BOFT has no stages (only OFT's 3-D blocks)
        self.alpha, self.scale, self.rank, self.factor = d["alpha"], d["scale"], d["rank"], d["factor"]
        self.constraint, self.trainable = d["constraint"], d["trainable"]
        self.dropout = nn.Dropout(d["dropout"]) if d["dropout"] > 0 else nn.Identity()
        self.delora_w_norm, self.delora_init = d.get("w_norm"), float(d.get("delora_init", delora_mod.DEFAULT_LAMBDA))
        if d.get("psoft"):
            self.psoft_cfg, self.psoft_basis = d["psoft"]["cfg"], d["psoft"]["basis"]

    def adapter_params(self) -> dict:
        return self.params

    def export_factors(self) -> tuple[torch.Tensor, torch.Tensor]:
        """A converted kind's plain-LoRA factors (what LoRALinear.export_factors gives), from the snapshot's copies."""
        if self.kind == "delora":
            p = self.params
            return delora_mod.factors(p["delora_A"].float(), p["delora_B"].float(), p["delora_lambda"].float(),
                                      self.delora_w_norm)
        if self.kind == "psoft" and getattr(self, "psoft_basis", None) is not None:
            a, b, _ = self.psoft_basis
            return _psoft.export_factors(self.params, a, b, self.psoft_cfg["scales"], self.psoft_cfg["orthogonal"])
        if self.kind == "hra":
            raise ValueError("an HRA snapshot cannot be exported: its change needs the frozen layer, which a snapshot "
                             "does not carry (save from the wrappers)")
        raise ValueError(f"export_factors: {self.kind} is not a converted kind")


def lora_snapshots(state: dict) -> dict:
    return {name: LoraSnapshot(d) for name, d in state.items()}


def face_token_mask(face_cells, hh: int, ww: int) -> torch.Tensor | None:
    """The face box's cells (regions.RegionMap.face_cells: cx0, cy0, cx1, cy1 on the [hh, ww] cell grid) as a mask
    over the image tokens, one per cell, row-major; None without a face."""
    if face_cells is None:
        return None
    cx0, cy0, cx1, cy1 = face_cells
    m = torch.zeros(hh, ww, dtype=torch.bool)
    m[cy0:cy1, cx0:cx1] = True
    return m.flatten()


def body_token_mask(rm, hh: int, ww: int) -> torch.Tensor | None:
    """The person's cells outside the face box (regions.RegionMap: the subject's cells are the prior's complement,
    minus face_cells) as a mask over the image tokens, one per cell, row-major; None without a person, or when the
    face box covers all of it. The face-and-body Keel's body share."""
    if rm is None or not rm.has_person or rm.prior.numel() != hh * ww:
        return None
    m = (~rm.prior).reshape(hh, ww).clone()
    if rm.face_cells is not None:
        cx0, cy0, cx1, cy1 = rm.face_cells
        m[cy0:cy1, cx0:cx1] = False
    if not bool(m.any()):
        return None
    return m.flatten()


def arm_face_tap(injected: dict, masks: list | None, layout=None, sink=None, body_masks: list | None = None) -> None:
    """Keel's face-token gain for the batch about to be forwarded: each sample's face token mask (face_token_mask;
    None: no face), `layout` a callable giving the model's token layout (the alignment Taps' `layout`) and `sink`
    the optimizer's face_energy; `body_masks` (the face-and-body version) each sample's body token mask
    (body_token_mask; None: no body), reported to the sink as a fourth energy. masks None disarms (disarm_face_tap)."""
    for m in injected.values():
        if masks is None:
            m.face_masks = m.body_masks = m.face_layout = m.face_sink = None
        else:
            m.face_masks, m.body_masks, m.face_layout, m.face_sink = masks, body_masks, layout, sink


def disarm_face_tap(injected: dict) -> None:
    arm_face_tap(injected, None)


def lora_parameters(injected: dict[str, LoRALinear]):
    for m in injected.values():
        for part, p in m.adapter_params().items():
            if part == "oft_blocks":
                mark_block_stack(p)
            yield p


def lora_pairs(injected: dict[str, LoRALinear]) -> list[tuple[torch.Tensor, torch.Tensor]]:
    """(lora_down, lora_up) of every LoRA-kind layer (a combined kind's LoRA part too: one with a LoRA part), for
    optimizers that precondition the pair (Keel)."""
    return [(m.lora_down.weight, m.lora_up.weight) for m in injected.values() if has_part(m.kind, "lora")]


OFT_LR_REFERENCE_BLOCK = 32  # oft_scaled_lr keeps this block size's lr (the default oft_block_size)


def oft_lr_scale(block: int) -> float:
    """oft_scaled_lr's lr factor for an OFT layer with blocks of `block` channels: sqrt(31 / (block - 1)), 1 at 32.

    Q = blocks - blocks^T, so an Adam-type step moves each of a block's b - 1 off-diagonal pairs by about 2 x lr and
    each output channel's rotation by about 2 x lr x sqrt(b - 1) (Muon's step grows the same way): at one lr a block
    of 64 moves about twice as far as a block of 16. Scaled OFT (OneTrainer #1315) divides Q by 2 x sqrt(b - 1) for
    that; under Adam an lr factor is the same thing, and the saved oft_blocks stay what ComfyUI reads."""
    return math.sqrt((OFT_LR_REFERENCE_BLOCK - 1) / max(int(block) - 1, 1))


def lora_param_groups(injected: dict[str, LoRALinear], lr: float, plus_ratio: float = 0.0,
                      oft_scaled: bool = False, oft_ratio: float = 1.0, lokr_ratio: float = 1.0) -> list[dict]:
    """Optimizer param groups. With LoRA+ (ratio > 1) the LoRA up matrices get lr x ratio in their own group; LoKr,
    OFT, BOFT and DoRA's magnitudes stay at lr (LoRA+ is a LoRA result). With oft_scaled, the rotation blocks of OFT
    and BOFT go in one group per block size at lr x oft_lr_scale(block) (named oft_b<size>; the biggest group first).
    A combined kind (combined.py: OFT + LoRA, OFT + LoKr, LoRA + LoKr, OFT + LoRA + LoKr): its LoRA part is a plain
    LoRA's (LoRA+ included); its rotation blocks train at lr x oft_ratio (oftlora_oft_lr_ratio), times
    oft_lr_scale(block) with oft_scaled: a ratio other than 1 puts them in a group of their own (named "oft", or
    oft_b<size> when scaled) after the LoRA ones; its LoKr tensors train at lr x lokr_ratio (combined_lokr_lr_ratio):
    a ratio other than 1 puts them in a group named "lokr" after those, else they stay in the base group as a plain
    LoKr's do. The plain kinds ignore both ratios."""
    downs = [m.lora_down.weight for m in injected.values() if has_part(m.kind, "lora")]
    ups = [m.lora_up.weight for m in injected.values() if has_part(m.kind, "lora")]
    lokr, oft, lokr_own = [], {}, []
    for m in injected.values():
        ratio = float(oft_ratio) if CB.has_part(m.kind, "oft") else 1.0
        kratio = float(lokr_ratio) if CB.has_part(m.kind, "lokr") else 1.0
        for part, p in m.adapter_params().items():
            if part in ("lora_down", "lora_up"):
                continue
            if part == "oft_blocks":
                mark_block_stack(p)
            if part == "oft_blocks" and (oft_scaled or ratio != 1.0):  # OFT's [n, b, b] and BOFT's [m, n, b, b]: by b
                oft.setdefault((int(p.shape[-1]) if oft_scaled else 0, ratio), []).append(p)
            elif part in ("lokr_w1", "lokr_w2") and kratio != 1.0:
                lokr_own.append(p)
            else:
                lokr.append(p)
    scaled = [{"params": ps, "lr": lr * ratio * (oft_lr_scale(b) if oft_scaled else 1.0),
               "name": f"oft_b{b}" if oft_scaled else "oft"}
              for (b, ratio), ps in sorted(oft.items(), key=lambda kv: (-sum(p.numel() for p in kv[1]), kv[0]))]
    if lokr_own:
        scaled.append({"params": lokr_own, "lr": lr * float(lokr_ratio), "name": "lokr"})
    if plus_ratio and plus_ratio > 1.0 and ups:
        groups = [{"params": downs, "lr": lr, "name": "lora_down"}, {"params": ups, "lr": lr * plus_ratio, "name": "lora_up"}]
        if lokr:
            groups.append({"params": lokr, "lr": lr, "name": "lora"})
        return groups + scaled
    base = downs + ups + lokr
    return ([{"params": base, "lr": lr, "name": "lora"}] if base or not scaled else []) + scaled


def lora_param_groups_by(injected: dict[str, LoRALinear], lr: float, group_of) -> list[dict]:
    """One param group per layer type (group_of(module name) -> type), for optimizers that adapt one lr per group."""
    groups: dict[str, list] = {}
    for name, m in injected.items():
        for part, p in m.adapter_params().items():
            groups.setdefault(group_of(name), []).append(mark_block_stack(p) if part == "oft_blocks" else p)
    return [{"params": ps, "lr": lr, "name": g} for g, ps in sorted(groups.items())]


@contextmanager
def gradless(modules: Iterable[LoRALinear]):
    """The adapters of `modules` take no gradient inside the block (a mixed dataset's batch of stills: still_lora_*).
    Their weights still act in the forward and the gradient still flows through them to the layers before, so the
    trained layers see the whole LoRA; only these weights get nothing from the batch. Their .grad is left as it is: a
    clip's gradient of the same step stays, and a step of stills alone leaves it None, which every optimizer here
    skips (a zero would move momentum optimizers on). Wrap the forward and the backward both: a checkpointed block's
    recompute runs in the backward. Restores each weight's own requires_grad on the way out."""
    saved = []
    for m in modules:
        for p in m.adapter_params().values():
            saved.append((p, p.requires_grad))
            p.requires_grad_(False)
    try:
        yield
    finally:
        for p, flag in saved:
            p.requires_grad_(flag)


def set_multiplier(injected: dict[str, LoRALinear], value: float) -> None:
    for m in injected.values():
        m.multiplier = value


def configure_fused_lora(model: nn.Module, on: bool) -> int:
    """fused_lora on or off on every LoRALinear in `model`. Returns how many of them it can apply to (fusable: a
    plain LoRA over an int8 W8A8 layer), counted whether it is on or off."""
    n = 0
    for m in model.modules():
        if isinstance(m, LoRALinear):
            m.fused_lora = bool(on)
            n += m.fusable()
    return n


def configure_nvfp4_fused_lora(model: nn.Module, on: bool) -> int:
    """nvfp4_fused_lora on or off on every LoRALinear in `model`. Returns how many of them it can apply to (fusable:
    a plain LoRA over an nvfp4 layer with native FP4 matmul on; on a GPU without FP4 tensor cores none takes it),
    counted whether it is on or off."""
    n = 0
    for m in model.modules():
        if isinstance(m, LoRALinear):
            m.nvfp4_fused_lora = bool(on)
            n += m.fusable_nvfp4()
    return n


@contextmanager
def switched_off(injecteds: Iterable[dict[str, LoRALinear]], names: Iterable[str]):
    """The named adapters off (multiplier 0: the frozen layer alone, for every kind) in each of the given
    {name: LoRALinear} dicts (a data-parallel run's copies), and each one's own previous multiplier back afterwards,
    whatever fails. The extras (sampling-only LoRAs) and the training adapter stay as they are."""
    names = list(names)
    saved = [(m, m.multiplier) for inj in injecteds for n in names for m in [inj.get(n)] if m is not None]
    try:
        for m, _ in saved:
            m.multiplier = 0.0
        yield
    finally:
        for m, value in saved:
            m.multiplier = value


def module_drop_seed(seed: int, step: int, copy: int = 0, batch: int = 0) -> int:
    """The module-dropout generator's seed for one batch: the run's seed, the optimizer step, the model copy (data
    parallel) and the batch's place among that copy's batches of the step. Own constant, like weightnoise.noise_seed."""
    x = int(seed)
    for v in (int(step), int(copy), int(batch)):
        x = x * 1_000_003 + v
    return (x * 7_919 + 0xD20F5) % (2 ** 63 - 1)


def module_drop_draw(names: list[str], p: float, seed: int, step: int, copy: int = 0, batch: int = 0,
                     eligible: Iterable[str] | None = None) -> set[str]:
    """The names of `names` that module dropout skips for one batch. One uniform number per name (sorted order, a
    CPU generator of its own seeded by module_drop_seed: the global torch RNG never moves), skipped when it is below
    p: the same arguments give the same draw, and a draw at 0.1 is inside the draw at 0.3. At least one module in
    `eligible` (the ones that take a gradient; default all) always stays on, the one with the highest number, so
    the backward always has a graph."""
    order = sorted(names)
    if not order or p <= 0:
        return set()
    gen = torch.Generator(device="cpu").manual_seed(module_drop_seed(seed, step, copy, batch))
    u = torch.rand(len(order), generator=gen, dtype=torch.float64).tolist()
    num = dict(zip(order, u))
    skipped = {n for n, v in num.items() if v < p}
    pool = set(order) if eligible is None else set(order) & set(eligible)
    if not pool:
        pool = set(order)
    if pool <= skipped:
        skipped.discard(max(pool, key=lambda n: (num[n], n)))
    return skipped


@contextmanager
def module_dropped(injected: dict[str, LoRALinear], p: float, seed: int = 0, step: int = 0, copy: int = 0,
                   batch: int = 0, unused: Iterable[str] = ()):
    """Module dropout (Drop-LoRA-Path): inside the block every module of `injected` is skipped as a whole with
    probability p (its strength 0: the frozen layer's own output), and the ones kept have theirs multiplied by
    1 / (1 - p), so the expected output is the LoRA's own. Set through LoRALinear.drop_scale, a plain attribute that
    multiplier (0 in the LoRA-off passes) does not touch, and put back to 1.0 on the way out whatever fails. Wrap the
    forward and the backward both: a checkpointed block's recompute runs in the backward and must see the same draw.
    Yields (skipped, total) module counts, or None at p 0, which touches nothing and makes no generator. A skipped
    module takes no part in the graph, so its .grad stays None unless another batch of the step used it. Call it
    inside gradless: the modules that still take a gradient there are the ones one of which always stays on. unused:
    modules the batch does not run though no gradless says so (a silent batch's audio layers); they are drawn like
    the others but are never the one that has to stay on."""
    if not p or p <= 0 or not injected:
        yield None
        return
    if p >= 1:
        raise ValueError(f"module dropout rate must be below 1, got {p!r}")
    # a switched-off layer (trainable False) is the frozen one already
    mods = {n: m for n, m in injected.items() if getattr(m, "trainable", True)}
    unused = set(unused)
    live = [n for n, m in mods.items() if n not in unused and any(q.requires_grad for q in m.adapter_params().values())]
    skipped = module_drop_draw(list(mods), p, seed, step, copy, batch, live)
    keep_scale = 1.0 / (1.0 - p)
    try:
        for n, m in mods.items():
            m.drop_scale = 0.0 if n in skipped else keep_scale
        yield len(skipped), len(mods)
    finally:
        for m in mods.values():
            m.drop_scale = 1.0


def _hra_view(m) -> SimpleNamespace:
    """An HRA wrapper or race view (both carry the frozen layer as .base) as the plain LoRA module its file holds: the
    factors of W (H - I) (hra.lora_factors), alpha = rank, scale 1. A switched-off layer gets empty factors (export skips
    it)."""
    u = m.adapter_params()["hra_u"]
    trainable = getattr(m, "trainable", True)
    if trainable and u.numel():
        base = getattr(m, "base", None)
        if base is None:
            raise ValueError("an HRA layer is saved as the plain LoRA of its weight change, which needs its frozen layer; "
                             "this one carries none")
        down, up = hra.lora_factors(dense_weight(base).to(u.device), u)
        down, up = down.cpu(), up.cpu()
    else:
        down, up = torch.empty(0, 0), torch.empty(0, 0)
    rank = int(down.shape[0]) if down.numel() else int(getattr(m, "rank", 0))
    parts = {"lora_down": down, "lora_up": up}
    return SimpleNamespace(kind="lora", alpha=float(rank), scale=1.0, rank=rank, factor=getattr(m, "factor", 8),
                           block=getattr(m, "block", 32), constraint=0.0, dora=False, multiplier=1.0,
                           trainable=trainable, adapter_params=lambda parts=parts: parts,
                           trained_as=hra.trained_as(rank))


def plain_view(injected: dict) -> dict:
    """`injected` with each converted-kind module (DeLoRA, PSOFT, HRA) replaced by the plain LoRA module that holds
    the same change (export_factors, alpha = rank, scale 1); the rest as they are. The view save_lora and
    export_state_dict write from."""
    views = {"delora": delora_mod.lora_view, "psoft": _psoft.lora_view, "hra": _hra_view}
    return {n: views[m.kind](m) if getattr(m, "kind", None) in CONVERTED_KINDS else m for n, m in injected.items()}


def combined_views(injected: dict, kind: str | None = None) -> dict[str, dict]:
    """The plain modules each layer of a combined kind holds, per part: {part: {name: a plain module}} for the kind's
    parts ("oft": an OFT module, "lora": a LoRA module, "lokr": a LoKr one at alpha 1), built from each layer's
    adapter_params (a wrapper, a race's view or a weight average's stub alike). What export_state_dict writes for each
    part is what a plain file of that part would hold. A layer without a part's tensors gets no module for it."""
    views: dict[str, dict] = {}
    for name, m in injected.items():
        k = kind or m.kind
        params = m.adapter_params()
        trainable = getattr(m, "trainable", True)
        if CB.has_part(k, "oft"):
            views.setdefault("oft", {})[name] = SimpleNamespace(
                kind="oft", trainable=trainable, constraint=float(getattr(m, "constraint", 0.0)), dora=False,
                multiplier=1.0, block=int(getattr(m, "block", 0)), rank=int(getattr(m, "rank", 0)),
                alpha=float(getattr(m, "alpha", 0.0)), adapter_params=lambda p=params: {"oft_blocks": p["oft_blocks"]})
        if CB.has_part(k, "lora"):
            rank = int(getattr(m, "rank", 0)) or (int(params["lora_down"].shape[0]) if "lora_down" in params else 0)
            alpha = float(getattr(m, "alpha", rank))
            views.setdefault("lora", {})[name] = SimpleNamespace(
                kind="lora", trainable=trainable, dora=False, multiplier=1.0, rank=rank, alpha=alpha,
                scale=getattr(m, "scale", alpha / rank if rank else 1.0),
                adapter_params=lambda p=params: {"lora_down": p["lora_down"], "lora_up": p["lora_up"]})
        if CB.has_part(k, "lokr"):
            views.setdefault("lokr", {})[name] = SimpleNamespace(
                kind="lokr", trainable=trainable, dora=False, multiplier=1.0, factor=int(getattr(m, "factor", 8)),
                rank=int(getattr(m, "rank", 0)), alpha=1.0, scale=1.0,
                adapter_params=lambda p=params: {"lokr_w1": p["lokr_w1"], "lokr_w2": p["lokr_w2"]})
    return views


def oftlora_views(injected: dict) -> tuple[dict, dict]:
    """The two plain modules an OFT + LoRA layer holds, per layer: ({name: an OFT module}, {name: a LoRA module}) (the
    OFT + LoRA case of combined_views)."""
    views = combined_views(injected, "oftlora")
    return views.get("oft", {}), views.get("lora", {})


def export_state_dict(injected: dict[str, LoRALinear], dtype=torch.bfloat16, fmt: str = "comfy") -> dict[str, torch.Tensor]:
    if fmt not in LORA_FORMATS:
        raise ValueError(f"LoRA format must be one of {LORA_FORMATS}, got {fmt!r}")
    injected = plain_view(injected)
    combined = next((m.kind for m in injected.values() if CB.is_combined(getattr(m, "kind", None))
                     and getattr(m, "trainable", True)), None)
    if combined is not None:
        label = CB.display_name(combined)
        if fmt == "kohya":
            raise ValueError(f"Kohya export is not available for {label} (network_type {combined}): its file holds "
                             f"{'an OFT rotation next to the LoRA' if combined == 'oftlora' else 'several adapters in one file'}"
                             ", which no kohya loader reads (use another lora_format)")
        other = sorted(n for n, m in injected.items() if getattr(m, "trainable", True) and m.kind != combined)
        if other:
            raise ValueError(f"an {label} file holds {label} layers only; {other[0]} is a {injected[other[0]].kind} "
                             "layer")
        views = combined_views({n: m for n, m in injected.items() if getattr(m, "trainable", True)}, combined)
        # each part as a plain file of its own would write it, its keys under the part's prefix
        return {k: v for part in CB.parts_of(combined)
                for k, v in ((CB.prefix_of(combined, part) + key, t)
                             for key, t in export_state_dict(views[part], dtype, fmt).items())}
    out = {}
    for name, m in injected.items():
        if not getattr(m, "trainable", True):
            continue  # a race's switched-off layer (empty tensors)
        if fmt == "kohya":
            if (m.kind != "lora" or set(m.adapter_params()) != {"lora_down", "lora_up"}
                    or getattr(m, "dora", False)):  # (OFT and BOFT: oft_blocks only)
                raise ValueError(f"Kohya export supports only plain LoRA tensors: {name}")
            if (getattr(m, "scale", m.alpha / m.rank) != m.alpha / m.rank
                    or getattr(m, "multiplier", 1.0) != 1.0):
                raise ValueError(f"Kohya export requires alpha/rank scaling and multiplier 1: {name}")
            key = "lora_unet_" + name.removeprefix("unet.").replace(".", "_")
            if f"{key}.alpha" in out:
                raise ValueError(f"Ambiguous kohya module name: {name}")
            parts = m.adapter_params()
            out[f"{key}.lora_down.weight"] = parts["lora_down"].detach().to("cpu", dtype).contiguous()
            out[f"{key}.lora_up.weight"] = parts["lora_up"].detach().to("cpu", dtype).contiguous()
            out[f"{key}.alpha"] = torch.tensor(float(m.alpha), dtype=torch.float32)
            continue
        parts = {k: v.detach().to("cpu", dtype).contiguous() for k, v in m.adapter_params().items()}
        key = (PEFT_PREFIX if fmt == "peft" else COMFY_PREFIX) + name  # ComfyUI maps "transformer." for Krea 2
        if "dora_scale" in parts:  # DoRA on the input axis: [1, in] (see the module docstring); always fp32: it holds
            parts.pop("dora_scale")  # the column norms whole, and bf16's 0.4% steps are as large as what training moves
            out[f"{key}.dora_scale"] = m.adapter_params()["dora_scale"].detach().to(
                "cpu", torch.float32).reshape(1, -1).contiguous()
        if m.kind == "oft":  # LyCORIS diag-OFT keys; .alpha is the COFT norm cap (absent: none)
            out[f"{key}.oft_blocks"] = parts["oft_blocks"]
            if getattr(m, "constraint", 0.0) > 0:
                out[f"{key}.alpha"] = torch.tensor(float(m.constraint), dtype=torch.float32)
            continue
        if m.kind == "boft":  # 4-D oft_blocks [m, n, b, b]; .alpha always (the cap, 0.0 = none): boft.py reads a
            out[f"{key}.oft_blocks"] = parts["oft_blocks"]  # missing alpha as an error and leaves the layer unpatched
            out[f"{key}.alpha"] = torch.tensor(float(getattr(m, "constraint", 0.0)), dtype=torch.float32)
            continue
        if m.kind == "lokr":  # LyCORIS keys
            out[f"{key}.lokr_w1"], out[f"{key}.lokr_w2"] = parts["lokr_w1"], parts["lokr_w2"]
            out[f"{key}.alpha"] = torch.tensor(1.0, dtype=torch.float32)  # full factors: no scaling
            continue
        if m.kind in LY.KINDS:  # LyCORIS LoHa / GLoRA keys; .alpha / rank is the change's scale (ComfyUI reads it)
            out.update(LY.export_keys(m.kind, key, parts))
            out[f"{key}.alpha"] = torch.tensor(float(m.alpha), dtype=torch.float32)
            continue
        if m.kind != "lora":
            raise _unknown_kind(m.kind)
        down, up = parts["lora_down"], parts["lora_up"]
        if fmt in ("folded", "comfy_ab", "peft"):  # peft: ComfyUI reads no alpha from the metadata, so scale 1
            # alpha / rank folded into lora_B, from the full-precision weight; the stubs a fine-tune extraction, a race
            # configuration or a weight average save have only adapter_params, alpha and rank
            raw = m.adapter_params()["lora_up"].detach().to("cpu", torch.float32)
            up = (raw * getattr(m, "scale", m.alpha / m.rank)).to(dtype).contiguous()
        if fmt == "peft":
            out[f"{PEFT_PREFIX}{name}.lora_A.weight"] = down
            out[f"{PEFT_PREFIX}{name}.lora_B.weight"] = up
        elif fmt == "folded":
            out[f"{key}.lora_A.weight"] = down
            out[f"{key}.lora_B.weight"] = up
        elif fmt == "comfy_ab":  # read at scale 1 (alpha = rank): alpha / rank folded into lora_B
            out[f"{COMFY_PREFIX}{name}.lora_A.weight"] = down
            out[f"{COMFY_PREFIX}{name}.lora_B.weight"] = up
        else:
            key = COMFY_PREFIX + name
            out[f"{key}.lora_down.weight"] = down
            out[f"{key}.lora_up.weight"] = up
            out[f"{key}.alpha"] = torch.tensor(float(m.alpha), dtype=torch.float32)
    return out


def network_kinds(injected: dict) -> set[str]:
    return {m.kind for m in injected.values() if getattr(m, "trainable", True)}


def peft_adapter_metadata(injected: dict[str, LoRALinear]) -> dict:
    """The PEFT LoraConfig for these modules, keys prefixed "transformer." as diffusers' loader expects. alpha = rank
    everywhere: export_state_dict folds each module's alpha / rank into its lora_B for this format, since ComfyUI's
    loader reads no alpha from this metadata and applies a file without .alpha keys at scale 1 (a Krea 2 LoRA of rank
    32, alpha 16 acted at twice the strength its samples showed). The trained alphas are in FOLDED_ALPHA_KEY."""
    cfg = dict(PEFT_CONFIG_TEMPLATE)
    injected = {n: m for n, m in plain_view(injected).items()
                if m.kind == "lora" and getattr(m, "trainable", True)}
    ranks = {m.rank for m in injected.values()}
    cfg["r"] = max(ranks)
    cfg["lora_alpha"] = float(cfg["r"])
    cfg["target_modules"] = sorted(injected)
    cfg["rank_pattern"] = {n: m.rank for n, m in injected.items() if m.rank != cfg["r"]}
    cfg["alpha_pattern"] = {n: float(m.rank) for n, m in injected.items() if m.rank != cfg["r"]}
    return {f"{PEFT_PREFIX}{k}": v for k, v in cfg.items()}


def save_lora(injected: dict[str, LoRALinear], path, metadata: dict | None = None, dtype=torch.bfloat16,
              fmt: str = "comfy", ss_base_model_version: str | None = None) -> None:
    if isinstance(dtype, str):
        dtype = SAVE_DTYPES[dtype]
    meta = {"format": "pt", "rulztrainer_version": "0.1.0"}
    if metadata:
        meta.update({k: (v if isinstance(v, str) else json.dumps(v)) for k, v in metadata.items()})
    for k in FORMAT_META_KEYS:  # describe these tensors, never the ones a copied description came with
        meta.pop(k, None)
    psoft_trained = _psoft.trained_as(injected)  # (PSOFT: its settings over all its layers, the rank asked for)
    injected = plain_view(injected)  # a converted kind (DeLoRA, PSOFT, HRA) is written as the plain LoRA holding its change
    trained = psoft_trained or next((m.trained_as for m in injected.values()
                                     if getattr(m, "trained_as", None) and m.trainable), None)
    kinds = network_kinds(injected)
    live = [m for m in injected.values() if getattr(m, "trainable", True)]
    if fmt == "kohya" and live:
        meta["ss_network_module"] = "networks.lora"
        meta["ss_network_dim"] = str(max(m.rank for m in live))
        meta["ss_network_alpha"] = str(float(max(m.alpha for m in live)))
        if ss_base_model_version is not None:
            meta["ss_base_model_version"] = str(ss_base_model_version)
    dora = any(getattr(m, "dora", False) for m in live)
    combined = next((k for k in CB.COMBINED_KINDS if k in kinds), None)
    if combined is not None:  # one file, every part under its prefix (rz_ / rz2_): not a lycoris or a kohya file
        if fmt == "kohya":
            raise ValueError(f"Kohya export is not available for {CB.display_name(combined)} (network_type {combined})")
        meta["rulztrainer_network"] = combined
        meta["rulztrainer_oftlora_layout"] = CB.layout_of(combined)
    elif "lokr" in kinds:
        meta["rulztrainer_network"] = "lokr"
        meta["ss_network_module"] = "lycoris.kohya"
        meta["ss_network_args"] = json.dumps({"algo": "lokr", "factor": max(m.factor for m in live
                                                                               if m.kind == "lokr"),
                                              **({"dora_wd": True, "wd_on_output": False} if dora else {})})
    elif kinds & set(LY.KINDS):
        kind = next(k for k in LY.KINDS if k in kinds)
        meta["rulztrainer_network"] = kind
        meta["ss_network_module"] = "lycoris.kohya"
        meta["ss_network_args"] = json.dumps({"algo": LY.ALGO[kind],
                                              **({"dora_wd": True, "wd_on_output": False} if dora else {})})
    elif "oft" in kinds:
        meta["rulztrainer_network"] = "oft"
        meta["ss_network_module"] = "lycoris.kohya"
        meta["ss_network_args"] = json.dumps({"algo": "diag-oft", "block_size": max(m.block for m in live
                                                                                     if m.kind == "oft"),
                                              "constraint": max(float(getattr(m, "constraint", 0.0)) for m in live)})
    elif "boft" in kinds:  # LyCORIS' butterfly OFT (its algo name in ss_network_args)
        boft = [m for m in live if m.kind == "boft"]
        meta["rulztrainer_network"] = "boft"
        meta["ss_network_module"] = "lycoris.kohya"
        shapes = [m.adapter_params()["oft_blocks"].shape for m in boft]  # (stubs of a weight average have no block)
        meta["ss_network_args"] = json.dumps({
            "algo": "boft", "block_size": max(int(getattr(m, "block", 0)) or int(sh[-1]) for m, sh in zip(boft, shapes)),
            "constraint": max(float(getattr(m, "constraint", 0.0)) for m in boft),
            "boft_stages": max(int(getattr(m, "stages", 0)) or int(sh[0]) for m, sh in zip(boft, shapes))})
    elif dora:
        meta["rulztrainer_network"] = "lora"
        meta["ss_network_args"] = json.dumps({"dora_wd": True, "wd_on_output": False})
    if trained is not None:  # a file of a converted kind: a plain LoRA, and what it was trained as
        meta["rulztrainer_network"] = "lora"
        meta["rulztrainer_trained_as"] = json.dumps(trained)
        if trained.get("kind") == "psoft" and fmt != "kohya":  # every layer's alpha is its rank (kohya's set above)
            meta["ss_network_alpha"] = str(meta.get("ss_network_dim") or trained["rank"])
    if dora:
        meta["rulztrainer_dora"] = "input axis: <stem>.dora_scale [1, in], ComfyUI's weight_decompose"
    if fmt == "peft" and "lora" in kinds:
        meta["lora_adapter_metadata"] = json.dumps(peft_adapter_metadata(injected), indent=2, sort_keys=True)
    lora_half = any(has_part(k, "lora") for k in kinds)  # (a combined kind's LoRA part is written in the run's format too)
    if fmt == "peft" and lora_half and "ss_network_dim" in meta:  # folded: read at alpha = rank
        meta["ss_network_alpha"] = meta["ss_network_dim"]
    if fmt in ("folded", "peft") and lora_half:  # what each lora_B was multiplied by (load_lora_weights)
        meta[FOLDED_ALPHA_KEY] = json.dumps({n: float(m.alpha) for n, m in injected.items()
                                             if has_part(m.kind, "lora") and getattr(m, "trainable", True)},
                                            sort_keys=True)
    if fmt == "comfy_ab" and lora_half:
        meta["rulztrainer_alpha"] = "folded into lora_B: read at alpha = rank"
        if "ss_network_dim" in meta:
            meta["ss_network_alpha"] = meta["ss_network_dim"]
    save_safetensors(export_state_dict(injected, dtype, fmt), path, metadata=meta)


def file_format(path) -> str:
    """The layout a LoRA file is saved in (one of LORA_FORMATS), for writing a file made from it the same way: peft
    (transformer.<module>.lora_A/B), folded or comfy_ab (diffusion_model.<module>.lora_A/B, alpha folded into lora_B;
    folded keeps the alphas in its metadata), else comfy (lora_down/up, or LoKr). A combined file: the layout of its LoRA
    part; one without a LoRA part (OFT + LoKr) holds the same keys in comfy, folded and comfy_ab, so only peft (its
    "transformer." prefix) or comfy can be told."""
    with safe_open(str(path), "pt") as f:
        all_keys = list(f.keys())
        meta = f.metadata() or {}
    combined_plain = False
    if any(is_combined_key(k) for k in all_keys):  # a combined file: its LoRA part's layout (keys read without the prefixes)
        got = CB.classify(path, all_keys, meta)
        if CB.has_part(got[0], "lora"):
            all_keys = [CB.strip_prefix(k) for k in all_keys if CB.part_of_key(k)[1] == "lora"]
        else:
            all_keys, combined_plain = [CB.strip_prefix(k) for k in all_keys], True
    keys = [k for k in all_keys if k.endswith(".lora_A.weight")]
    if any(k.startswith("lora_unet_") and k.endswith((".lora_down.weight", ".lora_up.weight", ".alpha"))
           for k in all_keys):
        return "kohya"
    if not keys:  # LoHa / GLoRA keep their own key names in every layout: only the PEFT prefix tells peft apart
        if any(k.startswith(PEFT_PREFIX) and k.endswith(LY.FILE_MARKERS + ((".oft_blocks", ".lokr_w1") if combined_plain
                                                                          else ())) for k in all_keys):
            return "peft"
        return "comfy"
    if any(k.startswith(PEFT_PREFIX) for k in keys):
        return "peft"
    return "folded" if FOLDED_ALPHA_KEY in meta else "comfy_ab"


def read_metadata(path) -> dict:
    """A LoRA file's metadata ({} when it has none)."""
    with safe_open(str(path), "pt") as f:
        return f.metadata() or {}


def recorded_config(path) -> dict | None:
    """The run settings a RulZ AI Trainer LoRA file records (its rulztrainer_config metadata: the settings it trained
    with, after the trainer's own choices such as a layout it picked), or None: another trainer's file, a file that
    records none, or no file there (an expert pair's resume_from names the pair, not a file)."""
    try:
        raw = read_metadata(path).get("rulztrainer_config")
        data = json.loads(raw) if raw else None
    except Exception:  # noqa: BLE001 (missing, unreadable or not a safetensors file: nothing recorded)
        return None
    return data if isinstance(data, dict) else None


_MODULE_KEYS = (".lora_down.weight", ".lora_A.weight", ".lokr_w1", ".oft_blocks", *LY.FILE_MARKERS)


def file_module_names(path) -> set[str]:
    """The adapter modules a LoRA file holds, read from its header alone, each as its module name with the dots
    turned to underscores: one form for every layout load_lora_weights reads (ComfyUI's diffusion_model.<module>,
    PEFT's transformer.<module>, kohya's lora_unet_<module>), so a file holding a module in two layouts counts it
    once."""
    with safe_open(str(path), "pt") as f:
        keys = list(f.keys())
    names = set()
    for key in unprefixed_keys(keys):  # (an OFT + LoRA file: both halves name the same modules)
        end = next((e for e in _MODULE_KEYS if key.endswith(e)), None)
        if end is None:
            continue
        stem = key[: -len(end)]
        for prefix in (COMFY_PREFIX, PEFT_PREFIX, "lora_unet_"):
            if stem.startswith(prefix):
                stem = stem[len(prefix):]
                break
        names.add(stem.replace(".", "_"))
    return names


def match_layers(names: Iterable[str], layers: Iterable[str]) -> tuple[dict[str, str], list[str]]:
    """Which of a model's `layers` (module names) the layers a LoRA file names are: ({its name: the module's name}, [the
    names no layer has]). The names may be file_module_names' or soup.read_ingredient's: with dots or a kohya file's
    underscores, without SDXL's unet. or with Ostris MGIT's language_model. in front. A flattened name two layers share
    is no match."""
    flat = flattened_module_names(layers)
    found, missing = {}, []
    for name in names:
        key = name.replace(".", "_")
        hits = next((flat[k] for k in (key, "unet_" + key, key.removeprefix(LM_PREFIX.replace(".", "_"))) if k in flat), [])
        if name in hits or len(hits) == 1:
            found[name] = name if name in hits else hits[0]
        else:
            missing.append(name)
    return found, missing


def read_peft_metadata(path) -> dict:
    """The PEFT LoraConfig stored in a diffusers-format LoRA file (prefixes stripped), or {}."""
    with safe_open(str(path), "pt") as f:
        meta = f.metadata() or {}
    raw = meta.get("lora_adapter_metadata")
    if not raw:
        return {}
    return {k.removeprefix(PEFT_PREFIX): v for k, v in json.loads(raw).items()}


def read_folded_alpha(path) -> dict | None:
    """A folded-format file's {module: alpha} (its lora_B already times alpha / rank), or None for another file."""
    with safe_open(str(path), "pt") as f:
        meta = f.metadata() or {}
    raw = meta.get(FOLDED_ALPHA_KEY)
    if raw is None:
        return None
    return {k.removeprefix(COMFY_PREFIX): float(v) for k, v in json.loads(raw).items()}


LM_PREFIX = "language_model."  # Ostris MGIT's blocks in a LoRA file (Arch.lora_file_view): language_model.layers.N...


def named_as_in_file(injected: dict[str, LoRALinear], keys: Iterable[str]) -> dict[str, LoRALinear]:
    """The modules under the names a LoRA file gives them. Only a file whose every key sits under language_model.
    (Ostris MGIT's: the model itself calls those blocks layers.N...) is read through renamed keys, so whoever loads one
    (the trainer, a check run, the LoRA test) needs to know nothing about it; any other file gets the modules as they
    are."""
    keys = list(keys)
    if (not keys or not all(LM_PREFIX in k or "lora_unet_language_model_" in k for k in keys)
            or any(LM_PREFIX in n for n in injected)):
        return injected
    return {LM_PREFIX + n: m for n, m in injected.items()}


def load_lora_weights(injected: dict[str, LoRALinear], path) -> int:
    """Load a previously exported LoRA (either format) into injected modules. Returns number of modules loaded. A combined
    file (OFT + LoRA, OFT + LoKr, LoRA + LoKr or OFT + LoRA + LoKr: its keys under rz_ / rz2_ prefixes) goes only into
    layers of the kind with the same parts, and those layers take only such a file: each part is read as the plain file
    of that part it holds, and every layer must receive every one of its parts."""
    converted = sorted(n for n, m in injected.items() if m.kind in CONVERTED_KINDS)
    if converted:  # the file holds the converted change only: nothing the layer trains, and the forward would ignore it
        raise ValueError(f"cannot load {Path(str(path)).name} into {len(converted)} {injected[converted[0]].kind} "
                         f"layers (e.g. {converted[0]}): the file is a plain LoRA of their change, not their own "
                         "parameters. A run continues from a training state folder (resume_state), and a render builds "
                         "plain LoRA layers (lora.plain_kind)")
    state = load_file(str(path))
    injected = named_as_in_file(injected, state)
    got = split_combined(state, path, read_metadata_or_none(path))
    name = Path(str(path)).name
    layer_kinds = sorted({m.kind for m in injected.values() if CB.is_combined(m.kind)})
    if got is None and layer_kinds:
        kind = layer_kinds[0]
        n = sum(1 for m in injected.values() if m.kind == kind)
        first = next(n_ for n_, m in injected.items() if m.kind == kind)
        label = CB.display_name(kind)
        raise ValueError(f"cannot load {name} into {n} {label} layers (e.g. {first}): it is "
                         f"not {CB.named(kind)} file (its keys do not carry the {CB.prefix_list(kind)} prefixes). "
                         f"{CB.named(kind)[0].upper() + CB.named(kind)[1:]} run continues from {CB.named(kind)} file or a training state "
                         "folder, not from a plain OFT, LoRA or "
                         "LoKr file")
    if got is not None:
        kind, parts = got
        label = CB.display_name(kind)
        others = sorted(n for n, m in injected.items() if m.kind != kind and getattr(m, "trainable", True))
        if others:
            raise ValueError(f"cannot load {name} into {injected[others[0]].kind} layers (e.g. "
                             f"{others[0]}): it is {CB.named(kind)} file ({CB.prefix_list(kind)} keys); only "
                             f"network_type {kind} reads it")
        loaded = {part: _load_modules(injected, state_of, path, role=part) for part, state_of in parts.items()}
        every = set().union(*loaded.values())
        lone = sorted(every - set.intersection(*(set(v) for v in loaded.values())))
        if lone:
            have = [CB.prefix_of(kind, p) for p in loaded if lone[0] in loaded[p]]
            lack = [CB.prefix_of(kind, p) for p in loaded if lone[0] not in loaded[p]]
            if len(loaded) == 2:  # (OFT + LoRA: its two halves)
                raise ValueError(f"{name}: layer {lone[0]} has only one half in the file ({have[0]} keys, no "
                                 f"{lack[0]} ones); {len(lone)} such layers")
            raise ValueError(f"{name}: layer {lone[0]} has only some of its parts in the file ({', '.join(have)} keys, "
                             f"no {', '.join(lack)} ones); {len(lone)} such layers")
        return len(next(iter(loaded.values())))
    return len(_load_modules(injected, state, path))


def _load_modules(injected: dict[str, LoRALinear], state: dict, path, role: str | None = None) -> list[str]:
    """load_lora_weights' per-layer reader over one plain file's tensors; the names of the layers it loaded. `role` reads
    a combined layer as that plain kind ("oft": its rotation; "lora": its LoRA pair; "lokr": its LoKr factors)."""
    kohya = any(k.startswith("lora_unet_") and k.endswith((".lora_down.weight", ".lora_up.weight", ".alpha"))
                for k in state)
    kohya_names = {}
    unet = any(n.startswith("unet.") for n in injected)  # SDXL's facade: only its unet. layers have kohya names
    if kohya:  # (SDXL: the unet. layers; Anima and the like: the module names themselves, lora_unet_blocks_0_...)
        for name in injected:
            if unet and not name.startswith("unet."):
                continue
            key = "lora_unet_" + name.removeprefix("unet.").replace(".", "_")
            if key in kohya_names:
                raise ValueError(f"Ambiguous kohya module names: {kohya_names[key]} and {name}")
            kohya_names[key] = name
    peft = any(k.endswith(".lora_A.weight") for k in state)
    peft_meta = read_peft_metadata(path) if peft else {}
    folded = read_folded_alpha(path) if peft else None  # a folded file: lora_B carries alpha / rank
    loaded: list[str] = []
    dora_fresh = []  # DoRA layers whose file has no magnitude: it starts where the loaded delta leaves the norm
    for name, m in injected.items():
        kind = role or m.kind
        stem = next((p + name for p in (COMFY_PREFIX, PEFT_PREFIX, "") if any(
            f"{p}{name}.{part}" in state for part in ("oft_blocks", "lokr_w1", "dora_scale", "lora_down.weight",
                                                       "lora_A.weight", "hada_w1_a", "a1.weight"))), None)
        if m.dora:
            scale = state.get(f"{stem}.dora_scale") if stem else None
            if scale is None:
                dora_fresh.append(m)
            elif scale.numel() != m.in_features or (scale.dim() == 2 and scale.shape[0] != 1):
                raise ValueError(f"{name}: the file's dora_scale has {tuple(scale.shape)}, not [1, {m.in_features}] "
                                 "(an output-axis DoRA file cannot continue here)")
            else:
                with torch.no_grad():
                    m.dora_scale.copy_(scale.reshape(-1).float())
        if kind in ROTATION_KINDS:  # OFT: 3-D [n, b, b]; BOFT: 4-D [m, n, b, b]; one never reads the other's file
            blocks = state.get(f"{stem}.oft_blocks") if stem else None
            if blocks is None:
                continue
            want = 3 if kind == "oft" else 4
            if blocks.dim() != want or tuple(blocks.shape) != tuple(m.oft_blocks.shape):
                have = "BOFT" if blocks.dim() == 4 else "OFT" if blocks.dim() == 3 else "an unknown"
                raise ValueError(
                    f"{CB.display_name(m.kind) if CB.is_combined(m.kind) else m.kind.upper()} shape mismatch for {name}: the file's "
                    f"oft_blocks is {tuple(blocks.shape)} ({have} layout), this layer needs {tuple(m.oft_blocks.shape)}; "
                    + (f"oft_block_size {m.block} gives that" if kind == "oft" else
                       f"oft_block_size {m.block} and boft_stages {m.stages} give that"))
            with torch.no_grad():
                m.oft_blocks.copy_(blocks.float())
            alpha = state.get(f"{stem}.alpha")
            m.constraint = float(alpha) if alpha is not None else 0.0
            loaded.append(name)
            continue
        if kind in LY.KINDS:
            key = LY.file_stem(m.kind, state, name, (COMFY_PREFIX, PEFT_PREFIX, ""))
            parts = LY.read_parts(m.kind, state, key) if key is not None else None
            if parts is None:
                continue
            have = m.adapter_params()
            if any(tuple(parts[p].shape) != tuple(have[p].shape) for p in parts):
                raise ValueError(f"{LY.LABEL[m.kind]} shape mismatch for {name}: file has "
                                 f"{', '.join(f'{p} {tuple(t.shape)}' for p, t in parts.items())}, lora_rank {m.rank} gives "
                                 f"{', '.join(f'{p} {tuple(have[p].shape)}' for p in parts)}")
            with torch.no_grad():
                for p, t in parts.items():
                    have[p].copy_(t.float())
            alpha = state.get(f"{key}.alpha")
            if alpha is not None:
                m.alpha = float(alpha)
                m.scale = m.alpha / m.rank
            else:  # none recorded: the file's change is at scale 1 (LoHa: one factor of the product; GLoRA: both terms)
                with torch.no_grad():
                    for p in ("loha_w1_a",) if m.kind == "loha" else ("glora_a1", "glora_b1"):
                        have[p].mul_(1.0 / m.scale)
            loaded.append(name)
            continue
        if kind == "lokr":
            key = next((p + name for p in (COMFY_PREFIX, PEFT_PREFIX, "") if f"{p}{name}.lokr_w1" in state), None)
            if key is None:
                continue
            w1, w2 = state[f"{key}.lokr_w1"], state.get(f"{key}.lokr_w2")
            if w2 is None:
                raise ValueError(f"{Path(str(path)).name}: {name} has no full lokr_w2 (LyCORIS stores it as a low-rank "
                                 "pair, lokr_w2_a / lokr_w2_b, unless full_matrix is set); this trainer continues only "
                                 "LoKr files with full factors")
            if w1.shape != m.lokr_w1.shape or w2.shape != m.lokr_w2.shape:
                raise ValueError(f"LoKr shape mismatch for {name}: file has w1 {tuple(w1.shape)} w2 {tuple(w2.shape)}, "
                                 f"factor {m.factor} gives {tuple(m.lokr_w1.shape)} {tuple(m.lokr_w2.shape)}")
            with torch.no_grad():
                m.lokr_w1.copy_(w1.float())
                m.lokr_w2.copy_(w2.float())
            loaded.append(name)
            continue
        if kind != "lora":
            raise _unknown_kind(m.kind)
        if peft:  # transformer.<module> (PEFT) or diffusion_model.<module> (folded; comfy_ab: alpha = rank)
            key = stem if folded is not None and stem else next(
                (p + name for p in (PEFT_PREFIX, COMFY_PREFIX) if f"{p}{name}.lora_A.weight" in state), PEFT_PREFIX + name)
            down, up = state.get(f"{key}.lora_A.weight"), state.get(f"{key}.lora_B.weight")
        else:
            key = ("lora_unet_" + name.removeprefix("unet.").replace(".", "_")
                   if kohya and (not unet or name.startswith("unet.")) else COMFY_PREFIX + name)
            if f"{key}.lora_down.weight" not in state and f"{COMFY_PREFIX}{name}.lora_down.weight" in state:
                key = COMFY_PREFIX + name  # (a file with both layouts: the ComfyUI names, as before)
            down, up = state.get(f"{key}.lora_down.weight"), state.get(f"{key}.lora_up.weight")
        if down is None or up is None:
            continue
        if down.shape != m.lora_down.weight.shape or up.shape != m.lora_up.weight.shape:
            raise ValueError(f"Rank mismatch for {name}: file has rank {down.shape[0]}, config has {m.rank} "
                             "(a LoRA from an EVA run has per-layer ranks: resume it with lora_init: eva)")
        if folded is not None:  # back to the unscaled factor at the alpha it trained with (scale 1 if none recorded)
            alpha = float(folded.get(name, m.rank))
            up = up.float() / (alpha / m.rank)
        with torch.no_grad():
            m.lora_down.weight.copy_(down.float())
            m.lora_up.weight.copy_(up.float())
        if folded is not None:
            m.alpha = alpha
        elif peft and not key.startswith(COMFY_PREFIX):
            alpha = (peft_meta.get("alpha_pattern") or {}).get(name, peft_meta.get("lora_alpha"))
        else:
            alpha = state.get(f"{key}.alpha")
        if alpha is not None:
            m.alpha = float(alpha)
            m.scale = m.alpha / m.rank
        else:  # comfy_ab, or a file that records none: its delta is up @ down at scale 1; keep the module's alpha
            with torch.no_grad():
                m.lora_up.weight.mul_(1.0 / m.scale)
        loaded.append(name)
    with torch.no_grad():
        for m in dora_fresh:  # m = ||W + delta|| per input column: the loaded LoRA's effect unchanged (scale 1)
            w = dense_weight(m.base).to(m.dora_scale.device)
            m.dora_scale.copy_((w + m.delta_weight()).norm(dim=0))
    if dora_fresh:
        log.info("DoRA: %d layers had no dora_scale in %s; their magnitude starts at the loaded weights' norm",
                 len(dora_fresh), Path(str(path)).name)
    return loaded


@torch.no_grad()
def resize_lora(m: LoRALinear, rank: int, alpha: float, down: torch.Tensor | None = None,
                up: torch.Tensor | None = None) -> None:
    """Give a LoRA-kind wrapper another rank in place: its two Parameters keep their identity and take new data (zeros
    unless `down` [rank, in] / `up` [out, rank] are given, copied), on their own devices in fp32; rank, alpha and scale
    (alpha / rank) are set together. A LoRA from an EVA run has a rank per layer (eva.py); this is how a wrapper made
    at the config's rank takes it."""
    rank = int(rank)
    shapes = m.adapter_shapes("lora", rank=rank)
    for param, given, part in ((m.lora_down.weight, down, "lora_down"), (m.lora_up.weight, up, "lora_up")):
        shape = shapes[part]
        param.data = (torch.zeros(shape, dtype=torch.float32, device=param.device) if given is None
                      else given.detach().to(param.device, torch.float32).reshape(shape).clone())
        param.grad = None
    m.lora_down.out_features, m.lora_up.in_features = rank, rank  # (nn.Linear's own record of its shape)
    m.rank, m.alpha = rank, float(alpha)
    m.scale = m.alpha / m.rank if m.kind == "lora" else 1.0


def fit_ranks_to_file(injected: dict[str, LoRALinear], path) -> int:
    """Resize the LoRA wrappers to the ranks a file holds, before load_lora_weights (which refuses another rank): a LoRA
    from an EVA run has a rank per layer. Each module's rank is the first dimension of its lora_down / lora_A tensor,
    read from the file's header (every layout load_lora_weights reads: comfy, peft, folded, comfy_ab, kohya). The
    module's alpha is the file's own when it has one (comfy, kohya), else the wrapper's alpha x file rank / wrapper
    rank, so alpha / rank (the scale) stays what the wrapper had; the loader then sets a folded file's recorded alphas.
    Modules the file lacks, and other kinds than LoRA, are left alone. Returns the modules resized."""
    resized = 0
    with safe_open(str(path), "pt") as f:
        keys = set(f.keys())
        kohya = any(k.startswith("lora_unet_") and k.endswith((".lora_down.weight", ".lora_up.weight", ".alpha"))
                    for k in keys)
        unet = any(n.startswith("unet.") for n in injected)
        for name, m in named_as_in_file(injected, keys).items():
            if m.kind != "lora" or not getattr(m, "trainable", True):
                continue
            stems = ["lora_unet_" + name.removeprefix("unet.").replace(".", "_")] if kohya and (
                not unet or name.startswith("unet.")) else []
            stems += [p + name for p in (COMFY_PREFIX, PEFT_PREFIX, "")]
            hit = next(((s, part) for s in stems for part in ("lora_down.weight", "lora_A.weight")
                        if f"{s}.{part}" in keys), None)
            if hit is None:
                continue
            stem, part = hit
            rank = int(f.get_slice(f"{stem}.{part}").get_shape()[0])
            if rank == m.rank:
                continue
            alpha = float(f.get_tensor(f"{stem}.alpha")) if f"{stem}.alpha" in keys else m.alpha * rank / m.rank
            resize_lora(m, rank, alpha)
            resized += 1
    return resized


# ---------------------------------------------------------------- extra (sampling-only) LoRAs


def parse_comfy_lora(state: dict[str, torch.Tensor], default_alpha: float | None = None,
                     alpha_pattern: dict | None = None, loha_as_lora: bool = False,
                     keep_half: bool = False) -> dict[str, tuple]:
    """Return {module_name: (kind, first, second, scale)} from a ComfyUI/PEFT-style LoRA file or a LyCORIS LoKr
    file: ("lora", down, up, scale) or ("lokr", w1, w2, scale). Fused qkv is split. default_alpha / alpha_pattern:
    the alpha for LoRA entries without an .alpha tensor (PEFT files keep it in their metadata: lora_alpha, and per
    module where it differs). LoKr factors are rebuilt from their low-rank parts (w_a @ w_b x alpha / rank) when a
    file stores them that way; Tucker (lokr_t2) is not read. LoHa: a rank-r^2 "lora" entry, or its built change as a
    "lokr" one when that is cheaper (loha_as_lora: always the "lora" entry); GLoRA is refused. The factors are fp32;
    keep_half: one the file stores in bf16 or fp16 stays in that type, half the memory, for a caller that keeps the
    entries and casts each factor before it computes (built factors are fp32 all the same)."""
    out: dict[str, tuple] = {}

    def stored(t: torch.Tensor) -> torch.Tensor:
        """A factor as the file has it, in the type the caller asked for."""
        if keep_half and t.dtype in (torch.bfloat16, torch.float16):
            return t.clone()  # a copy: load_file's tensors are the mapped file, which would stay open
        return t.float()

    stems = set()
    for k in state:
        for suf in (".lora_down.weight", ".lora_up.weight", ".lora_A.weight", ".lora_B.weight"):
            if k.endswith(suf):
                stems.add(k[: -len(suf)])
    lokr_stems = {k[: -len(suf)] for k in state for suf in (".lokr_w1", ".lokr_w1_a", ".lokr_w2", ".lokr_w2_a")
                  if k.endswith(suf)}
    for stem in lokr_stems:
        if f"{stem}.lokr_t2" in state:
            log.warning("%s: a Tucker-decomposed LoKr entry cannot be applied while sampling; skipped", stem)
            continue
        alpha = state.get(f"{stem}.alpha")
        alpha = float(alpha) if alpha is not None else None
        dims = []  # the rank of each factor stored as a low-rank pair

        def factor_of(part):
            w = state.get(f"{stem}.{part}")
            if w is not None:
                return stored(w)
            wa, wb = state.get(f"{stem}.{part}_a"), state.get(f"{stem}.{part}_b")
            if wa is None or wb is None:
                return None
            dims.append(wb.shape[0])
            if wb.dim() > 2:  # a conv factor kept as [r, in, kh, kw] (some tools): the product in that shape
                return (wa.float() @ wb.float().flatten(1)).reshape(wa.shape[0], *wb.shape[1:])
            return wa.float() @ wb.float()

        w1, w2 = factor_of("lokr_w1"), factor_of("lokr_w2")
        if w1 is None or w2 is None:
            continue
        # alpha / rank scales the Kronecker product once, the last decomposed factor's rank (ComfyUI and LyCORIS
        # likewise; with both factors decomposed, scaling each would apply it twice); full factors: no scaling
        scale = alpha / dims[-1] if dims and alpha is not None else 1.0
        out[_module_name(stem)] = ("lokr", w1, w2, scale)
    lycoris = LY.file_entries(state)
    glora = sorted(s for s, kind in lycoris.items() if kind == "glora")
    if glora:
        raise ValueError(f"{len(glora)} GLoRA entries (e.g. {glora[0]}): a GLoRA change is W @ a1 @ a2 + b1 @ b2, so it "
                         "depends on the base weights and needs the base layer run on a modified input; it cannot be "
                         "applied as a sampling-only extra, averaged or read as a plain LoRA from the file alone")
    for stem, kind in lycoris.items():  # LoHa: a rank r^2 LoRA through its factors, or the built change as a LoKr
        got = LY.loha_extra_entry(state, stem)
        if got is None:
            log.warning("%s: a Tucker-decomposed LoHa entry cannot be applied while sampling; skipped", stem)
            continue
        w1a, w1b, w2a, w2b, scale = got
        # loha_as_lora: always the exact rank-r^2 LoRA (a training adapter reads LoRA entries only)
        if loha_as_lora or LY.loha_factored(w1a.shape[0], w1b.shape[1], w1a.shape[1]):
            r = w1a.shape[1]
            down = (w1b[:, None, :] * w2b[None, :, :]).reshape(r * r, -1)
            up = (w1a[:, :, None] * w2a[:, None, :]).reshape(w1a.shape[0], r * r)
            out[_module_name(stem)] = ("lora", down.contiguous(), up.contiguous(), scale)
        else:  # the change as one full factor: kron([[1]], delta)
            out[_module_name(stem)] = ("lokr", torch.ones(1, 1), LY.loha_delta(w1a, w1b, w2a, w2b), scale)
    for stem in stems:
        down = state.get(f"{stem}.lora_down.weight", state.get(f"{stem}.lora_A.weight"))
        up = state.get(f"{stem}.lora_up.weight", state.get(f"{stem}.lora_B.weight"))
        if down is None or up is None:
            continue
        rank = down.shape[0]
        name = _module_name(stem)
        alpha = state.get(f"{stem}.alpha")
        alpha = float(alpha) if alpha is not None else (alpha_pattern or {}).get(name, default_alpha)
        scale = (float(alpha) / rank) if alpha is not None else 1.0
        down, up = stored(down), stored(up)
        if name.endswith(".proj.qkv"):
            for n, part in zip("qkv", up.chunk(3, 0)):
                out[name[: -len("qkv")] + n] = ("lora", down, part.contiguous(), scale)
        else:
            out[name] = ("lora", down, up, scale)
    return out


def _module_name(stem: str) -> str:
    """A LoRA file's module stem without its trainer prefix (diffusion_model. / transformer. / lora_unet_)."""
    name = stem
    for p in ("diffusion_model.", "transformer.", "lora_unet_"):
        if name.startswith(p):
            name = name[len(p):]
    if name.startswith("layers_"):  # lora_unet_layers_0_proj_q style
        name = name.replace("_", ".", 2).replace("proj_", "proj.")
    return name


def parse_bias_diffs(state: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    """{module_name: bias offset} from a LoRA file's `<module>.diff_b` entries (ComfyUI adds them to the bias)."""
    return {_module_name(k[: -len(".diff_b")]): v.float() for k, v in state.items() if k.endswith(".diff_b")}


def _kohya_name_map(model: nn.Module) -> dict[str, str]:
    """{kohya stem without lora_unet_: module name} for the model's `unet.` layers that a LoRA can target (convs,
    linears, already wrapped linears), the same mapping load_lora_weights and the exporter use. A name two layers
    share is an error."""
    wrapped = {n for n, m in model.named_modules() if isinstance(m, LoRALinear)}
    out: dict[str, str] = {}
    unet = any(n.startswith("unet.") for n, _ in model.named_modules())  # SDXL's facade; the others have no unet.
    if not unet and not getattr(model, "kohya_plain_names", False):
        return out  # (Anima sets kohya_plain_names: its layers are lora_unet_blocks_0_..., no unet. in front)
    for name, m in model.named_modules():
        if (unet and not name.startswith("unet.")) or not name or not (isinstance(m, (nn.Conv2d, LoRALinear)) or _is_linear_like(m)):
            continue
        parts = name.split(".")
        if any(".".join(parts[:i]) in wrapped for i in range(1, len(parts))):  # a wrapper's own inner layers
            continue
        key = name.removeprefix("unet.").replace(".", "_")
        if key in out:
            raise ValueError(f"Ambiguous kohya module names: {out[key]} and {name}")
        out[key] = name
    return out


def _kohya_norm_map(model: nn.Module, taken: dict[str, str]) -> dict[str, list[str]]:
    """{kohya stem without lora_unet_: [module names]} of the model's other modules with a weight (norms: GroupNorm,
    LayerNorm, RMSNorm-like), which _kohya_name_map leaves out: where a kohya file's norm offsets (w_norm / b_norm,
    diff / diff_b) land, on the models that map covers (SDXL's unet. facade, kohya_plain_names). taken:
    _kohya_name_map's result. A stem with more than one name (two norms, or a norm and a layer) is ambiguous: the
    caller refuses it when a file asks for it."""
    unet = any(n.startswith("unet.") for n, _ in model.named_modules())
    if not unet and not getattr(model, "kohya_plain_names", False):
        return {}
    wrapped = {n for n, m in model.named_modules() if isinstance(m, LoRALinear)}
    out: dict[str, list[str]] = {}
    for name, m in model.named_modules():
        if (unet and not name.startswith("unet.")) or not name or isinstance(m, (nn.Conv2d, LoRALinear)) \
                or _is_linear_like(m) or not isinstance(getattr(m, "weight", None), torch.Tensor):
            continue
        parts = name.split(".")
        if any(".".join(parts[:i]) in wrapped for i in range(1, len(parts))):  # a wrapper's own inner layers
            continue
        key = name.removeprefix("unet.").replace(".", "_")
        out.setdefault(key, [taken[key]] if key in taken else []).append(name)
    return out


class LayerResolver:
    """Where a LoRA file's module names land on a model: attach_extra_lora's rules, shared with lora_merge (the LoRAs
    merged into the model as it loads). A name is the file's stem without its prefix (_module_name). A kohya name
    (lora_unet_<path with _>) goes through the model's kohya map first (SDXL's unet. facade, Anima's
    kohya_plain_names; kohya=True when the file has such keys); a Conv2d is found by that name as it is; anything
    else by the name, or by `rename` of it (the Arch's lora_module_name: another trainer's names for the model's own)
    when the model has no module of that name. A norm's weight offset (a `diff` entry) goes to the module of the name
    (or its rename) when that has a weight and is no Linear; a kohya name goes through the model's kohya norm map
    first (built when first asked; kohya_norm refuses a stem a norm shares with a layer or another norm)."""

    def __init__(self, model: nn.Module, rename: Callable[[str], str] | None = None, kohya: bool = False):
        self.model = model
        self.names = {n for n, _ in model.named_modules()}
        self.rename = rename
        self.kohya = kohya
        self.kmap = _kohya_name_map(model) if kohya else {}
        self._norms: dict[str, list[str]] | None = None

    def module(self, name: str) -> nn.Module | None:
        return self.model.get_submodule(name) if name in self.names else None

    def own_name(self, name: str) -> str:
        """The name, or the rename of it when the model has no module of that name."""
        if name not in self.names and self.rename is not None:
            name = self.rename(name)
        return name

    def layer(self, name: str) -> tuple[str | None, str]:
        """(kind, target) of a LoRA / bias entry: kind "conv" (a Conv2d, target its name), "linear" (a Linear-like
        layer or a LoRALinear, target its name, renamed if need be) or None (no such layer; target the name tried)."""
        name = self.kmap.get(name, name)  # kohya's lora_unet_<path with _> -> the model's own module name
        if isinstance(self.module(name), nn.Conv2d):
            return "conv", name
        target = self.own_name(name)
        module = self.module(target)
        if module is not None and (isinstance(module, LoRALinear) or _is_linear_like(module)):
            return "linear", target
        return None, name

    def kohya_norm(self, name: str) -> str | None:
        """The model's norm a kohya name (lora_unet_<path with _>) names, through the kohya norm map (built when first
        asked); None when the file is not kohya or no norm has that path. A stem two modules share (two norms, or a
        norm and a layer) is an error (ValueError), whatever the offset's shape."""
        if not self.kohya:
            return None
        if self._norms is None:
            self._norms = _kohya_norm_map(self.model, self.kmap)
        found = self._norms.get(name)
        if found and len(found) > 1:
            raise ValueError(f"Ambiguous kohya module names: {found[0]} and {found[1]}")
        return found[0] if found else None

    def norm(self, name: str) -> tuple[str, nn.Module | None]:
        """(target, module) of a norm's weight or bias offset (diff / w_norm, diff_b / b_norm): module None unless the
        model has a module of that name (or its rename) that is not Linear-like (the caller checks its weight or
        bias). A kohya name (lora_unet_<path with _>) is the model's norm of that path; one two modules share is an
        error (kohya_norm)."""
        name = self.kohya_norm(name) or name
        name = self.own_name(name)
        module = self.module(name)
        return name, (module if module is not None and not _is_linear_like(module) else None)


def _add_conv_extra(model: nn.Module, conv: nn.Conv2d, entry: tuple, strength: float) -> bool:
    """Record a sampling-only LoRA entry for a Conv2d (applied by set_extras_enabled as a forward hook); False when
    its shapes do not fit the layer. down [r, in, kh, kw], up [out, r] or [out, r, 1, 1]."""
    kind, down, up, scale = entry
    if kind != "lora":
        return False
    if up.dim() == 2:
        up = up[:, :, None, None]
    if (down.dim() != 4 or up.dim() != 4 or conv.groups != 1 or conv.padding_mode != "zeros"
            or down.shape[1] != conv.in_channels or tuple(down.shape[2:]) != tuple(conv.kernel_size)
            or up.shape[0] != conv.out_channels or up.shape[1] != down.shape[0] or tuple(up.shape[2:]) != (1, 1)):
        return False
    model.__dict__.setdefault("_rz_conv_extras", []).append((conv, down, up, scale * strength))
    return True


def _set_conv_extras(model: nn.Module, enabled: bool) -> None:
    """Switch the Conv2d LoRA entries on (one forward hook each, adding up(down(x)) x scale to the conv's output, the
    weights staged once on the conv's device) or off (hooks and staged copies gone). Idempotent."""
    for handle in model.__dict__.pop("_rz_conv_hooks", []):
        handle.remove()
    if not enabled:
        return
    import torch.nn.functional as F

    handles = []
    for conv, down, up, scale in model.__dict__.get("_rz_conv_extras", []):
        w = conv.weight
        dtype = w.dtype if w.dtype.is_floating_point else torch.float32
        staged = [down.to(w.device, dtype), up.to(w.device, dtype)]

        def hook(m, args, out, staged=staged, scale=scale):
            x = args[0]
            d, u = staged
            if d.dtype != x.dtype:
                d, u = d.to(x.dtype), u.to(x.dtype)
            h = F.conv2d(x, d, stride=m.stride, padding=m.padding, dilation=m.dilation)
            return out + F.conv2d(h, u) * scale

        handles.append(conv.register_forward_hook(hook))
    model.__dict__["_rz_conv_hooks"] = handles


def _pruned_adaln(model: nn.Module, target: str, module: nn.Module, entry: tuple, strength: float) -> tuple | None:
    """An AdaLN entry of the full MiniMax H3 model (down [r, 2688]) on a pruned model, whose AdaLN Linears read 8 values
    (a file's curve table) or 9 (pruned on load): the entry to attach to the Linear as any other, or None once its rows
    are on the AdalnProj (h3/model.py). An entry that fits the Linear already, or nothing, is returned as it is."""
    _, down, up, scale = entry
    proj = model.get_submodule(target.rsplit(".", 1)[0])
    if (down.dim() != 2 or down.shape[1] == module.in_features or up.shape[0] != module.out_features
            or not hasattr(proj, "add_sampling_rows")):
        return entry
    basis = getattr(model, "adaln_basis", None)
    if basis is not None and down.shape[1] == basis.shape[0]:
        # pruned on load: silu(emb) is the mean plus basis @ c, and the model's time embedding is [c, 1]
        projection = torch.cat([basis.float().cpu(), model.adaln_mean.float().cpu()[:, None]], dim=1)
        return "lora", down.float() @ projection, up, scale
    table = getattr(model, "adaln_t_table", None)
    if table is not None:
        from .h3.model import silu_temb_grid

        if down.shape[1] == silu_temb_grid().shape[1]:
            proj.add_sampling_rows(table, down, up, scale * strength)
            return None
    return entry


def attach_extra_lora(model: nn.Module, path: str, strength: float = 1.0,
                      rename: Callable[[str], str] | None = None,
                      convert: Callable[[dict], dict] | None = None, report: dict | None = None,
                      guidance: bool = False, adaln: bool = False) -> int:
    """Attach a sampling-only LoRA (e.g. a turbo/step-distill LoRA) to the model, with its diff_b bias offsets and the
    `diff` weight offsets of normalization layers. rename: maps a file's module name that the model does not have to
    the model's own (another trainer's layout, e.g. ComfyUI's Krea 2 names); convert: rewrites the whole file first
    (ComfyUI's fused FIBO 2.0 layout). Returns the modules matched; the unmatched ones are logged.
    report: filled with how much of the file was used: matched (modules), missed (entries no module took), unread
    (keys of kinds this loader cannot apply) and unread_kinds (their names).
    guidance: see attach_guidance_lora.
    adaln: apply MiniMax H3's full-model AdaLN layers to a pruned model too (_pruned_adaln); left out otherwise."""
    state = load_file(str(path))
    refuse_oftlora_file(state, path, "a sampling-only LoRA")
    if guidance and (offsets := [k for k in state if k.endswith((".diff", ".diff_b"))]):
        log.warning("%s: %d bias and norm offsets are ignored (only LoRA layers can act in the guidance pass alone)",
                    Path(path).name, len(offsets))
        state = {k: v for k, v in state.items() if k not in offsets}
    if convert is not None:
        state = convert(state)
    peft_meta = read_peft_metadata(path)
    # keep_half: the extras stay in RAM for the whole run, and every forward casts them to its own dtype
    entries = parse_comfy_lora(state, default_alpha=peft_meta.get("lora_alpha"),
                               alpha_pattern=peft_meta.get("alpha_pattern"), keep_half=True)
    biases = parse_bias_diffs(state)
    res = LayerResolver(model, rename, kohya=any(k.startswith("lora_unet_") for k in state))

    matched, missed = set(), []
    for stem in [k[: -len(".diff")] for k in state if k.endswith(".diff")]:  # a norm's weight offset
        name, module = res.norm(_module_name(stem))
        weight = getattr(module, "weight", None) if module is not None else None
        delta = state[stem + ".diff"]
        if not isinstance(weight, torch.Tensor) or tuple(weight.shape) != tuple(delta.shape):
            missed.append(name)
            continue
        diffs = model.__dict__.setdefault("_rz_param_diffs", [])
        diffs.append((weight, weight.detach().clone(), delta.to(weight.device, torch.float32) * strength))
        matched.add(name)
    for kind, table in (("lora", entries), ("bias", biases)):
        for name, value in table.items():
            found, target = res.layer(name)
            if found == "conv":  # a Conv2d target: a LoRA entry is applied by a forward hook (a bias offset is not)
                if kind == "lora" and not guidance and _add_conv_extra(model, res.module(target), value, strength):
                    matched.add(target)
                else:
                    missed.append(target)
                continue
            if found is None:
                missed.append(target)
                continue
            module = model.get_submodule(target)
            if adaln and kind == "lora" and value[0] == "lora" and target.endswith(".adaln_proj.linear"):
                value = _pruned_adaln(model, target, module, value, strength)
                if value is None:  # its rows are on the AdalnProj: the Linear stays as it is
                    matched.add(target)
                    continue
            if kind == "lora" and value[0] == "lora" and value[1].dim() == 4:  # a 1x1 conv file entry on a Linear
                if value[1].shape[2:] != (1, 1) or value[2].shape[2:] != (1, 1):
                    missed.append(name)
                    continue
                value = ("lora", value[1].flatten(1), value[2].flatten(1), value[3])
            if not isinstance(module, LoRALinear):
                module = _wrap(model, target, rank=1, alpha=1.0, trainable=False)
            if kind == "lora":
                ekind, first, second, scale = value
                if ekind == "lokr":
                    a, b = first.shape
                    c, d = second.shape
                    if a * c != module.out_features or b * d != module.in_features:
                        missed.append(name)
                        continue
                elif first.shape[1] != module.in_features or second.shape[0] != module.out_features:
                    missed.append(name)  # (the same layer names on a model of another width)
                    continue
                (module.guidance_extras if guidance else module.extras).append((ekind, first, second, scale * strength))
            else:
                if value.numel() != module.out_features:
                    missed.append(name)
                    continue
                module.extra_biases.append((value, strength))
            matched.add(target)
    if missed:
        log.warning("%s: %d of %d LoRA entries match no layer of this model (e.g. %s)", Path(path).name, len(missed),
                    len(entries) + len(biases), ", ".join(sorted(missed)[:3]))
    read = (".lora_down.weight", ".lora_up.weight", ".lora_A.weight", ".lora_B.weight", ".alpha", ".diff_b",
            ".diff", ".lokr_w1", ".lokr_w2", ".lokr_w1_a", ".lokr_w1_b", ".lokr_w2_a", ".lokr_w2_b")
    # a complete LoHa entry (all four tensors, no Tucker) is read; a partial or Tucker one is named in the warning
    loha_read = {f"{stem}.{LY.FILE_SUFFIX[p]}" for stem, kind in LY.file_entries(state).items()
                 if kind == "loha" and f"{stem}.hada_t1" not in state and f"{stem}.hada_t2" not in state
                 for p in LY.PARTS["loha"]}
    state = {k: v for k, v in state.items() if k not in loha_read}
    unread = sorted({k.rsplit(".", 2)[-2] if k.endswith(".weight") else k.rsplit(".", 1)[-1]
                     for k in state if not k.endswith(read)})
    if unread:  # full weight diffs (diff), DoRA (dora_scale), Tucker LoKr / LoHa (lokr_t2, hada_t1)
        log.warning("%s: %d entries of kinds this loader cannot apply are ignored (%s); only LoRA (lora_down/up, "
                    "lora_A/B), LoKr (lokr_w1/w2), LoHa (hada_w1/w2) and diff_b are applied while sampling", Path(path).name,
                    sum(1 for k in state if not k.endswith(read)), ", ".join(unread[:5]))
    if report is not None:
        report.update(matched=len(matched), missed=len(set(missed) - matched),
                      unread=sum(1 for k in state if not k.endswith(read)), unread_kinds=unread[:5])
    return len(matched)


def attach_guidance_lora(model: nn.Module, path: str, strength: float = 1.0,
                         rename: Callable[[str], str] | None = None,
                         convert: Callable[[dict], dict] | None = None) -> int:
    """Attach a sampling-only LoRA that acts in the text-free pass of guidance alone (guidance_pass), never in the
    prompt's: Ideogram 4's unconditional LoRA. As attach_extra_lora otherwise; returns the modules matched."""
    return attach_extra_lora(model, path, strength, rename=rename, convert=convert, guidance=True)


@contextmanager
def guidance_pass(model: nn.Module):
    """The forwards inside are a sample's text-free guidance pass: the guidance LoRA is on, if one is attached and the
    sampling extras are on. The weights stay where stage_extras put them; only a flag changes."""
    layers = [m for m in model.modules() if isinstance(m, LoRALinear) and m.guidance_extras]
    for m in layers:
        m.guidance_on = True
    try:
        yield
    finally:
        for m in layers:
            m.guidance_on = False


def flattened_module_names(names) -> dict[str, list[str]]:
    """{a module name with its dots as underscores: the module names that flatten to it}: how a kohya file names
    layers once lora_unet_ is gone (blocks_0_attn_out_proj for blocks.0.attn.out_proj). A key with two names is
    ambiguous and is not used."""
    out: dict[str, list[str]] = {}
    for n in names:
        if n:
            out.setdefault(n.replace(".", "_"), []).append(n)
    return out


def attach_training_adapter(model: nn.Module, path: str, strength: float = 1.0,
                            rename: Callable[[str], str] | None = None,
                            convert: Callable[[dict], dict] | None = None) -> int:
    """Attach a training adapter: a LoRA file applied while training and off while sampling (it follows the extras'
    switch: on whenever they are off), never part of the saved LoRA. Only LoRA entries (lora_down/up, lora_A/B; LoHa as its rank-r^2 LoRA) are
    read. Returns the modules matched; the unmatched ones are logged."""
    state = load_file(str(path))
    refuse_oftlora_file(state, path, "a training adapter")
    if convert is not None:
        state = convert(state)
    peft_meta = read_peft_metadata(path)
    entries = parse_comfy_lora(state, default_alpha=peft_meta.get("lora_alpha"),
                               alpha_pattern=peft_meta.get("alpha_pattern"), loha_as_lora=True)
    names = {n for n, _ in model.named_modules()}
    plain: dict[str, list[str]] | None = None  # kohya's flattened names (blocks_0_attn_out_proj) -> ours, built if needed
    matched, missed, skipped = set(), [], 0
    for name, (kind, down, up, scale) in entries.items():
        if kind != "lora":
            skipped += 1
            continue
        if name not in names and rename is not None:
            name = rename(name)
        if name not in names:  # a kohya file (lora_unet_ + the module name with dots as underscores): its one layer
            if plain is None:
                plain = flattened_module_names(names)
            hits = plain.get(name, [])
            name = hits[0] if len(hits) == 1 else name
        module = model.get_submodule(name) if name in names else None
        if module is None or not (isinstance(module, LoRALinear) or _is_linear_like(module)) \
                or down.shape[1] != module.in_features or up.shape[0] != module.out_features:
            missed.append(name)
            continue
        if not isinstance(module, LoRALinear):
            module = _wrap(model, name, rank=1, alpha=1.0, trainable=False)
        dev, dtype = module.lora_down.weight.device, module.compute_dtype
        down, up = down.to(dev, dtype), (up * (scale * strength)).to(dev, dtype)
        if module.train_down is not None:  # a second adapter on the layer: the ranks side by side
            down, up = torch.cat([module.train_down, down]), torch.cat([module.train_up, up], dim=1)
        module.train_down, module.train_up = down, up
        matched.add(name)
    if missed:
        log.warning("%s: %d of %d training adapter entries match no layer of this model (e.g. %s)", Path(path).name,
                    len(missed), len(entries), ", ".join(sorted(missed)[:3]))
    if skipped:
        log.warning("%s: %d LoKr entries ignored (a training adapter is read as a LoRA)", Path(path).name, skipped)
    return len(matched)


def extras_active(model: nn.Module) -> bool:
    """Whether a sampling-only LoRA is attached and switched on."""
    return bool(model.__dict__.get("_rz_conv_hooks")) or any(
        isinstance(m, LoRALinear) and m.extras_enabled and (m.extras or m.extra_biases)
        or getattr(m, "sampling_on", False) for m in model.modules())


def set_extras_enabled(model: nn.Module, enabled: bool) -> None:
    swap = model.__dict__.get("_rz_block_swap")
    if swap is not None:  # norm offsets change the streamed weights: no stale prefetched copies
        swap.reset()
    for m in model.modules():
        if getattr(m, "sampling_rows", ()):  # MiniMax H3's AdaLN rows on a pruned model (h3/model.AdalnProj)
            m.sampling_on = enabled
        if isinstance(m, LoRALinear):
            m.extras_enabled = enabled
            if enabled and (m.extras or m.extra_biases or m.guidance_extras):
                m.stage_extras()  # on the layer's device once, not uploaded on every forward of the round
            else:
                m.unstage_extras()  # the GPU copies go; the originals stay in RAM
    _set_conv_extras(model, enabled)  # Conv2d entries (SDXL's DMD2 LoRA): hooks on while sampling, off for training
    with torch.no_grad():  # norm weight offsets: swapped in for sampling, the original weight back for training
        per_weight: dict[int, list] = {}  # several files' offsets on one weight add up (each was set alone, so the
        for weight, original, delta in model.__dict__.get("_rz_param_diffs", []):  # last file's won)
            if weight.device != original.device:  # the model moved since the LoRA was attached
                original.data = original.data.to(weight.device)
                delta.data = delta.data.to(weight.device)
            row = per_weight.setdefault(id(weight), [weight, original, None])  # the first file's copy: the original
            row[2] = delta.float() if row[2] is None else row[2] + delta
        for weight, original, total in per_weight.values():
            weight.copy_((original.float() + total).to(weight.dtype) if enabled else original)
