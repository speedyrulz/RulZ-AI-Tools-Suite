"""LoHa and GLoRA (network_type "loha" / "glora"): the two LyCORIS adapter kinds that ComfyUI's weight adapters read as
they are, with the math, the shapes, the init and the file keys in one place (lora.LoRALinear and the loaders call in).

LoHa (Hadamard product of two rank-r pairs; LyCORIS algo "loha", also in PEFT). Keys <stem>.hada_w1_a [out, r],
.hada_w1_b [r, in], .hada_w2_a [out, r], .hada_w2_b [r, in] and the scalar .alpha. The weight change is
    delta = ((w1_a @ w1_b) * (w2_a @ w2_b)) * (alpha / r),     r = hada_w1_b.shape[0]
(no alpha key: scale 1), merged as W + strength * delta. The effective rank reaches r^2. The Hadamard product of two
rank-r matrices is a rank-r^2 product, A' = rows (w1_a[o, i] * w2_a[o, j]) and B' = (w1_b[i, n] * w2_b[j, n]), so
delta @ x = A' @ (B' @ x) never builds [out, in] when r * r * (out + in) < out * in. Init as LyCORIS (no scalar):
w1_b ~ N(0, 1), w1_a ~ N(0, 0.1), w2_b ~ N(0, 1), w2_a = 0: the change is 0 at step 0. Tucker keys (hada_t1 / t2)
belong to conv layers and are not written.

GLoRA (LyCORIS algo "glora", new layout). Keys <stem>.a1.weight [in, r], .a2.weight [r, in], .b1.weight [out, r],
.b2.weight [r, in] and .alpha. The change depends on the layer's own weight:
    delta = (W @ a1 @ a2 + b1 @ b2) * (alpha / r),     r = a2.shape[0]
so the layer runs on a modified input, y = base(x + s * a1(a2 x)) + s * b1(b2 x) with s = alpha / r (times the
multiplier), which holds for a quantized frozen layer as it is. The bias is not changed. ComfyUI tells the "new"
layout from the old one by shapes (its calculate_weight): a square layer (in == out) is read as the old layout when
r == out, so a GLoRA rank must stay below min(in, out) for every targeted layer (check_glora_rank). Init: a1 and b1
kaiming-uniform (a = sqrt(5)), a2 and b2 zero. Because W @ a1 @ a2 comes from the base weights, a saved file is exact for
the base precision it was trained on and slightly different on a base of another precision.
"""
from __future__ import annotations

import math

import torch
from torch import nn

KINDS = ("loha", "glora")
PARTS = {"loha": ("loha_w1_a", "loha_w1_b", "loha_w2_a", "loha_w2_b"),
         "glora": ("glora_a1", "glora_a2", "glora_b1", "glora_b2")}
# the part name -> the file key suffix after the stem (ComfyUI / LyCORIS names)
FILE_SUFFIX = {"loha_w1_a": "hada_w1_a", "loha_w1_b": "hada_w1_b", "loha_w2_a": "hada_w2_a", "loha_w2_b": "hada_w2_b",
               "glora_a1": "a1.weight", "glora_a2": "a2.weight", "glora_b1": "b1.weight", "glora_b2": "b2.weight"}
ALGO = {"loha": "loha", "glora": "glora"}  # ss_network_args "algo"
LABEL = {"loha": "LoHa", "glora": "GLoRA"}
ALL_PARTS = tuple(p for kind in KINDS for p in PARTS[kind])
FILE_MARKERS = (".hada_w1_a", ".a1.weight")  # a stem's marker key for each kind (file_module_names)


def is_kind(kind: str) -> bool:
    return kind in KINDS


def shapes(kind: str, out_features: int, in_features: int, rank: int) -> dict[str, tuple]:
    """The tensor shapes of a kind on a layer of [out, in]."""
    r = int(rank)
    if kind == "loha":
        return {"loha_w1_a": (out_features, r), "loha_w1_b": (r, in_features),
                "loha_w2_a": (out_features, r), "loha_w2_b": (r, in_features)}
    check_glora_rank(r, out_features, in_features)
    return {"glora_a1": (in_features, r), "glora_a2": (r, in_features),
            "glora_b1": (out_features, r), "glora_b2": (r, in_features)}


def check_glora_rank(rank: int, out_features: int, in_features: int, name: str = "") -> None:
    """GLoRA needs rank < min(in, out): ComfyUI reads a square layer with rank == out as the old layout (calculate_weight),
    a different weight change, and a rank at or above the layer's size is no low-rank change anyway."""
    if rank < 1 or rank >= min(out_features, in_features):
        where = f" ({name})" if name else ""
        raise ValueError(f"GLoRA rank {rank} must be at least 1 and below the smaller side of every layer it targets: "
                         f"a layer of {out_features} x {in_features}{where} cannot take it (ComfyUI would read a square "
                         "layer with rank = size as the old GLoRA layout). Lower lora_rank")


def comfy_glora_is_new_layout(a1: torch.Tensor, a2: torch.Tensor, b1: torch.Tensor, b2: torch.Tensor,
                              weight_shape) -> bool:
    """ComfyUI's shape rule (comfy/weight_adapter/glora.py calculate_weight), with v = (a1, a2, b1, b2): the layout is
    "old" only when v[3].shape[1] == v[2].shape[0] == v[0].shape[0] == v[1].shape[1] (a square layer) and the rank
    equals the layer's output size; everything else is the new layout this trainer writes."""
    old = b2.shape[1] == b1.shape[0] == a1.shape[0] == a2.shape[1]
    if b2.shape[0] == b1.shape[1] == a1.shape[1] == a2.shape[0]:
        if old and a2.shape[0] == weight_shape[0] and weight_shape[0] == weight_shape[1]:
            return False
        return True
    return not old


@torch.no_grad()
def init_parts(kind: str, part_shapes: dict[str, tuple], generator=None) -> dict[str, torch.Tensor]:
    """Fresh CPU fp32 weights as LyCORIS initializes them (the change is zero at step 0)."""
    out = {}
    for part, shape in part_shapes.items():
        if part in ("loha_w1_b", "loha_w2_b"):
            w = torch.randn(shape, generator=generator)
        elif part == "loha_w1_a":
            w = torch.randn(shape, generator=generator) * 0.1
        elif part in ("glora_a1", "glora_b1"):
            w = torch.empty(shape)
            nn.init.kaiming_uniform_(w, a=math.sqrt(5), generator=generator)
        else:  # loha_w2_a, glora_a2, glora_b2
            w = torch.zeros(shape)
        out[part] = w
    return out


def loha_delta(w1a: torch.Tensor, w1b: torch.Tensor, w2a: torch.Tensor, w2b: torch.Tensor) -> torch.Tensor:
    """The unscaled change [out, in]: (w1_a @ w1_b) * (w2_a @ w2_b), as ComfyUI builds it."""
    return (w1a @ w1b) * (w2a @ w2b)


def loha_factored(out_features: int, in_features: int, rank: int) -> bool:
    """Whether the rank-r^2 product is cheaper than the full change for a layer of this size."""
    return rank * rank * (out_features + in_features) < out_features * in_features


def loha_update(x: torch.Tensor, w1a: torch.Tensor, w1b: torch.Tensor, w2a: torch.Tensor, w2b: torch.Tensor,
                factored: bool | None = None) -> torch.Tensor:
    """delta @ x for x [..., in] (unscaled): through the rank-r^2 factors, or the built change when that is cheaper
    (factored None picks by size). Gradients reach all four factors either way."""
    out_f, r = w1a.shape
    in_f = w1b.shape[1]
    if factored is None:
        factored = loha_factored(out_f, in_f, r)
    if not factored:
        return nn.functional.linear(x, loha_delta(w1a, w1b, w2a, w2b))
    a = (w1a[:, :, None] * w2a[:, None, :]).reshape(out_f, r * r)
    b = (w1b[:, None, :] * w2b[None, :, :]).reshape(r * r, in_f)
    return nn.functional.linear(nn.functional.linear(x, b), a)


def glora_delta(weight: torch.Tensor, a1: torch.Tensor, a2: torch.Tensor, b1: torch.Tensor,
                b2: torch.Tensor) -> torch.Tensor:
    """The unscaled change [out, in]: W @ a1 @ a2 + b1 @ b2 (ComfyUI's new layout)."""
    return (weight.float() @ a1.float()) @ a2.float() + b1.float() @ b2.float()


def glora_input(x: torch.Tensor, a1: torch.Tensor, a2: torch.Tensor, scale: float) -> torch.Tensor:
    """x + scale * a1 (a2 x): the input the frozen layer sees (W (x + s a1 a2 x) = W x + s W a1 a2 x)."""
    return x + nn.functional.linear(nn.functional.linear(x, a2), a1) * scale


def glora_output(base, x: torch.Tensor, a1, a2, b1, b2, scale: float) -> torch.Tensor:
    """base(x + s a1 a2 x) + s b1 b2 x. The base layer's own bias is added once, by base itself."""
    y = base(glora_input(x, a1.to(x.dtype), a2.to(x.dtype), scale))
    return y + nn.functional.linear(nn.functional.linear(x, b2.to(x.dtype)), b1.to(x.dtype)) * scale


def delta_of(kind: str, parts: dict[str, torch.Tensor], scale: float, weight: torch.Tensor | None = None) -> torch.Tensor:
    """The scaled weight change [out, in] (fp32) of a kind from its tensors; GLoRA needs the layer's weight."""
    p = {k: v.float() for k, v in parts.items()}
    if kind == "loha":
        return loha_delta(p["loha_w1_a"], p["loha_w1_b"], p["loha_w2_a"], p["loha_w2_b"]) * scale
    if weight is None:
        raise ValueError("a GLoRA change depends on the layer's weight: it cannot be built from the file alone")
    return glora_delta(weight, p["glora_a1"], p["glora_a2"], p["glora_b1"], p["glora_b2"]) * scale


def export_keys(kind: str, key: str, parts: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    """{<stem>.<file suffix>: tensor} for the kind's parts (the alpha key is the caller's)."""
    return {f"{key}.{FILE_SUFFIX[p]}": parts[p] for p in PARTS[kind]}


def file_stem(kind: str, state: dict, name: str, prefixes) -> str | None:
    """The key stem (prefix + module name) a file holds this kind's tensors under, or None."""
    marker = FILE_SUFFIX[PARTS[kind][0]]
    return next((p + name for p in prefixes if f"{p}{name}.{marker}" in state), None)


def read_parts(kind: str, state: dict, stem: str) -> dict[str, torch.Tensor] | None:
    """The kind's tensors under a stem as {part: tensor}, None when a key is missing."""
    out = {}
    for p in PARTS[kind]:
        t = state.get(f"{stem}.{FILE_SUFFIX[p]}")
        if t is None:
            return None
        out[p] = t
    return out


def file_entries(state: dict) -> dict[str, str]:
    """{stem: kind} of every LoHa / GLoRA module a file state holds: a stem with all four tensors of the kind (GLoRA's
    a1 / a2 / b1 / b2 are common names, so one of them alone is not taken for it). Tucker keys are not read."""
    out = {}
    for k in state:
        for kind in KINDS:
            suffix = "." + FILE_SUFFIX[PARTS[kind][0]]
            if k.endswith(suffix):
                stem = k[: -len(suffix)]
                if all(f"{stem}.{FILE_SUFFIX[p]}" in state for p in PARTS[kind]):
                    out[stem] = kind
    return out


def loha_extra_entry(state: dict, stem: str):
    """(w1a, w1b, w2a, w2b, scale) of a LoHa file module as a sampling-only extra, or None (a key missing, or a
    Tucker entry). scale = alpha / r as ComfyUI reads it (1 without an alpha key)."""
    if f"{stem}.hada_t1" in state or f"{stem}.hada_t2" in state:
        return None
    parts = read_parts("loha", state, stem)
    if parts is None:
        return None
    alpha = state.get(f"{stem}.alpha")
    r = parts["loha_w1_b"].shape[0]
    scale = float(alpha) / r if alpha is not None else 1.0
    return (*(parts[p].float() for p in PARTS["loha"]), scale)
