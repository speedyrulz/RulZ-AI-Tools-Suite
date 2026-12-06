"""HRA (Householder reflection adaptation) math for RulZ AI Trainer's network_type "hra".

Adapted from Hugging Face PEFT's tuners/hra (Apache-2.0, Copyright the HuggingFace Inc. team): the init, the compact WY
form of the product of reflections and the forward that never builds the dense H.

A layer trains r Householder vectors hra_u [in, r]; its weight becomes W' = W H with H = H_1 ... H_r,
H_i = I - 2 v_i v_i^T and v_i = u_i / ||u_i||. The product is kept in compact WY form, H = I - V T V^T with V the
normalized columns and T = (I/2 + triu(V^T V, 1))^-1 (upper triangular), so nothing is applied one reflection at a time.

Two choices differ from a naive port:

  * No Gram-Schmidt (PEFT's apply_GS): measured here, with it the step-0 change is ||W (H - I)|| / ||W|| = 0.36 (the
    layer is not the base model any more) and the gradient norm was about 5e16. Without it, paired identical columns
    (the init below) make H = I exactly while the gradient stays finite and nonzero.
  * The r-dimensional projections run in fp32 whatever the activations' dtype. Near the init H - I is tiny, and in bf16
    the relative error of the input shift (x V) T^T V^T was 820% (eps 1e-4) against 0.7% with fp32 projections.

The forward is y = base(x - s (x V) T^T V^T): one call of the frozen layer, so it also works on quantized (int8 / fp8 /
nvfp4) bases, and in exact arithmetic equals W + s (W H - W) (s the strength), which is what the exported LoRA gives in
ComfyUI. In bf16 the layer's output then carries the same rounding error as a plain LoRA's (base + up(down(x))) and as
the exported LoRA merged into a bf16 weight: measured equal at every size of change (1024 x 1024 layer, rank 16).

The shareable file is an exact plain LoRA of the weight change W (H - I) = -W V T V^T. Saving up = -W V T and
down = V^T would lose it in bf16 near the init (measured 540% off), so V is re-factored by a QR in fp32:
V = Q R, down = Q^T [r, in], up = -W Q (R T R^T) [out, r].
"""
from __future__ import annotations

import json
import math
from pathlib import Path

import torch
from safetensors.torch import load_file
from torch import nn

from .atomic import save_safetensors

KIND = "hra"
NATIVE_FILE = "adapter_native.safetensors"  # a state folder's own HRA vectors (DeLoRA's native file has the same name)
TRAINED_AS_KEY = "rulztrainer_trained_as"


def trained_as(rank: int) -> dict:
    """What an HRA file records it was trained as (rulztrainer_trained_as)."""
    return {"kind": KIND, "rank": int(rank)}


def _wide(dtype: torch.dtype) -> torch.dtype:
    """fp32, or float64 when that is what a test runs in: never narrower than fp32."""
    return torch.promote_types(dtype, torch.float32)


def check_rank(rank: int) -> None:
    if int(rank) < 2 or int(rank) % 2:
        raise ValueError(f"HRA needs an even lora_rank of at least 2 (reflections start in identical pairs), got {rank}")


def init_u(in_features: int, rank: int, generator=None) -> torch.Tensor:
    """PEFT's reset_hra_parameters for even r: kaiming-uniform half, every column repeated twice, so H = I at step 0
    (a pair of identical reflections cancels) while the gradient on u is not zero."""
    check_rank(rank)
    half = torch.zeros(in_features, rank // 2)
    nn.init.kaiming_uniform_(half, a=math.sqrt(5), generator=generator)
    return torch.repeat_interleave(half, 2, dim=1)


def householder_vt(u: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """(V [in, r], T [r, r]) in fp32 with H = I - V T V^T (compact WY of the r reflections, no Gram-Schmidt)."""
    u = u.to(_wide(u.dtype))
    eye = torch.eye(u.shape[1], device=u.device, dtype=u.dtype)
    v = u / u.norm(dim=0)
    tinv = 0.5 * eye + torch.triu(v.T @ v, diagonal=1)
    t = torch.linalg.solve_triangular(tinv, eye, upper=True)
    return v, t


class _Project(torch.autograd.Function):
    """P = x V in fp32 for x of any dtype. Saves x as it is (not an fp32 copy: activation memory like a LoRA's);
    the backward gives dx in x's dtype and dV in fp32."""

    @staticmethod
    def forward(ctx, x, v):
        ctx.save_for_backward(x, v)
        return x.to(v.dtype) @ v

    @staticmethod
    def backward(ctx, dp):
        x, v = ctx.saved_tensors
        dx = (dp @ v.T).to(x.dtype) if ctx.needs_input_grad[0] else None
        dv = None
        if ctx.needs_input_grad[1]:
            dv = x.reshape(-1, x.shape[-1]).to(dp.dtype).T @ dp.reshape(-1, dp.shape[-1])
        return dx, dv


def input_delta(x: torch.Tensor, u: torch.Tensor) -> torch.Tensor:
    """Delta x = (x V) T^T V^T in x's dtype: what the layer subtracts from its input, since x H^T = x - Delta x."""
    v, t = householder_vt(u)
    p = _Project.apply(x, v)
    return ((p @ t.T) @ v.T).to(x.dtype)


@torch.no_grad()
def weight_change(w: torch.Tensor, u: torch.Tensor) -> torch.Tensor:
    """W (H - I) = -W V T V^T [out, in] in fp32."""
    v, t = householder_vt(u.detach())
    return -((w.to(v.dtype) @ v) @ t) @ v.T


@torch.no_grad()
def lora_factors(w: torch.Tensor, u: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """(down [r, in], up [out, r]) fp32 with up @ down = W (H - I), through V = Q R (see the module docstring)."""
    v, t = householder_vt(u.detach())
    q, r = torch.linalg.qr(v, mode="reduced")
    down = q.T.contiguous()
    up = -(w.to(q.dtype) @ q) @ (r @ t @ r.T)
    return down, up.contiguous()


# ---------------------------------------------------------------- the native file of a training state


def save_native(injected: dict, path) -> int:
    """The Householder vectors of every trainable HRA wrapper in `injected` as <module>.hra_u (fp32), for a state
    folder (the shareable file holds only the change, which cannot resume a run). Returns the modules written (0:
    nothing written, no HRA layer)."""
    tensors, rank = {}, 0
    for name, m in injected.items():
        if getattr(m, "kind", None) != KIND or not getattr(m, "trainable", True):
            continue
        tensors[f"{name}.hra_u"] = m.hra_u.detach().to("cpu", torch.float32).contiguous()
        rank = max(rank, int(m.rank))
    if not tensors:
        return 0
    save_safetensors(tensors, path, metadata={TRAINED_AS_KEY: json.dumps(trained_as(rank))})
    return len(tensors)


def load_native(injected: dict, path) -> int:
    """Continue exactly: the saved vectors into the HRA wrappers; raises when the file is missing, a layer is not HRA,
    or a vector is absent or of another shape (never a silent partial load). Returns the modules loaded."""
    path = Path(path)
    if not path.is_file():
        raise ValueError(f"{path.parent.name} has no {NATIVE_FILE}: an HRA run resumes from the state folder's native "
                         "file (its lora.safetensors holds only the converted change). It was not saved by an HRA run, "
                         "or the file was left out when the folder was copied")
    state = load_file(str(path))
    loaded = 0
    for name, m in injected.items():
        if not getattr(m, "trainable", True):
            continue  # save_native leaves these out
        if m.kind != KIND:
            raise ValueError(f"{name} is not an HRA layer (network_type {m.kind})")
        t = state.get(f"{name}.hra_u")
        if t is None:
            raise ValueError(f"{NATIVE_FILE} has no {name}.hra_u: same rank, targets and blocks "
                             "(lora_rank / lora_targets / lora_blocks)?")
        if tuple(t.shape) != tuple(m.hra_u.shape):
            raise ValueError(f"{name}.hra_u: the file has {tuple(t.shape)}, this run {tuple(m.hra_u.shape)} (lora_rank "
                             "differs?)")
        with torch.no_grad():
            m.hra_u.copy_(t.to(m.hra_u.device, m.hra_u.dtype))
        loaded += 1
    return loaded
