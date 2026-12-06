"""DeLoRA (Decoupled Low-rank Adaptation) as the trainer's adapter kind `network_type: delora`.

Source: Bini et al. 2025, "Decoupling Angles and Strength in Low-rank Adaptation" (https://huggingface.co/papers/2503.18225),
and its implementation in PEFT 0.22.0 (src/peft/tuners/delora, Apache-2.0, Copyright 2025-present the HuggingFace Inc.
team). The math here follows PEFT's `_compute_delta` and `DeloraLinear.forward`.

Per targeted Linear (in -> out) and rank r the trained tensors are (fp32):
  delora_A       [r, in]    kaiming-uniform (a = sqrt(5)), the input directions
  delora_B       [out, r]   zeros, the output directions
  delora_lambda  [1]        starts at `delora_lambda` (PEFT's default 15): the boundary of the change's size
and one fixed buffer, w_norm [in] = ||W[:, i]|| (the frozen weight's column norms, from the dequantized weight).

Each rank component k is normalized by the norms of its own A row and B column, so only its direction counts:

  s_k   = (lambda / r) / (max(||A_k||, 1e-4) * max(||B[:, k]||, 1e-4))
  delta = B diag(s) A diag(w_norm)           (the weight change, [out, in])

The forward adds linear(linear(dropout(x), A * w_norm), B * s) (the same as PEFT's x * w_norm before A and s between
A and B, with the factors multiplied out first). PEFT's `module_dropout` is a dropout on the input x; the trainer's
`lora_dropout` setting plays that part.

The saved file is an exact plain LoRA: down = A * w_norm [r, in], up = B * s [out, r], so up @ down == delta, at scale
1 (alpha written = rank). The DeLoRA parameters themselves live only in a training state folder
(adapter_native.safetensors), which is what resume_state continues from.

Not run on real weights yet. PEFT refuses quantized layers; here the column norms come from the dequantized weight, so
an int8 / fp8 base works (the same route DoRA's magnitude takes)."""
from __future__ import annotations

import json
import math
from pathlib import Path
from types import SimpleNamespace

import torch
from safetensors import safe_open
from safetensors.torch import load_file

from .atomic import save_safetensors

KIND = "delora"
PARTS = ("delora_A", "delora_B", "delora_lambda")
DEFAULT_LAMBDA = 15.0  # PEFT's default
NORM_FLOOR = 1e-4  # PEFT's clamp on ||A_k|| and ||B_k||
NATIVE_FILE = "adapter_native.safetensors"
TRAINED_AS_KEY = "rulztrainer_trained_as"


def scalings(A: torch.Tensor, B: torch.Tensor, lam: torch.Tensor) -> torch.Tensor:
    """s [r]: (lambda / r) / (||A_k|| * ||B_k||), both norms floored at 1e-4 (PEFT's clamp)."""
    an = torch.clamp(A.norm(dim=1), min=NORM_FLOOR)
    bn = torch.clamp(B.norm(dim=0), min=NORM_FLOOR)
    return (lam.reshape(()) / A.shape[0]) / (an * bn)


def factors(A: torch.Tensor, B: torch.Tensor, lam: torch.Tensor, w_norm: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """(down [r, in], up [out, r]) with up @ down == the weight change: down = A * w_norm, up = B * s. The one place
    the forward, delta_weight and the saved file take their numbers from. w_norm follows A's device (a swapped block's
    buffer can sit in RAM while the adapter is on the GPU)."""
    s = scalings(A, B, lam)
    return A * w_norm.to(A.device, A.dtype)[None, :], B * s[None, :]


def delta(A: torch.Tensor, B: torch.Tensor, lam: torch.Tensor, w_norm: torch.Tensor) -> torch.Tensor:
    down, up = factors(A, B, lam, w_norm)
    return up @ down


def reference_delta(A, B, lam, r: int, w_norm) -> torch.Tensor:
    """PEFT 0.22.0's DeloraLayer._compute_delta, line by line (the tests' reference)."""
    An = torch.clamp(A.norm(dim=1), min=1e-4)
    Bn = torch.clamp(B.norm(dim=0), min=1e-4)
    diag = torch.diag_embed(lam / r / (An * Bn))
    out = B @ diag @ A
    return out * w_norm.unsqueeze(0)


def init_tensors(out_features: int, in_features: int, rank: int, lam: float, generator=None) -> dict[str, torch.Tensor]:
    A = torch.empty(rank, in_features)
    torch.nn.init.kaiming_uniform_(A, a=math.sqrt(5), generator=generator)
    return {"delora_A": A, "delora_B": torch.zeros(out_features, rank), "delora_lambda": torch.full((1,), float(lam))}


def trained_as(rank: int, lam: float) -> dict:
    return {"kind": KIND, "rank": int(rank), "delora_lambda": float(lam)}


def lora_view(m) -> SimpleNamespace:
    """A converted wrapper (or snapshot) as the plain LoRA module lora.export_state_dict and save_lora read: the exact
    factors, alpha = rank, scale 1, multiplier 1."""
    down, up = m.export_factors()
    rank = int(down.shape[0])
    parts = {"lora_down": down.detach(), "lora_up": up.detach()}
    return SimpleNamespace(kind="lora", alpha=float(rank), scale=1.0, rank=rank, factor=getattr(m, "factor", 8),
                           block=getattr(m, "block", 32), constraint=0.0, dora=False, multiplier=1.0,
                           trainable=getattr(m, "trainable", True), adapter_params=lambda parts=parts: parts,
                           trained_as=trained_as(rank, getattr(m, "delora_init", DEFAULT_LAMBDA)))


# ---------------------------------------------------------------- the native file of a training state


def save_native(injected: dict, path) -> int:
    """The DeLoRA tensors of every converted wrapper in `injected` as <module>.<part> (fp32) plus the fixed column norms
    as <module>.delora_w_norm, with the settings in the metadata. Returns the modules written (0: nothing written)."""
    tensors, first = {}, None
    for name, m in injected.items():
        if getattr(m, "kind", None) != KIND or not getattr(m, "trainable", True):
            continue
        for part, p in m.adapter_params().items():
            tensors[f"{name}.{part}"] = p.detach().to("cpu", torch.float32).contiguous()
        tensors[f"{name}.delora_w_norm"] = m.delora_w_norm.detach().to("cpu", torch.float32).contiguous()
        first = first or m
    if first is None:
        return 0
    save_safetensors(tensors, path, metadata={TRAINED_AS_KEY: json.dumps(trained_as(first.rank, first.delora_init))})
    return len(tensors) // 4


def load_native(injected: dict, path) -> int:
    """Continue exactly: the saved DeLoRA tensors (and column norms) into the wrappers; raises when the file is missing
    or does not fit. Returns the modules loaded."""
    path = Path(path)
    if not path.is_file():
        raise ValueError(f"{path.parent.name} has no {NATIVE_FILE}: a DeLoRA run resumes from the state folder's native "
                         "file (its lora.safetensors holds only the converted change). It was not saved by a DeLoRA "
                         "run, or the file was left out when the folder was copied")
    state = load_file(str(path))
    start = lambda_of_file(path)  # the run's starting lambda, which later files record (not this config's value)
    loaded = 0
    for name, m in injected.items():
        if not getattr(m, "trainable", True):
            continue  # save_native leaves these out
        if m.kind != KIND:
            raise ValueError(f"{name} is not a DeLoRA layer (network_type {m.kind})")
        for part, p in m.adapter_params().items():
            t = state.get(f"{name}.{part}")
            if t is None:
                raise ValueError(f"{NATIVE_FILE} has no {name}.{part}: same rank, targets and blocks "
                                 "(lora_rank / lora_targets / lora_blocks)?")
            if tuple(t.shape) != tuple(p.shape):
                raise ValueError(f"{name}.{part}: the file has {tuple(t.shape)}, this run {tuple(p.shape)} (lora_rank "
                                 "differs?)")
            with torch.no_grad():
                p.copy_(t.to(p.device, p.dtype))
        w = state.get(f"{name}.delora_w_norm")
        if w is None or tuple(w.shape) != (m.in_features,):
            raise ValueError(f"{NATIVE_FILE} has no usable {name}.delora_w_norm")
        m.delora_w_norm = w.to(m.delora_A.device, torch.float32).clone()  # the one the run trained with
        if start is not None:
            m.delora_init = start
        loaded += 1
    return loaded


def lambda_of_file(path) -> float | None:
    """The initial lambda a converted file or native file records (rulztrainer_trained_as), or None."""
    try:
        with safe_open(str(path), "pt") as f:
            raw = (f.metadata() or {}).get(TRAINED_AS_KEY)
        return float(json.loads(raw)["delora_lambda"]) if raw else None
    except Exception:  # noqa: BLE001
        return None
