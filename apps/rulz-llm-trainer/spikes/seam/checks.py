"""Shared measurement code for the seam tests (test_seam.py) and the report (seam_report.py). CPU, fp32."""
from __future__ import annotations

import contextlib
import math

import torch
from torch import nn

import families as F
from layerseam import LayerSeam, SeamOwner


def step(model, b) -> torch.Tensor:
    """One forward + backward; returns the loss (detached)."""
    model.zero_grad(set_to_none=True)
    out = model(**b)
    out.loss.backward()
    return out.loss.detach()


def grads(model) -> dict[str, torch.Tensor]:
    return {n: p.grad.detach().clone() for n, p in model.named_parameters() if p.grad is not None}


def trainable(model) -> list[str]:
    return [n for n, p in model.named_parameters() if p.requires_grad]


def max_diff(a: dict, b: dict) -> tuple[float, str]:
    """Largest |a - b| relative to max|a| over all tensors, and where."""
    worst, where = 0.0, ""
    assert a.keys() == b.keys(), sorted(set(a) ^ set(b))
    for k in a:
        scale = max(float(a[k].abs().max()), 1e-12)
        d = float((a[k] - b[k]).abs().max()) / scale
        if d > worst or math.isnan(d):
            worst, where = d, k
    return worst, where


def zero_grads(g: dict) -> list[str]:
    return [k for k, v in g.items() if float(v.abs().max()) == 0.0]


def attach_lora_like(model, rank: int = 4, seed: int = 0) -> list[nn.Parameter]:
    """Freeze every base parameter and add a LoRA-like pair (A [r, in], B [out, r]) on every nn.Linear inside the
    decoder layers, applied by a forward hook (out + x A^T B^T). A and B are registered on the Linear, so they move
    with it; the hook runs inside the layer's forward, so the recomputation runs it too. Returns the new parameters."""
    from layerseam import find_decoder

    for p in model.parameters():
        p.requires_grad_(False)
    _, layers, _ = find_decoder(model)
    g = torch.Generator().manual_seed(seed + 7)
    params = []
    for layer in layers:
        for m in layer.modules():
            if isinstance(m, nn.Linear):
                out_f, in_f = m.weight.shape
                m.lora_A = nn.Parameter(torch.randn(rank, in_f, generator=g) * 0.05)
                m.lora_B = nn.Parameter(torch.randn(out_f, rank, generator=g) * 0.05)
                m.register_forward_hook(_lora_hook)
                params += [m.lora_A, m.lora_B]
    return params


def _lora_hook(mod, args, out):
    x = args[0]
    return out + (x.to(mod.lora_A.dtype) @ mod.lora_A.t() @ mod.lora_B.t()).to(out.dtype)


class RecordingOffload:
    """Stands in for rulzllm.common.actoffload.ActivationOffload on the CPU (the real one is CUDA-only: `enabled` is
    False without CUDA and its pack passes CPU tensors through). It installs saved-tensor hooks exactly where
    checkpointed() installs the real ones, around the checkpoint() call, and records what gets packed."""

    enabled = True

    def __init__(self):
        self.packed: list[torch.Tensor] = []

    def hooks(self):
        return torch.autograd.graph.saved_tensors_hooks(self._pack, lambda t: t)

    def _pack(self, t):
        self.packed.append(t)
        return t


@contextlib.contextmanager
def hf_default_checkpointing(model):
    """transformers' own gradient checkpointing (non-reentrant), for comparison with the seam."""
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    try:
        yield
    finally:
        model.gradient_checkpointing_disable()


def capture_layer_calls(model, b) -> list[tuple[tuple, dict]]:
    """(args, kwargs) each decoder layer received in one forward (no grad)."""
    from layerseam import find_decoder

    _, layers, _ = find_decoder(model)
    calls: list = [None] * len(layers)
    hs = []
    for i, layer in enumerate(layers):
        def pre(mod, args, kwargs, i=i):
            calls[i] = (args, dict(kwargs))
        hs.append(layer.register_forward_pre_hook(pre, with_kwargs=True))
    try:
        with torch.no_grad():
            model(**b)
    finally:
        for h in hs:
            h.remove()
    return calls


def experts_hit(model, b) -> list[int]:
    """Distinct experts routed to, per MoE layer, in one forward."""
    hits = []
    hs = []
    for name, m in model.named_modules():
        if type(m).__name__.endswith("Experts") and hasattr(m, "gate_up_proj"):
            def pre(mod, args):
                hits.append(int(torch.unique(args[1]).numel()))
            hs.append(m.register_forward_pre_hook(pre))
    try:
        with torch.no_grad():
            model(**b)
    finally:
        for h in hs:
            h.remove()
    return hits


def seam_model(fam, owner: SeamOwner | None = None, **build_kw):
    model = F.build(fam, **build_kw)
    seam = LayerSeam(model, owner).enable_checkpointing()
    return model, seam
