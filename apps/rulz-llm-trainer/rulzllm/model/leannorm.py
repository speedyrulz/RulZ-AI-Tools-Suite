"""RMSNorm that keeps only its input for the backward, in the input's own dtype, and works through slices.

transformers' RMSNorms widen the hidden states to fp32 and autograd saves that fp32 copy: at 32k tokens and hidden
4096 that is 512 MB per norm, and a Qwen3 layer has four (two of them on q and k). Every kept layer holds them until
its backward, and a checkpointed layer holds them while it is recomputed, which is where the step's peak is.

`apply_lean_norms` swaps the norms' class (as rulzllm.model.tiled does, so module paths and the state dict stay as they
are). The forward runs the original class's forward over slices of rows into one output, without a graph, and saves the
input tensor alone; the backward runs the original forward of each slice again with a graph and differentiates it. The
operations, their order and their dtypes are the original's own, and an RMSNorm works row by row (the mean over the
last dimension), so the values and the gradients are bit-identical. The original forward runs for fp32 hidden states and
for a norm with a trainable weight (only the LoRA factors train, so there is none in a run).
"""
from __future__ import annotations

import inspect

import torch
from torch import nn

SLICE_ELEMENTS = 1 << 23  # elements per slice: 32 MB in fp32 (2,048 tokens of hidden 4096)
# CUDA picks how it splits a sum over the last dimension by the number of rows, up to 16 of them: a slice of a longer
# input that is shorter than that could round its mean differently from the whole. No slice but an only one is.
MIN_ROWS = 64

_LEAN_CLASSES: dict[type, type] = {}


def _slices(flat: torch.Tensor) -> list[slice]:
    """The rows of `flat` in slices of about SLICE_ELEMENTS; a remainder under MIN_ROWS joins the slice before it."""
    n, step = flat.shape[0], max(MIN_ROWS, SLICE_ELEMENTS // max(1, flat.shape[-1]))
    starts = list(range(0, n, step))
    if len(starts) > 1 and n - starts[-1] < MIN_ROWS:
        starts.pop()
    return [slice(a, b) for a, b in zip(starts, starts[1:] + [n])]


class _LeanNormFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, weight, module):
        ctx.module = module
        # the weight is saved too, not read from the module again: block swap streams it, and the module may hold its
        # RAM copy by the time the backward gets here (detached: an assignment to the Parameter's .data must not
        # reach the saved one)
        ctx.save_for_backward(x, None if weight is None else weight.detach())
        flat = x.reshape(-1, x.shape[-1])
        orig = type(module)._rz_orig_class.forward
        out = None
        for rows in _slices(flat):
            part = orig(module, flat[rows])
            if out is None:
                out = torch.empty(flat.shape, dtype=part.dtype, device=part.device)
            out[rows] = part
        return out.view(x.shape)

    @staticmethod
    def backward(ctx, grad):
        x, weight = ctx.saved_tensors
        module = ctx.module
        plain = object.__new__(type(module)._rz_orig_class)  # the same norm, with the weight the forward used
        plain.__dict__ = dict(module.__dict__)
        plain._parameters = dict(module._parameters)
        if weight is not None:
            plain._parameters["weight"] = weight
        flat, g = x.reshape(-1, x.shape[-1]), grad.reshape(-1, grad.shape[-1])
        orig = type(module)._rz_orig_class.forward
        gx = torch.empty(flat.shape, dtype=x.dtype, device=x.device)
        for rows in _slices(flat):
            part = flat[rows].detach().requires_grad_(True)
            with torch.enable_grad():
                y = orig(plain, part)
            gx[rows] = torch.autograd.grad(y, part, g[rows])[0]
        return gx.view(x.shape), None, None


class _LeanNormMixin:
    """Placed in front of the original class."""

    def forward(self, x):
        w = self._parameters.get("weight")
        # fp32 hidden states (CPU runs): there is no widened copy to save, and the original's gradient reaches x in two
        # parts there (added to x's other gradients one after the other, which rounds differently)
        if x.dtype == torch.float32 or x.numel() == 0 or (w is not None and w.requires_grad):
            return type(self)._rz_orig_class.forward(self, x)
        return _LeanNormFn.apply(x, w, self)


def can_lean(module: nn.Module) -> bool:
    """An RMSNorm called with the hidden states alone (Qwen3.5's gated one takes two tensors) that has no parameter
    but its weight, no buffer and no submodule."""
    cls = type(module)
    if not cls.__name__.endswith("RMSNorm") or isinstance(module, _LeanNormMixin):
        return False
    if set(module._parameters) - {"weight"} or module._buffers or module._modules:
        return False
    return len(inspect.signature(cls.forward).parameters) == 2


def apply_lean_norms(root: nn.Module) -> list[nn.Module]:
    """Make every RMSNorm under `root` lean. Returns the norms changed (for remove_lean_norms)."""
    done = [m for m in root.modules() if can_lean(m)]
    for m in done:
        cls = type(m)
        if cls not in _LEAN_CLASSES:
            _LEAN_CLASSES[cls] = type(f"Lean{cls.__name__}", (_LeanNormMixin, cls),
                                      {"_rz_orig_class": cls, "__module__": __name__})
        m.__class__ = _LEAN_CLASSES[cls]
    return done


def remove_lean_norms(norms) -> None:
    for m in norms:
        if isinstance(m, _LeanNormMixin):
            m.__class__ = type(m)._rz_orig_class
