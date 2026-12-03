"""Tiled MLP (`memory.tile_mlp`): a decoder layer's MLP (or MoE block) runs over slices of `tile` tokens, each slice
under its own non-reentrant checkpoint, and the outputs are concatenated. Only one slice's wide intermediates (the
gate / up projections, several times the hidden size) exist at a time, in the forward and in the backward (the
tiled-MLP idea of ALST and Unsloth; M0's TiledSlices, `spikes/gpu/families.py`).

Unlike the M0 spike, which wrapped `layer.mlp` in a new module, the MLP keeps its place: its class is swapped for a
subclass whose forward tiles (`Tiled<Class>`), and swapped back by `untile`. Module paths, the state dict and LoRA
names therefore do not change (a wrapper would have inserted `.inner.` into every MLP path, and LoRA discovery,
PEFT keys and prepared bases would depend on the order of calls). No instance `forward` is assigned, so the
use_kernels check (`assert_plain`) still sees plain modules.

The tiled module must work token by token and return one tensor: a dense MLP called as (x [B, S, H]) or (x [T, H]),
or an experts module called as (tokens [T, H], top_k_index [T, K], top_k_weights [T, K]); the first argument decides
the token dimension (dim 1 of a 3-D input, else dim 0) and every argument is sliced on it.
"""
from __future__ import annotations

import torch
from torch import nn
from torch.utils.checkpoint import checkpoint

_TILED_CLASSES: dict[type, type] = {}


class _TiledMixin:
    """Placed in front of the original class: forward() slices, calls the original class's forward per slice."""

    _rz_tile: int = 0
    _rz_slices: int = 0  # slices run in the last tiled forward (for tests and logs)

    def forward(self, x, *rest):
        orig = type(self)._rz_orig_class.forward  # the plain function (called with self explicitly)
        dim = 1 if x.ndim == 3 else 0
        n = x.shape[dim]
        tile = int(self._rz_tile)
        if tile <= 0 or n <= tile:
            self._rz_slices = 1
            return orig(self, x, *rest)
        outs = []
        grad = torch.is_grad_enabled()
        for i in range(0, n, tile):
            # contiguous: a slice along the sequence of a [B > 1, S, H] input is a strided view, and blocks that
            # flatten with .view(-1, H) (Qwen3.6's sparse MoE block) refuse strided views
            sl = [t.narrow(dim, i, min(tile, n - i)).contiguous() for t in (x, *rest)]
            out = checkpoint(orig, self, *sl, use_reentrant=False) if grad else orig(self, *sl)
            if not isinstance(out, torch.Tensor):
                raise TypeError(f"tile_mlp: {type(self).__name__} returns {type(out).__name__}, not one tensor; "
                                f"set memory.tile_mlp: 0 for this model")
            outs.append(out)
        self._rz_slices = len(outs)
        return torch.cat(outs, dim=dim)


def _tiled_class(cls: type) -> type:
    t = _TILED_CLASSES.get(cls)
    if t is None:
        t = type(f"Tiled{cls.__name__}", (_TiledMixin, cls), {"_rz_orig_class": cls, "__module__": __name__})
        _TILED_CLASSES[cls] = t
    return t


def tile(module: nn.Module, tile_tokens: int) -> None:
    """Make `module` run over slices of `tile_tokens` tokens (a module already tiled just gets the new size)."""
    if not isinstance(module, _TiledMixin):
        module.__class__ = _tiled_class(type(module))
    module._rz_tile = int(tile_tokens)


def untile(module: nn.Module) -> None:
    if isinstance(module, _TiledMixin):
        module.__class__ = type(module)._rz_orig_class
        module.__dict__.pop("_rz_tile", None)
        module.__dict__.pop("_rz_slices", None)


def is_tiled(module: nn.Module) -> bool:
    return isinstance(module, _TiledMixin)


def apply_tiled_mlp(layer: nn.Module, tile_tokens: int) -> list[str]:
    """Tile the decoder layer's MLP: `layer.mlp` (a dense MLP, or Qwen3.6's whole sparse MoE block) and, for Gemma 4's
    MoE layers, `layer.experts` as well (its router runs untiled: [tokens, experts] is small). Returns the tiled
    attribute names; nothing for tile_tokens <= 0."""
    if tile_tokens <= 0:
        return []
    names = []
    if isinstance(getattr(layer, "mlp", None), nn.Module):
        tile(layer.mlp, tile_tokens)
        names.append("mlp")
    if getattr(layer, "enable_moe_block", False) and isinstance(getattr(layer, "experts", None), nn.Module):
        tile(layer.experts, tile_tokens)
        names.append("experts")
    return names


def remove_tiled_mlp(layer: nn.Module) -> None:
    for name in ("mlp", "experts"):
        m = getattr(layer, name, None)
        if isinstance(m, nn.Module):
            untile(m)
