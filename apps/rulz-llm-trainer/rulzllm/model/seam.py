"""The layer seam (M0 contract section 1, branch A): our code attaches to each decoder layer of a transformers 5.25
model WITHOUT rewriting the model's forward. From the M0 spike `spikes/seam/layerseam.py`, kept to what one card needs
(the device pre-hooks for a split model come with M3).

How transformers runs a decoder layer: every decoder layer class subclasses `GradientCheckpointingLayer`, which wraps
the class's `forward` (not `__call__`). When `layer.gradient_checkpointing and layer.training and
torch.is_grad_enabled()`, it calls

    layer._gradient_checkpointing_func(functools.partial(forward, layer, **kwargs), *args)

and otherwise the plain `forward`. So:

* checkpointing: we set, per layer, `gradient_checkpointing = True` and `_gradient_checkpointing_func` to our own
  callable (LayerCheckpoint), which runs RulZ AI Trainer's `checkpointed(owner, fn, *args)` (non-reentrant checkpoint
  + ActivationOffload saved-tensor hooks) or, for a layer flagged `keep_activations`, the plain function. The model
  must be in training mode with gradients on for this route; under `no_grad` (held-out loss) HF calls the plain
  forward, which is what we want there.
* per-layer hooks: ordinary module hooks run once per forward and NOT again in the backward's recomputation (the
  checkpoint wraps `forward`, inside `__call__`). Hooks that must also run in the recomputation (block swap streams the
  frozen weights in again) are "inner" hooks: LayerCheckpoint runs them inside the checkpointed function.
  SeamBlockSwap uses them for the training route and module hooks for the no-grad route.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable

import torch
from torch import nn

from rulzllm.common.blockswap import BlockSwap, _set
from rulzllm.common.checkpointing import checkpointed


# ----------------------------------------------------------------------------------------------- the layer list
def find_decoder(model: nn.Module) -> tuple[nn.Module, nn.ModuleList, str]:
    """The text decoder module, its decoder-layer ModuleList and the list's dotted path in `model`.

    Uses transformers' own `get_decoder()` (ForCausalLM -> .model), then checks that `.layers` is a plain
    nn.ModuleList of GradientCheckpointingLayer (true for every M0 family). Raises TypeError if not."""
    from transformers.modeling_layers import GradientCheckpointingLayer

    decoder = model.get_decoder() if hasattr(model, "get_decoder") else model
    layers = getattr(decoder, "layers", None)
    if not isinstance(layers, nn.ModuleList):
        raise TypeError(f"{type(decoder).__name__}.layers is {type(layers).__name__}, not nn.ModuleList")
    bad = [type(m).__name__ for m in layers if not isinstance(m, GradientCheckpointingLayer)]
    if bad:
        raise TypeError(f"decoder layers that are not GradientCheckpointingLayer: {sorted(set(bad))}")
    path = next(n for n, m in model.named_modules() if m is layers)
    return decoder, layers, path


def layer_index_of(name: str, layers_path: str) -> int | None:
    """The decoder layer index of module path `name` ("model.layers.3.mlp.up_proj" -> 3), None outside the layers."""
    prefix = layers_path + "."
    if not name.startswith(prefix):
        return None
    head = name[len(prefix):].split(".", 1)[0]
    return int(head) if head.isdigit() else None


def tied_embeddings(model: nn.Module) -> bool:
    """The LM head and the input embedding share one weight (same Parameter or same storage)."""
    head = model.get_output_embeddings() if hasattr(model, "get_output_embeddings") else None
    emb = model.get_input_embeddings() if hasattr(model, "get_input_embeddings") else None
    if head is None or emb is None:
        return False
    hw = getattr(getattr(head, "base", head), "weight", None)  # a LoRA-wrapped head keeps its Linear as .base
    ew = getattr(getattr(emb, "base", emb), "weight", None)
    if hw is None or ew is None:
        return False
    if hw is ew:
        return True
    return hw.device.type != "meta" and hw.device == ew.device and hw.numel() > 0 and hw.data_ptr() == ew.data_ptr()


# ------------------------------------------------------------------------------------- use_kernels / plain modules
def kernel_state(model: nn.Module) -> dict:
    """What `use_kernels` / kernelize can have changed (M0 rule 5: off, always, and checked at load).

    kernels' kernelize() replaces a module's forward PER INSTANCE (`module.forward = MethodType(...)`, stored in
    `module.__dict__`) and marks it with `module.__dict__['_kernel_repo']`; function kernels live in a module's
    `_kernel_funcs` dict and are replaced the same way. transformers' fusions swap module CLASSES for `Fused<Class>`.
    Returns every such change found (all lists empty = plain torch modules)."""
    replaced, repos, func_replaced, fused = [], [], [], []
    for name, m in model.named_modules():
        if "forward" in m.__dict__:
            replaced.append(name)
        if "_kernel_repo" in m.__dict__:
            repos.append(f"{name}: {m.__dict__['_kernel_repo']}")
        for fname, f in (m.__dict__.get("_kernel_funcs") or {}).items():
            if "forward" in getattr(f, "__dict__", {}) or "_kernel_repo" in getattr(f, "__dict__", {}):
                func_replaced.append(f"{name}.{fname}")
        if type(m).__name__.startswith("Fused"):
            fused.append(f"{name}: {type(m).__name__}")
    return {
        "use_kernels": bool(getattr(model, "use_kernels", False)),
        "fusion_config": getattr(getattr(model, "config", None), "fusion_config", None),
        "instance_forward_replaced": replaced,
        "kernel_repos": repos,
        "kernel_funcs_replaced": func_replaced,
        "fused_classes": fused,
    }


def assert_plain(model: nn.Module) -> None:
    """Raise if anything in kernel_state() shows a replaced forward, a kernel repo, a fused class or use_kernels on."""
    s = kernel_state(model)
    bad = {k: s[k] for k in ("instance_forward_replaced", "kernel_repos", "kernel_funcs_replaced", "fused_classes")
           if s[k]}
    if s["use_kernels"] or s["fusion_config"] or bad:
        raise RuntimeError(f"model is not plain torch modules: use_kernels={s['use_kernels']} "
                           f"fusion_config={s['fusion_config']} {bad}")


# ----------------------------------------------------------------------------------- checkpointing through our code
@dataclass
class SeamOwner:
    """What checkpointing.checkpointed() reads: `activation_offload` (an ActivationOffload or None) and
    `save_attention` (selective checkpointing that keeps the SDPA outputs; off in M1)."""
    activation_offload: Any = None
    save_attention: bool = False


class LayerCheckpoint:
    """Installed as `layer._gradient_checkpointing_func`; HF calls it with (partial(forward, layer, **kwargs), *args).
    The keyword arguments (rotary tables, masks, position ids) sit in the partial; the positional ones (the hidden
    states) are what the checkpoint saves, and what ActivationOffload sends to pinned RAM."""

    def __init__(self, seam: "LayerSeam", index: int):
        self.seam, self.index = seam, index
        self.layer = seam.layers[index]

    def __call__(self, fn: Callable, *args):
        seam, layer, i = self.seam, self.layer, self.index
        seam.calls[i] = seam.calls.get(i, 0) + 1

        def run(*a):
            seam.runs[i] = seam.runs.get(i, 0) + 1  # 1 per step when kept, 2 when checkpointed (+ recomputation)
            for h in list(seam.inner_pre.get(i, ())):
                h(layer, a)
            out = fn(*a)
            for h in list(seam.inner_post.get(i, ())):
                h(layer, a, out)
            return out

        if getattr(layer, "keep_activations", False):
            return run(*args)
        return checkpointed(seam.owner, run, *args)


class LayerSeam:
    """Our hold on a transformers decoder: layer list, per-layer checkpointing, inner hooks, call counters.

    `decoder` is the HF module that owns `.layers`; RulZ AI Trainer's helpers that index `model.layers`
    (set_kept_blocks, BlockSwap, frozen_block_gb) take `seam.decoder`."""

    def __init__(self, model: nn.Module, owner: SeamOwner | None = None):
        self.model = model
        self.decoder, self.layers, self.path = find_decoder(model)
        self.owner = owner or SeamOwner()
        self.inner_pre: dict[int, list] = {}
        self.inner_post: dict[int, list] = {}
        self.calls: dict[int, int] = {}  # LayerCheckpoint calls (one per training forward)
        self.runs: dict[int, int] = {}  # executions of the layer body inside our function
        self.installed = False

    def enable_checkpointing(self) -> "LayerSeam":
        for i, layer in enumerate(self.layers):
            layer.gradient_checkpointing = True
            layer._gradient_checkpointing_func = LayerCheckpoint(self, i)
        self.installed = True
        return self

    def disable_checkpointing(self) -> None:
        for layer in self.layers:
            layer.__dict__.pop("gradient_checkpointing", None)  # back to the class default (False)
            layer.__dict__.pop("_gradient_checkpointing_func", None)
        self.installed = False

    def routes_through_seam(self, layer: nn.Module) -> bool:
        """True when the next call of `layer` goes through LayerCheckpoint (HF's own condition)."""
        return bool(getattr(layer, "gradient_checkpointing", False) and layer.training and torch.is_grad_enabled()
                    and isinstance(getattr(layer, "_gradient_checkpointing_func", None), LayerCheckpoint))

    def add_inner_hooks(self, index: int, pre: Callable | None = None, post: Callable | None = None) -> None:
        if pre is not None:
            self.inner_pre.setdefault(index, []).append(pre)
        if post is not None:
            self.inner_post.setdefault(index, []).append(post)

    def remove_inner_hooks(self, index: int, pre: Callable | None = None, post: Callable | None = None) -> None:
        """Take out hooks added with add_inner_hooks (matched by equality: bound methods of one object compare
        equal); empty lists are dropped."""
        for table, hook in ((self.inner_pre, pre), (self.inner_post, post)):
            if hook is None or index not in table:
                continue
            table[index] = [h for h in table[index] if h != hook]
            if not table[index]:
                del table[index]

    def reset_counts(self) -> None:
        self.calls.clear()
        self.runs.clear()


# --------------------------------------------------------------------------------------- block swap through the seam
class SeamBlockSwap(BlockSwap):
    """RulZ AI Trainer's BlockSwap on a transformers decoder, unchanged except where its hooks run.

    BlockSwap registers ordinary forward pre/post hooks; under transformers' checkpointing they would run in the
    forward only and the recomputation would find the weights back in RAM (M0: a NaN-weight test proves it). Here the
    same `_pre`/`_post` run as seam inner hooks (inside the checkpointed function, so again in the recomputation) when
    the layer routes through the seam, and as module hooks otherwise (eval, no_grad). `remove()` takes out both kinds
    and puts the swapped weights back on the device (M0 fix list 7a item 4)."""

    def __init__(self, seam: LayerSeam, indices, device, **kw):
        self.seam = seam
        super().__init__(seam.decoder, indices, device, **kw)  # registers its module hooks; replaced below
        for h in self.hooks:
            h.remove()
        self.hooks = []
        self.pre_calls = 0
        for i in self.indices:
            block = seam.layers[i]
            self.hooks.append(block.register_forward_pre_hook(self._module_pre))
            self.hooks.append(block.register_forward_hook(self._module_post))
            seam.add_inner_hooks(i, pre=self._inner_pre, post=self._inner_post)

    def _module_pre(self, block, args):
        if not self.seam.routes_through_seam(block):
            self._counted_pre(block, args)

    def _module_post(self, block, args, output):
        if not self.seam.routes_through_seam(block):
            self._post(block, args, output)

    def _inner_pre(self, block, args):
        self._counted_pre(block, args)

    def _inner_post(self, block, args, output):
        self._post(block, args, output)

    def _counted_pre(self, block, args):
        self.pre_calls += 1
        self._pre(block, args)

    @torch.no_grad()
    def remove(self, restore: bool = True) -> None:
        """Remove every hook this swap installed (module hooks and seam inner hooks) and, with `restore`, put the
        swapped blocks' frozen weights back on the device for good, so the model runs without the swap."""
        for h in self.hooks:
            h.remove()
        self.hooks = []
        for i in self.indices:
            self.seam.remove_inner_hooks(i, pre=self._inner_pre, post=self._inner_post)
            block = self.seam.layers[i]
            block.__dict__.pop("_rz_swap_index", None)
            if restore:
                for mod, name, is_buf, cpu in self.entries.get(i, []):
                    _set(mod, name, is_buf, cpu.to(self.device))
        self.installed.clear()
        self.ready.clear()
        self.inflight.clear()
        self.entries = {} if restore else self.entries


def share_swapped(swap: BlockSwap, src: nn.Module, dst: nn.Module) -> None:
    """Two copies: point `dst`'s frozen tensors of the swapped blocks at `src`'s, which `swap` (src's block swap) has
    already put in page-locked RAM. Call it before `dst` gets its own block swap: pin_memory() returns a tensor that is
    already page-locked as it is, so both cards stream from one copy. Nothing writes these tensors, and each block swap
    rebinds `.data` on its own model's modules only. Both models must have the same module tree (LoRA injected)."""
    paths = {id(m): n for n, m in src.named_modules()}
    for rows in swap.entries.values():
        for mod, name, is_buf, cpu in rows:
            _set(dst.get_submodule(paths[id(mod)]), name, is_buf, cpu)
