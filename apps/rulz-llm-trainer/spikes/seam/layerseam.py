"""The layer seam (plan 5.3, branch A): our code attaches to each decoder layer of a transformers 5.25.1 model WITHOUT
rewriting the model's forward.

How transformers 5.25.1 runs a decoder layer (modeling_layers.GradientCheckpointingLayer): every decoder layer class of
the families checked here subclasses GradientCheckpointingLayer, which wraps the class's `forward` (not `__call__`).
When `layer.gradient_checkpointing and layer.training and torch.is_grad_enabled()`, it calls

    layer._gradient_checkpointing_func(functools.partial(forward, layer, **kwargs), *args)

and otherwise `forward(layer, *args, **kwargs)`. So:

* (b) checkpointing: we set, per layer, `gradient_checkpointing = True` and `_gradient_checkpointing_func` to our own
  callable (LayerCheckpoint), which runs RulZ AI Trainer's `checkpointed(owner, fn, *args)` (non-reentrant checkpoint
  + ActivationOffload saved-tensor hooks + selective attention saving) or, for a layer flagged `keep_activations`,
  the plain function. The positional args (the hidden states, plus Gemma's per-layer input) are what checkpoint saves;
  the keyword arguments (rotary tables, masks, position ids) sit in the partial and are shared by all layers.
* (c) placement: module forward pre-hooks (with_kwargs=True) run in `__call__`, BEFORE the wrapper above, so a hook
  can replace every tensor the layer receives; the replaced kwargs are bound into the partial, so the backward's
  recomputation reuses them (no second move).
* (d) per-layer hooks: ordinary module hooks run ONCE per forward and NOT again in the recomputation, because the
  checkpoint wraps `forward`, inside `__call__`. RulZ AI Trainer's BlockSwap needs its hooks in the recomputation too
  (it streams the frozen weights in again), so hooks that must also run in the recomputation are registered here as
  "inner" hooks: LayerCheckpoint runs them inside the checkpointed function. SeamBlockSwap shows the adaptation.

The eval / no_grad path (probes, held-out loss) never reaches LayerCheckpoint: HF calls the plain forward. Inner hooks
therefore need a module-hook twin for that path (SeamBlockSwap does this with `routes_through_seam`).

RulZ AI Trainer's modules index `model.layers`; the HF owner of the layer list is `seam.decoder` (it has `.layers`), so
set_kept_blocks / BlockSwap / frozen_block_gb take `seam.decoder`. multigpu.apply_assignment also needs the tail
modules (`split_tail_modules`), which differ per family: an adapter in M1, not a rewrite.
"""
from __future__ import annotations

import functools
import sys
from collections.abc import Mapping, MutableMapping
import threading
import pathlib
from dataclasses import dataclass, field
from typing import Any, Callable

import torch
from torch import nn

_APP = pathlib.Path(__file__).resolve().parents[2]  # apps/rulz-llm-trainer
if str(_APP) not in sys.path:
    sys.path.insert(0, str(_APP))

from rulzllm.common.checkpointing import checkpointed  # noqa: E402
from rulzllm.common.blockswap import BlockSwap  # noqa: E402


# ----------------------------------------------------------------------------------------------- (a) the layer list
def find_decoder(model: nn.Module) -> tuple[nn.Module, nn.ModuleList, str]:
    """The text decoder module, its decoder-layer ModuleList and the list's dotted path in `model`.

    Uses transformers' own `get_decoder()` (ForCausalLM -> .model; multimodal wrappers -> .language_model), then
    checks that `.layers` is a plain nn.ModuleList of GradientCheckpointingLayer. Raises if not (branch B signal)."""
    from transformers.modeling_layers import GradientCheckpointingLayer

    decoder = model.get_decoder() if hasattr(model, "get_decoder") else model
    layers = getattr(decoder, "layers", None)
    if not isinstance(layers, nn.ModuleList):
        raise TypeError(f"{type(decoder).__name__}.layers is {type(layers).__name__}, not nn.ModuleList")
    bad = [type(l).__name__ for l in layers if not isinstance(l, GradientCheckpointingLayer)]
    if bad:
        raise TypeError(f"decoder layers that are not GradientCheckpointingLayer: {sorted(set(bad))}")
    path = next(n for n, m in model.named_modules() if m is layers)
    return decoder, layers, path


def tail_modules(model: nn.Module, decoder: nn.Module) -> list[tuple[str, nn.Module]]:
    """Modules that run after the last decoder layer and take its output: the final norm and the LM head."""
    out = []
    for name in ("norm",):
        m = getattr(decoder, name, None)
        if isinstance(m, nn.Module):
            out.append((name, m))
    head = model.get_output_embeddings() if hasattr(model, "get_output_embeddings") else None
    if isinstance(head, nn.Module):
        out.append(("lm_head", head))
    return out


# ------------------------------------------------------------------------------- (b) checkpointing through our code
@dataclass
class SeamOwner:
    """What checkpointing.checkpointed() reads: `activation_offload` (an ActivationOffload or None) and
    `save_attention` (selective checkpointing that keeps the SDPA outputs)."""
    activation_offload: Any = None
    save_attention: bool = False


class LayerCheckpoint:
    """Installed as `layer._gradient_checkpointing_func`; HF calls it with (partial(forward, layer, **kwargs), *args)."""

    def __init__(self, seam: "LayerSeam", index: int):
        self.seam, self.index = seam, index
        self.layer = seam.layers[index]

    def __call__(self, fn: Callable, *args):
        seam, layer, i = self.seam, self.layer, self.index
        seam.calls[i] = seam.calls.get(i, 0) + 1
        if seam.on_enter is not None:
            seam.on_enter(i, fn, args)

        def run(*a):
            seam.runs[i] = seam.runs.get(i, 0) + 1  # 1 per forward when kept, 2 when checkpointed (+ recompute)
            for h in seam.inner_pre.get(i, ()):
                h(layer, a)
            out = fn(*a)
            for h in seam.inner_post.get(i, ()):
                h(layer, a, out)
            return out

        if getattr(layer, "keep_activations", False):
            return run(*args)
        return checkpointed(seam.owner, run, *args)


class LayerSeam:
    """Our hold on a transformers decoder: layer list, per-layer checkpointing, inner hooks, call counters."""

    def __init__(self, model: nn.Module, owner: SeamOwner | None = None):
        self.model = model
        self.decoder, self.layers, self.path = find_decoder(model)
        self.owner = owner or SeamOwner()
        self.inner_pre: dict[int, list] = {}
        self.inner_post: dict[int, list] = {}
        self.calls: dict[int, int] = {}  # LayerCheckpoint calls (one per routed forward)
        self.runs: dict[int, int] = {}  # executions of the layer body inside our function
        self.on_enter: Callable | None = None  # (index, fn, args) -> None, for inspection
        self.installed = False

    def enable_checkpointing(self) -> "LayerSeam":
        for i, layer in enumerate(self.layers):
            layer.gradient_checkpointing = True
            layer._gradient_checkpointing_func = LayerCheckpoint(self, i)
        self.installed = True
        return self

    def disable_checkpointing(self) -> None:
        for layer in self.layers:
            layer.gradient_checkpointing = False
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

    def reset_counts(self) -> None:
        self.calls.clear()
        self.runs.clear()


# --------------------------------------------------------------------------------------- (c) placing layers by device
def _tensors(obj, path="", out=None):
    """(path, tensor) of every tensor in obj, through tuples, lists and mappings (dicts and UserDicts such as
    transformers' KVSharingDict)."""
    out = [] if out is None else out
    if isinstance(obj, torch.Tensor):
        out.append((path, obj))
    elif isinstance(obj, (tuple, list)):
        for j, x in enumerate(obj):
            _tensors(x, f"{path}[{j}]", out)
    elif isinstance(obj, Mapping):
        for k, x in obj.items():
            _tensors(x, f"{path}[{k!r}]", out)
    return out


class DeviceMover:
    """Forward pre-hooks (with_kwargs) that move every tensor a layer receives to that layer's device.

    * Tensors in tuples/lists are moved (a new tuple/list); plain values pass through.
    * Mappings are never copied (same object): Gemma 4's `shared_kv_states` (a KVSharingDict, a UserDict, not a
      dict) is written by "store" layers and read by later "reuse" layers, so handing a layer a copy would lose the
      writes. Their values are moved IN PLACE (`move_shared_kv=True`, the default), as transformers' own
      KVSharingDict.to() does for accelerate's device maps, so a reuse layer on another card than its producer reads
      K/V on its own card.
    * Each keyword-argument tensor is moved once per device per forward (cache cleared by a pre-hook on the decoder),
      so the shared rotary tables and masks exist once per device, not once per layer (each checkpointed layer's
      partial keeps its kwargs alive until the backward: per-layer copies of an S x S mask would cost S*S bytes per
      layer). Positional args (the hidden states) are moved without caching, so the cache never keeps a layer's
      output alive (that would undo activation offload on the source card).
    * `transform(t, device)` does the move; the default is `t.to(device, non_blocking=True)`. A test can pass a
      transform that copies (`t.clone()`) to prove on the CPU that every tensor argument is replaced.
    """

    def __init__(self, seam: LayerSeam, assignment: list, tail_device=None, transform: Callable | None = None,
                 move_shared_kv: bool = True, record: bool = False):
        self.seam = seam
        self.assignment = [torch.device(d) for d in assignment]
        # The tail (final norm, LM head, loss) goes on the primary card (assignment[0]) with the embedding by default:
        # Gemma 4 and Granite tie lm_head.weight to embed_tokens.weight (one Parameter), so moving the head moves the
        # embedding too. install() refuses a tail device other than the embedding's for a tied model.
        self.tail_device = torch.device(tail_device) if tail_device is not None else self.assignment[0]
        self.transform = transform or (lambda t, dev: t.to(dev, non_blocking=True))
        self.move_shared_kv = move_shared_kv
        self.record = record
        self.cache: dict[tuple[int, torch.device], tuple[torch.Tensor, torch.Tensor]] = {}
        self.produced: set[int] = set()  # ids of tensors this mover handed out (this forward)
        self.seen: list[dict] = []  # what each hooked module received (when record=True)
        self.handles: list = []
        self.lock = threading.Lock()

    def install(self) -> "DeviceMover":
        if tied_embeddings(self.seam.model):
            emb = self.seam.model.get_input_embeddings().weight.device
            if emb != self.tail_device:
                raise ValueError(f"lm_head is tied to the input embedding (on {emb}); the tail must go there too, "
                                 f"not to {self.tail_device}")
        for i, layer in enumerate(self.seam.layers):
            layer.to(self.assignment[i])
            self.handles.append(layer.register_forward_pre_hook(
                functools.partial(self._pre, f"layer{i}", self.assignment[i]), with_kwargs=True))
        for name, mod in tail_modules(self.seam.model, self.seam.decoder):
            mod.to(self.tail_device)
            self.handles.append(mod.register_forward_pre_hook(
                functools.partial(self._pre, name, self.tail_device), with_kwargs=True))
        self.handles.append(self.seam.decoder.register_forward_pre_hook(self._new_forward))
        return self

    def remove(self) -> None:
        for h in self.handles:
            h.remove()
        self.handles = []

    def _new_forward(self, module, args):
        with self.lock:
            self.cache.clear()
            self.produced.clear()

    def _move_tensor(self, t: torch.Tensor, dev: torch.device, cache: bool) -> torch.Tensor:
        if id(t) in self.produced and t.device == dev:  # already one of ours on this device
            return t
        if not cache:  # positional args: the hidden states, a fresh tensor per layer; never held past the call
            moved = self.transform(t, dev)
            self.produced.add(id(moved))
            return moved
        key = (id(t), dev)
        hit = self.cache.get(key)
        if hit is not None and hit[0] is t:
            return hit[1]
        moved = self.transform(t, dev)
        self.cache[key] = (t, moved)  # keeps t alive, so its id is not reused within this forward
        self.produced.add(id(moved))
        return moved

    def _move(self, obj, dev, cache: bool = True):
        if isinstance(obj, torch.Tensor):
            return self._move_tensor(obj, dev, cache)
        if isinstance(obj, tuple):
            return tuple(self._move(x, dev, cache) for x in obj)
        if isinstance(obj, list):
            return [self._move(x, dev, cache) for x in obj]
        if isinstance(obj, MutableMapping):
            if self.move_shared_kv:
                for k in list(obj.keys()):
                    obj[k] = self._move(obj[k], dev, cache)  # in place: the dict object stays the same
            return obj
        return obj

    def _pre(self, name, dev, module, args, kwargs):
        if self.record:
            self.seen.append({"module": name, "args": _describe(args), "kwargs": _describe(kwargs)})
        with self.lock:
            new_args = self._move(args, dev, cache=False)
            new_kwargs = {k: self._move(v, dev, cache=True) for k, v in kwargs.items()}
        return new_args, new_kwargs


def tied_embeddings(model: nn.Module) -> bool:
    """lm_head.weight IS the input embedding's weight (one Parameter)."""
    head = model.get_output_embeddings() if hasattr(model, "get_output_embeddings") else None
    emb = model.get_input_embeddings() if hasattr(model, "get_input_embeddings") else None
    return head is not None and emb is not None and head.weight is emb.weight


def _describe(obj) -> Any:
    if isinstance(obj, torch.Tensor):
        return {"tensor": list(obj.shape), "dtype": str(obj.dtype).replace("torch.", ""), "device": str(obj.device),
                "grad": obj.requires_grad, "id": id(obj)}
    if isinstance(obj, tuple):
        return {"tuple": [_describe(x) for x in obj]}
    if isinstance(obj, list):
        return {"list": [_describe(x) for x in obj]}
    if isinstance(obj, Mapping):
        return {"mapping": type(obj).__name__, "id": id(obj), "items": {str(k): _describe(v) for k, v in obj.items()}}
    if obj is None or isinstance(obj, (bool, int, float, str)):
        return obj
    return {"object": type(obj).__name__}


# ------------------------------------------------------------------------------------- (d) block swap through the seam
class SeamBlockSwap(BlockSwap):
    """RulZ AI Trainer's BlockSwap on a transformers decoder, unchanged except where its hooks run.

    BlockSwap registers ordinary forward pre/post hooks; under transformers' checkpointing they would run in the
    forward only and the recomputation would find the weights back in RAM. Here the same `_pre`/`_post` run as seam
    inner hooks (inside the checkpointed function, so again in the recomputation) when the layer routes through the
    seam, and as module hooks otherwise (eval, no_grad)."""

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


# --------------------------------------------------------------------------------------------- inspection helpers
def linear_names(layer: nn.Module) -> list[tuple[str, list[int]]]:
    """(name, [out, in]) of every nn.Linear inside a decoder layer."""
    return [(n, list(m.weight.shape)) for n, m in layer.named_modules() if isinstance(m, nn.Linear)]


def expert_params(layer: nn.Module) -> list[tuple[str, list[int], str]]:
    """Parameters of 3 or more dims inside a decoder layer (fused routed-expert weights), with the owning class."""
    out = []
    for mn, m in layer.named_modules():
        for pn, p in m.named_parameters(recurse=False):
            if p.dim() >= 3:
                out.append((f"{mn}.{pn}" if mn else pn, list(p.shape), type(m).__name__))
    return out


def plain_tensor_attributes(module: nn.Module) -> list[str]:
    """Tensor attributes that are neither parameters nor buffers (they would not follow `module.to(device)`)."""
    out = []
    for mn, m in module.named_modules():
        for k, v in vars(m).items():
            if isinstance(v, torch.Tensor) and k not in m._parameters and k not in m._buffers:
                out.append(f"{mn}.{k}" if mn else k)
    return out


def kernel_state(model: nn.Module) -> dict:
    """What `use_kernels` / kernelize can have changed, for a load-time check (M1 keeps this check).

    kernels' kernelize() replaces a module's forward PER INSTANCE (`module.forward = MethodType(...)`, stored in
    `module.__dict__`) and marks it with `module.__dict__['_kernel_repo']`; function kernels live in a module's
    `_kernel_funcs` dict and are replaced the same way. transformers' fusions (kernel_config / config.fusion_config)
    swap module CLASSES for `Fused<Class>`. Returns every such change found (all lists empty = plain torch modules)."""
    replaced, repos, func_replaced, fused, kernel_layers = [], [], [], [], []
    for name, m in model.named_modules():
        if "forward" in m.__dict__:
            replaced.append(name)
        if "_kernel_repo" in m.__dict__:
            repos.append(f"{name}: {m.__dict__['_kernel_repo']}")
        for fname, f in (m.__dict__.get("_kernel_funcs") or {}).items():
            if "forward" in f.__dict__ or "_kernel_repo" in f.__dict__:
                func_replaced.append(f"{name}.{fname}")
        if type(m).__name__.startswith("Fused"):
            fused.append(f"{name}: {type(m).__name__}")
        layer_name = getattr(type(m), "kernel_layer_name", None)
        if layer_name:
            kernel_layers.append((type(m).__name__, layer_name))
    return {
        "use_kernels": bool(getattr(model, "use_kernels", False)),
        "fusion_config": getattr(getattr(model, "config", None), "fusion_config", None),
        "instance_forward_replaced": replaced,
        "kernel_repos": repos,
        "kernel_funcs_replaced": func_replaced,
        "fused_classes": fused,
        "kernelizable_classes": sorted(set(kernel_layers)),
        "kernelizable_funcs": sorted({fn for _, m in model.named_modules()
                                      for fn in (m.__dict__.get("_kernel_funcs") or {})}),
    }


def assert_plain(model: nn.Module) -> None:
    """Raise if anything in kernel_state() shows a replaced forward, a kernel repo, a fused class or use_kernels on."""
    s = kernel_state(model)
    bad = {k: s[k] for k in ("instance_forward_replaced", "kernel_repos", "kernel_funcs_replaced", "fused_classes")
           if s[k]}
    if s["use_kernels"] or s["fusion_config"] or bad:
        raise RuntimeError(f"model is not plain torch modules: use_kernels={s['use_kernels']} "
                           f"fusion_config={s['fusion_config']} {bad}")


def resolved_kernel_functions(module) -> dict[str, str]:
    """For transformers' `use_kernel_func_from_hub_with_fallback` functions in a modeling module: which implementation
    each one resolved to at import (the original package, e.g. fla, or the torch reference) and the devices on which
    the package version is used."""
    out = {}
    for name, obj in vars(module).items():
        fwd = getattr(type(obj), "forward", None)
        if fwd is None or not isinstance(obj, nn.Module) or not hasattr(type(obj), "kernel_layer_name"):
            continue
        cells = _closure_vars(fwd)
        func = cells.get("func")
        inner = _closure_vars(func) if func is not None else {}
        impl = inner.get("implementation")
        if impl is None:
            out[name] = f"{getattr(func, '__module__', '?')}.{getattr(func, '__name__', '?')} (no package fallback)"
            continue
        devices = inner.get("supported_devices")
        out[name] = f"{impl.__module__}.{getattr(impl, '__name__', impl)} on {devices}" if devices else \
            f"{impl.__module__}.{getattr(impl, '__name__', impl)} (torch reference)"
    return out


def _closure_vars(fn) -> dict:
    fn = getattr(fn, "__func__", fn)
    code = getattr(fn, "__code__", None)
    if code is None or not fn.__closure__:
        return {}
    out = {}
    for n, c in zip(code.co_freevars, fn.__closure__):
        try:
            out[n] = c.cell_contents
        except ValueError:
            pass
    return out


def foreign_tensors(layer: nn.Module, args: tuple, kwargs: dict) -> list[dict]:
    """Run `layer(*args, **kwargs)` (no grad) and list every tensor an op reads that is NOT one of the layer's own
    parameters or buffers, NOT reachable from its arguments (through tuples, lists, dicts) and NOT created during the
    call. Such a tensor would be hidden state that a device pre-hook cannot move (a module-level constant, a tensor
    cached on another module, another layer's state). Matched by storage, so views count as their base."""
    from torch.utils._python_dispatch import TorchDispatchMode
    from torch.utils._pytree import tree_flatten

    def sid(t):
        try:
            return t.untyped_storage().data_ptr()
        except Exception:
            return None

    allowed = {sid(t) for t in list(layer.parameters()) + list(layer.buffers())}
    allowed |= {sid(t) for _, t in _tensors((args, kwargs))}
    produced: set = set()
    found: list[dict] = []

    class Audit(TorchDispatchMode):
        def __torch_dispatch__(self, func, types, a=(), kw=None):
            kw = kw or {}
            flat, _ = tree_flatten((a, kw))
            for t in flat:
                if isinstance(t, torch.Tensor) and t.numel() > 0:
                    s = sid(t)
                    if s not in allowed and s not in produced:
                        found.append({"op": str(func), "shape": list(t.shape), "dtype": str(t.dtype)})
            out = func(*a, **kw)
            for t in tree_flatten(out)[0]:
                if isinstance(t, torch.Tensor):
                    produced.add(sid(t))
            return out

    with torch.no_grad(), Audit():
        layer(*args, **kwargs)
    return found
