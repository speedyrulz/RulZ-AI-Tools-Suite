"""Split model (M3 contract section 3): one model whose decoder layers are divided over two cards, trained as one.

    res = assignment_for(cfg, config_json, free_gb, context_gb=0.0)  # fitplan.split_for, as the Fit planner
    loaded = load(..., device=devices[0], layer_devices=[devices[p] for p in res["assignment"]])
    mem = apply_memory(model, cfg.memory, info, layer_cards=res["assignment"])
    mover = DeviceMover(model, devices, res["assignment"]).install()

* Layers in two contiguous ranges: the first on the primary (position 0), which also holds the embedding, the rotary
  module, the final norm, lm_head and the loss; the rest on the second card. A tied head stays with its embedding on
  the primary (DeviceMover refuses anything else).
* The assignment: gpus.split_plan when given, else rulzllm.multi.assign's balanced cut, with budgets from each card's
  free memory at start (capped by memory.vram_limit_gb) less its fixed parts: rulzllm.fitplan.split_for, the same
  function and part estimates the Fit planner uses. A malformed plan, a model with KV-shared layers (Gemma E2B/E4B,
  M0 fix item 3: a recomputation could read the other card's copy of the shared K/V) or too few layers is refused
  (SplitRefused). When the estimate says the layers do not fit, the trainer warns and goes on with the most even cut:
  the estimate is not a measurement (the fit check is).
* Moving tensors (M0 contract section 1 rule 3, the spike's DeviceMover): forward pre-hooks (with kwargs) move every
  tensor a layer receives to its card: keyword tensors (rotary tables, masks, position ids) once per card per forward,
  positional ones (the hidden states) and any tensor that needs a gradient uncached, so nothing keeps a layer's
  output alive; a mapping is handed on as a NEW mapping of the same type holding the moved values (never changed in
  place: a checkpointed layer on the other card keeps the original in its partial for its recomputation; the
  KV-shared models that needed writes seen across layers are refused).
  Tail pre-hooks (final norm, lm_head) bring the hidden states back to the primary; rulzllm.model.loss_sum also moves
  them to the head's card (Liger reads the head's weight without calling the module). The hooks run in the forward
  only: a checkpointed layer's recomputation reuses the moved kwargs bound into its partial and the saved input.
* Per-card state is keyed by card POSITION, never by torch.device: the tests run two "cards" that are both the CPU, so
  the hooks run while nothing really moves (a cloning transform proves every tensor is replaced).
* CUDA: a layer's hook also makes its card the current CUDA device (a Triton kernel launches on the current device;
  rulzllm.common.quant's wrappers switch by themselves, other kernels may not); the primary is current again at the
  end of every forward, also an aborted one.
* Speed: the cards take turns (no overlap until M5's pipelined split): a step is about as slow as one card running
  every layer.
"""
from __future__ import annotations

import copy
import functools
import re
import threading
import weakref
from collections.abc import Mapping, MutableMapping
from typing import Callable

import torch
from torch import nn

from rulzllm.model.load import norm_device
from rulzllm.model.seam import find_decoder, tied_embeddings


class SplitRefused(ValueError):
    """A split the trainer refuses (the message says why)."""


# ------------------------------------------------------------------------------------------------ the assignment
def kv_shared_layers(config) -> int:
    """num_kv_shared_layers of a model config (a config.json dict, multimodal ones through text_config, or a
    transformers config object); 0 when it has none."""
    if isinstance(config, Mapping):
        tc = config.get("text_config") if isinstance(config.get("text_config"), Mapping) else config
        return int(tc.get("num_kv_shared_layers") or config.get("num_kv_shared_layers") or 0)
    tc = config.get_text_config() if hasattr(config, "get_text_config") else config
    return int(getattr(tc, "num_kv_shared_layers", 0) or 0)


def assignment_for(cfg, config: dict, free_gb: list[float | None], *, context_gb: float) -> dict:
    """The card position of every decoder layer (fitplan.split_for: gpus.split_plan when given, else the balanced
    cut by each card's budget), with split_for's figures: {"assignment", "ranges", "fits", "reason", "per_card"}.
    Refused (SplitRefused): KV-shared layers, a malformed plan, fewer layers than cards. `free_gb` per card position
    (GiB; None off CUDA); `context_gb` 0.0 when the free memory was measured after this process's CUDA context
    existed."""
    from rulzllm import fitplan

    if kv_shared_layers(config) > 0:
        raise SplitRefused(f"gpus.mode split: this model has KV-shared layers (num_kv_shared_layers "
                           f"{kv_shared_layers(config)}, Gemma E2B/E4B): not supported in a split model. Use gpus.mode "
                           f"two_copies or one card (these models are small).")
    res = fitplan.split_for(cfg, config, list(free_gb), context_gb=context_gb)
    if not res.get("assignment"):
        raise SplitRefused(f"gpus.mode split: {res.get('reason') or 'no layer assignment'}")
    return res


# ------------------------------------------------------------------------------------------------ out of memory
_GPU_RE = re.compile(r"\bGPU (\d+)\b")


def cards_named(text: str, ordinals: list[int | None]) -> list[int]:
    """The card positions an out-of-memory message names: torch's text says "GPU N" with N the CUDA ordinal
    (`ordinals[p]`: card p's ordinal, None off CUDA)."""
    found = {int(m) for m in _GPU_RE.findall(str(text))}
    return [p for p, o in enumerate(ordinals) if o is not None and o in found]


def out_of_memory_cards(e: BaseException, before: list[int], after: list[int], ordinals: list[int | None]
                        ) -> list[int]:
    """Which card(s) ran out: the error's own `cards` when it names them, else the cards whose allocator counted an
    out-of-memory error since `before` (rulzllm.model.memory.oom_count per card), else the cards the message names;
    [] when none of these tells (the caller then treats every card as a candidate)."""
    cards = getattr(e, "cards", None)
    if cards:
        return sorted(set(int(c) for c in cards))
    rose = [p for p, (a, b) in enumerate(zip(before, after)) if b > a]
    if rose:
        return rose
    return cards_named(str(e), ordinals)


def verify_round_outcomes(searching: list[int], stats: dict, ran_out: list[int] | None) -> dict[int, bool | None]:
    """The verdict of one joint verify round of a split model's kept counts, per card still searching: True (fits),
    False (fails, steps down) or None (undetermined: the same count is tried again). `stats[p]` = (reserved peak,
    allocator retries, budget, out-of-memory count) as rulzllm.common.checkpointing.verify_outcomes reads them;
    `ran_out` = None without an out-of-memory error, else the card(s) it is known to have hit ([] unknown).

    Without an error each searching card is judged by its own figures (verify_outcomes). With one, only a searching
    card that ran out fails; when the error hit a card whose count is already settled, or no known card, the round
    proves nothing for the searching cards: undetermined, never failed (verify_outcomes would fail every searching
    card when none of them ran out)."""
    from rulzllm.common import checkpointing as ck

    if ran_out is None:
        return ck.verify_outcomes(searching, stats, False)
    hit = [p for p in searching if p in ran_out]
    return {p: (False if p in hit else None) for p in searching}


# ------------------------------------------------------------------------------------------------ moving tensors
def tensors(obj, path: str = "", out: list | None = None) -> list[tuple[str, torch.Tensor]]:
    """(path, tensor) of every tensor in obj, through tuples, lists and mappings."""
    out = [] if out is None else out
    if isinstance(obj, torch.Tensor):
        out.append((path, obj))
    elif isinstance(obj, (tuple, list)):
        for j, x in enumerate(obj):
            tensors(x, f"{path}[{j}]", out)
    elif isinstance(obj, Mapping):
        for k, x in obj.items():
            tensors(x, f"{path}[{k!r}]", out)
    return out


def _to(t: torch.Tensor, dev: torch.device) -> torch.Tensor:
    return t.to(dev, non_blocking=True)


def _module_device(module: nn.Module) -> torch.device | None:
    for p in module.parameters():
        return p.device
    for b in module.buffers():
        return b.device
    return None


class DeviceMover:
    """Forward pre-hooks that move every tensor a decoder layer receives to its card, and the hidden states back to the
    primary for the tail (module docstring). `devices[p]` is card position p's device, `layer_cards[i]` layer i's
    card position; the tail (final norm, lm_head) runs on `tail_card` (0, the primary, with the embedding).

    `transform(t, device)` makes the move (default `t.to(device, non_blocking=True)`; a cross-card copy is ordered
    against both cards' current streams by torch). A test passes one that copies (t.clone()) to prove on the CPU that
    every tensor argument is replaced: `is_ours(t, card)` tells whether a tensor is one this mover handed to that card
    (tracked by weak reference, so nothing is kept alive and a reused id never passes for one of ours)."""

    def __init__(self, model: nn.Module, devices, layer_cards: list[int], *, tail_card: int = 0,
                 transform: Callable | None = None):
        self.model = model
        self.decoder, self.layers, self.path = find_decoder(model)
        self.devices = [norm_device(d) for d in devices]  # ("cuda" alone: the current card, cuda:N)
        self.layer_cards = [int(p) for p in layer_cards]
        if len(self.layer_cards) != len(self.layers):
            raise ValueError(f"layer_cards gives {len(self.layer_cards)} cards for {len(self.layers)} layers")
        if any(not 0 <= p < len(self.devices) for p in self.layer_cards):
            raise ValueError(f"layer_cards names a card outside 0-{len(self.devices) - 1}")
        self.tail_card = int(tail_card)
        self.transform = transform or _to
        self.cache: dict[tuple[int, int], tuple[torch.Tensor, torch.Tensor]] = {}
        self.produced: weakref.WeakValueDictionary = weakref.WeakValueDictionary()  # (id, card) -> tensor handed out
        self.moved = 0  # tensors handed out (tests)
        self.handles: list = []
        self.lock = threading.Lock()

    # ---- setup
    def tail_modules(self) -> list[tuple[str, nn.Module]]:
        """The modules that run after the last layer and take its output: the final norm and lm_head."""
        out = []
        norm = getattr(self.decoder, "norm", None)
        if isinstance(norm, nn.Module):
            out.append(("norm", norm))
        head = self.model.get_output_embeddings() if hasattr(self.model, "get_output_embeddings") else None
        if isinstance(head, nn.Module):
            out.append(("lm_head", head))
        return out

    def install(self) -> "DeviceMover":
        """Register the hooks. Refused (SplitRefused): a tied head whose tail is not on the embedding's card (the
        primary). Raises ValueError when a layer's weights are not on its card (placement went wrong)."""
        if tied_embeddings(self.model):
            emb = self.model.get_input_embeddings()
            emb_dev = _module_device(getattr(emb, "base", emb))
            if self.tail_card != 0 or emb_dev != self.devices[self.tail_card]:
                raise SplitRefused(f"lm_head is tied to the input embedding (on {emb_dev}, the primary card): the "
                                   f"head, final norm and loss must stay there, not on card {self.tail_card} "
                                   f"({self.devices[self.tail_card]})")
        for i, layer in enumerate(self.layers):
            dev = _module_device(layer)
            want = self.devices[self.layer_cards[i]]
            if dev is not None and dev != want:
                raise ValueError(f"decoder layer {i} is on {dev}, its card is {want}")
        for i, layer in enumerate(self.layers):
            self.handles.append(layer.register_forward_pre_hook(
                functools.partial(self._pre, self.layer_cards[i]), with_kwargs=True))
        for _, mod in self.tail_modules():
            self.handles.append(mod.register_forward_pre_hook(
                functools.partial(self._pre, self.tail_card), with_kwargs=True))
        self.handles.append(self.decoder.register_forward_pre_hook(self._begin))
        self.handles.append(self.decoder.register_forward_hook(self._end, always_call=True))
        return self

    def remove(self) -> None:
        for h in self.handles:
            h.remove()
        self.handles = []
        self.clear()

    def clear(self) -> None:
        """Forget this forward's moved keyword tensors and make the primary the current CUDA device again (at every
        forward's start and end, and after an aborted step)."""
        with self.lock:
            self.cache.clear()
        self._use(0)

    # ---- the hooks
    def _use(self, card: int) -> None:
        dev = self.devices[card]
        if dev.type == "cuda" and torch.cuda.current_device() != dev.index:
            torch.cuda.set_device(dev)

    def _begin(self, module, args):
        self.clear()

    def _end(self, module, args, output):
        self.clear()

    def is_ours(self, t: torch.Tensor, card: int) -> bool:
        return self.produced.get((id(t), int(card))) is t

    def _move_tensor(self, t: torch.Tensor, card: int, cache: bool) -> torch.Tensor:
        if self.is_ours(t, card):  # already handed to this card
            return t
        if t.requires_grad:  # a graph tensor (an activation): never kept alive by the cache
            cache = False
        dev = self.devices[card]
        if cache:
            hit = self.cache.get((id(t), card))
            if hit is not None and hit[0] is t:
                return hit[1]
        moved = self.transform(t, dev)
        if cache:
            self.cache[(id(t), card)] = (t, moved)  # keeps t alive, so its id is not reused within this forward
        self.produced[(id(moved), card)] = moved
        self.moved += 1
        return moved

    def _move(self, obj, card: int, cache: bool):
        if isinstance(obj, torch.Tensor):
            return self._move_tensor(obj, card, cache)
        if isinstance(obj, tuple):
            return tuple(self._move(x, card, cache) for x in obj)
        if isinstance(obj, list):
            return [self._move(x, card, cache) for x in obj]
        if isinstance(obj, MutableMapping):
            new = copy.copy(obj)  # a new mapping of the same type: the caller's (and other cards') stay as they were
            for k in list(obj.keys()):
                new[k] = self._move(obj[k], card, cache)
            return new
        return obj

    def _pre(self, card: int, module, args, kwargs):
        with self.lock:
            self._use(card)
            new_args = self._move(args, card, cache=False)
            new_kwargs = {k: self._move(v, card, cache=True) for k, v in kwargs.items()}
        return new_args, new_kwargs
