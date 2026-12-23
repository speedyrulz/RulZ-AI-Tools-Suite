"""Fitting one card (plan 5.4): the memory settings attached to a loaded model (M1 contract 4.2, `memory:` config).

    state = apply_memory(model, cfg.memory, info)

* Every decoder layer runs through our checkpoint function (the seam): non-reentrant checkpointing, each layer keeping
  only its input for the backward; with `activation_offload` on CUDA that input waits in pinned RAM
  (rulzllm.common.actoffload; on the CPU it is a no-op).
* `keep_blocks`: the last N layers keep their activations (no recomputation). "auto" starts at 0 and is calibrated by
  the trainer (`calibrate` measures one forward + backward with 1 and 3 kept; `set_kept_blocks` sets the count);
  `shrink_kept_blocks` halves the count after an out-of-memory step, as RulZ AI Trainer does.
* `tile_mlp`: each layer's MLP runs over slices of that many tokens (rulzllm.model.tiled; 0 = off).
* Every RMSNorm of the decoder keeps its input for the backward instead of an fp32 copy of it (rulzllm.model.leannorm;
  the same values and gradients).
* `block_swap`: the first N layers' frozen weights live in RAM and stream in when their layer runs (SeamBlockSwap,
  inside the checkpoint function so the recomputation streams them again). These layers are always checkpointed.
* The model is put in training mode: transformers routes a layer through the checkpoint function only then (with
  gradients on). Under no_grad (held-out loss) the plain forward runs, checkpoint-free. Dropout is 0 in every M1
  family's config.
* `loss` / `ce_chunk` are read by rulzllm.model.loss.loss_sum through `model._rulz_memory`.
* Split model (M3, `layer_cards`): one MemoryState over a model whose decoder layers sit on two cards. The kept layers
  are counted per card (`kept_cards`): each card keeps the last n of ITS range, so a card's count is what its own
  memory pays for. A number given as keep_blocks applies to every card; `calibrate_cards` measures every card at
  once (each card's own peak); `shrink_kept_blocks(state, pos)` halves one card's count.
"""
from __future__ import annotations

import logging
from dataclasses import dataclass, field

import torch
from torch import nn

from rulzllm.common import checkpointing as ckpt
from rulzllm.common.actoffload import ActivationOffload

from .leannorm import apply_lean_norms, remove_lean_norms
from .seam import LayerSeam, SeamBlockSwap, SeamOwner
from .tiled import apply_tiled_mlp, remove_tiled_mlp

_log = logging.getLogger("rulzllm")


@dataclass
class MemoryState:
    """What apply_memory attached, and the kept-block count the trainer adjusts."""
    model: nn.Module
    info: object
    seam: LayerSeam
    owner: SeamOwner
    offload: ActivationOffload | None
    block_swap: SeamBlockSwap | None
    keep_blocks: object  # the config value: "auto" or an int
    kept: int = 0  # layers keeping their activations now
    tiled: list[int] = field(default_factory=list)  # layer indices with a tiled MLP
    tile: int = 0
    lean_norms: list[nn.Module] = field(default_factory=list)  # RMSNorms that save only their input (leannorm)
    loss: str = "liger"
    ce_chunk: int = 1024
    device: torch.device = field(default_factory=lambda: torch.device("cpu"))
    loss_head: str | None = None  # the loss head that really ran last ("liger" | "chunked"), set by loss_sum
    layer_cards: list[int] | None = None  # split: the card position of every decoder layer (None: one card)
    kept_cards: list[int] = field(default_factory=list)  # split: layers keeping their activations, per card

    @property
    def n_layers(self) -> int:
        return len(self.seam.layers)

    @property
    def n_cards(self) -> int:
        """Cards the model's layers sit on (1 unless split)."""
        return 1 if self.layer_cards is None else max(self.layer_cards) + 1

    @property
    def candidates(self) -> list[int]:
        """Layers that may keep their activations: every layer but the block-swapped ones (those always recompute,
        so their streamed weights are let go after each run)."""
        swapped = set(self.block_swap.indices) if self.block_swap is not None else set()
        return [i for i in range(self.n_layers) if i not in swapped]

    def card_candidates(self, pos: int) -> list[int]:
        """The candidate layers on card `pos` (a split model), in order; every candidate for one card."""
        if self.layer_cards is None:
            return self.candidates
        return [i for i in self.candidates if self.layer_cards[i] == pos]

    def remove(self) -> None:
        """Undo everything: checkpointing off, no kept layers, MLPs untiled, block swap removed (weights back on the
        device)."""
        if self.block_swap is not None:
            self.block_swap.remove(restore=True)
            self.block_swap = None
        ckpt.set_kept_blocks(self.seam.decoder, [])
        self.kept = 0
        self.kept_cards = [0] * len(self.kept_cards)
        for i in self.tiled:
            remove_tiled_mlp(self.seam.layers[i])
        self.tiled = []
        remove_lean_norms(self.lean_norms)
        self.lean_norms = []
        self.seam.disable_checkpointing()
        if getattr(self.model, "_rulz_memory", None) is self:
            del self.model._rulz_memory


def _device_of(model: nn.Module) -> torch.device:
    emb = model.get_input_embeddings()
    w = getattr(getattr(emb, "base", emb), "weight", None)
    return w.device if w is not None else torch.device("cpu")


def apply_memory(model: nn.Module, cfg_memory, info, *, layer_cards: list[int] | None = None) -> MemoryState:
    """Attach the memory settings of `cfg_memory` to `model` (see the module docstring). Call after inject_lora.
    `layer_cards` (a split model): the card position of every decoder layer; the kept layers are then counted per
    card. Block swap does not combine with it (refused)."""
    device = _device_of(model)
    if layer_cards is not None and int(cfg_memory.block_swap or 0) > 0:
        raise ValueError("a split model does not combine with memory.block_swap")
    # ahead=1: only the next layer's input comes back early (what the Fit planner counts), not two of them
    offload = ActivationOffload(ahead=1) if (bool(cfg_memory.activation_offload) and device.type == "cuda") else None
    owner = SeamOwner(activation_offload=offload)
    seam = LayerSeam(model, owner).enable_checkpointing()
    swap = None
    n_swap = min(int(cfg_memory.block_swap or 0), len(seam.layers))
    if n_swap > 0:
        swap = SeamBlockSwap(seam, range(n_swap), device)
    tile_tokens = int(cfg_memory.tile_mlp or 0)
    tiled = [i for i, layer in enumerate(seam.layers) if apply_tiled_mlp(layer, tile_tokens)]
    state = MemoryState(model=model, info=info, seam=seam, owner=owner, offload=offload, block_swap=swap,
                        keep_blocks=cfg_memory.keep_blocks, tiled=tiled, tile=tile_tokens, loss=str(cfg_memory.loss),
                        ce_chunk=int(cfg_memory.ce_chunk), device=device,
                        lean_norms=apply_lean_norms(seam.decoder))
    if layer_cards is not None:
        if len(layer_cards) != state.n_layers:
            raise ValueError(f"layer_cards gives {len(layer_cards)} cards for {state.n_layers} layers")
        state.layer_cards = [int(p) for p in layer_cards]
        state.kept_cards = [0] * state.n_cards
    set_kept_blocks(state, 0 if cfg_memory.keep_blocks == "auto" else int(cfg_memory.keep_blocks))
    model._rulz_memory = state
    model.train()
    per_card = f" ({' + '.join(str(k) for k in state.kept_cards)} per card)" if state.layer_cards is not None else ""
    _log.info("Memory: checkpointing on %d layers (offload %s), %d kept%s, MLP tiles %s, block swap %d, loss %s",
              state.n_layers, "on" if offload is not None else "off", state.kept, per_card, tile_tokens or "off",
              n_swap, state.loss)
    return state


def _apply_kept_cards(state: MemoryState, counts: list[int]) -> None:
    """Split: card p keeps the last counts[p] candidate layers of its own range."""
    keep: list[int] = []
    got = []
    for p, n in enumerate(counts):
        mine = ckpt.kept_indices(state.card_candidates(p), int(n))
        keep += mine
        got.append(len(mine))
    state.kept = ckpt.set_kept_blocks(state.seam.decoder, keep)
    state.kept_cards = got


def set_kept_blocks(state: MemoryState, n: int) -> int:
    """The last `n` candidate layers keep their activations (0: every layer is checkpointed). Returns the count set
    (at most the number of candidates). A split model: the last `n` of EACH card's range (the total is returned)."""
    if state.layer_cards is not None:
        _apply_kept_cards(state, [int(n)] * state.n_cards)
        return state.kept
    keep = ckpt.kept_indices(state.candidates, int(n))
    state.kept = ckpt.set_kept_blocks(state.seam.decoder, keep)
    return state.kept


def card_kept_blocks(state: MemoryState, pos: int) -> int:
    """Layers keeping their activations on card `pos` (one card: every kept layer)."""
    if state.layer_cards is None:
        return int(state.kept)
    return int(state.kept_cards[pos])


def set_card_kept_blocks(state: MemoryState, pos: int, n: int) -> int:
    """Card `pos` keeps the last `n` candidate layers of its range, the other cards keep theirs (one card:
    set_kept_blocks). Returns the count set on that card."""
    if state.layer_cards is None:
        return set_kept_blocks(state, n)
    counts = list(state.kept_cards)
    counts[pos] = max(0, int(n))
    _apply_kept_cards(state, counts)
    return state.kept_cards[pos]


def shrink_kept_blocks(state: MemoryState, pos: int | None = None) -> bool:
    """One step lighter after an out-of-memory step: halve the kept layers (n -> n // 2, so 1 -> 0), as RulZ AI
    Trainer's _shrink_kept_blocks does. False when none were kept (nothing left to shrink). A split model: card
    `pos` only, or (None) every card that still keeps some."""
    if state.layer_cards is not None:
        cards = [pos] if pos is not None else list(range(state.n_cards))
        before = list(state.kept_cards)
        shrunk = [p for p in cards if before[p] > 0]
        if not shrunk:
            return False
        counts = list(before)
        for p in shrunk:
            counts[p] = before[p] // 2
        _apply_kept_cards(state, counts)
        _log.warning("Out of GPU memory with %s layers keeping their activations per card: now %s",
                     " + ".join(map(str, before)), " + ".join(map(str, state.kept_cards)))
        return True
    if state.kept <= 0:
        return False
    before = state.kept
    set_kept_blocks(state, before // 2)
    _log.warning("Out of GPU memory with %d layers keeping their activations: now %d kept", before, state.kept)
    return True


def synthetic_step(model: nn.Module, state: MemoryState, sample_len: int, *, seed: int = 0) -> float:
    """One forward + backward of a synthetic `sample_len`-token sample with every token trained (the worst case for
    the loss head), through hidden_states / loss_sum like a training step. Uses its own generator (the run's random
    streams stay untouched), clears every gradient afterwards. Returns the loss per token."""
    from .loss import hidden_states, loss_sum

    vocab = int(getattr(state.info, "vocab", 0) or model.get_output_embeddings().out_features)
    g = torch.Generator("cpu").manual_seed(seed)
    ids = torch.randint(0, vocab, (1, int(sample_len)), generator=g).to(state.device)
    was_training = model.training
    model.train()
    try:
        h = hidden_states(model, ids, None)
        loss, n = loss_sum(model, state.info, h, ids)
        del h  # as a training step does (train.accumulate)
        (loss / max(n, 1)).backward()
        value = float(loss.detach()) / max(n, 1)
    finally:
        for p in model.parameters():
            p.grad = None
        model.train(was_training)
    return value


def calibrate(model: nn.Module, sample_len: int, *, state: MemoryState | None = None) -> dict | None:
    """Peak GPU memory of one forward + backward of a synthetic `sample_len` sample (the run's longest) with the
    last 1 and the last 3 candidate layers keeping their activations; the trainer turns this into a kept count
    (rulzllm.common.checkpointing.choose_kept_blocks: peak_one + (k - 1) * per_block must fit the budget). The kept
    count is restored afterwards. CUDA only: on the CPU it returns None (nothing to measure). Needs LoRA injected (the
    backward needs trainable parameters).

    An out-of-memory error during a measurement is caught: `oom_at` names the kept count that ran out and the
    counts measured before it stay in the result (per_block is None then). oom_at == 1: no layer can keep its
    activations (peak_one None, keep 0); oom_at == 3: 1 fits, 3 do not. With activation offload the slope between 1
    and 3 kept reads low (RulZ AI Trainer's checkpointing.py), so a predicted count above 3 should be verified with
    real steps (synthetic_step) before training."""
    state = state or getattr(model, "_rulz_memory", None)
    if state is None:
        raise ValueError("calibrate needs apply_memory first")
    if state.device.type != "cuda":
        return None
    dev = state.device
    before = state.kept
    counts = sorted({min(1, len(state.candidates)), min(3, len(state.candidates))})
    reserved, allocated, oom_at = {}, {}, None
    try:
        for k in counts:
            set_kept_blocks(state, k)
            torch.cuda.synchronize(dev)
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats(dev)
            try:
                synthetic_step(model, state, sample_len)
            except torch.OutOfMemoryError:
                oom_at = k
                break
            torch.cuda.synchronize(dev)
            reserved[k] = int(torch.cuda.max_memory_reserved(dev))
            allocated[k] = int(torch.cuda.max_memory_allocated(dev))
    finally:
        set_kept_blocks(state, before)
        if state.offload is not None:
            state.offload.take_bytes()
        torch.cuda.empty_cache()
    return _figures(sample_len, len(state.candidates), reserved, allocated, oom_at,
                    int(torch.cuda.get_device_properties(dev).total_memory))


def _figures(sample_len: int, n_candidates: int, reserved: dict, allocated: dict, oom_at: int | None,
             total: int, cut_at: int | None = None) -> dict:
    """calibrate's result for one card from its measured peaks by kept count (`total`: the card's memory, bytes).
    `cut_at`: a count this card did not complete because ANOTHER card ran out in that pass (split): nothing at or
    above it is known, as with oom_at."""
    done = sorted(reserved)
    peak_one = reserved[done[0]] if done else None
    per_block = None
    if len(done) >= 2:
        per_block = (reserved[done[-1]] - reserved[done[0]]) / (done[-1] - done[0])
    elif len(done) == 1 and oom_at is None and cut_at is None:
        per_block = 0.0  # only one count to measure (a single candidate layer)
    out = {"sample_len": int(sample_len), "n_candidates": int(n_candidates), "kept": done, "oom_at": oom_at,
           "peak_reserved": reserved, "peak_allocated": allocated, "peak_one": peak_one, "per_block": per_block,
           "total": int(total)}
    if cut_at is not None:
        out["cut_at"] = cut_at
    return out


def oom_count(device) -> int:
    """The caching allocator's out-of-memory count on a CUDA device (0 elsewhere): how a split model tells which card
    ran out."""
    device = torch.device(device)
    if device.type != "cuda":
        return 0
    return int(torch.cuda.memory_stats(device).get("num_ooms", 0))


def oom_marks(counts: list[int], reserved: list[dict], ran_out: list[int]) -> tuple[list, list]:
    """After a calibrate_cards pass at per-card `counts` ran out of memory on the cards `ran_out`: (oom_at, cut_at)
    per card. A card that ran out gets oom_at = its count; any other card gets cut_at = its count only when that
    count had not completed on it already (a card with one candidate layer measured at 1 keeps its full answer)."""
    oom_at: list[int | None] = [None] * len(counts)
    cut_at: list[int | None] = [None] * len(counts)
    for p, k in enumerate(counts):
        if p in ran_out:
            oom_at[p] = k
        elif k not in reserved[p]:
            cut_at[p] = k
    return oom_at, cut_at


def calibrate_cards(model: nn.Module, sample_len: int, devices, *, state: MemoryState | None = None
                    ) -> list[dict | None]:
    """calibrate for a split model: one forward + backward of a synthetic `sample_len` sample with the last 1, then
    the last 3 candidate layers of EVERY card's range keeping their activations, each card's own peak read on that
    card (a card's kept layers keep their activations in its own memory). Returns calibrate's figures per card
    position (one card: [calibrate(...)]); None per card off CUDA. An out-of-memory error ends the measurement: the
    card(s) whose allocator ran out (oom_count, else the card the message names, else every card) get `oom_at`, the
    others keep what was measured before it (oom_marks). The kept counts are restored afterwards."""
    from rulzllm.multi.split import cards_named

    state = state or getattr(model, "_rulz_memory", None)
    if state is None:
        raise ValueError("calibrate needs apply_memory first")
    if state.layer_cards is None:
        return [calibrate(model, sample_len, state=state)]
    devices = [torch.device(d) for d in devices]
    if len(devices) != state.n_cards:
        raise ValueError(f"{len(devices)} devices for a model on {state.n_cards} cards")
    if any(d.type != "cuda" for d in devices):
        return [None] * len(devices)
    before = list(state.kept_cards)
    cands = [state.card_candidates(p) for p in range(state.n_cards)]
    reserved: list[dict] = [{} for _ in devices]
    allocated: list[dict] = [{} for _ in devices]
    oom_at: list[int | None] = [None] * len(devices)
    cut_at: list[int | None] = [None] * len(devices)
    try:
        for k in (1, 3):
            counts = [min(k, len(c)) for c in cands]
            _apply_kept_cards(state, counts)
            for d in devices:
                torch.cuda.synchronize(d)
            torch.cuda.empty_cache()
            for d in devices:
                torch.cuda.reset_peak_memory_stats(d)
            ooms = [oom_count(d) for d in devices]
            try:
                synthetic_step(model, state, sample_len)
            except torch.OutOfMemoryError as e:
                rose = ([p for p, d in enumerate(devices) if oom_count(d) > ooms[p]]
                        or cards_named(str(e), [d.index for d in devices]) or list(range(len(devices))))
                oom_at, cut_at = oom_marks(counts, reserved, rose)
                break
            for p, d in enumerate(devices):
                torch.cuda.synchronize(d)
                reserved[p][counts[p]] = max(reserved[p].get(counts[p], 0), int(torch.cuda.max_memory_reserved(d)))
                allocated[p][counts[p]] = max(allocated[p].get(counts[p], 0),
                                              int(torch.cuda.max_memory_allocated(d)))
    finally:
        _apply_kept_cards(state, before)
        if state.offload is not None:
            state.offload.take_bytes()
        torch.cuda.empty_cache()
    return [_figures(sample_len, len(cands[p]), reserved[p], allocated[p], oom_at[p],
                     int(torch.cuda.get_device_properties(d).total_memory), cut_at[p]) for p, d in enumerate(devices)]
