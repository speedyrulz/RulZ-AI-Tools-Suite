"""Fitting one card (plan 5.4): the memory settings attached to a loaded model (M1 contract 4.2, `memory:` config).

    state = apply_memory(model, cfg.memory, info)

* Every decoder layer runs through our checkpoint function (the seam): non-reentrant checkpointing, each layer keeping
  only its input for the backward; with `activation_offload` on CUDA that input waits in pinned RAM
  (rulzllm.common.actoffload; on the CPU it is a no-op).
* `keep_blocks`: the last N layers keep their activations (no recomputation). "auto" starts at 0 and is calibrated by
  the trainer (`calibrate` measures one forward + backward with 1 and 3 kept; `set_kept_blocks` sets the count);
  `shrink_kept_blocks` halves the count after an out-of-memory step, as RulZ AI Trainer does.
* `tile_mlp`: each layer's MLP runs over slices of that many tokens (rulzllm.model.tiled; 0 = off).
* `block_swap`: the first N layers' frozen weights live in RAM and stream in when their layer runs (SeamBlockSwap,
  inside the checkpoint function so the recomputation streams them again). These layers are always checkpointed.
* The model is put in training mode: transformers routes a layer through the checkpoint function only then (with
  gradients on). Under no_grad (held-out loss) the plain forward runs, checkpoint-free. Dropout is 0 in every M1
  family's config.
* `loss` / `ce_chunk` are read by rulzllm.model.loss.loss_sum through `model._rulz_memory`.
"""
from __future__ import annotations

import logging
from dataclasses import dataclass, field

import torch
from torch import nn

from rulzllm.common import checkpointing as ckpt
from rulzllm.common.actoffload import ActivationOffload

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
    loss: str = "liger"
    ce_chunk: int = 1024
    device: torch.device = field(default_factory=lambda: torch.device("cpu"))
    loss_head: str | None = None  # the loss head that really ran last ("liger" | "chunked"), set by loss_sum

    @property
    def n_layers(self) -> int:
        return len(self.seam.layers)

    @property
    def candidates(self) -> list[int]:
        """Layers that may keep their activations: every layer but the block-swapped ones (those always recompute,
        so their streamed weights are let go after each run)."""
        swapped = set(self.block_swap.indices) if self.block_swap is not None else set()
        return [i for i in range(self.n_layers) if i not in swapped]

    def remove(self) -> None:
        """Undo everything: checkpointing off, no kept layers, MLPs untiled, block swap removed (weights back on the
        device)."""
        if self.block_swap is not None:
            self.block_swap.remove(restore=True)
            self.block_swap = None
        ckpt.set_kept_blocks(self.seam.decoder, [])
        self.kept = 0
        for i in self.tiled:
            remove_tiled_mlp(self.seam.layers[i])
        self.tiled = []
        self.seam.disable_checkpointing()
        if getattr(self.model, "_rulz_memory", None) is self:
            del self.model._rulz_memory


def _device_of(model: nn.Module) -> torch.device:
    emb = model.get_input_embeddings()
    w = getattr(getattr(emb, "base", emb), "weight", None)
    return w.device if w is not None else torch.device("cpu")


def apply_memory(model: nn.Module, cfg_memory, info) -> MemoryState:
    """Attach the memory settings of `cfg_memory` to `model` (see the module docstring). Call after inject_lora."""
    device = _device_of(model)
    offload = ActivationOffload() if (bool(cfg_memory.activation_offload) and device.type == "cuda") else None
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
                        ce_chunk=int(cfg_memory.ce_chunk), device=device)
    set_kept_blocks(state, 0 if cfg_memory.keep_blocks == "auto" else int(cfg_memory.keep_blocks))
    model._rulz_memory = state
    model.train()
    _log.info("Memory: checkpointing on %d layers (offload %s), %d kept, MLP tiles %s, block swap %d, loss %s",
              state.n_layers, "on" if offload is not None else "off", state.kept, tile_tokens or "off", n_swap,
              state.loss)
    return state


def set_kept_blocks(state: MemoryState, n: int) -> int:
    """The last `n` candidate layers keep their activations (0: every layer is checkpointed). Returns the count set
    (at most the number of candidates)."""
    keep = ckpt.kept_indices(state.candidates, int(n))
    state.kept = ckpt.set_kept_blocks(state.seam.decoder, keep)
    return state.kept


def shrink_kept_blocks(state: MemoryState) -> bool:
    """One step lighter after an out-of-memory step: halve the kept layers (n -> n // 2, so 1 -> 0), as RulZ AI
    Trainer's _shrink_kept_blocks does. False when none were kept (nothing left to shrink)."""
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
        (loss / max(n, 1)).backward()
        value = float(loss.detach()) / max(n, 1)
    finally:
        for p in model.parameters():
            p.grad = None
        model.train(was_training)
    return value


def calibrate(model: nn.Module, sample_len: int, *, state: MemoryState | None = None) -> dict | None:
    """Peak GPU memory of one forward + backward of a synthetic `sample_len` sample (the run's max_tokens) with the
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
    done = sorted(reserved)
    peak_one = reserved[done[0]] if done else None
    per_block = None
    if len(done) >= 2:
        per_block = (reserved[done[-1]] - reserved[done[0]]) / (done[-1] - done[0])
    elif len(done) == 1 and oom_at is None:
        per_block = 0.0  # only one count to measure (a single candidate layer)
    return {"sample_len": int(sample_len), "n_candidates": len(state.candidates), "kept": done, "oom_at": oom_at,
            "peak_reserved": reserved, "peak_allocated": allocated, "peak_one": peak_one, "per_block": per_block,
            "total": int(torch.cuda.get_device_properties(dev).total_memory)}
