# Copied from rulztrainer 4.9.0 apps/RulzTrainer/rulztrainer/checkpointing.py
"""Selective gradient checkpointing: blocks that fit in spare GPU memory keep their activations.

With gradient checkpointing every DiT block's forward runs twice per step (once in the forward, once recomputed in the
backward). A block flagged `keep_activations` skips the checkpoint, so its forward runs once and its activations stay
in memory until the backward reaches it. The block runners of every model family check the flag (MOSS `_run_layer`,
FIBO / Krea 2 `_run`).

`checkpoint_keep_blocks: -1` (auto) measures the peak memory of one forward+backward on the largest training bucket
with one and with three blocks kept and keeps as many of the last trained blocks as the free memory allows
(Trainer._calibrate_checkpointing, choose_kept_blocks); a step that still runs out keeps fewer from then on. N keeps the
last N trained blocks; 0 checkpoints every block.

`checkpoint_save_attention` (selective activation checkpointing): a checkpointed block keeps the outputs of its
scaled-dot-product-attention kernel and recomputes everything else, so the backward's recompute skips attention.
Gradients are the same. A block compiled with torch.compile needs the checkpoint inside the compiled region (an eager
selective checkpoint around a compiled block silently turns the compile off: dynamo does not run under its dispatch
mode), so compile_save_attention compiles the whole checkpointed call into `block._rz_sac_call`. A compiled block
without it (block swap's blocks, whose hooks must run eagerly) gets the plain checkpoint.
"""
from __future__ import annotations

import functools
from typing import Iterable

import torch
from torch import nn
from torch.utils.checkpoint import CheckpointPolicy, checkpoint, create_selective_checkpoint_contexts

_SDPA_NAMES = ("_scaled_dot_product_flash_attention", "_scaled_dot_product_efficient_attention",
               "_scaled_dot_product_cudnn_attention", "_scaled_dot_product_flash_attention_for_cpu")


def _sdpa_ops() -> set:
    ops = set()
    for name in _SDPA_NAMES:
        op = getattr(torch.ops.aten, name, None)
        if op is None:
            continue
        ops.add(op)
        if hasattr(op, "default"):
            ops.add(op.default)
    return ops


_SAVE_OPS = _sdpa_ops()


def save_attention_policy(ctx, op, *args, **kwargs):
    """Selective checkpoint policy: the attention kernels' outputs stay, everything else is recomputed."""
    if op in _SAVE_OPS:
        return CheckpointPolicy.MUST_SAVE
    return CheckpointPolicy.PREFER_RECOMPUTE


def save_attention_context():
    """The context_fn of a selective checkpoint that keeps the attention outputs."""
    return create_selective_checkpoint_contexts(save_attention_policy)


def sac_checkpoint(fn, *args):
    """checkpoint(fn, *args), non-reentrant, with the attention outputs kept."""
    return checkpoint(fn, *args, use_reentrant=False, context_fn=save_attention_context)


def compile_save_attention(block: nn.Module, backend: str = "inductor"):
    """Compile `block`'s selectively checkpointed call as one function and store it as block._rz_sac_call (checkpointed()
    calls it). The block's own compile (block.compile, for kept blocks, samples and probes) is separate and stays: the
    two graphs live side by side and neither recompiles the other."""
    block._rz_sac_call = torch.compile(functools.partial(sac_checkpoint, block), backend=backend, dynamic=True)
    return block._rz_sac_call

GB = 1024 ** 3


def checkpointed(owner: nn.Module, fn, *args):
    """checkpoint(fn, *args), non-reentrant, as every family's block runner calls it; with an ActivationOffload on
    `owner.activation_offload` (activation_offload: true, rulztrainer.actoffload) the inputs it saves for the backward
    wait in RAM; with `owner.save_attention` (checkpoint_save_attention) the attention outputs are kept too."""
    off = getattr(owner, "activation_offload", None)
    if getattr(owner, "save_attention", False):
        sac = getattr(fn, "_rz_sac_call", None)
        if sac is not None:
            run = sac
        elif getattr(fn, "_rz_compiled", False):  # never an eager selective checkpoint around a compiled block
            run = functools.partial(checkpoint, fn, use_reentrant=False)
        else:
            run = functools.partial(sac_checkpoint, fn)
    else:
        run = functools.partial(checkpoint, fn, use_reentrant=False)
    if off is None or not off.enabled:
        return run(*args)
    with off.hooks():
        return run(*args)


def set_kept_blocks(model: nn.Module, indices: Iterable[int]) -> int:
    """Flag model.layers[i] for i in `indices` to keep its activations, clear the flag on every other block.
    Returns the number of kept blocks."""
    keep = set(int(i) for i in indices)
    for i, block in enumerate(model.layers):
        block.keep_activations = i in keep
    return sum(1 for b in model.layers if getattr(b, "keep_activations", False))


def kept_blocks(model: nn.Module) -> list[int]:
    return [i for i, b in enumerate(model.layers) if getattr(b, "keep_activations", False)]


def trained_block_indices(n_blocks: int, blocks: list[int] | None) -> list[int]:
    """Blocks that run a backward pass: every block from the first one with a LoRA on (blocks before it have neither
    trainable parameters nor inputs that need a gradient, so checkpointing them saves nothing)."""
    if blocks is None:
        return list(range(n_blocks))
    if not blocks:
        return []
    return list(range(min(blocks), n_blocks))


def kept_indices(candidates: list[int], k: int) -> list[int]:
    """The last k of the candidate blocks (k <= 0: none)."""
    if k <= 0:
        return []
    return list(candidates[-k:])


def choose_kept_blocks(n_candidates: int, peak_one: float, per_block: float, budget: float) -> int:
    """How many of the last blocks fit (all in bytes). Keeping the very last block costs next to nothing: its backward
    recomputes it anyway when checkpointed. Every further kept block adds its full activations, since they are all
    alive when the backward starts. So the peak with k >= 1 kept is peak_one + (k - 1) * per_block, where per_block is
    the measured slope between keeping one and keeping three blocks."""
    if n_candidates <= 0 or peak_one > budget:
        return 0
    if per_block <= 0:  # a further kept block measured as free: keep them all
        return n_candidates
    return min(n_candidates, 1 + int((budget - peak_one) // per_block))


def memory_margin(total: float, identity_loss: bool = False) -> float:
    """Memory left unused below the card's total: max(1.5 GB, 8%), plus 1.5 GB more while the identity loss runs (its
    VAE decode with gradients happens inside the step, after the calibration's measurement)."""
    return max(1.5 * GB, 0.08 * total) + (1.5 * GB if identity_loss else 0.0)
