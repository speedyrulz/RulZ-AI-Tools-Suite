# Copied from rulztrainer 4.71.0 apps/RulzTrainer/rulztrainer/checkpointing.py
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
mode), so compile_save_attention compiles the whole checkpointed call into `block._rz_sac_call`. Block swap's blocks
get the plain checkpoint, compiled or not. Their hooks run inside the checkpoint and copy weights in at other points of
the recompute than of the forward, and from PyTorch 2.13 on a selective checkpoint raises for an operation its forward
did not run.

With `activation_offload` too, the kept attention outputs stay on the GPU and only the blocks' inputs go to RAM
(_SAC_HOOKS).
"""
from __future__ import annotations

import functools
import inspect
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

# Whether the tensors a selective checkpoint keeps pass through the saved-tensor hooks around it, as activation_offload
# puts them there (rulztrainer.actoffload). A selective checkpoint keeps them outside the autograd graph, so the hooks
# never saw them. PyTorch 2.14 made that a choice (respect_saved_tensors_hooks), 2.14 and 2.15 warn when it is left open
# and 2.16 raises: that ended a run with both options in its first block that is not compiled.
# False: only the blocks' inputs go to RAM. checkpoint_save_attention pays GPU memory to skip the recompute of attention;
# the same outputs copied out and back would cost PCIe traffic for each block instead. It is what every version before
# did and what a compiled block does. (True would change nothing today: they come detached, and the offload leaves alone
# what needs no gradient.) The gradients are the same either way.
# An older PyTorch hands a keyword it does not know on to the block, so it is only passed where it is known.
_SAC_HOOKS = ({"respect_saved_tensors_hooks": False}
              if "respect_saved_tensors_hooks" in inspect.signature(checkpoint).parameters else {})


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
    return checkpoint(fn, *args, use_reentrant=False, context_fn=save_attention_context, **_SAC_HOOKS)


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
        elif getattr(fn, "_rz_compiled", False) or hasattr(fn, "_rz_swap_index"):
            # never an eager selective checkpoint around a compiled block or block swap's hooks (module docstring)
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


def memory_margin(total: float, identity_loss: bool = False, thinning: bool = False,
                  platform: str | None = None) -> float:
    """Memory left unused below the card's total: max(1.5 GB, 8%), plus 1.5 GB more while the identity loss runs (its
    VAE decode with gradients happens inside the step, after the calibration's measurement), plus 1 GB on Windows with
    background_kept (thinning): a token count that changes every step leaves spare blocks in the allocator (Fizgig
    measured up to 1 GB on Krea 2; runplan.thinning_extra_gb). platform: sys.platform when None."""
    import sys

    extra = 1.0 * GB if thinning and (platform or sys.platform) == "win32" else 0.0
    return max(1.5 * GB, 0.08 * total) + (1.5 * GB if identity_loss else 0.0) + extra


# ------------------------------------------------------------------ verifying the calibrated count
# The calibration predicts how many blocks fit from two measured points (1 and 3 kept). With activation_offload the
# allocated slope between them reads too low (the side-stream copies of the saved inputs are still in flight), so the
# prediction can be far too high. Before training starts, the predicted count is run for real (two passes back to
# back) and stepped down until it fits. The logic below is pure, so it is tested without a GPU.
VERIFY_ROUNDS = 3  # at most this many verify rounds (each is two forward+backward passes)
MEASURED_KEPT = 3  # the calibration measured 1 and this many kept blocks: counts up to here are known to fit


def verify_margin(total: float, identity_loss: bool = False, thinning: bool = False,
                  platform: str | None = None) -> float:
    """Memory that must stay free during verification: max(0.5 GB, 2%), plus 1.5 GB while the identity loss runs, plus
    memory_margin's 1 GB on Windows with background_kept (verification runs every token at one fixed shape, so the
    spare a changing token count leaves in the allocator never shows in it). It is smaller than memory_margin on
    purpose: verification only ever lowers the count, it never raises it."""
    import sys

    extra = 1.0 * GB if thinning and (platform or sys.platform) == "win32" else 0.0
    return max(0.5 * GB, 0.02 * total) + (1.5 * GB if identity_loss else 0.0) + extra


def verify_passes(oom: bool, retries: int, peak_reserved: float, capacity: float, identity_loss: bool = False,
                  thinning: bool = False) -> bool:
    """One GPU passes a verify round with no out-of-memory error, no allocator retries (the allocator freed its cache
    and tried again: slow) and a reserved peak that leaves the verify margin free below `capacity`. The capacity is
    the one the budget used (min(free + reserved, total) at the start of the round), not the card's raw total: memory
    another program holds is not ours to use."""
    return not oom and retries <= 0 and peak_reserved <= capacity - verify_margin(capacity, identity_loss, thinning)


def verify_outcomes(searching: Iterable[str], stats: dict, oom: bool, identity_loss: bool = False,
                    thinning: bool = False) -> dict[str, bool | None]:
    """Pass (True), fail (False) or undetermined (None) for every GPU in `searching` after one verify round.
    `stats[d]` = (max reserved, allocator retries, capacity, increase in the allocator's out-of-memory count).
    Without an out-of-memory error each GPU is judged by verify_passes. With one, the GPUs whose own out-of-memory
    count rose failed; when none did, every searching GPU fails (the error is not known to be anyone's). Any other GPU
    is undetermined: the joint step was aborted, so nothing is proven for it, whatever its reserved peak."""
    searching = list(searching)
    if not oom:
        return {d: verify_passes(False, stats[d][1], stats[d][0], stats[d][2], identity_loss, thinning) for d in searching}
    hit = {d for d in searching if stats[d][3] > 0}
    if not hit:
        return {d: False for d in searching}
    return {d: (False if d in hit else None) for d in searching}


class VerifySearch:
    """One GPU's search for the highest kept count that fits: `lo` is a count known to fit (measured). The first
    candidate is the prediction itself; after a failure the next one is halfway between the
    highest passing count and the lowest failing one, so always at least one block below the last failure and never
    above the prediction."""

    def __init__(self, predicted: int, lo: int):
        self.lo = max(0, min(lo, predicted))
        self.fail: int | None = None  # the lowest count that failed
        self.candidate = predicted
        self.done = predicted <= self.lo

    def record(self, passed: bool | None) -> None:
        """Note how the candidate fared; None (undetermined) changes nothing: the same count is tried again."""
        if self.done or passed is None:
            return
        if passed:
            self.lo = self.candidate
            if self.fail is None:  # the prediction itself held
                self.done = True
                return
        else:
            self.fail = self.candidate
        mid = (self.lo + self.fail) // 2
        if mid <= self.lo:  # the failing count is the one just above the passing one
            self.done = True
        else:
            self.candidate = mid

    @property
    def result(self) -> int:
        """The highest count that passed (the measured one when none did); never above the prediction."""
        return self.lo


def verify_kept_counts(predicted: dict[str, int], measured: dict[str, int], run_round, max_rounds: int = VERIFY_ROUNDS
                       ) -> dict[str, int]:
    """Verify the predicted kept counts per GPU. `measured[d]` is the count known to fit (min(3, blocks)); only GPUs
    with a prediction above it are searched. `run_round(counts, searching)` runs one verify round with those per-GPU
    counts and returns {d: passed} for the searching GPUs (True, False, or None for undetermined, which
    is tried again at the same count); GPUs whose search is over keep their settled count in later rounds
    (with model_split only the GPU that failed steps down). Returns the final count per GPU."""
    searches = {d: VerifySearch(k, measured.get(d, 0)) for d, k in predicted.items()}
    for _ in range(max_rounds):
        active = [d for d, s in searches.items() if not s.done]
        if not active:
            break
        counts = {d: (s.candidate if not s.done else s.result) for d, s in searches.items()}
        passed = run_round(counts, active)
        for d in active:
            searches[d].record(passed.get(d, False))
    return {d: s.result for d, s in searches.items()}
