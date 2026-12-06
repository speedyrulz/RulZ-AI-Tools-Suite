"""The weights a save, a sample or a probe uses when they are not the ones training steps on (Schedule-Free).

Prodigy + Schedule-Free (optimizers/prodigy_plus.py, optimizer "prodigyplus") trains on one point y and keeps another, z;
the weights worth keeping are their average x, which `optimizer.eval()` writes into the parameters and
`optimizer.train()` takes back out. Every place that saves the LoRA or renders with it already goes through
Trainer._averaged (the weight average of lora_ema uses the same road), so that is where this is applied: `applied()`
brackets the work, and puts training's own weights back exactly (a copy taken before, not the lerp's inverse, so any
number of swaps leaves y bit for bit as it was).
"""
from __future__ import annotations

import contextlib

import torch


def is_schedule_free(optimizer) -> bool:
    """True for an optimizer whose weights to save are its average, reached through eval() / train()."""
    if optimizer is None or not callable(getattr(optimizer, "eval", None)) or not callable(getattr(optimizer, "train", None)):
        return False
    return any(g.get("use_schedulefree") for g in getattr(optimizer, "param_groups", ()))


@contextlib.contextmanager
def applied(optimizer):
    """The Schedule-Free average in the optimizer's parameters for the duration, training's weights back after (also
    after an error). In-place copies, so the optimizer state and compiled graphs keep pointing at the same tensors.
    Does nothing for an optimizer that is not Schedule-Free."""
    if not is_schedule_free(optimizer):
        yield
        return
    params = [p for g in optimizer.param_groups for p in g["params"]]
    with torch.no_grad():
        backup = [p.detach().to("cpu", copy=True) for p in params]  # (y: the weights training steps on)
    optimizer.eval()
    try:
        yield
    finally:
        optimizer.train()  # the flag Schedule-Free's step checks ("Not in train mode!"), and its own lerp back ...
        with torch.no_grad():
            for p, b in zip(params, backup):  # ... replaced by the exact copy
                p.copy_(b)
