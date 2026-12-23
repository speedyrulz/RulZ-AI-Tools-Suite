"""Helpers the model families share: the `auto` quantization chooser, a GPU's memory, the padding of cached text rows and
the block runner. Each family keeps its own thresholds, log label and format name and passes them in; what the family
differs in (its own int8 name, CPU rule or log line) stays in the family's file."""
from __future__ import annotations

import logging

import torch

from .compiling import thread_prepare

log = logging.getLogger("rulztrainer")


def gpu_gb(device) -> float:
    dev = torch.device(device)
    return torch.cuda.get_device_properties(dev.index or 0).total_memory / 2**30


def flux3_gpu_gb(device) -> float:
    """gpu_gb as flux3.loading names it, found at each call: the families that borrow it from there (and the tests that
    replace it there) see the same function."""
    from .flux3.loading import _gpu_gb

    return _gpu_gb(device)


def device_total_gb(devices, gpu_gb=gpu_gb) -> tuple[float, str]:
    """(GB, where) a model on `devices` (one device or a list) lives in: every CUDA device of them added up. A model on
    the CPU (a sampling model) is sized for the smallest GPU, where it will run."""
    devices = [devices] if isinstance(devices, (str, torch.device)) else list(devices)
    gpus = [d for d in devices if torch.device(d).type == "cuda"]
    if gpus:
        return sum(gpu_gb(d) for d in gpus), "+".join(str(d) for d in gpus)
    return min(gpu_gb(f"cuda:{i}") for i in range(torch.cuda.device_count())), "the smallest GPU"


def auto_quant(quant: str, devices, bf16_from: float, int8_from: float, int8_name: str, label: str,
               gpu_gb=gpu_gb) -> str:
    """`auto`: bf16 ("none") from `bf16_from` GB, else `int8_name` from `int8_from` GB, else nvfp4, counting the memory
    of every GPU the model is split over; any other `quant` is kept. `label` names the model in the log line. Without
    CUDA, `auto` is bf16."""
    if quant != "auto" or not torch.cuda.is_available():
        return "none" if quant == "auto" else quant
    total, where = device_total_gb(devices, gpu_gb)
    fmt = "none" if total >= bf16_from else int8_name if total >= int8_from else "nvfp4"
    if fmt != "none":
        log.info("%s: auto quantization -> %s for %.0f GB (%s)", label, fmt, total, where)
    return fmt


def pad_rows(rows: list[torch.Tensor]) -> tuple[torch.Tensor, torch.Tensor]:
    """[S_i, D] rows -> [B, S, D] (right-padded with zeros) and a [B, S] bool mask of the real rows."""
    length = max(r.shape[0] for r in rows)
    embeds = rows[0].new_zeros(len(rows), length, rows[0].shape[-1])
    mask = torch.zeros(len(rows), length, dtype=torch.bool)
    for i, r in enumerate(rows):
        embeds[i, : r.shape[0]] = r
        mask[i, : r.shape[0]] = True
    return embeds, mask


def run_block(owner, checkpoint, block, *args):
    """One transformer block of `owner`: through `checkpoint(owner, block, *args)` (rulztrainer.checkpointing.checkpointed,
    as the family's module names it) when the model trains with gradient checkpointing and the block is not one that
    keeps its activations, else called as it is."""
    thread_prepare()  # dynamo's limits in this thread (autograd recompute, data-parallel workers)
    if (owner.gradient_checkpointing and owner.training and torch.is_grad_enabled()
            and not getattr(block, "keep_activations", False)):  # see rulztrainer.checkpointing
        return checkpoint(owner, block, *args)
    return block(*args)
