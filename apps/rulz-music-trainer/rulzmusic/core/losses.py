"""Masked losses: padding and fully masked rows contribute nothing, in float32."""
from __future__ import annotations

import torch
import torch.nn.functional as F


def masked_mse(pred: torch.Tensor, target: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    """Mean squared error over [B, T, C] tensors, averaged over unmasked elements only.

    `mask` is [B, T]. Masked values never reach the result, so even NaN padding is harmless, in the loss and in
    its gradients (they are zeroed before any arithmetic, so backward never multiplies by NaN).
    """
    pred, target = pred.float(), target.float()
    keep = mask.bool().unsqueeze(-1)
    zero = torch.zeros((), dtype=pred.dtype, device=pred.device)
    pred, target = torch.where(keep, pred, zero), torch.where(keep, target, zero)
    sq = (pred - target) ** 2
    count = keep.sum() * pred.shape[-1]
    return sq.sum() / count.clamp(min=1)


def masked_ce(logits: torch.Tensor, targets: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    """Cross entropy over [B, T, V] / [B, T], or [B, T, K, V] / [B, T, K] for K codebooks.

    `mask` is [B, T] (shared by the codebooks) or shaped like `targets`. The mean is over unmasked
    elements; targets at masked positions are ignored, whatever they hold.
    """
    logits = logits.float()
    keep = mask.bool()
    if keep.ndim < targets.ndim:
        keep = keep.unsqueeze(-1).expand_as(targets)
    logits = torch.where(keep.unsqueeze(-1), logits, torch.zeros((), dtype=logits.dtype, device=logits.device))
    safe = torch.where(keep, targets, torch.zeros_like(targets)).long()
    ce = F.cross_entropy(logits.reshape(-1, logits.shape[-1]), safe.reshape(-1), reduction="none")
    ce = torch.where(keep.reshape(-1), ce, torch.zeros((), dtype=ce.dtype, device=ce.device))
    return ce.sum() / keep.sum().clamp(min=1)
