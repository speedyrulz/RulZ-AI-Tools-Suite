"""Masked losses: padding and fully masked rows contribute nothing, in float32."""
from __future__ import annotations

import torch
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

CE_CHUNK = 1024  # rows of logits whose float32 copies are alive at once in masked_ce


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


def _row_ce(rows: torch.Tensor, targets: torch.Tensor, keep: torch.Tensor) -> torch.Tensor:
    """Cross entropy of each row of [N, V] logits in float32; 0 (and no gradient) where `keep` is False."""
    rows = rows.float()
    zero = torch.zeros((), dtype=rows.dtype, device=rows.device)
    ce = F.cross_entropy(torch.where(keep.unsqueeze(-1), rows, zero), targets, reduction="none")
    return torch.where(keep, ce, zero)


def masked_ce(logits: torch.Tensor, targets: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    """Cross entropy over [B, T, V] / [B, T], or [B, T, K, V] / [B, T, K] for K codebooks.

    `mask` is [B, T] (shared by the codebooks) or shaped like `targets`. The mean is over unmasked
    elements; targets at masked positions are ignored, whatever they hold.
    """
    keep = mask.bool()
    if keep.ndim < targets.ndim:
        keep = keep.unsqueeze(-1).expand_as(targets)
    safe = torch.where(keep, targets, torch.zeros_like(targets)).long().reshape(-1)
    rows, keep = logits.reshape(-1, logits.shape[-1]), keep.reshape(-1)
    if rows.shape[0] > CE_CHUNK:
        # the float32 copies of a long song's logits are several GB: one chunk at a time, made again in the backward
        chunks = zip(rows.split(CE_CHUNK), safe.split(CE_CHUNK), keep.split(CE_CHUNK))
        if torch.is_grad_enabled() and rows.requires_grad:
            ce = torch.cat([checkpoint(_row_ce, *chunk, use_reentrant=False, preserve_rng_state=False)
                            for chunk in chunks])
        else:
            ce = torch.cat([_row_ce(*chunk) for chunk in chunks])
    else:
        ce = _row_ce(rows, safe, keep)
    return ce.sum() / keep.sum().clamp(min=1)
