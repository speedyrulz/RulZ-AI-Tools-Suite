"""Loss heads for the M0 scripts: a chunked cross-entropy (logits never exist whole) and a wrapper around Liger's fused
linear cross-entropy. Both take the final hidden states [N, H] and the (already shifted) labels [N] (-100 = ignored)
and the lm_head weight [V, H]; both support Gemma-style final logit soft-capping and Granite-style logit scaling.
"""
from __future__ import annotations

import torch
from torch.utils.checkpoint import checkpoint

IGNORE = -100


def _chunk_nll(h: torch.Tensor, w: torch.Tensor, labels: torch.Tensor, softcap: float | None,
               logit_scale: float) -> torch.Tensor:
    """Sum of the negative log-likelihood of one chunk's tokens (fp32 logits of this chunk only)."""
    logits = (h @ w.t()).float()
    if logit_scale != 1.0:
        logits = logits / logit_scale
    if softcap:
        logits = softcap * torch.tanh(logits / softcap)
    lse = torch.logsumexp(logits, dim=-1)
    tgt = logits.gather(-1, labels.clamp(min=0)[:, None])[:, 0]
    return ((lse - tgt) * (labels != IGNORE)).sum()


def chunked_ce_loss(hidden: torch.Tensor, weight: torch.Tensor, labels: torch.Tensor, chunk: int = 4096,
                    softcap: float | None = None, logit_scale: float = 1.0, reduction: str = "mean") -> torch.Tensor:
    """Cross-entropy of `hidden @ weight.T` against `labels`, `chunk` tokens at a time.

    Every chunk runs under a non-reentrant checkpoint, so autograd keeps only the chunk's inputs and the backward
    recomputes one chunk's logits at a time: the peak is one chunk's fp32 logits (chunk x vocab x 4 bytes), whatever
    the sequence length. reduction: "mean" over the labelled tokens, or "sum".
    """
    if hidden.ndim != 2 or labels.ndim != 1 or hidden.shape[0] != labels.shape[0]:
        raise ValueError(f"hidden [N, H] and labels [N] expected, got {tuple(hidden.shape)} and {tuple(labels.shape)}")
    total = hidden.new_zeros((), dtype=torch.float32)
    for i in range(0, hidden.shape[0], chunk):
        h, y = hidden[i:i + chunk], labels[i:i + chunk]
        if torch.is_grad_enabled() and hidden.requires_grad:
            total = total + checkpoint(_chunk_nll, h, weight, y, softcap, logit_scale, use_reentrant=False)
        else:
            total = total + _chunk_nll(h, weight, y, softcap, logit_scale)
    if reduction == "sum":
        return total
    return total / (labels != IGNORE).sum().clamp(min=1)


def full_ce_loss(hidden: torch.Tensor, weight: torch.Tensor, labels: torch.Tensor, softcap: float | None = None,
                 logit_scale: float = 1.0, reduction: str = "mean") -> torch.Tensor:
    """Reference: the whole logits tensor at once (tests, small shapes)."""
    nll = _chunk_nll(hidden, weight, labels, softcap, logit_scale)
    return nll if reduction == "sum" else nll / (labels != IGNORE).sum().clamp(min=1)


def liger_available() -> tuple[bool, str]:
    """(usable, reason): Liger's kernels are triton kernels, so they need a CUDA tensor to run at all."""
    try:
        from liger_kernel.transformers.functional import liger_fused_linear_cross_entropy  # noqa: F401
    except Exception as e:  # noqa: BLE001
        return False, f"liger_kernel does not import ({type(e).__name__}: {e})"
    if not torch.cuda.is_available():
        return False, "no CUDA device (liger kernels are triton kernels)"
    return True, "ok"


def liger_ce_loss(hidden: torch.Tensor, weight: torch.Tensor, labels: torch.Tensor, softcap: float | None = None,
                  logit_scale: float = 1.0) -> torch.Tensor:
    """Liger's fused linear cross-entropy (mean over the labelled tokens). Logit scaling is folded into the hidden
    states (the scale is linear), soft-capping is Liger's own `softcap`."""
    from liger_kernel.transformers.functional import liger_fused_linear_cross_entropy

    h = hidden / logit_scale if logit_scale != 1.0 else hidden
    return liger_fused_linear_cross_entropy(h, weight, labels, ignore_index=IGNORE, softcap=softcap,
                                            reduction="mean")
