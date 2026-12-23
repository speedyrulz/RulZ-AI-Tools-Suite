"""The decoder's last hidden state and the summed next-token loss (M1 contract 4.2), without whole-vocabulary logits.

    h = hidden_states(model, input_ids, attention_mask)        # [B, S, H], no logits
    loss, n = loss_sum(model, info, h, labels)                 # sum of per-token CE, number of trained tokens

The trainer divides by the step's N (trained tokens over the whole step, counted before any forward), never by a
per-sample mean (M0 two-copies contract).

* Shift: position t predicts token t+1 of the SAME row (labels are shifted per row, then flattened); -100 is ignored.
  Only the rows whose next token is trained go through the head at all (RE sessions train a fraction of their
  tokens), which changes nothing in the sum.
* Final norm: every M1 family's decoder applies its final norm itself (`hidden_states = self.norm(...)` at the end of
  the TextModel forward, checked once per decoder class); loss_sum applies `decoder.norm` only for a decoder that
  does not.
* Split model (M3): the hidden states are moved to the head's card (the primary) before the final norm and the head,
  so the loss runs there in every family, whether or not the decoder applied its norm itself.
* Head: Granite's logit scale (logits / logits_scaling) and Gemma's soft-cap (cap * tanh(logits / cap)) are applied.
* Liger's fused linear cross-entropy (`reduction="sum"`) on CUDA: the logits never exist whole. On the CPU, or when
  `memory.loss: chunked`, or when Liger cannot run, a chunked cross-entropy: `ce_chunk` tokens at a time, each chunk
  under a non-reentrant checkpoint, so only one chunk's fp32 logits live at a time (M0: chunks above 1,024 tokens ran
  out of memory on a 16 GB card).
* An lm_head LoRA (untied models only) always takes the chunked path, through the wrapped head's own forward: base
  logits in the head's dtype plus the fp32 LoRA logits, summed in fp32 and rounded once, chunk by chunk. The weight
  is never merged (a merged [vocab, hidden] weight would cost several fp32 copies of the head and round the LoRA
  part before the matmul), and each chunk is checkpointed whenever the hidden states OR the head's factors need a
  gradient (an lm_head-only adapter on a frozen decoder too).
"""
from __future__ import annotations

import inspect
import logging

import torch
from torch import nn
from torch.utils.checkpoint import checkpoint

from .lora import LoraLinear
from .seam import find_decoder

IGNORE = -100
DEFAULT_CHUNK = 1024
_log = logging.getLogger("rulzllm")
_NORM_APPLIED: dict[type, bool] = {}
_LIGER_BROKEN: list[str] = []  # the reason, once Liger failed at run time (chunked from then on)


def hidden_states(model: nn.Module, input_ids: torch.Tensor, attention_mask: torch.Tensor | None = None
                  ) -> torch.Tensor:
    """The decoder's last hidden state [B, S, H] (after its final norm in every M1 family). No logits, no K/V cache
    (`use_cache=False`: under no_grad a cache would keep every layer's K/V). Pass attention_mask=None when nothing is
    padded: the attention then runs as plain causal (M0 measured that way).

    With gradients on and memory settings attached (apply_memory), the model is put back in training mode first:
    transformers routes a layer through our checkpoint function only in training mode, and a step that ran in eval
    mode (after a held-out pass left it there) would keep every layer's activations and run out of memory."""
    if torch.is_grad_enabled() and not model.training and getattr(model, "_rulz_memory", None) is not None:
        model.train()
    decoder, _, _ = find_decoder(model)
    out = decoder(input_ids=input_ids, attention_mask=attention_mask, use_cache=False)
    return out.last_hidden_state if hasattr(out, "last_hidden_state") else out[0]


def decoder_applies_norm(decoder: nn.Module) -> bool:
    """True when the decoder's forward ends by applying `self.norm` (every M1 family); read from the source once per
    class. A decoder without a `norm` module counts as applying it (nothing to add)."""
    cls = type(decoder)
    if cls not in _NORM_APPLIED:
        if not isinstance(getattr(decoder, "norm", None), nn.Module):
            _NORM_APPLIED[cls] = True
        else:
            try:
                src = inspect.getsource(cls.forward)
            except (OSError, TypeError):
                src = "self.norm("  # no source to read: transformers' decoders all apply it
            _NORM_APPLIED[cls] = "self.norm(" in src
    return _NORM_APPLIED[cls]


def shifted_labels(labels: torch.Tensor) -> torch.Tensor:
    """Per row: position t gets labels[t + 1], the last position -100 (it predicts nothing in this sample)."""
    if labels.dim() == 1:
        labels = labels.unsqueeze(0)
    return nn.functional.pad(labels[:, 1:], (0, 1), value=IGNORE)


def _logits(h: torch.Tensor, head: nn.Module, softcap: float | None, logit_scale: float) -> torch.Tensor:
    """fp32 logits of the rows h. A LoRA-wrapped head runs its own forward: base logits h W^T in the head's dtype plus
    the LoRA logits (h A^T) B^T * scale in fp32, summed in fp32 and rounded once (LoraLinear, PEFT's order); the
    weight is never merged."""
    logits = head(h).float()
    if logit_scale != 1.0:
        logits = logits / logit_scale
    if softcap:
        logits = softcap * torch.tanh(logits / softcap)
    return logits


def _chunk_nll(h: torch.Tensor, y: torch.Tensor, head: nn.Module, softcap: float | None, logit_scale: float
               ) -> torch.Tensor:
    """Sum of the negative log-likelihood of one chunk (all of its labels are trained), fp32 logits of this chunk."""
    logits = _logits(h, head, softcap, logit_scale)
    return (torch.logsumexp(logits, dim=-1) - logits.gather(-1, y[:, None])[:, 0]).sum()


def _head_trains(head: nn.Module) -> bool:
    return any(p.requires_grad for p in head.parameters())


def chunked_ce_sum(h: torch.Tensor, y: torch.Tensor, head: nn.Module, *, chunk: int, softcap: float | None,
                   logit_scale: float) -> torch.Tensor:
    """Summed CE of rows h [N, H] against targets y [N] (no ignored targets), `chunk` rows at a time. Whenever a
    backward will run through the head (the hidden states need a gradient, or the head carries trainable LoRA
    factors), each chunk runs under a non-reentrant checkpoint: the backward keeps only the chunk's inputs and
    recomputes one chunk's logits at a time, never [N, vocab]."""
    total = h.new_zeros((), dtype=torch.float32)
    grad = torch.is_grad_enabled() and (h.requires_grad or _head_trains(head))
    for i in range(0, h.shape[0], chunk):
        hc, yc = h[i:i + chunk], y[i:i + chunk]
        if grad:
            part = checkpoint(_chunk_nll, hc, yc, head, softcap, logit_scale, use_reentrant=False)
        else:
            part = _chunk_nll(hc, yc, head, softcap, logit_scale)
        total = total + part
    return total


def liger_ce_sum(h: torch.Tensor, y: torch.Tensor, head: nn.Module, *, softcap: float | None,
                 logit_scale: float) -> torch.Tensor:
    """Liger's fused linear cross-entropy, summed, on a plain head (no LoRA: an adapted head always takes the
    chunked path). The logit scale is linear, so it is folded into h."""
    from liger_kernel.transformers.functional import liger_fused_linear_cross_entropy

    if isinstance(head, LoraLinear):
        raise TypeError("liger_ce_sum takes a plain head; an lm_head LoRA uses the chunked loss")
    hh = h / logit_scale if logit_scale != 1.0 else h
    return liger_fused_linear_cross_entropy(hh, head.weight, y, bias=getattr(head, "bias", None), ignore_index=IGNORE,
                                            reduction="sum", softcap=softcap).float()


def liger_usable(h: torch.Tensor) -> tuple[bool, str]:
    """(usable, reason): Liger's kernels are triton kernels and need a CUDA tensor."""
    if _LIGER_BROKEN:
        return False, _LIGER_BROKEN[0]
    if not h.is_cuda:
        return False, "not on a CUDA device"
    try:
        from liger_kernel.transformers.functional import liger_fused_linear_cross_entropy  # noqa: F401
    except Exception as e:  # noqa: BLE001
        return False, f"liger_kernel does not import ({type(e).__name__}: {e})"
    return True, "ok"


def _module_device(module: nn.Module | None) -> torch.device | None:
    """The device of a module's first own weight (a LoRA-wrapped head: its base Linear's), None without one."""
    if module is None:
        return None
    base = getattr(module, "base", module)
    w = getattr(base, "weight", None)
    if isinstance(w, torch.Tensor):
        return w.device
    for p in module.parameters():
        return p.device
    return None


def _memory_settings(model: nn.Module) -> tuple[str, int]:
    state = getattr(model, "_rulz_memory", None)
    if state is None:
        return "liger", DEFAULT_CHUNK
    return state.loss, state.ce_chunk


def loss_sum(model: nn.Module, info, hidden: torch.Tensor, labels: torch.Tensor, *, loss: str | None = None,
             chunk: int | None = None) -> tuple[torch.Tensor, int]:
    """(sum of the per-token cross-entropy over the next tokens labels[:, 1:] != -100, their count). fp32 scalar.

    `loss` ("liger" | "chunked") and `chunk` default to the model's memory settings (apply_memory: memory.loss,
    memory.ce_chunk), else liger / 1024; keyword-only extras beyond the contract. Liger falls back to the chunked
    loss where it cannot run (the CPU) and, after a run-time failure, for the rest of the process."""
    mode, size = _memory_settings(model)
    mode = loss or mode
    size = int(chunk or size)
    decoder, _, _ = find_decoder(model)
    head = model.get_output_embeddings()
    head_dev = _module_device(head)
    if head_dev is not None and hidden.device != head_dev:  # a split model: the last layer ran on another card
        hidden = hidden.to(head_dev)  # (Liger reads head.weight directly: no module hook would move them)
    if not decoder_applies_norm(decoder):
        hidden = decoder.norm(hidden)
    if hidden.dim() == 2:
        hidden = hidden.unsqueeze(0)
    y = shifted_labels(labels.to(hidden.device)).reshape(-1)
    h = hidden.reshape(-1, hidden.shape[-1])
    keep = y != IGNORE
    n = int(keep.sum())
    if n == 0:
        return hidden.sum().float() * 0.0, 0  # keeps the graph (a zero gradient), no head call
    idx = keep.nonzero()[:, 0]
    first = int(idx[0])
    # one run that is most of the sample (raw text: all but the last token): a view, no second copy. A short run is
    # copied: a view would keep the whole hidden states alive in the chunked loss's graph
    if int(idx[-1]) - first + 1 == n and 2 * n >= h.shape[0]:
        h, y = h.narrow(0, first, n), y.narrow(0, first, n)
    else:
        h, y = h.index_select(0, idx), y.index_select(0, idx)
    softcap = getattr(info, "softcap", None)
    scale = float(getattr(info, "logit_scale", 1.0) or 1.0)
    state = getattr(model, "_rulz_memory", None)
    if mode == "liger" and not isinstance(head, LoraLinear):  # an adapted head: chunked, never a merged weight
        ok, why = liger_usable(h)
        if ok:
            try:
                out = liger_ce_sum(h, y, head, softcap=softcap, logit_scale=scale)
                _note_head(state, "liger")
                return out, n
            except torch.OutOfMemoryError:
                raise
            except Exception as e:  # noqa: BLE001  (a triton build problem: chunked from now on)
                _LIGER_BROKEN.append(f"{type(e).__name__}: {e}")
                _log.warning("Liger cross-entropy failed (%s); using the chunked loss from now on", _LIGER_BROKEN[0])
        elif h.is_cuda and why not in _WARNED:  # on a GPU this costs memory: say so once
            _WARNED.add(why)
            _log.warning("Liger cross-entropy cannot run (%s); using the chunked loss (%d-token chunks)", why, size)
    _note_head(state, "chunked")
    return chunked_ce_sum(h, y, head, chunk=size, softcap=softcap, logit_scale=scale), n


_WARNED: set[str] = set()


def _note_head(state, which: str) -> None:
    """Record on the MemoryState which loss head really ran (status / logs: a GPU run must show "liger")."""
    if state is not None:
        state.loss_head = which
