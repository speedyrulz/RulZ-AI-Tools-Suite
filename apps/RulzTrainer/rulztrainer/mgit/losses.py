"""Ostris MGIT's training loss: the cross-entropy on the hidden codes, and the decoded-picture ("feature") loss.

Ported from ai-toolkit's extensions_built_in/diffusion_models/ostris_mgit/ (ostris_mgit.py's get_llm_loss and
_masked_ce, src/siglip_loss.py; Copyright Ostris, MIT), with its numbers unchanged.

    loss = mean over pictures of (the mean cross-entropy over the picture's hidden codes)
         + weight * feature_term

The feature term compares pictures: the known codes are kept, each hidden one takes the model's best guess, the frozen
tokenizer decodes that grid with a gradient, and SigLIP 2's features of it are compared (MSE) with the real picture's.
The best guess has no gradient of its own, so the one that reaches a hidden code is that of its digits' distributions
(straight through, codes.straight_through_digits). Only pictures with enough known codes take part: a decode of mostly
guesses says little.
"""
from __future__ import annotations

import math
from typing import NamedTuple

import torch
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

from .codes import check_codes, hidden_mask, straight_through_digits
from .tokenizer import from_house

LOGITS_CHUNK = 2048  # codes whose 64000 logits exist at once (0.5 GB)
SIGLIP_REPO = "google/siglip2-base-patch16-naflex"
MAX_PATCHES = 1024  # 512 x 512 px for a square picture


def code_loss_map(model, states: torch.Tensor, model_input: torch.Tensor, codes: torch.Tensor,
                  digits: bool = False) -> tuple[torch.Tensor, torch.Tensor | None]:
    """states: the model's output [B, G, h, w, D]; model_input: what it was given (mgit.codes.corrupt); codes: the real
    codes [B, G, h, w] -> (the loss map [B, G, h, w] fp32, the hidden codes' straight-through digits or None).

    The map is the cross-entropy on a hidden code times n / (the picture's hidden codes), 0 on a known one: its plain
    mean over a picture is the mean cross-entropy over the picture's hidden codes, ostris' loss. The digits, (hidden
    codes, sum(levels)), are for feature_term alone (they follow model_input's hidden codes in memory order)."""
    check_codes(codes, model.codebook_size)
    if codes.shape != model_input.shape or states.shape[:-1] != codes.shape:
        raise ValueError(f"states {tuple(states.shape)}, input {tuple(model_input.shape)} and codes "
                         f"{tuple(codes.shape)} are not of the same pictures")
    hidden = hidden_mask(model_input).to(states.device)
    h, t = states[hidden], codes.to(states.device)[hidden].long()

    def chunk(h, t):
        logits = model.code_logits(h)
        out = (F.cross_entropy(logits, t.to(logits.device), reduction="none"),)
        return out + ((straight_through_digits(logits, model.code_levels),) if digits else ())

    parts = []
    for start in range(0, t.shape[0], LOGITS_CHUNK):
        row = h[start: start + LOGITS_CHUNK], t[start: start + LOGITS_CHUNK]
        parts.append(checkpoint(chunk, *row, use_reentrant=False) if torch.is_grad_enabled() else chunk(*row))
    out = [torch.cat(p).to(states.device) for p in zip(*parts)]
    count = hidden.flatten(1).sum(1).view(-1, 1, 1, 1)
    scale = (hidden[0].numel() / count).expand(hidden.shape)[hidden]
    loss = torch.zeros(hidden.shape, device=states.device).masked_scatter(hidden, out[0] * scale)
    return loss, (out[1] if digits else None)


# ---------------------------------------------------------------- the decoded-picture loss


def _target_hw(h: int, w: int, patch: int, max_patches: int, eps: float = 1e-5) -> tuple[int, int]:
    """NaFlex's size: the largest scale of (h, w), snapped up to the patch, within max_patches."""

    def snap(x, s):
        return max(patch, int(math.ceil((x * s) / patch) * patch))

    lo, hi = eps / 10, 1.0
    while hi - lo >= eps:
        mid = (lo + hi) / 2
        th, tw = snap(h, mid), snap(w, mid)
        if (th // patch) * (tw // patch) <= max_patches:
            lo = mid
        else:
            hi = mid
    return snap(h, lo), snap(w, lo)


class FeatureLoss:
    """SigLIP 2 NaFlex base as a picture comparison: one bilinear resize down to at most MAX_PATCHES patches, the
    penultimate layer's patch features, MSE. Not an nn.Module: the encoder is never trained, saved or quantized.
    encoder: a Siglip2VisionModel to use (tests); None reads SIGLIP_REPO, downloaded once."""

    def __init__(self, device, dtype=torch.bfloat16, encoder=None):
        if encoder is None:
            from transformers import Siglip2VisionModel

            from ..downloads import ensure_hf_snapshot

            path = ensure_hf_snapshot(SIGLIP_REPO, "SigLIP 2 (the decoded-picture loss)",
                                      allow_patterns=["config.json", "*.safetensors"])
            encoder = Siglip2VisionModel.from_pretrained(path, ignore_mismatched_sizes=True)
        self.encoder = encoder.to(device, dtype=dtype).eval().requires_grad_(False)
        self.patch = int(self.encoder.config.patch_size)

    def features(self, images: torch.Tensor) -> torch.Tensor:
        """(B, 3, H, W) in [-1, 1], which is SigLIP's own normalization (mean 0.5, std 0.5) -> the penultimate layer's
        patch features (B, patches, dim) in the encoder's dtype, with a gradient to `images` unless grad is off."""
        param = next(self.encoder.parameters())
        images = images.to(param.device, param.dtype).clamp(-1.0, 1.0)
        h, w = _target_hw(images.shape[2], images.shape[3], self.patch, MAX_PATCHES)
        images = F.interpolate(images, size=(h, w), mode="bilinear", align_corners=False)
        # a patch is flattened (row, col, channel), as SigLIP's processor does it (F.unfold's order is another)
        patches = images.unfold(2, self.patch, self.patch).unfold(3, self.patch, self.patch)
        patches = patches.permute(0, 2, 3, 4, 5, 1).flatten(3).flatten(1, 2)
        batch, count = patches.shape[:2]
        out = self.encoder(
            pixel_values=patches,
            pixel_attention_mask=torch.ones(batch, count, dtype=torch.long, device=patches.device),
            spatial_shapes=torch.tensor([[h // self.patch, w // self.patch]], dtype=torch.int32,
                                        device=patches.device).repeat(batch, 1),
            output_hidden_states=True)
        return out["hidden_states"][-2]

    def __call__(self, images: torch.Tensor, want: torch.Tensor) -> torch.Tensor:
        """The MSE of `images`' features against the cached features `want` (B, patches, dim) of the real pictures."""
        got = self.features(images).float()
        if got.shape != want.shape:
            raise ValueError(f"the cached picture features {tuple(want.shape)} do not fit the decoded pictures' "
                             f"{tuple(got.shape)}: they were made at another size")
        return F.mse_loss(got, want.to(got.device).float())


class FeatureTerm(NamedTuple):
    term: torch.Tensor  # mse * share, with the gradient: the loss adds weight * term
    mse: torch.Tensor  # detached: the mean over the pictures that took part (for the log)
    share: float  # the share of the batch's pictures that took part


def feature_rows(model_input: torch.Tensor, cutoff: float) -> torch.Tensor:
    """[B] bool: the pictures with at least `cutoff` of their codes known, which take part in the feature term."""
    return (1.0 - hidden_mask(model_input).flatten(1).float().mean(1)) >= cutoff


def feature_term(vae, feature_loss: FeatureLoss, model_input: torch.Tensor, codes: torch.Tensor, digits: torch.Tensor,
                 features: torch.Tensor, cutoff: float = 0.2) -> FeatureTerm | None:
    """The decoded-picture loss of a batch, None when no picture has enough known codes. vae: the LatentDI; digits: from
    code_loss_map(..., digits=True) of the same batch; features: the real pictures' cached features [B, patches, dim]
    (FeatureLoss.features). Ask feature_rows first to know whether the digits are needed."""
    rows = feature_rows(model_input, cutoff).to(vae.device)
    if not bool(rows.any()):
        return None
    codes = codes.to(vae.device)
    b, groups, h, w = codes.shape
    # known codes: their digits; hidden codes: the model's best guess, with a gradient to its digit distributions
    grid = vae.digit_weights(from_house(codes)).view(b, h, w, groups, -1).permute(0, 3, 1, 2, 4).contiguous()
    grid[hidden_mask(model_input).to(vae.device)] = digits.to(vae.device, grid.dtype)
    weights = grid.permute(0, 2, 3, 1, 4).reshape(b, h * w, -1)
    mse = feature_loss(vae.decode_weights(weights[rows], h, w), features[rows.to(features.device)])
    share = rows.float().mean().item()
    return FeatureTerm(mse * share, mse.detach(), share)
