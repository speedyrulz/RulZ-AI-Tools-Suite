"""How the region sweeps and the training maps read Ostris MGIT (rulztrainer.readings has the other families').

MGIT has no noise. A picture is a grid of codes, a reading hides a share of them (mgit.codes) and the model guesses
them. So here "noise" is the order the codes are hidden in (mgit.codes.draw_order, from the same per-picture, per-level
generators as every family's), "sigma" is the share that is hidden, and the model's input is the codes in float32 with
-1 on the hidden ones (bf16 would round a code to another code).

The model answers with one state per code, [B, G, h, w, D]; the logits of one code are 64000 floats, so they are made
a few thousand codes at a time (model.code_logits), only for the hidden codes, without a gradient.

    region reading   exp(the mean cross-entropy over the region's hidden codes) / codebook_size: the part of the code
                     list the model still hesitates between (1: no idea). The cross-entropy itself moves only 1 to 2%
                     in a whole run, so a share of it says nothing; this one moves with what the model learns. A
                     position counts in a region by the region's part of it (the parts map is soft), a known code not
                     at all. "Learned" (1 - reading / first reading) then reads 1 - exp(-improvement).
    "loss" map       the same for each image token (2 x 2 positions): its hidden codes only; a token without one
                     takes the picture's own value, so the viewers never see a hole.
    "effect" map     the total variation distance 0.5 * sum |p - q| between two guesses (0: the same guess, 1: an
                     entirely different one), the mean over the token's hidden codes; empty tokens take the
                     picture's mean.

The numbers compare between MGIT runs only, not with another model's.
"""
from __future__ import annotations

import torch
import torch.nn.functional as F

from ..readings import Reader
from ..regionwatch import CHANNELS, COLUMNS
from .codes import check_codes, corrupt, draw_order, hidden_mask
from .losses import LOGITS_CHUNK

MIN_HIDDEN = 16.0  # hidden codes a region's reading needs: over two or three guesses exp(their mean) jumps by a
#                    factor, and one such picture would carry the mean over all of them
EFFECT_CHUNK = LOGITS_CHUNK // 8  # two guesses' logits and their softmaxes exist at once for an effect


def hidden_ce(model, states: torch.Tensor, model_input: torch.Tensor, codes: torch.Tensor,
              chunk: int = LOGITS_CHUNK) -> tuple[torch.Tensor, torch.Tensor]:
    """(the cross-entropy summed over each position's hidden codes [B, h, w] fp32, the number of hidden codes there
    [B, h, w]). Known codes count for nothing and nothing is scaled: the plain cross-entropy of the model's guesses."""
    hidden = hidden_mask(model_input).to(states.device)
    rows, target = states[hidden], codes.to(states.device)[hidden].long()
    parts = []
    for start in range(0, target.shape[0], chunk):
        logits = model.code_logits(rows[start:start + chunk])
        parts.append(F.cross_entropy(logits, target[start:start + chunk].to(logits.device),
                                     reduction="none").to(states.device))
    ce = torch.cat(parts) if parts else target.new_zeros(0, dtype=torch.float32)
    full = torch.zeros(hidden.shape, device=states.device).masked_scatter(hidden, ce)
    return full.sum(1), hidden.sum(1).float()


def hidden_distance(model, states: torch.Tensor, other: torch.Tensor, model_input: torch.Tensor,
                    chunk: int = EFFECT_CHUNK) -> tuple[torch.Tensor, torch.Tensor]:
    """(the total variation distance between two guesses, summed over each position's hidden codes [B, h, w], the number
    of hidden codes there [B, h, w])."""
    hidden = hidden_mask(model_input).to(states.device)
    a, b = states[hidden], other.to(states.device)[hidden]
    parts = []
    for start in range(0, a.shape[0], chunk):
        p = model.code_logits(a[start:start + chunk]).softmax(-1)
        q = model.code_logits(b[start:start + chunk]).softmax(-1)
        parts.append((0.5 * (p - q).abs().sum(-1)).to(states.device))
    tv = torch.cat(parts) if parts else a.new_zeros(0, dtype=torch.float32)
    full = torch.zeros(hidden.shape, device=states.device).masked_scatter(hidden, tv)
    return full.sum(1), hidden.sum(1).float()


def region_perplexities(total: torch.Tensor, count: torch.Tensor, parts: list, codebook: int):
    """([reading per COLUMNS region] per picture, [cells] per picture), None for a picture without a parts map of this
    grid. total / count: [B, h, w], the cross-entropy summed over each position's hidden codes and how many there are.
    A region with fewer than MIN_HIDDEN hidden codes reads 0.0: no reading at this level (RegionSweep._record skips it, in
    every sweep alike, since the hidden codes of a picture are fixed)."""
    out_r, out_c = [None] * len(parts), [None] * len(parts)
    idx = [i for i, p in enumerate(parts) if p is not None and tuple(p.shape[-2:]) == tuple(total.shape[-2:])]
    if not idx:
        return out_r, out_c
    f = torch.stack([parts[i][:6] for i in idx]).to(total.device, torch.float32) / 255.0  # [n, 6, h, w]
    groups = torch.stack([f[:, list(CHANNELS[c])].sum(dim=1) for c in COLUMNS], dim=1)  # [n, regions, h, w]
    area = groups.sum(dim=(2, 3))
    num = (total[idx][:, None].double() * groups.double()).sum(dim=(2, 3))
    den = (count[idx][:, None].double() * groups.double()).sum(dim=(2, 3))
    mean = num / den.clamp_min(1e-6)
    reading = torch.where(den >= max(MIN_HIDDEN, 1e-6), mean.exp() / codebook, torch.zeros_like(mean))
    reading, area = reading.cpu().tolist(), area.cpu().tolist()
    for j, i in enumerate(idx):
        out_r[i], out_c[i] = reading[j], area[j]
    return out_r, out_c


def token_values(total: torch.Tensor, count: torch.Tensor, side: int, how) -> torch.Tensor:
    """[h / side, w / side] from the first picture's per-position sums: per token how(sum, number of hidden codes) over
    the token's positions, and for a token without a hidden code the same of the whole picture."""
    h, w = total.shape[-2:]
    cells = lambda x: x[0].reshape(h // side, side, w // side, side).sum(dim=(1, 3)).double()  # noqa: E731
    t, n = cells(total), cells(count)
    whole = how(t.sum(), n.sum().clamp_min(1.0))
    value = how(t, n.clamp_min(1.0))
    return torch.where(n > 0, value, whole.expand_as(value)).float()


class CodeReader(Reader):
    """The reader of a model that hides picture codes (see the module's docstring)."""

    name = "codes"
    level_noun = "hidden share"
    sigma_labels = {"0.25": "25% of the codes hidden (detail)", "0.5": "50% of the codes hidden",
                    "0.75": "75% of the codes hidden (layout)"}

    def draw(self, shape, generator):
        return draw_order(shape, generator)

    def corrupt(self, latents, noise, sigma):
        return corrupt(latents, noise, sigma), None

    def read_out(self, out):
        return out  # the states stay as the model made them: logits are made from the hidden ones alone

    def region_readings(self, model, out, given, held, latents, parts: list):
        check_codes(latents, model.codebook_size)  # (whole numbers in float32: a code is an index)
        total, count = hidden_ce(model, out, given, latents)
        return region_perplexities(total, count, parts, model.codebook_size)

    def loss_map(self, model, out, given, held, latents):
        check_codes(latents, model.codebook_size)
        total, count = hidden_ce(model, out[:1], given[:1], latents[:1])
        k = model.codebook_size
        return token_values(total, count, model.code_side, lambda s, n: (s / n).exp() / k)

    def effect_map(self, model, out, other, given, latents):
        total, count = hidden_distance(model, out[:1], other[:1], given[:1])
        return token_values(total, count, model.code_side, lambda s, n: s / n)
