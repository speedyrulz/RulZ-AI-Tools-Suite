"""Which picture codes are hidden: the mask side of Ostris MGIT's training and sampling.

Ported from ai-toolkit's extensions_built_in/diffusion_models/ostris_mgit/src/codes.py (Copyright Ostris, MIT), which
trains the model, with its numbers unchanged.

MGIT has no noise. A picture is a grid of codes, [B, G, h, w] here (G codes per 16 px position, the trainer's
"latents", see mgit.tokenizer.to_house), and a training step hides a share of them. Which ones is a Halton sequence over
(row, column, slot) under a random shift per picture, the order the sampler locks codes in, so the known codes are
spread evenly over the picture. In the trainer's terms:

    noise  = draw_order(...)   the place of every code in that order, a permutation of 0..n-1 per picture
    sigma  = the share of the codes that is hidden (1: all of them, the sampler's first step)
    input  = corrupt(...)      the codes, with -1 where a code is hidden

Everything is float32: whole numbers up to 2**24 are exact in it. bf16 is not (it has 8 bits: 63999 becomes 64000), so
check_codes refuses it.
"""
from __future__ import annotations

from typing import Sequence

import torch

HIDDEN = -1  # the value of a hidden code in the model's input

_POINTS: dict[str, torch.Tensor] = {}  # per device, grown as needed: a shorter sequence is the start of a longer one


def check_codes(codes: torch.Tensor, codebook_size: int, lowest: int = 0, what: str = "codes") -> None:
    """ValueError unless `codes` is float32 (or int64) and holds whole numbers from `lowest` to codebook_size - 1. A
    code is an index, so a value that was noised, scaled or rounded by bf16 is another code altogether: training on it
    would run without an error and teach nonsense."""
    if codes.dtype not in (torch.float32, torch.int64):
        raise ValueError(f"MGIT {what} must be float32 (or int64), not {codes.dtype}: a lower precision rounds a code "
                         "to another code")
    ok = (codes >= lowest) & (codes < codebook_size)
    if codes.dtype == torch.float32:
        ok = ok & (codes == codes.round())
    if not bool(ok.all()):
        bad = codes[~ok]
        raise ValueError(f"MGIT {what} must be whole numbers from {lowest} to {codebook_size - 1}: {bad.numel()} of "
                         f"{codes.numel()} are not (e.g. {bad[0].item():g}). Nothing may mix noise into picture codes")


def _radical_inverse(index: torch.Tensor, base: int) -> torch.Tensor:
    index = index.clone()
    out = torch.zeros(index.shape, dtype=torch.float64, device=index.device)
    scale = 1.0
    while bool((index > 0).any()):
        scale /= base
        out += scale * (index % base).double()
        index //= base
    return out


def _halton_points(count: int, device) -> torch.Tensor:
    have = _POINTS.get(str(device))
    if have is None or have.shape[1] < count:
        index = torch.arange(1, count + 1, device=device)
        have = _POINTS[str(device)] = torch.stack([_radical_inverse(index, base) for base in (2, 3, 5)])
    return have[:, :count]  # (3, count)


def halton_rank(h: int, w: int, groups: int, batch: int, generator: torch.Generator | None = None) -> torch.Tensor:
    """(B, n) float64 rank per code in ostris' flat order, (y * w + x) * groups + g: when a Halton sequence in (row,
    column, slot) first lands on it, under a random shift per row (Cranley-Patterson), so the seed changes the order but
    not its spread. Lower locks first. On the CPU, with the generator's draws: the same as the model card's sampler."""
    n = h * w * groups
    count = 8 * n
    points = _halton_points(count, torch.device("cpu"))
    sizes = torch.tensor([h, w, groups], dtype=torch.float64)[:, None]
    ranks = []
    for _ in range(batch):
        shifted = (points + torch.rand(3, 1, dtype=torch.float64, generator=generator)) % 1
        y, x, g = (shifted * sizes).long().unbind(0)
        cell = (y * w + x) * groups + g
        # a code the sequence never reached goes last, in random order
        first = count + torch.rand(n, dtype=torch.float64, generator=generator)
        first.scatter_reduce_(0, cell, torch.arange(count, dtype=torch.float64), reduce="amin")
        ranks.append(first)
    return torch.stack(ranks)


def draw_order(shape: Sequence[int], generator: torch.Generator | None = None) -> torch.Tensor:
    """The "noise" of a batch of codes of `shape` [B, G, h, w]: the place of each code in its picture's lock order, a
    permutation of 0..n-1 per row (n = G * h * w), float32 on the CPU, drawn with the (CPU) generator."""
    batch, groups, h, w = (int(v) for v in shape)
    place = halton_rank(h, w, groups, batch, generator).argsort(1).argsort(1)
    return place.view(batch, h, w, groups).permute(0, 3, 1, 2).to(torch.float32).contiguous()


def corrupt(codes: torch.Tensor, order: torch.Tensor, sigma: torch.Tensor) -> torch.Tensor:
    """The model input: `codes` with HIDDEN (-1) on the share `sigma` (a number, [B] or [B, 1, 1, 1]) that comes last in
    `order`; the codes the sampler would lock first stay known. At least one code is hidden per picture."""
    if order.shape != codes.shape:
        raise ValueError(f"the order {tuple(order.shape)} is not for codes of {tuple(codes.shape)}")
    n = codes[0].numel()
    share = torch.as_tensor(sigma, device=codes.device).to(torch.float32).reshape(-1, 1, 1, 1)
    hide = (share * n).round().clamp(1, n)
    return codes.masked_fill(order.to(codes.device) >= n - hide, HIDDEN)


def hidden_mask(model_input: torch.Tensor) -> torch.Tensor:
    """bool, the shape of the model input: True where the code is hidden."""
    return model_input < 0


def straight_through_digits(logits: torch.Tensor, levels: Sequence[int]) -> torch.Tensor:
    """logits (n, codebook) -> (n, sum(levels)): per digit a weight for each of its counts, the digits side by side in
    order. In value the one-hot digits of the best code; its gradient is the gradient of each digit's distribution under
    softmax(logits)."""
    levels = [int(v) for v in levels]
    probs = torch.softmax(logits, dim=-1).view(-1, *reversed(levels))  # the first digit is the last dim
    dims = range(1, len(levels) + 1)
    soft = torch.cat([probs.sum(dim=[dim for dim in dims if dim != len(levels) - digit])
                      for digit in range(len(levels))], dim=-1)
    best = logits.argmax(-1)
    picks, place, start = [], 1, 0
    for count in levels:
        picks.append(best // place % count + start)
        place *= count
        start += count
    hard = torch.zeros_like(soft).scatter_(1, torch.stack(picks, 1), 1.0)
    return hard + (soft - soft.detach())
