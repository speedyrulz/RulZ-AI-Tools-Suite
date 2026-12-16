"""Ostris MGIT's sampler: the masked decode, the model card's own (modeling_ostris_mgit.py's sample_codes and
draw_cells, Copyright Ostris, Apache-2.0) with its defaults (Halton order, cosine schedule). The same seed gives the
same codes.

Every code starts hidden. A step runs the model on the grid as it is, draws a code for every hidden place from the
model's distribution, then locks some of the draws and throws the rest away: a cosine schedule says how many (few at
first), the Halton order which. A locked code never changes. The draw temperature falls in a line from `temperature` to
`temperature_end`. Guidance is on the logits: uncond + cfg * (cond - uncond).

The text runs once per prompt (model.encode_text); every step runs the picture over its keys and values."""
from __future__ import annotations

import math

import torch

from .codes import HIDDEN, halton_rank
from .tokenizer import to_house

DRAW_CHUNK = 2048  # codes per logits chunk: it sets how the generator's draws fall, so another value is another picture


def step_temperature(start: float, end: float, step: int, steps: int) -> float:
    """The draw temperature of `step` (0 based): start on the first step, end on the last."""
    if steps < 2 or end == start:
        return max(start, 1e-5)
    return max(start + (end - start) * (step / (steps - 1)), 1e-5)


def _draw(model, states: torch.Tensor, states_uncond: torch.Tensor | None, cfg: float, temperature: float,
          generator: torch.Generator) -> torch.Tensor:
    """states (N, D) of the codes to draw (states_uncond: with the negative prompt, or None) -> (N,) codes."""
    picked = []
    for start in range(0, states.shape[0], DRAW_CHUNK):
        rows = slice(start, start + DRAW_CHUNK)
        logits = model.code_logits(states[rows])
        if states_uncond is not None:
            logits_uncond = model.code_logits(states_uncond[rows])
            logits.sub_(logits_uncond).mul_(cfg).add_(logits_uncond)
        if temperature != 1.0:
            logits.div_(temperature)
        cumulative = torch.cumsum(torch.softmax(logits, dim=-1), dim=-1)
        u = torch.rand(logits.shape[0], 1, generator=generator).to(logits.device) * cumulative[:, -1:]
        # right: a draw of exactly 0 must not land on a leading code of no probability
        index = torch.searchsorted(cumulative, u, right=True).clamp_(max=logits.shape[-1] - 1)
        picked.append(index[:, 0].to(states.device))
    return torch.cat(picked)


@torch.no_grad()
def sample(model, pos_embeds, pos_mask, neg_embeds, neg_mask, *, width, height, steps=30, cfg=3.5, seed=0,
           device="cuda", progress=None, temperature=1.0, temperature_end=0.2, **ignored) -> torch.Tensor:
    """The picture's codes [B, G, H/16, W/16], float32 (the trainer's latents; mgit.loading.decode_latents makes the
    picture), B the rows of pos_embeds (1 for a sample). width / height are cut to a multiple of 32. cfg 1 runs without
    the negative prompt, and so does neg_embeds None. Other families' options (a shift, sigmas) are ignored."""
    side, groups = model.code_side, model.code_groups
    h, w = (max(1, int(v) // (16 * side)) * side for v in (height, width))
    batch, n = pos_embeds.shape[0], h * w * groups
    generator = torch.Generator("cpu").manual_seed(int(seed))
    texts = [model.encode_text(pos_embeds.to(device), pos_mask)]
    if cfg != 1.0 and neg_embeds is not None:
        texts.append(model.encode_text(neg_embeds.to(device).expand(batch, -1, -1),
                                       None if neg_mask is None else neg_mask.expand(batch, -1)))
    # flat in ostris' order, (y * w + x) * groups + g: the generator's draws are handed out along it
    codes = torch.full((batch, n), HIDDEN, dtype=torch.long, device=device)
    locked = torch.zeros((batch, n), dtype=torch.bool, device=device)
    rank = halton_rank(h, w, groups, batch, generator).float().to(device)  # (fp32, as the model card's)
    steps = max(1, min(int(steps), n))
    for s in range(steps):
        free_count = n - int(locked[0].sum())  # the same in every row
        free = (~locked).nonzero()[:, 1].view(batch, free_count)
        grid = to_house(codes.view(batch, h, w, groups))
        states = []
        for text in texts:
            flat = model.forward_image(grid, text).permute(0, 2, 3, 1, 4).flatten(1, 3)  # (B, n, D) in that order
            states.append(flat.gather(1, free[..., None].expand(-1, -1, flat.shape[-1])).flatten(0, 1))
        picked = _draw(model, states[0], states[1] if len(states) > 1 else None, float(cfg),
                       step_temperature(temperature, temperature_end, s, steps), generator).view(batch, free_count)
        # the cosine schedule: none left after the last step; at least one code locks per step
        left = min(int(n * math.cos(math.pi / 2 * ((s + 1) / steps))), free_count - 1) if s < steps - 1 else 0
        keep = (-rank.gather(1, free)).topk(free_count - left, dim=1).indices
        new = free.gather(1, keep)
        codes.scatter_(1, new, picked.gather(1, keep))
        locked.scatter_(1, new, True)
        if progress:
            progress(s + 1, steps)
    return to_house(codes.view(batch, h, w, groups))
