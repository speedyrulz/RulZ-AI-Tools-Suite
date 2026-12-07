"""Background kept (`background_kept`: all | half | quarter), after Fizgig's background thinning (families/thinning.py).

Each training step on a picture with a person mask sends only some of its image tokens through the DiT: every subject
cell (the region map's person cells and dilated face box, `~RegionMap.prior`), a ring RING cells wide around them, and
a fresh random share of the rest of the background. The model families in capabilities.BACKGROUND_KEPT gather the kept
tokens in their forward (`token_keep`, as krea2/model.py does), each kept token keeping its own position. The loss is
the region-weighted loss over the kept cells only, with the weights renormalised to mean 1 over those cells (Fizgig's
`weighted_loss`), so keeping every token is exactly the ordinary region-weighted loss. A side effect worth knowing: the
background holds less of the weight sum on a thinned step, so the subject's share of the loss goes up
(`kept_weight_share` is logged so a likeness change can be told apart from that reweighting).

The region map's 16 px cell is one token in most of these families (Krea 2's patchified latents are
[B, 64, H/16, W/16]), so the subject grid is the token grid as it is: no pooling. MiniMax-H3-Image and P-H3-Image
patchify 2x2 cells into one token (the patch factor in capabilities.BACKGROUND_KEPT): the picker then works on the
token grid (token_subject: a token is subject if any of its cells is; the ring, ROUND and SMALL count tokens), and the
loss reads the kept tokens' cells (token_cells), in the order the model returns them. The kept count is rounded so the
image tokens and the other rows of the model's sequence (Arch.thin_text_len: the text, where the model runs it with
the image) make a multiple of ROUND (ROUND_SMALL for a picture under SMALL tokens), so torch.compile sees few shapes.

Only the families in capabilities.BACKGROUND_KEPT, batch 1, Off by default (config.py validate_background_kept).
Samples, probes, region sweeps, EVA's start pass and the checkpoint calibration always run every token."""
from __future__ import annotations

import torch
import torch.nn.functional as F

RING, ROUND, ROUND_SMALL, SMALL = 2, 64, 16, 512
SHARES = {"all": None, "half": 0.5, "quarter": 0.25}
WORDS = {"half": "half of the background", "quarter": "a quarter of the background"}
SEED_OFFSET = 0x7B1A  # the picker's own generator: seed + SEED_OFFSET + step * 64 + batch (the run's `gen` untouched)


def share(value) -> float | None:
    """background_kept as the share of the background kept (0.5, 0.25), or None for all (the ordinary path)."""
    return SHARES.get(str(value or "all"), None)


def draw_seed(seed: int, step: int, batch: int) -> int:
    """The picker's seed for a step's batch: the same draw on a resume or an out-of-memory retry."""
    return (int(seed) + SEED_OFFSET + int(step) * 64 + int(batch)) % (2 ** 63)


def pick(subject: torch.Tensor, text_len: int, frac: float, generator: torch.Generator, ring: int = RING):
    """subject: the picture's subject cells, a bool [h, w] (or [1, h, w]) grid on the token grid. Returns the sorted
    kept image-token indices (row-major over (h, w), a CPU LongTensor), or None when nothing would be left out.

    Every subject cell and every cell within `ring` of one is kept, plus round(frac * rest) random other cells; the
    count is then rounded up so image + text tokens make a multiple of ROUND (ROUND_SMALL under SMALL image tokens)."""
    s = subject.reshape(subject.shape[-2], subject.shape[-1]).to("cpu", torch.bool)
    h, w = s.shape
    n = h * w
    if not bool(s.any()):  # no subject: nothing to thin around (the caller trains such a picture whole)
        return None
    round_to = ROUND if n >= SMALL else ROUND_SMALL
    core = F.max_pool2d(s[None, None].float(), 2 * ring + 1, stride=1, padding=ring)[0, 0] > 0
    core = core.flatten()
    core_idx = core.nonzero().flatten()
    bg_idx = (~core).nonzero().flatten()
    n_core, n_bg = core_idx.numel(), bg_idx.numel()
    want = n_core + int(round(float(frac) * n_bg))
    total = -(-(want + int(text_len)) // round_to) * round_to
    n_keep = max(n_core, min(n, total - int(text_len)))
    if n_keep >= n:
        return None
    perm = torch.randperm(n_bg, generator=generator)[: n_keep - n_core]
    return torch.cat((core_idx, bg_idx[perm])).sort().values


def token_subject(subject_cells: torch.Tensor, patch: int) -> torch.Tensor:
    """The subject [h, w] on the model's token grid: as it is for patch 1 (the same tensor), else [h/p, w/p] where a
    token is subject if any of its p x p cells is (never thinner than the cell grid). h and w must divide by p."""
    if int(patch) == 1:
        return subject_cells
    p = int(patch)
    s = subject_cells.reshape(subject_cells.shape[-2], subject_cells.shape[-1])
    if s.shape[0] % p or s.shape[1] % p:
        raise ValueError(f"a {s.shape[0]} x {s.shape[1]} cell grid does not divide into {p} x {p} tokens")
    return F.max_pool2d(s[None, None].float(), p, stride=p)[0, 0] > 0


def token_cells(token_keep: torch.Tensor, w_tokens: int, patch: int) -> torch.Tensor:
    """The cell indices (row-major over the cell grid) of the kept tokens, in the order the model returns them:
    token-major, then dy, then dx. Patch 1: `token_keep` itself (the same tensor)."""
    if int(patch) == 1:
        return token_keep
    p, wt = int(patch), int(w_tokens)
    t = token_keep.long().reshape(-1)
    d = torch.arange(p, device=t.device)
    rows = (p * (t // wt))[:, None, None] + d[None, :, None]  # [K, p, 1]
    cols = (p * (t % wt))[:, None, None] + d[None, None, :]  # [K, 1, p]
    return (rows * (p * wt) + cols).reshape(-1)


def take(x: torch.Tensor, keep: torch.Tensor) -> torch.Tensor:
    """The kept cells of a [B, C, h, w] tensor as a [B, C, 1, K] one (every dim=(1, 2, 3) reduction stays valid)."""
    return x.flatten(2)[:, :, keep.to(x.device)].unsqueeze(2)


def kept_weight(weight: torch.Tensor, keep: torch.Tensor) -> torch.Tensor:
    """The region weights [B, 1, h, w] at the kept cells, renormalised to mean 1 over them per picture ([B, 1, 1, K]):
    Fizgig's weighted_loss. With every cell kept it is the map as it is (already mean 1)."""
    wk = take(weight, keep)
    return wk / wk.mean(dim=(1, 2, 3), keepdim=True).clamp_min(1e-8)


def kept_weight_share(weight: torch.Tensor, keep: torch.Tensor) -> float:
    """The kept cells' share of the picture's full region-weight sum (1.0 with every cell kept): how much of the
    weight the thinned loss sees before it is renormalised."""
    w = weight.flatten(1).float()
    total = float(w.sum())
    return float(w[:, keep.to(w.device)].sum()) / total if total > 0 else 1.0


class Stats:
    """The run's running numbers for the log line on thinned steps 1, 10 and every 100th (Fizgig's log_step)."""

    def __init__(self, value: str):
        self.value = value
        self.steps = self.kept = self.tokens = 0
        self.subject = self.weight = 0.0
        self.whole = 0  # batches trained whole: no person mask

    def add(self, kept: int, total: int, subject: float, weight: float) -> None:
        self.steps += 1
        self.kept += int(kept)
        self.tokens += int(total)
        self.subject += float(subject)
        self.weight += float(weight)

    def due(self) -> bool:
        return self.steps in (1, 10) or (self.steps > 0 and self.steps % 100 == 0)

    def line(self, kept: int, total: int, text_len: int, weight: float) -> str:
        s = max(1, self.steps)
        return (f"Background kept {self.value}: this step {kept}/{total} image tokens (+{text_len} text), "
                f"kept weight share {weight:.2f}; mean over {self.steps} thinned batches "
                f"{self.kept / s:.0f}/{self.tokens / s:.0f}, subject share {self.subject / s:.2f}, kept weight share "
                f"{self.weight / s:.2f}; {self.whole} batches trained whole (no person mask)")
