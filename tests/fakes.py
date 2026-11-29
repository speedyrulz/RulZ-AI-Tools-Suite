"""Tiny fake stages for the CPU tests: one flow stage and one token stage (optional codebook axis)."""
from __future__ import annotations

import sys
from pathlib import Path

APP_DIR = str(Path(__file__).resolve().parent.parent)
if APP_DIR not in sys.path:  # until a conftest sets the path
    sys.path.insert(0, APP_DIR)

import numpy as np  # noqa: E402
import torch  # noqa: E402
from torch import nn  # noqa: E402

from rulzmusic.core.stage import CacheField, Stage  # noqa: E402
from rulzmusic.core.window import Window  # noqa: E402


def _pad(rows: list[torch.Tensor], value: float = 0) -> tuple[torch.Tensor, torch.Tensor]:
    length = max(r.shape[0] for r in rows)
    out = torch.full((len(rows), length, *rows[0].shape[1:]), value, dtype=rows[0].dtype)
    mask = torch.zeros(len(rows), length, dtype=torch.bool)
    for i, r in enumerate(rows):
        out[i, : r.shape[0]] = r
        mask[i, : r.shape[0]] = True
    return out, mask


class FakeFlowStage(Stage):
    """Latents [T, C] that depend on a conditioning vector; the net sees x_t, t and the condition."""

    objective = "flow"
    frame_rate = 8.0
    crop_multiple = 4
    max_seconds = 2.0  # 16 frames

    def __init__(self, channels: int = 4, cond_dim: int = 3, seed: int = 0) -> None:
        self.channels, self.cond_dim, self.seed = channels, cond_dim, seed
        self.examples_seen: list[bool] = []  # drop_cond of every example, for the null-conditioning test

    def make_items(self, n: int = 6) -> list[dict]:
        g = torch.Generator().manual_seed(123)
        mix = torch.randn(self.cond_dim, self.channels, generator=g)
        items = []
        for i in range(n):
            cond = torch.randn(self.cond_dim, generator=g)
            length = 12 + 6 * (i % 4)  # some shorter than 16 frames, some longer
            items.append({"latents": (cond @ mix).expand(length, -1).clone(), "cond": cond, "song_length": length})
        return items

    def cache_fields(self) -> list[CacheField]:
        return [CacheField("latents", True, "fake-codec-1"), CacheField("cond", False, "fake-text-1")]

    def build_cache(self, item):
        return item

    def load_trainable(self, cfg) -> dict[str, nn.Module]:
        torch.manual_seed(self.seed)
        net = nn.Sequential(nn.Linear(self.channels + 1 + self.cond_dim, 64), nn.Tanh(), nn.Linear(64, self.channels))
        return {"net": net}

    def make_example(self, cached, window: Window, rng: np.random.Generator, drop_cond: bool):
        self.examples_seen.append(drop_cond)
        cond = torch.zeros(self.cond_dim) if drop_cond else cached["cond"]
        return {"latents": cached["latents"][window.start:window.end], "cond": cond}

    def collate(self, examples):
        latents, mask = _pad([e["latents"] for e in examples], value=7.0)  # junk in the padding
        return {"latents": latents, "frame_mask": mask, "cond": torch.stack([e["cond"] for e in examples])}

    def predict(self, nets, batch, x_t, t):
        b, n, _ = x_t.shape
        extra = torch.cat([t.view(b, 1, 1).expand(b, n, 1), batch["cond"].unsqueeze(1).expand(b, n, -1)], dim=-1)
        return nets["net"](torch.cat([x_t, extra], dim=-1))


class FakeTokenStage(Stage):
    """Next-token model over a deterministic sequence; `codebooks` > 0 adds a [T, K] codebook axis."""

    objective = "tokens"
    frame_rate = 4.0
    max_seconds = 8.0  # 32 tokens

    def __init__(self, vocab: int = 11, codebooks: int = 0, seed: int = 0) -> None:
        self.vocab, self.codebooks, self.seed = vocab, codebooks, seed

    def make_items(self, n: int = 6) -> list[dict]:
        items = []
        for i in range(n):
            length = 20 + 8 * (i % 3)
            base = (torch.arange(length) * 3 + i) % self.vocab
            toks = torch.stack([(base + k) % self.vocab for k in range(self.codebooks)], -1) if self.codebooks else base
            items.append({"tokens": toks, "song_length": length})
        return items

    def cache_fields(self) -> list[CacheField]:
        return [CacheField("tokens", True, "fake-codec-1")]

    def build_cache(self, item):
        return item

    def load_trainable(self, cfg) -> dict[str, nn.Module]:
        torch.manual_seed(self.seed)
        out = self.vocab * max(1, self.codebooks)
        return {"lm": nn.ModuleDict({"emb": nn.Embedding(self.vocab, 16), "head": nn.Linear(16, out)})}

    def make_example(self, cached, window, rng, drop_cond):
        return {"tokens": cached["tokens"][window.start:window.end]}

    def collate(self, examples):
        tokens, mask = _pad([e["tokens"] for e in examples])
        return {"tokens": tokens, "frame_mask": mask}

    def logits_and_targets(self, nets, batch):
        lm, tokens = nets["lm"], batch["tokens"]
        hidden = lm["emb"](tokens[:, :-1])
        if self.codebooks:
            hidden = hidden.sum(2)
        logits = lm["head"](hidden)
        if self.codebooks:
            logits = logits.view(*logits.shape[:2], self.codebooks, self.vocab)
        mask = batch["frame_mask"][:, 1:] & batch["frame_mask"][:, :-1]
        return logits, tokens[:, 1:], mask
