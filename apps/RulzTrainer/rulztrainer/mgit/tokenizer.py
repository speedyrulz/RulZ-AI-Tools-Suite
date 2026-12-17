"""The image tokenizer inside an Ostris MGIT checkpoint (tokenizer_di.*, ostris_tokenizer_di16_v1): pictures <-> codes.

Ported from ai-toolkit's extensions_built_in/diffusion_models/ostris_mgit/src/latent_di.py (Copyright Ostris, MIT); the
taesd autoencoder it carries (tae.*) follows madebyollin/taesd (MIT). Frozen, fp32, every size read from tensor shapes.

    picture [B, 3, H, W] in [-1, 1] -> tae.encoder -> latent -> fold patch x patch -> TokenEncoder -> FSQ
        -> indices (B, h, w, groups), `groups` codes per 16 px position
    indices -> level embedding -> TokenDecoder -> unfold -> latent -> tae.decoder -> picture

Ostris' code keeps the codes as (y, x, slot); the trainer's latents are [B, slot, y, x]. to_house / from_house are the
only place that turns one into the other.

decode_weights is the decode with a gradient (the decoded-picture loss). It keeps every activation of a full-size
decoder, several GB at 1024 px, so it checkpoints its stages while a gradient is taken (`gradient_checkpointing`): the
same numbers, one more run of this small network.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import torch
import torch.nn.functional as F
from torch import nn
from torch.utils.checkpoint import checkpoint

HEAD_DIM = 64
ROPE_THETA = 10000.0
NORM_EPS = 1e-6
TAE_DOWN = 8
FSQ_EPS = 1e-3


def to_house(indices: torch.Tensor) -> torch.Tensor:
    """Ostris' (B, h, w, groups) codes -> the trainer's [B, groups, h, w], float32."""
    return indices.permute(0, 3, 1, 2).to(torch.float32).contiguous()


def from_house(codes: torch.Tensor) -> torch.Tensor:
    """The trainer's [B, groups, h, w] -> ostris' (B, h, w, groups), int64 (a hidden code stays -1)."""
    return codes.permute(0, 2, 3, 1).to(torch.int64).contiguous()


@dataclass
class LatentDIConfig:
    latent_channels: int
    patch: int
    levels: tuple[int, ...]  # of one code
    groups: int  # codes per code position
    enc_width: int
    enc_depth: int
    dec_width: int
    dec_depth: int
    mlp_ratio: int
    midblock_gn: bool = False

    @property
    def token_dim(self) -> int:
        return self.latent_channels * self.patch ** 2

    @property
    def spatial_compression(self) -> int:
        return TAE_DOWN * self.patch

    @property
    def codebook_size(self) -> int:
        return math.prod(self.levels)


def _depth(shapes: dict, prefix: str) -> int:
    return len({k[len(prefix):].split(".")[0] for k in shapes if k.startswith(prefix)})


def config_from_shapes(shapes: dict[str, tuple], levels: torch.Tensor, basis: torch.Tensor) -> LatentDIConfig:
    """shapes: tokenizer key (without tokenizer_di.) -> tensor shape; levels / basis: the values of quantizer._levels
    and quantizer._basis (no shape gives those)."""
    enc_width, token_dim = shapes["encoder.proj_in.weight"]
    dec_width = shapes["decoder.proj_out.weight"][1]
    latent_channels = shapes["tae.decoder.1.weight"][1]
    all_levels = [int(v) for v in levels.tolist()]
    groups = int((basis == 1).sum())  # the basis restarts at 1 on every group
    return LatentDIConfig(
        latent_channels=latent_channels, patch=math.isqrt(token_dim // latent_channels),
        levels=tuple(all_levels[: len(all_levels) // groups]), groups=groups, enc_width=enc_width,
        enc_depth=_depth(shapes, "encoder.blocks."), dec_width=dec_width, dec_depth=_depth(shapes, "decoder.blocks."),
        mlp_ratio=shapes["decoder.blocks.0.fc1.weight"][0] // dec_width,
        midblock_gn=any(k.startswith("tae.") and ".pool." in k for k in shapes))


# ---------------------------------------------------------------- the taesd autoencoder (madebyollin/taesd layout)


def _conv(n_in: int, n_out: int, **kwargs) -> nn.Conv2d:
    return nn.Conv2d(n_in, n_out, 3, padding=1, **kwargs)


class _Clamp(nn.Module):
    def forward(self, x):
        return torch.tanh(x / 3) * 3


class _TAEBlock(nn.Module):
    def __init__(self, n_in: int, n_out: int, use_midblock_gn: bool = False):
        super().__init__()
        self.conv = nn.Sequential(_conv(n_in, n_out), nn.ReLU(), _conv(n_out, n_out), nn.ReLU(), _conv(n_out, n_out))
        self.skip = nn.Conv2d(n_in, n_out, 1, bias=False) if n_in != n_out else nn.Identity()
        self.fuse = nn.ReLU()
        self.pool = None
        if use_midblock_gn:
            n_gn = n_in * 4
            self.pool = nn.Sequential(nn.Conv2d(n_in, n_gn, 1, bias=False), nn.GroupNorm(4, n_gn),
                                      nn.ReLU(inplace=True), nn.Conv2d(n_gn, n_in, 1, bias=False))

    def forward(self, x):
        if self.pool is not None:
            x = x + self.pool(x)
        return self.fuse(self.conv(x) + self.skip(x))


def _tae_encoder(latent_channels: int, gn: bool) -> nn.Sequential:
    B = _TAEBlock
    return nn.Sequential(
        _conv(3, 64), B(64, 64),
        _conv(64, 64, stride=2, bias=False), B(64, 64), B(64, 64), B(64, 64),
        _conv(64, 64, stride=2, bias=False), B(64, 64), B(64, 64), B(64, 64),
        _conv(64, 64, stride=2, bias=False), B(64, 64, gn), B(64, 64, gn), B(64, 64, gn),
        _conv(64, latent_channels))


def _tae_decoder(latent_channels: int, gn: bool) -> nn.Sequential:
    B = _TAEBlock
    return nn.Sequential(
        _Clamp(), _conv(latent_channels, 64), nn.ReLU(),
        B(64, 64, gn), B(64, 64, gn), B(64, 64, gn), nn.Upsample(scale_factor=2), _conv(64, 64, bias=False),
        B(64, 64), B(64, 64), B(64, 64), nn.Upsample(scale_factor=2), _conv(64, 64, bias=False),
        B(64, 64), B(64, 64), B(64, 64), nn.Upsample(scale_factor=2), _conv(64, 64, bias=False),
        B(64, 64), _conv(64, 3))


class TAE(nn.Module):
    """Pictures in [-1, 1] here; taesd's own convention is [0, 1]."""

    def __init__(self, latent_channels: int, use_midblock_gn: bool):
        super().__init__()
        self.encoder = _tae_encoder(latent_channels, use_midblock_gn)
        self.decoder = _tae_decoder(latent_channels, use_midblock_gn)

    def encode(self, images: torch.Tensor) -> torch.Tensor:
        return self.encoder(((images + 1) / 2).contiguous(memory_format=torch.channels_last))

    def decode(self, latents: torch.Tensor, run=None) -> torch.Tensor:
        x = latents.contiguous(memory_format=torch.channels_last)
        for stage in self.decoder:
            # (only the blocks hold enough activations to be worth running twice)
            x = run(stage, x) if run is not None and isinstance(stage, _TAEBlock) else stage(x)
        return (x * 2 - 1).clamp(-1, 1)


# ---------------------------------------------------------------- the token transformer


def rope_2d(h: int, w: int, device) -> tuple[torch.Tensor, torch.Tensor]:
    quarter = HEAD_DIM // 4
    freqs = 1.0 / (ROPE_THETA ** (torch.arange(quarter, device=device, dtype=torch.float32) / quarter))
    ys = torch.arange(h, device=device, dtype=torch.float32).repeat_interleave(w)
    xs = torch.arange(w, device=device, dtype=torch.float32).repeat(h)
    angles = torch.cat([ys[:, None] * freqs, xs[:, None] * freqs], dim=-1)
    return angles.cos(), angles.sin()


def _rotate(t: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    a, b = t[..., 0::2], t[..., 1::2]
    return torch.stack([a * cos - b * sin, a * sin + b * cos], dim=-1).flatten(-2).to(t.dtype)


class Block(nn.Module):
    def __init__(self, width: int, mlp_ratio: int):
        super().__init__()
        self.heads = width // HEAD_DIM
        self.norm1 = nn.RMSNorm(width, eps=NORM_EPS)
        self.qkv = nn.Linear(width, width * 3)
        self.q_norm = nn.RMSNorm(HEAD_DIM, eps=NORM_EPS)
        self.k_norm = nn.RMSNorm(HEAD_DIM, eps=NORM_EPS)
        self.proj = nn.Linear(width, width)
        self.norm2 = nn.RMSNorm(width, eps=NORM_EPS)
        self.fc1 = nn.Linear(width, width * mlp_ratio)
        self.fc2 = nn.Linear(width * mlp_ratio, width)

    def forward(self, x, cos, sin):
        b, n, width = x.shape
        q, k, v = self.qkv(self.norm1(x)).view(b, n, 3, self.heads, HEAD_DIM).permute(2, 0, 3, 1, 4)
        attn = F.scaled_dot_product_attention(_rotate(self.q_norm(q), cos, sin), _rotate(self.k_norm(k), cos, sin), v)
        x = x + self.proj(attn.transpose(1, 2).reshape(b, n, width))
        return x + self.fc2(F.gelu(self.fc1(self.norm2(x)), approximate="tanh"))


class TokenEncoder(nn.Module):
    def __init__(self, cfg: LatentDIConfig):
        super().__init__()
        self.proj_in = nn.Linear(cfg.token_dim, cfg.enc_width)
        self.blocks = nn.ModuleList([Block(cfg.enc_width, cfg.mlp_ratio) for _ in range(cfg.enc_depth)])
        self.norm_out = nn.RMSNorm(cfg.enc_width, eps=NORM_EPS)
        self.proj_out = nn.Linear(cfg.enc_width, len(cfg.levels) * cfg.groups)

    def forward(self, tokens, cos, sin):
        x = self.proj_in(tokens)
        for block in self.blocks:
            x = block(x, cos, sin)
        return self.proj_out(self.norm_out(x))


class TokenDecoder(nn.Module):
    def __init__(self, cfg: LatentDIConfig):
        super().__init__()
        self.level_embed = nn.Embedding(sum(cfg.levels) * cfg.groups, cfg.dec_width)
        self.blocks = nn.ModuleList([Block(cfg.dec_width, cfg.mlp_ratio) for _ in range(cfg.dec_depth)])
        self.norm_out = nn.RMSNorm(cfg.dec_width, eps=NORM_EPS)
        self.proj_out = nn.Linear(cfg.dec_width, cfg.token_dim)

    def forward(self, x, cos, sin, run=None):
        """x (B, N, dec_width): per position the sum of its digits' level_embed rows -> (B, N, token_dim)."""
        for block in self.blocks:
            x = block(x, cos, sin) if run is None else run(block, x, cos, sin)
        return self.proj_out(self.norm_out(x))


class FSQuantizer(nn.Module):
    """Each of the D dims is bounded by tanh and rounded to one of levels[d] values; a code's index is the mixed-radix
    number of its digits (first digit least significant). The levels repeat `groups` times and every repeat is a code
    with its own index."""

    def __init__(self, levels, groups: int):
        super().__init__()
        self.groups = int(groups)
        lv = torch.tensor(list(levels), dtype=torch.int32)
        basis = torch.cumprod(torch.cat([torch.ones(1, dtype=torch.int32), lv[:-1]]), 0).to(torch.int32)
        self.register_buffer("_levels", lv.repeat(self.groups))
        self.register_buffer("_basis", basis.repeat(self.groups))

    def digits(self, z: torch.Tensor) -> torch.Tensor:
        """z (..., D) unquantized -> level indices (..., D)."""
        levels = self._levels.float()
        half_l = (levels - 1) * (1 + FSQ_EPS) / 2
        offset = torch.where(self._levels % 2 == 0, 0.5, 0.0)
        bounded = torch.tanh(z.float() + torch.atanh(offset / half_l)) * half_l - offset
        return (bounded.round() + (self._levels // 2).float()).round().long()

    def to_indices(self, digits: torch.Tensor) -> torch.Tensor:
        """digits (..., D) -> indices (..., groups)."""
        return (digits * self._basis.long()).unflatten(-1, (self.groups, -1)).sum(-1)

    def to_digits(self, indices: torch.Tensor) -> torch.Tensor:
        """indices (..., groups) -> digits (..., D)."""
        indices = indices.long().repeat_interleave(self._levels.numel() // self.groups, dim=-1)
        return torch.div(indices, self._basis.long(), rounding_mode="floor") % self._levels.long()


def _checkpointed(fn, *args):
    return checkpoint(fn, *args, use_reentrant=False)


class LatentDI(nn.Module):
    """The trainer's "VAE" of this family. `fingerprint`: mgit.loading.tokenizer_fingerprint of the file it was read
    from ("" for one built by hand)."""

    def __init__(self, cfg: LatentDIConfig):
        super().__init__()
        self.cfg = cfg
        self.fingerprint = ""
        self.gradient_checkpointing = True  # decode_weights only
        self.tae = TAE(cfg.latent_channels, cfg.midblock_gn)
        self.encoder = TokenEncoder(cfg)
        self.quantizer = FSQuantizer(cfg.levels, cfg.groups)
        self.decoder = TokenDecoder(cfg)
        self.register_buffer("attn_window", torch.zeros((), dtype=torch.long))  # a checkpoint key: always 0 here

    @property
    def device(self) -> torch.device:
        return self.decoder.proj_out.weight.device

    @property
    def dtype(self) -> torch.dtype:
        return self.decoder.proj_out.weight.dtype

    @torch.no_grad()
    def encode(self, images: torch.Tensor) -> torch.Tensor:
        """(B, 3, H, W) in [-1, 1] -> code indices (B, H/16, W/16, groups), int64."""
        latent = self.tae.encode(images)
        p = self.cfg.patch
        h, w = latent.shape[2] // p, latent.shape[3] // p
        tokens = F.pixel_unshuffle(latent, p).flatten(2).transpose(1, 2)
        z = self.encoder(tokens, *rope_2d(h, w, latent.device))
        return self.quantizer.to_indices(self.quantizer.digits(z)).unflatten(1, (h, w))

    def _digit_rows(self, indices: torch.Tensor) -> torch.Tensor:
        """code indices (B, h, w, groups) -> (B, h * w, D): the level_embed row of every digit."""
        levels = self.quantizer._levels.long()
        return self.quantizer.to_digits(indices.flatten(1, 2)) + (torch.cumsum(levels, 0) - levels)

    def _decode_embeds(self, x: torch.Tensor, h: int, w: int) -> torch.Tensor:
        """x (B, h * w, dec_width): per position the sum of its digits' level_embed rows -> pictures."""
        run = _checkpointed if self.gradient_checkpointing and torch.is_grad_enabled() and x.requires_grad else None
        tokens = self.decoder(x, *rope_2d(h, w, x.device), run=run)
        return self.tae.decode(F.pixel_shuffle(tokens.transpose(1, 2).reshape(x.shape[0], -1, h, w), self.cfg.patch),
                               run=run)

    @torch.no_grad()
    def decode(self, indices: torch.Tensor) -> torch.Tensor:
        """code indices (B, h, w, groups) -> pictures (B, 3, H, W) in [-1, 1]."""
        return self._decode_embeds(self.decoder.level_embed(self._digit_rows(indices)).sum(-2), indices.shape[1],
                                   indices.shape[2])

    @torch.no_grad()
    def digit_weights(self, indices: torch.Tensor) -> torch.Tensor:
        """code indices (B, h, w, groups) -> (B, h * w, level_embed rows): 1.0 on the rows decode embeds, a code's
        sum(levels) rows side by side in the order of indices.flatten(1)."""
        digits = self._digit_rows(indices)
        rows = self.decoder.level_embed.weight.shape[0]
        return torch.zeros((*digits.shape[:2], rows), device=digits.device).scatter_(-1, digits, 1.0)

    def decode_weights(self, weights: torch.Tensor, h: int, w: int) -> torch.Tensor:
        """decode with a gradient: weights (B, h * w, level_embed rows) as digit_weights gives them -> pictures (B, 3,
        H, W) in [-1, 1]. The same picture as decode when the weights are one-hot."""
        embed = self.decoder.level_embed.weight
        return self._decode_embeds(weights.to(embed.dtype) @ embed, h, w)


def build(state: dict[str, torch.Tensor]) -> LatentDI:
    """The frozen fp32 tokenizer of a checkpoint's tokenizer_di.* tensors (the prefix stripped)."""
    if "quantizer._levels" not in state or "decoder.proj_out.weight" not in state:
        raise ValueError("no image tokenizer in this file (tokenizer_di.*): not an all-in-one Ostris MGIT checkpoint")
    if int(state.get("attn_window", 0)) != 0:
        raise ValueError(f"the image tokenizer uses windowed attention ({int(state['attn_window'])}), which ai-toolkit "
                         "does not train with and this trainer does not run")
    state = {k: v.float() if v.is_floating_point() else v for k, v in state.items()}
    state.setdefault("attn_window", torch.zeros((), dtype=torch.long))
    cfg = config_from_shapes({k: tuple(v.shape) for k, v in state.items()}, state["quantizer._levels"],
                             state["quantizer._basis"])
    with torch.device("meta"):
        model = LatentDI(cfg)
    model.load_state_dict(state, assign=True, strict=True)
    model.tae.to(memory_format=torch.channels_last)
    return model.eval().requires_grad_(False)
