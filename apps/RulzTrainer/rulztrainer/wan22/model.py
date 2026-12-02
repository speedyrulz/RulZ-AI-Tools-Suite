"""Training port of the text-only Wan transformer, using original checkpoint names."""
from __future__ import annotations

import math
import torch
import torch.nn.functional as F
from torch import nn

from ..attention import sdpa
from ..checkpointing import checkpointed
from ..compiling import thread_prepare
from ..lora import mark_text_inputs
from ..pan2.model import timestep_embedding, _wdtype, _module_device

SHIFT = 5.0


class RMSNorm(nn.Module):
    def __init__(self, dim, eps):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(dim))
        self.eps = eps

    def forward(self, x):
        y = x * torch.rsqrt(x.float().pow(2).mean(-1, keepdim=True) + self.eps)
        if self.weight.dtype in (torch.float16, torch.bfloat16):
            y = y.to(self.weight.dtype)
        return (y * self.weight).to(x.dtype)


class Attention(nn.Module):
    def __init__(self, dim, heads, eps):
        super().__init__()
        self.heads = heads
        self.q, self.k, self.v, self.o = (nn.Linear(dim, dim) for _ in range(4))
        self.norm_q, self.norm_k = RMSNorm(dim, eps), RMSNorm(dim, eps)

    def forward(self, x, context=None, cos=None, sin=None):
        source = x if context is None else context
        q = self.norm_q(self.q(x)).unflatten(-1, (self.heads, -1))
        k = self.norm_k(self.k(source)).unflatten(-1, (self.heads, -1))
        v = self.v(source).unflatten(-1, (self.heads, -1))
        if cos is not None:
            def rotate(z):
                a, b = z.unflatten(-1, (-1, 2)).unbind(-1)
                return torch.stack((a * cos[..., 0::2] - b * sin[..., 1::2],
                                    a * sin[..., 1::2] + b * cos[..., 0::2]), -1).flatten(-2).to(z.dtype)
            q, k = rotate(q), rotate(k)
        q, k, v = (z.transpose(1, 2) for z in (q, k, v))
        tap = getattr(self, '_rz_tap', None)
        grid = getattr(self, 'rz_grid', None)  # (token rows, columns) of a still; None on a clip: no tap
        if tap is not None and context is not None and grid is not None:
            tap(q.unflatten(2, grid).repeat_interleave(2, 2).repeat_interleave(2, 3).flatten(2, 3), k)
        return self.o(sdpa(q, k, v).transpose(1, 2).flatten(2).to(x.dtype))


class Block(nn.Module):
    def __init__(self, dim, heads, ffn_dim, eps, cross_attn_norm):
        super().__init__()
        self.norm1 = nn.LayerNorm(dim, eps, elementwise_affine=False)
        self.norm2 = nn.LayerNorm(dim, eps, elementwise_affine=False)
        self.norm3 = nn.LayerNorm(dim, eps, elementwise_affine=True) if cross_attn_norm else nn.Identity()
        self.self_attn, self.cross_attn = Attention(dim, heads, eps), Attention(dim, heads, eps)
        self.ffn = nn.Sequential(nn.Linear(dim, ffn_dim), nn.GELU(approximate='tanh'), nn.Linear(ffn_dim, dim))
        self.modulation = nn.Parameter(torch.randn(1, 6, dim) / math.sqrt(dim))

    @property
    def cross_attention(self):
        return self.cross_attn

    @property
    def q_proj(self):
        return self.self_attn.q

    def forward(self, x, context, t, cos, sin):
        a, b, c, d, e, f = (self.modulation.float() + t.float()).chunk(6, dim=1)
        y = (self.norm1(x.float()) * (1 + b) + a).to(x.dtype)
        x = (x.float() + self.self_attn(y, cos=cos, sin=sin) * c).to(x.dtype)
        y = F.layer_norm(x.float(), x.shape[-1:],
                         self.norm3.weight.float() if isinstance(self.norm3, nn.LayerNorm) else None,
                         self.norm3.bias.float() if isinstance(self.norm3, nn.LayerNorm) else None,
                         self.norm3.eps) if isinstance(self.norm3, nn.LayerNorm) else x
        x = x + self.cross_attn(y.to(x.dtype), context)
        y = (self.norm2(x.float()) * (1 + e) + d).to(x.dtype)
        return (x.float() + self.ffn(y).float() * f).to(x.dtype)


class Head(nn.Module):
    def __init__(self, dim, out_dim):
        super().__init__()
        self.head = nn.Linear(dim, out_dim)
        self.modulation = nn.Parameter(torch.randn(1, 2, dim) / math.sqrt(dim))


class Wan22Transformer(nn.Module):
    CONFIG_KEYS = ('patch_size', 'in_channels', 'out_channels', 'num_attention_heads', 'attention_head_dim',
                   'num_layers', 'ffn_dim', 'freq_dim', 'text_dim', 'eps', 'cross_attn_norm', 'rope_max_seq_len')

    def __init__(self, patch_size=(1, 2, 2), in_channels=48, out_channels=48, num_attention_heads=24,
                 attention_head_dim=128, num_layers=30, ffn_dim=14336, freq_dim=256, text_dim=4096,
                 eps=1e-6, cross_attn_norm=True, rope_max_seq_len=1024):
        super().__init__()
        dim = num_attention_heads * attention_head_dim
        self.config = dict(patch_size=list(patch_size), in_channels=in_channels, out_channels=out_channels,
                           num_attention_heads=num_attention_heads, attention_head_dim=attention_head_dim,
                           num_layers=num_layers, ffn_dim=ffn_dim, freq_dim=freq_dim, text_dim=text_dim,
                           eps=eps, cross_attn_norm=cross_attn_norm, rope_max_seq_len=rope_max_seq_len)
        self.patch_size, self.latent_channels, self.text_dim = tuple(patch_size), out_channels, text_dim
        self.hidden_size, self.head_dim, self.freq_dim, self.eps = dim, attention_head_dim, freq_dim, eps
        self.shift, self.gradient_checkpointing = SHIFT, False
        self.patch_embedding = nn.Conv3d(in_channels, dim, kernel_size=patch_size, stride=patch_size)
        self.text_embedding = nn.Sequential(nn.Linear(text_dim, dim), nn.GELU(approximate='tanh'), nn.Linear(dim, dim))
        self.time_embedding = nn.Sequential(nn.Linear(freq_dim, dim), nn.SiLU(), nn.Linear(dim, dim))
        self.time_projection = nn.Sequential(nn.SiLU(), nn.Linear(dim, 6 * dim))
        self.blocks = nn.ModuleList([Block(dim, num_attention_heads, ffn_dim, eps, cross_attn_norm) for _ in range(num_layers)])
        self.head = Head(dim, math.prod(patch_size) * out_channels)

    @classmethod
    def from_config(cls, config):
        return cls(**{k: config[k] for k in cls.CONFIG_KEYS if k in config})

    @property
    def layers(self):
        return self.blocks

    def split_tail_modules(self):
        return [self.head]

    def _run(self, block, *args):
        thread_prepare()
        if self.gradient_checkpointing and self.training and torch.is_grad_enabled() and not getattr(block, 'keep_activations', False):
            return checkpointed(self, block, *args)
        return block(*args)

    def forward(self, hidden_states, timestep, encoder_hidden_states, encoder_attention_mask=None, skip_layers=None,
                condition=None):
        # Diffusers supplies no cross-attention mask: padded text tokens participate in attention.
        # condition (Wan 2.2 I2V-A14B only): [B, 20, T, h, w] (a still: [B, 20, h, w]), the first-frame mask and latent
        # of i2v.condition_latent, concatenated to the noisy latents on the channel axis before the patch embedding
        # (in_channels is 16 + 20 = 36 there); latent_channels stays the 16 output channels.
        clip = hidden_states.ndim == 5
        if not clip:
            hidden_states = hidden_states.unsqueeze(2)
        if condition is not None:
            if condition.ndim == 4:
                condition = condition.unsqueeze(2)
            if condition.shape[0] != hidden_states.shape[0] or condition.shape[2:] != hidden_states.shape[2:]:
                raise ValueError(f'condition {tuple(condition.shape)} does not match the latents '
                                 f'{tuple(hidden_states.shape)} (batch, frames and grid must agree)')
            hidden_states = torch.cat([hidden_states, condition.to(device=hidden_states.device,
                                                                   dtype=hidden_states.dtype)], dim=1)
        device = hidden_states.device
        batch, _, frames, out_h, out_w = hidden_states.shape
        pt, ph, pw = self.patch_size
        if frames % pt:
            raise ValueError('latent frames must be divisible by the temporal patch size')
        if out_h % ph or out_w % pw:  # not a 32 px image (a probe or reward size): padded to whole tokens, cropped
            # after, as PAN 2 does (frames ride in the batch axis for the circular padding of the last two axes)
            flat = hidden_states.transpose(1, 2).flatten(0, 1)
            flat = F.pad(flat, (0, out_w % pw, 0, out_h % ph), mode='circular')
            hidden_states = flat.unflatten(0, (batch, frames)).transpose(1, 2)
        height, width = hidden_states.shape[-2:]
        sizes = (frames // pt, height // ph, width // pw)
        axes = (self.head_dim - 4 * (self.head_dim // 6), 2 * (self.head_dim // 6), 2 * (self.head_dim // 6))
        grids = torch.meshgrid(*(torch.arange(n, device=device, dtype=torch.float64) for n in sizes), indexing='ij')
        angles = []
        for grid, dim in zip(grids, axes):
            freqs = 1.0 / (10000 ** (torch.arange(0, dim, 2, device=device, dtype=torch.float64) / dim))
            angles.append((grid.reshape(-1, 1) * freqs).repeat_interleave(2, -1))
        angles = torch.cat(angles, -1)
        cos, sin = angles.cos().float()[None, :, None], angles.sin().float()[None, :, None]
        t = torch.as_tensor(timestep, device=device, dtype=torch.float32).reshape(-1).expand(batch)
        t = timestep_embedding(t, self.freq_dim)
        t = self.time_embedding[2](F.silu(self.time_embedding[0](t.to(_wdtype(self.time_embedding[0])))).to(_wdtype(self.time_embedding[2]))).float()
        proj = self.time_projection[1](F.silu(t).to(_wdtype(self.time_projection[1]))).float().unflatten(-1, (6, -1))
        context = self.text_embedding(encoder_hidden_states.to(device=device, dtype=_wdtype(self.text_embedding[0])))
        x = self.patch_embedding(hidden_states.to(_wdtype(self.patch_embedding))).flatten(2).transpose(1, 2).contiguous()
        taps = getattr(self, '_rz_taps', None)
        if taps is not None:
            # a clip clears the grid a still left behind, so an installed attention tap is not called with it
            for block in self.blocks:
                block.cross_attn.rz_grid = None if clip else sizes[1:]
            if clip:
                taps = None
        if taps is not None:
            if taps.armed:
                taps.set_layout(0, (0, height * width), (0, context.shape[1]), None)
                # the LoRA layers' token taps (Keel's face gain, Hull's region gains) see a token per 2 x 2 cells,
                # and the text alone in cross-attention k / v and the text embedding (lora.image_span)
                taps.layout["tokens"] = (sizes[1], sizes[2], ph, pw, out_h, out_w)  # + the cells before any padding
                mark_text_inputs([m for block in self.blocks for m in (block.cross_attn.k, block.cross_attn.v)]
                                 + [self.text_embedding[0], self.text_embedding[2]])
        for i, block in enumerate(self.blocks):
            if i in (skip_layers or ()):
                continue
            if getattr(self, 'split_devices', None):
                bdev = _module_device(block)
                if bdev is not None and x.device != bdev:
                    x, context, proj, cos, sin = (v.to(bdev) for v in (x, context, proj, cos, sin))
            x = self._run(block, x, context, proj, cos, sin)
            if taps is not None and taps.armed and taps.recording and i in taps.hidden_layers:
                cells = x.unflatten(1, sizes[1:]).repeat_interleave(ph, 1).repeat_interleave(pw, 2).flatten(1, 2)
                taps.record_hidden(i, cells)
        if getattr(self, 'split_devices', None):
            x, t = x.to(_module_device(self.head)), t.to(_module_device(self.head))
        shift, scale = (self.head.modulation.float() + t.unsqueeze(1)).chunk(2, dim=1)
        x = (F.layer_norm(x.float(), (self.hidden_size,), eps=self.eps) * (1 + scale) + shift).to(x.dtype)
        x = self.head.head(x.to(_wdtype(self.head.head))).float()
        x = x.reshape(batch, *sizes, pt, ph, pw, self.latent_channels).permute(0, 7, 1, 4, 2, 5, 3, 6)
        x = x.reshape(batch, self.latent_channels, frames, height, width)[..., :out_h, :out_w].to(device)
        return x if clip else x.squeeze(2)


WanTransformer = Wan22Transformer  # the name the loaders import
