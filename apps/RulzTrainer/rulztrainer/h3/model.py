"""MiniMax H3 omni-transformer (H3-Omni-Transformer, 33B) for LoRA training on pictures (one-frame videos), video
clips with sound and sound recordings, in RulzTrainer's
conventions.

Ported from diffusers' transformer_minimax_h3.py (MiniMaxH3Transformer3DModel, Copyright 2025 The MiniMax Team and The
HuggingFace Team, Apache-2.0), with the packed layout of diffusers' modular pipeline
(modular_pipelines/minimax_h3/before_denoise.py: build_packed_sequence, the timestep plan) and ComfyUI's
comfy/ldm/minimax/model.py (the pruned AdaLN curve table, the video -> audio sigma mapping) as references. What is
modeled on evidence and how it is checked is in tests/test_h3.py; nothing here was run on the real weights.

Module names are the original checkpoint's (MiniMaxAI/MiniMax-H3 FL2VA/transformer, Comfy-Org's single files):
blocks.N.attn.qkv_proj ([q; k; v] stacked by rows, the layout of Comfy-Org's files), attn.q_norm / k_norm,
attn.out_proj, mlp.fc1 ([gate; value]), mlp.fc2, adaln_proj.linear, norm1 / norm2; token_refiner.blocks.N (the same
attention / MLP without AdaLN or RoPE); video_patch_proj, audio_patch_proj, condition_proj, time_embedder.proj_in /
proj_out (or adaln_t_table in a pruned file) and final_layer.{norm, adaln_proj.linear, video_out, audio_out}. A LoRA on
these names is the layout the ecosystem trains and loads (diffusion_model.blocks.N.attn.qkv_proj.lora_A/B: ai-toolkit,
diffusion-pipe, musubi-tuner, ComfyUI's loader, diffusers' MiniMaxH3LoraLoaderMixin), and the training adapters fit it
as they are.

The forward takes what the trainer gives every family: `hidden_states` the normalized H3 video-VAE latents of ONE frame
[B, 24, H/16, W/16] (the model patchifies 1x2x2, so H and W are multiples of 32 px), `timestep` sigma * 1000, the text
features [B, S, 5120] (Qwen3-VL-32B's hidden state after decoder layer 50, h3/loading.py) and a [B, S] mask of the real
tokens. It returns the velocity in the trainer's convention (noise - x0): H3's heads predict the data-ward velocity
(x0 - noise; diffusers' MiniMaxH3Scheduler: x0 = x_t + sigma * v), so the output is negated, as ComfyUI does.

One packed sequence per sample, [text | target audio | target video], full self-attention, no cross-attention:
  - the one-frame layout of musubi-tuner's one-frame mode (docs/minimax_h3_1f.md) and ComfyUI's EmptyMiniMaxH3LatentAV:
    one target video latent frame plus the two audio latent frames per stereo channel the joint layout requires
    (round(1 pixel frame * 40 / 24) = 2), channel-major, 4 audio rows;
  - RoPE over (t, h, w): text token j at (j, 0, 0); the media clock starts at the sample's real text length L: the
    video frame at t = L with the area-normalized (h, w) grid (diffusers' _frame_position_grid), audio frame f at
    t = L + f, h = 0, w pinned to the two ends of the width grid (left channel, right channel). Positions are per
    sample, so a padded batch gives each sample what it gets alone; padded text tokens are masked out as keys;
  - timesteps: H3 runs one base time per item with two shifts, 12 for video and 3 for audio (the released schedulers,
    ComfyUI's MiniMaxH3SigmaShift, musubi's training). The trainer draws the video sigma; the audio sigma follows in
    closed form (base = s_v / (12 - 11 s_v), s_a = 3 base / (1 + 2 base)), as ComfyUI's model does. The model reads
    t = 1 - sigma (1 = clean); text rows run at the video time (the pipeline's row plan);
  - AdaLN: each block has one projection giving 6 vectors per (timestep, modality) pair, modality tags 0 video, 1 text,
    2 audio (the pipeline's tags; a T2VA presentation is all text). Pruned files (Comfy-Org's *_pruned_*) replace the
    time embedder by an fp32 [1025, 8] table of the SiLU'd time-embedding curve over t, interpolated linearly, feeding
    8-wide projections without the SiLU (ComfyUI's use_adaln_curves path; kept in fp32 as ComfyUI keeps them); full
    checkpoints are pruned on load the same way (`adaln_rank`: the time embedder stays, its SiLU'd output goes onto a
    rank-8 basis plus a constant channel, musubi-tuner's --prune_adaln; h3/loading.py);
  - the audio stream: an image has no sound. Without `audio_states` the 4 audio rows are the silence placeholder
    (`audio_silence`, the audio VAE's encoding of a zero waveform, set by the loader) noised to the audio sigma with
    fresh noise, as musubi's one-frame training does (--video_only: the audio rows are context, never supervised). The
    trainer's loss then reads the video output alone. A clip with sound or a sound recording passes its own rows
    (`audio_states`, already noised at the audio's sigma: Arch.audio_sigma) with `return_audio`, and the trainer adds
    the audio loss on the audio prediction (a recording has that loss alone). The sampler (h3/sampler.py) passes its own audio rows and steps them
    with the audio prediction (`return_audio`), as joint generation does.

Gradient checkpointing (torch.utils.checkpoint), the model-split device hand-off and the alignment taps work like the
other ports (the taps see each 2x2 token on its 4 latent cells, the grid of the region maps); an odd latent grid (a
probe size that is not whole 32 px) is padded circularly and cropped back, as ComfyUI pads to the patch size;
`skip_layers` skips blocks (kept for the shared sampler signature); QuantLinear / LoRALinear replace
nn.Linear transparently. The fp32 islands of the checkpoint (patch projections, time embedder, output heads, the pruned
AdaLN) stay fp32 when the loader keeps them so; the blocks run in the condition projection's dtype (bf16).

MiniMax-H3-Image (rulztrainer.h3image) is the same stack without the audio stream (`audio_latents_dim=None`, diffusers'
MiniMaxH3ImageTransformer2DModel, ComfyUI's MiniMaxH3ImageModel): the sequence is [text | target image], one time for
both, the image at t = L. It is step-distilled with one output head per sampling step ("PDD", `pdd_steps` heads on the
sigma grid `pdd_sigmas`): final_layer.video_out holds them stacked by rows as Comfy-Org's files do, block 0 a full
head and blocks 1.. offsets from it (checked on the released bytes: block k = head k - head 0 of MiniMaxAI's
pdd_fused_heads.safetensors, whose heads are diffusers' pdd_proj_out.k). A training forward uses the head of the grid
interval that holds its sigma (ai-toolkit's rule for PDD checkpoints); a sampling step passes `sigma_next` and gets
the step-size-weighted mean of the heads it spans (ComfyUI's _pdd_head)."""
from __future__ import annotations

import contextlib
import functools
import math
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
import torch.utils.checkpoint
from torch import nn

from .. import int8_attention as _int8
from ..attention import sdpa
from ..checkpointing import checkpointed
from ..familycommon import run_block
from ..multigpu import module_device as _module_device
from ..quant import linear_compute_dtype as _wdtype

VIDEO_TAG, TEXT_TAG, AUDIO_TAG = 0, 1, 2  # the pipeline's modality tags (they index the AdaLN table)
MODALITIES = 3
SHIFT_VIDEO, SHIFT_AUDIO = 12.0, 3.0  # the released schedulers' shifts (scheduler/ and audio_scheduler/ configs)
AUDIO_CHANNELS = 2  # stereo, packed channel-major
ONE_FRAME_AUDIO_LATENTS = 2  # audio latent frames per channel for a one-frame target (musubi, ComfyUI)
ROPE_SPATIAL_SCALE = 32.0
PATCH = 2  # the transformer's 1x2x2 patch (latents per token edge)

# ---------------------------------------------------------------- clips (text-to-video: samples, training clips)
# The video VAE encodes 17 pixel frames per chunk into 5 latent frames and drops 3 at the end, so a clip is
# 17n + 5 frames and 5n + 2 latent frames (diffusers' align_num_frames / video_latent_num_frames). Rotary time runs
# 5/3 units per pixel frame: latent frame k after the first spans 5/3 * (1, 4, 4, 4, 4)[k % 5] (the VAE's 17 ->
# 5 grouping), and the audio stream's 40 latents per second, one unit each, keep pace with the 24 fps video.
FPS = 24
VAE_CHUNK_FRAMES, VAE_CHUNK_LATENTS = 17, 5
AUDIO_LATENTS_PER_SECOND = 40
ROPE_FRAME_RESCALE = 5.0 / 3.0
ROPE_FRAMES_PER_LATENT = (1, 4, 4, 4, 4)


def snap_frames(frames: int) -> int:
    """A clip length the VAE takes: 1 (a still) or the next 17n + 5 up (diffusers' align_num_frames; 5, 22, 39, 56,
    ...)."""
    frames = int(frames)
    if frames <= 1:
        return 1
    while frames % VAE_CHUNK_FRAMES != VAE_CHUNK_LATENTS:
        frames += 1
    return frames


def video_latent_frames(frames: int) -> int:
    """Latent frames of a 17n + 5 clip: 5n + 2 (a still: 1)."""
    frames = int(frames)
    if frames <= 1:
        return 1
    if frames % VAE_CHUNK_FRAMES != VAE_CHUNK_LATENTS:
        raise ValueError(f"a MiniMax H3 clip is 17n + 5 frames, got {frames}")
    return (frames - VAE_CHUNK_LATENTS) // VAE_CHUNK_FRAMES * VAE_CHUNK_LATENTS + 2


def pixel_frames(latent_frames: int) -> int:
    """The clip length of 5n + 2 latent frames (ai-toolkit's inverse): 17n + 5; one latent frame is a still."""
    t = int(latent_frames)
    if t <= 1:
        return 1
    if (t - 2) % VAE_CHUNK_LATENTS:
        raise ValueError(f"a MiniMax H3 clip has 5n + 2 latent frames, got {t}")
    return (t - 2) // VAE_CHUNK_LATENTS * VAE_CHUNK_FRAMES + VAE_CHUNK_LATENTS


def audio_latent_frames(frames: int) -> int:
    """Audio latent frames per stereo channel that cover `frames` video frames: round(frames / 24 * 40) (diffusers'
    audio_latent_num_frames; a still: 2, the one-frame layout's)."""
    return int(round(int(frames) / FPS * AUDIO_LATENTS_PER_SECOND))


def temporal_positions(latent_frames: int) -> torch.Tensor:
    """[T] float64 rotary time of each latent frame from 0 (diffusers' _temporal_position_grid without its origin)."""
    spans = torch.tensor([ROPE_FRAME_RESCALE * ROPE_FRAMES_PER_LATENT[k % len(ROPE_FRAMES_PER_LATENT)]
                          for k in range(int(latent_frames))], dtype=torch.float64)
    return torch.cat([torch.zeros(1, dtype=torch.float64), spans[:-1].cumsum(0)])


def shift_sigma(base, shift: float):
    """The schedulers' exponential shift: s * b / (1 + (s - 1) * b)."""
    return shift * base / (1.0 + (shift - 1.0) * base)


def time_shift_sigma(sigma, from_shift: float, to_shift: float):
    """A sigma on one shift's curve to the same base time on another shift's (ComfyUI's time_shift_sigma)."""
    base = sigma / (from_shift + sigma * (1.0 - from_shift))
    return shift_sigma(base, to_shift)


def audio_sigma(sigma_video, shift_video: float = SHIFT_VIDEO, shift_audio: float = SHIFT_AUDIO):
    return time_shift_sigma(sigma_video, shift_video, shift_audio)


# ---------------------------------------------------------------- PDD output heads (one per distilled sampling step)

PDD_EPS = 1e-5  # a sigma this close under a grid point still starts that point's interval (fp32 timesteps)
# MiniMax-H3-Image's grid: its 6 heads' sigmas (MiniMaxAI/MiniMax-H3-Image pdd_config.json, the "config" metadata of
# Comfy-Org's files and diffusers' sample_sigmas, all the same numbers)
H3_IMAGE_PDD_SIGMAS = (1.0, 0.9675236940383911, 0.8875485062599182, 0.75, 0.5327739119529724, 0.23200887441635132, 0.0)


def pdd_grid(n: int, shift: float) -> list[float]:
    """The sigma grid of n PDD heads distilled on the uniform base grid under a flow shift (ComfyUI's pdd_grid; the
    video checkpoints'). MiniMax-H3-Image ships its own grid (h3image.loading.PDD_SIGMAS)."""
    return [float(shift_sigma(k / n, float(shift))) for k in range(n, -1, -1)]


def pdd_span(grid, sigma: float, sigma_next: float | None = None) -> tuple[int, int]:
    """The head intervals [start, stop) a forward at `sigma` uses on a decreasing grid of n + 1 sigmas (interval k runs
    from grid[k] down to grid[k + 1]). Training (no sigma_next): the one interval that holds sigma, a grid point
    opening its own (ai-toolkit's pdd_span). Sampling: from the grid point nearest sigma to the one nearest
    sigma_next, at least one interval (ComfyUI's FinalLayer)."""
    n = len(grid) - 1
    if sigma_next is None:
        start = sum(1 for k in range(1, n) if grid[k] >= sigma - PDD_EPS)
        return start, start + 1

    def nearest(s: float) -> int:
        return min(range(n + 1), key=lambda k: abs(grid[k] - s))

    start = min(nearest(sigma), n - 1)
    return start, max(nearest(sigma_next), start + 1)


def pdd_head_weights(grid, start: int, stop: int) -> torch.Tensor:
    """[n] fp32 weights over the stacked head blocks for a step spanning intervals [start, stop): block 0 (the full
    head) at 1, each offset block k >= 1 at its share of the step, dt_k / sum(dt). The step-size-weighted mean of the
    full heads head_k = block_0 + block_k (ComfyUI's _pdd_head, ai-toolkit's pdd_head_weights)."""
    n = len(grid) - 1
    dt = [grid[k] - grid[k + 1] for k in range(start, stop)]
    total = sum(dt)
    w = torch.zeros(n, dtype=torch.float32)
    w[0] = 1.0
    for j, k in enumerate(range(start, stop)):
        if k >= 1:
            w[k] = dt[j] / total
    return w


def timestep_embedding(t: torch.Tensor, dim: int) -> torch.Tensor:
    """diffusers' Timesteps(dim, flip_sin_to_cos=True, downscale_freq_shift=0) on the unscaled model time, fp32."""
    half = dim // 2
    freqs = torch.exp(-math.log(10000.0) * torch.arange(half, dtype=torch.float32, device=t.device) / half)
    args = t.to(torch.float32)[:, None] * freqs[None]
    return torch.cat([torch.cos(args), torch.sin(args)], dim=-1)


class RMSNorm(nn.Module):
    """torch.nn.RMSNorm (what diffusers' port uses): F.rms_norm with the stored weight."""

    def __init__(self, dim: int, eps: float = 1e-5):
        super().__init__()
        self.dim, self.eps = dim, eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.rms_norm(x, (self.dim,), self.weight.to(x.dtype), self.eps)


def inv_freq(freq_dim: int, theta: float = 10000.0, device=None) -> torch.Tensor:
    """diffusers' MiniMaxH3RotaryPosEmbed.inv_freq (the checkpoint's rope.inv_freq): theta^(-k / freq_dim)."""
    return 1.0 / (theta ** (torch.arange(0, 2 * freq_dim, 2, dtype=torch.float32, device=device) / (2 * freq_dim)))


def rope_tables(pos: torch.Tensor, freqs: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """cos / sin [B, L, 6 * F] for positions [B, L, 3] (float64), as diffusers computes them: positions to fp32, one
    inv_freq for the three axes, (t, h, w) concatenated, then the whole block twice (rotate-half convention)."""
    angles = pos.to(torch.float32).unsqueeze(-1) * freqs.view(1, 1, 1, -1)  # [B, L, 3, F]
    angles = torch.cat(angles.unbind(dim=2), dim=-1)
    angles = torch.cat((angles, angles), dim=-1)
    return angles.cos(), angles.sin()


def apply_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    """x [B, L, heads, D]: the leading cos.shape[-1] channels of every head rotate (rotate_half), the rest pass."""
    r = cos.shape[-1]
    rot, rest = x[..., :r], x[..., r:]
    c, s = cos.to(x.dtype)[:, :, None, :], sin.to(x.dtype)[:, :, None, :]
    x1, x2 = rot.chunk(2, dim=-1)
    rot = rot * c + torch.cat((-x2, x1), dim=-1) * s
    return torch.cat((rot, rest), dim=-1)


def _axis(dim: int, sqrt_area: float) -> torch.Tensor:
    """One aspect-normalized spatial axis (diffusers' _spatial_position_grid): dim // 2 coordinates over the unit
    interval centred on 0.5, times 32, the right end excluded; numpy's linspace in float64 as the reference does."""
    ratio = dim / sqrt_area
    left = (1.0 - ratio) / 2.0
    return torch.from_numpy(np.linspace(left, left + ratio, dim // PATCH, endpoint=False) * ROPE_SPATIAL_SCALE)


# PyTorch's memory-efficient attention computes key / value addresses in int32: a view that spans more elements than
# this reads wrapped memory (kohya-ss/musubi-tuner#1089; AkaneTendo25's musubi-tuner fork, af74039)
SDPA_INT32_EXTENT = 2**31


def view_extent(t: torch.Tensor) -> int:
    """The indexing span of a view, the largest size x stride over its dimensions (an upper bound of the span the
    attention kernel addresses, so it can only copy a little early)."""
    if t.numel() == 0:
        return 0
    return max(size * stride for size, stride in zip(t.shape, t.stride()))


def materialize_wide_view(t: torch.Tensor) -> torch.Tensor:
    """`t`, copied when it is a strided view wider than the int32 range. The value rows reach attention as a view into
    the fused qkv_proj output (row stride 3 x 7168), q and k fresh from their norms; past about 99.9k packed rows
    (batch x sequence: a clip of about 14 s at 768 x 1344) the view spans more than 2^31 elements and the
    memory-efficient kernel reads wrapped memory, so the clip trains and samples on garbage. Shorter sequences pay
    nothing."""
    if t.is_contiguous() or view_extent(t) <= SDPA_INT32_EXTENT:
        return t
    return t.contiguous()


def placeholder_seed(model) -> int | None:
    """The seed `model`'s next forward draws its silent-audio placeholder noise from (MiniMax H3 and P-H3 without
    audio_states), or None for a model that draws none. Read before a forward that a reference pass is compared with,
    and hand it to same_placeholder_noise for the reference."""
    seed = getattr(model, "audio_noise_seed", None)
    return None if seed is None else int(seed)


@contextlib.contextmanager
def same_placeholder_noise(model, seed: int | None):
    """Forwards of `model` inside draw the silent-audio placeholder's noise from `seed` (placeholder_seed before the
    forward to match), so a LoRA-off reference sees the audio rows the LoRA-on prediction saw: otherwise each forward
    draws its own and the difference holds noise in the audio context that no LoRA can remove (AkaneTendo25's
    musubi-tuner fork replays the student's RNG for the same reason, 138a92d). Afterwards the run's own sequence of
    seeds carries on as if these forwards had drawn none. A no-op for a model without the placeholder or seed None."""
    if seed is None or not hasattr(model, "audio_noise_seed"):
        yield
        return
    after = model.audio_noise_seed
    model.audio_noise_seed = int(seed)
    try:
        yield
    finally:
        model.audio_noise_seed = after


def frame_grid(height: int, width: int) -> tuple[torch.Tensor, torch.Tensor]:
    """The (h, w) rotary coordinates [N, 2] of one latent frame of height x width latent cells, and its width axis."""
    sqrt_area = float(np.sqrt(height * width))
    hs, ws = _axis(height, sqrt_area), _axis(width, sqrt_area)
    gh, gw = torch.meshgrid(hs, ws, indexing="ij")
    return torch.stack([gh.reshape(-1), gw.reshape(-1)], dim=-1), ws


def patchify(latents: torch.Tensor) -> torch.Tensor:
    """[B, C, h, w] (one frame) -> [B, h/2 * w/2, C * 4] rows, row-major, channels (c, ph, pw) as the pipeline packs."""
    b, c, h, w = latents.shape
    x = latents.reshape(b, c, h // PATCH, PATCH, w // PATCH, PATCH).permute(0, 2, 4, 1, 3, 5)
    return x.reshape(b, (h // PATCH) * (w // PATCH), c * PATCH * PATCH)


def unpatchify(rows: torch.Tensor, channels: int, h: int, w: int) -> torch.Tensor:
    b = rows.shape[0]
    x = rows.reshape(b, h // PATCH, w // PATCH, channels, PATCH, PATCH).permute(0, 3, 1, 4, 2, 5)
    return x.reshape(b, channels, h, w)


class Attention(nn.Module):
    """Self-attention: fused [q; k; v] projection, per-head q/k RMSNorm, partial RoPE (blocks only), padding mask."""

    # sample_int8_attention: the H3 Image sampler turns this on for the length of a render (int8_attention.sample_scope);
    # training steps and every other family never see it on. A plain attribute: torch.compile guards on it, so the
    # training graphs (False) stay as they are and a render takes its own graph. Set on the instance in __init__ (not
    # only as a class default): the first assignment of an instance attribute would itself invalidate a compiled graph.
    int8_attn = False

    def __init__(self, hidden: int, heads: int, head_dim: int, eps: float = 1e-5):
        super().__init__()
        self.int8_attn = False
        self.heads, self.head_dim = heads, head_dim
        self.inner = heads * head_dim  # larger than hidden in H3 (56 x 128 = 7168 > 5376)
        self.qkv_proj = nn.Linear(hidden, 3 * self.inner, bias=False)
        self.q_norm = RMSNorm(head_dim, eps)
        self.k_norm = RMSNorm(head_dim, eps)
        self.out_proj = nn.Linear(self.inner, hidden, bias=False)

    def forward(self, x: torch.Tensor, cos=None, sin=None, key_mask: torch.Tensor | None = None) -> torch.Tensor:
        """key_mask: [B, 1, 1, L] bool of the keys every query may see (None: all)."""
        q, k, v = self.qkv_proj(x).split(self.inner, dim=-1)
        q = self.q_norm(q.unflatten(-1, (self.heads, self.head_dim)))
        k = self.k_norm(k.unflatten(-1, (self.heads, self.head_dim)))
        v = materialize_wide_view(v).unflatten(-1, (self.heads, self.head_dim))
        if cos is not None:
            q, k = apply_rope(q, cos, sin), apply_rope(k, cos, sin)
        q, k, v = q.transpose(1, 2), k.to(q.dtype).transpose(1, 2), v.to(q.dtype).transpose(1, 2)
        tap = getattr(self, "_rz_tap", None)  # rulztrainer.alignment: the trigger's attention (training-only loss)
        if tap is not None:
            grid = getattr(self, "rz_grid", None)  # (first video row, token rows, token columns): each 2x2 token's
            if grid is not None:  # queries stand for its 4 latent cells, the grid the region maps are on
                v0, hp, wp = grid
                # only a still of that layout: a clip forward (a clip sample or training clip after a tapped still
                # step) leaves the grid stale, and the taps read stills alone
                if q.shape[2] - v0 == hp * wp:
                    cells = q[:, :, v0:].unflatten(2, (hp, wp)).repeat_interleave(2, 2).repeat_interleave(2, 3)
                    tap(torch.cat([q[:, :, :v0], cells.flatten(2, 3)], dim=2), k)
            else:
                tap(q, k)
        out = _int8.attend(q, k, v, key_mask) if self.int8_attn and not torch.is_grad_enabled() else None
        if out is None:
            out = sdpa(q, k, v, attn_mask=key_mask)
        return self.out_proj(out.transpose(1, 2).flatten(2).to(x.dtype))


class MLP(nn.Module):
    """fc2(silu(gate) * value), fc1 = [gate; value] by rows (the checkpoint's order; diffusers' SwiGLU reads the
    halves swapped, see h3/loading.py).

    chunk_rows (ffn_chunk_rows, set by the trainer; 0 off): with gradients on, the tokens run through the layer
    `chunk_rows` at a time, each piece in its own non-reentrant checkpoint (after AkaneTendo25's musubi-tuner,
    1d4399b). The layer's temporaries ([tokens, 2 x 14336] out of fc1, the gated half) are the largest of a block:
    about 1.2 GB at 10k tokens and 4 GB on a long clip, in bf16. Chunked, a checkpointed block's forward holds one
    piece's at a time, and its backward recomputes and frees them a piece at a time. The cost is one more pass of
    the layer's forward in the backward. Not in a compiled graph (torch.compile traces the whole block), not while
    Keel's face tap or Hull's region gains read this layer's tokens (they need the whole sequence), and not in
    block-swapped blocks (the trainer leaves them at 0: their weights are back in RAM when a piece is recomputed).
    Rows are independent, so a piece gives what the whole would, but for nvfp4 layers on the FP4 path, which scale
    each piece by its own largest value."""

    def __init__(self, hidden: int, ffn: int):
        super().__init__()
        self.fc1 = nn.Linear(hidden, 2 * ffn, bias=False)
        self.fc2 = nn.Linear(ffn, hidden, bias=False)
        self.chunk_rows = 0

    def _rows(self, x: torch.Tensor) -> torch.Tensor:
        gate, value = self.fc1(x).chunk(2, dim=-1)
        return self.fc2(F.silu(gate) * value)

    def _chunked(self, x: torch.Tensor) -> bool:
        n = int(self.chunk_rows or 0)
        if n <= 0 or x.ndim < 2 or x.shape[-2] <= n or not torch.is_grad_enabled() or torch.compiler.is_compiling():
            return False
        return not any(getattr(m, "face_sink", None) is not None or getattr(m, "hull_arm", None) is not None
                       for m in (self.fc1, self.fc2))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self._chunked(x):
            return torch.cat([torch.utils.checkpoint.checkpoint(self._rows, part, use_reentrant=False)
                              for part in x.split(int(self.chunk_rows), dim=-2)], dim=-2)
        return self._rows(x)


class RefinerBlock(nn.Module):
    """Plain pre-norm block over the text alone: no AdaLN, no RoPE."""

    def __init__(self, hidden: int, heads: int, head_dim: int, ffn: int, eps: float, qk_eps: float):
        super().__init__()
        self.norm1 = RMSNorm(hidden, eps)
        self.attn = Attention(hidden, heads, head_dim, qk_eps)
        self.norm2 = RMSNorm(hidden, eps)
        self.mlp = MLP(hidden, ffn)

    def forward(self, x: torch.Tensor, key_mask=None) -> torch.Tensor:
        x = x + self.attn(self.norm1(x), key_mask=key_mask)
        return x + self.mlp(self.norm2(x))


class TokenRefiner(nn.Module):
    def __init__(self, num_layers: int, hidden: int, heads: int, head_dim: int, ffn: int, eps: float, qk_eps: float,
                 final_eps: float):
        super().__init__()
        self.blocks = nn.ModuleList([RefinerBlock(hidden, heads, head_dim, ffn, eps, qk_eps)
                                     for _ in range(num_layers)])
        self.final_norm = RMSNorm(hidden, final_eps)

    def forward(self, x: torch.Tensor, key_mask=None) -> torch.Tensor:
        for block in self.blocks:
            x = block(x, key_mask)
        return self.final_norm(x)


class AdalnProj(nn.Module):
    """One projection of the time embedding to expand x hidden values per modality (block: 6 x 3, final layer: 2 x 1).
    The full model applies SiLU to the fp32 embedding and casts to the projection's dtype after (diffusers); a pruned
    file's curve table has the SiLU baked in."""

    # a sampling-only LoRA's full-model AdaLN rows on a pruned file, which has no 2688-wide Linear to take them
    # (add_sampling_rows; lora.set_extras_enabled switches them). Class defaults: an instance attribute set on a
    # compiled model would invalidate its graph
    sampling_rows: tuple = ()
    sampling_table: torch.Tensor | None = None
    sampling_on: bool = False

    def __init__(self, t_dim: int, hidden: int, expand: int, modalities: int, apply_silu: bool = True):
        super().__init__()
        self.expand, self.modalities, self.hidden, self.apply_silu = expand, modalities, hidden, apply_silu
        self.linear = nn.Linear(t_dim, expand * hidden * modalities, bias=True)

    def forward(self, temb: torch.Tensor) -> torch.Tensor:
        """[M, t_dim] -> [M, modalities, expand, hidden]."""
        x = F.silu(temb) if self.apply_silu else temb
        out = self.linear(x.to(_wdtype(self.linear)))
        if self.sampling_on:
            out = self._add_sampling_rows(temb, out)
        return out.unflatten(-1, (self.modalities, self.expand, self.hidden))

    def add_sampling_rows(self, table: torch.Tensor, down: torch.Tensor, up: torch.Tensor, scale: float) -> None:
        """A LoRA's (down [r, 2688], up [out, r]) on the pruned curve table's model: the grid stands in for
        silu(time embedding), so what each of the 1025 table rows gets is worked out once, down @ grid.T [r, 1025]."""
        grid = silu_temb_grid().float()
        if grid.shape[0] != table.shape[0]:
            raise ValueError(f"the pruned AdaLN table has {table.shape[0]} rows, the SiLU grid {grid.shape[0]}")
        self.sampling_table = table.detach().float().cpu()
        self.sampling_rows = (*self.sampling_rows, (down.float() @ grid.T, up.float() * scale))

    def _add_sampling_rows(self, temb: torch.Tensor, out: torch.Tensor) -> torch.Tensor:
        """out [M, ...] plus each LoRA's rows at the table row nearest each embedding (the model blends two rows: half
        a grid step off at worst, as larryvrh's node and Fizgig take it)."""
        table = self.sampling_table.to(temb.device)
        row = torch.cdist(temb.detach().float(), table).argmin(dim=1)
        for down, up in self.sampling_rows:
            add = down.to(out.device)[:, row.to(out.device)].T @ up.to(out.device).T
            out = out + add.to(out.dtype)
        return out


@functools.lru_cache(maxsize=1)
def silu_temb_grid() -> torch.Tensor:
    """silu(time embedding) of the full model at the 1025 times of a pruned file's table, [1025, 2688]
    (silu_temb_grid.pt; where it comes from: silu_temb_grid.LICENSE.txt)."""
    return torch.load(Path(__file__).with_name("silu_temb_grid.pt"), map_location="cpu", weights_only=True)


def _modulate(h: torch.Tensor, bounds, mods, k_scale: int, k_shift: int) -> torch.Tensor:
    """h * (1 + scale) + shift per segment; mods: per segment [B, 6, hidden]."""
    parts = []
    for (a, b), m in zip(bounds, mods):
        scale, shift = m[:, k_scale, None].to(h.dtype), m[:, k_shift, None].to(h.dtype)
        parts.append(h[:, a:b] * (1.0 + scale) + shift)
    return torch.cat(parts, dim=1)


def _gated(x: torch.Tensor, y: torch.Tensor, bounds, mods, k_gate: int) -> torch.Tensor:
    return x + torch.cat([y[:, a:b] * m[:, k_gate, None].to(y.dtype) for (a, b), m in zip(bounds, mods)], dim=1)


class DiTBlock(nn.Module):
    """Pre-norm self-attention and feed-forward over the packed sequence, each AdaLN-modulated per segment
    (text: video time + text tag, audio: audio time + audio tag, video: video time + video tag)."""

    def __init__(self, hidden: int, heads: int, head_dim: int, ffn: int, t_dim: int, eps: float, qk_eps: float,
                 apply_silu: bool = True):
        super().__init__()
        self.hidden = hidden
        self.norm1 = RMSNorm(hidden, eps)
        self.attn = Attention(hidden, heads, head_dim, qk_eps)
        self.norm2 = RMSNorm(hidden, eps)
        self.mlp = MLP(hidden, ffn)
        self.adaln_proj = AdalnProj(t_dim, hidden, 6, MODALITIES, apply_silu)

    def forward(self, x, temb, cos, sin, key_mask, n_text: int, n_audio: int):
        """temb [2B, t_dim]: the video time's embeddings, then the audio time's ([B, t_dim], the one time, for a model
        without an audio stream: n_audio 0)."""
        batch = x.shape[0]
        mod = self.adaln_proj(temb)  # [2B, 3, 6, hidden]: shift, scale, gate (attention), shift, scale, gate (MLP)
        mv = mod[:batch]
        if n_audio:
            ma = mod[batch:]
            mods = (mv[:, TEXT_TAG], ma[:, AUDIO_TAG], mv[:, VIDEO_TAG])
            bounds = ((0, n_text), (n_text, n_text + n_audio), (n_text + n_audio, x.shape[1]))
        else:
            mods = (mv[:, TEXT_TAG], mv[:, VIDEO_TAG])
            bounds = ((0, n_text), (n_text, x.shape[1]))
        h = _modulate(self.norm1(x), bounds, mods, 1, 0)
        x = _gated(x, self.attn(h, cos, sin, key_mask), bounds, mods, 2)
        h = _modulate(self.norm2(x), bounds, mods, 4, 3)
        return _gated(x, self.mlp(h), bounds, mods, 5)


class FinalLayer(nn.Module):
    """RMSNorm, shift / scale from the time embedding (no modality axis), and the fp32 heads: video, and audio when
    the model has that stream. pdd_steps > 1: video_out holds that many heads stacked by rows (block 0 a full head,
    the others offsets from it) and the forward blends them by `pdd_weights`."""

    def __init__(self, hidden: int, t_dim: int, video_dim: int, audio_dim: int | None, eps: float,
                 apply_silu: bool = True, pdd_steps: int = 1):
        super().__init__()
        self.video_dim, self.pdd_steps = video_dim, int(pdd_steps)
        self.norm = RMSNorm(hidden, eps)
        self.adaln_proj = AdalnProj(t_dim, hidden, 2, 1, apply_silu)
        self.video_out = nn.Linear(hidden, video_dim * self.pdd_steps, bias=True)
        if audio_dim:
            self.audio_out = nn.Linear(hidden, audio_dim, bias=True)
        else:
            self.audio_out = None

    def forward(self, x, temb, n_text: int, n_audio: int, pdd_weights: torch.Tensor | None = None):
        """pdd_weights: [B, pdd_steps] over the stacked heads (pdd_head_weights). Returns (video rows, audio rows or
        None)."""
        batch = x.shape[0]
        mod = self.adaln_proj(temb)[:, 0]  # [2B, 2, hidden]: shift, scale ([B, 2, hidden] without audio)
        a0, v0 = n_text, n_text + n_audio

        def head(rows, m, out):
            h = self.norm(rows)
            h = h * (1.0 + m[:, 1, None].to(h.dtype)) + m[:, 0, None].to(h.dtype)
            return out(h.to(_wdtype(out)))

        video = head(x[:, v0:], mod[:batch], self.video_out)
        if self.pdd_steps > 1:
            if pdd_weights is None:
                raise ValueError("the PDD output heads need the weights of the step's heads")
            stacked = video.unflatten(-1, (self.pdd_steps, self.video_dim))  # [B, N, heads, video_dim]
            video = torch.einsum("bnkd,bk->bnd", stacked, pdd_weights.to(stacked.device, stacked.dtype))
        audio = head(x[:, a0:v0], mod[batch:], self.audio_out) if n_audio else None
        return video, audio


class MiniMaxH3Transformer(nn.Module):
    """MiniMaxH3Transformer3DModel for one-frame targets. hidden_states: [B, 24, H/16, W/16] normalized latents."""

    # the original checkpoint's config names (FL2VA/transformer/config.json, the Comfy-Org files' "config" metadata)
    CONFIG_KEYS = ("hidden_size", "num_layers", "token_refiner_num_layers", "num_attention_heads",
                   "attention_head_dim", "ffn_hidden_size", "latents_dim", "audio_latents_dim", "patch_size",
                   "text_dim", "timestep_input_dim", "time_embed_hidden_size", "time_embed_dim", "rope_inv_freq_len",
                   "rope_theta", "norm_eps", "qk_norm_eps", "final_norm_eps", "adaln_curve_grid", "adaln_rank",
                   "pdd_steps", "pdd_sigmas")

    def __init__(self, hidden_size=5376, num_layers=50, token_refiner_num_layers=2, num_attention_heads=56,
                 attention_head_dim=128, ffn_hidden_size=14336, latents_dim=24, audio_latents_dim=32,
                 patch_size=(1, 2, 2), text_dim=5120, timestep_input_dim=256, time_embed_hidden_size=5376,
                 time_embed_dim=2688, rope_inv_freq_len=16, rope_theta=10000.0, norm_eps=1e-5, qk_norm_eps=1e-5,
                 final_norm_eps=1e-5, adaln_curve_grid=None, adaln_rank=None, pdd_steps=1, pdd_sigmas=None):
        """adaln_curve_grid: a pruned file's curve table (Comfy-Org's *_pruned_*). adaln_rank: a full checkpoint
        pruned on load (h3/loading.prune_adaln): the time embedder stays, its SiLU'd output is projected onto a
        rank-r basis and the AdaLN projections read the r coefficients plus a constant channel (r + 1 wide).
        audio_latents_dim None: no audio stream (MiniMax-H3-Image). pdd_steps / pdd_sigmas: the stacked per-step
        output heads and the pdd_steps + 1 decreasing sigmas they were distilled on (default: MiniMax-H3-Image's
        released grid for 6 heads, else the uniform base grid under the video shift, ComfyUI's)."""
        super().__init__()
        if tuple(patch_size) != (1, PATCH, PATCH):
            raise ValueError(f"MiniMax H3 patchifies 1x2x2, got {tuple(patch_size)}")
        if 6 * rope_inv_freq_len > attention_head_dim:
            raise ValueError("the rotary channels (6 x rope_inv_freq_len) exceed the head size")
        if adaln_curve_grid is not None and adaln_rank is not None:
            raise ValueError("a pruned curve table and a load-time AdaLN basis exclude each other")
        pdd_steps = int(pdd_steps or 1)
        audio_latents_dim = audio_latents_dim or None
        if pdd_steps > 1 and audio_latents_dim is not None:
            raise ValueError("a MiniMax H3 video + audio checkpoint with per-step (PDD) output heads, such as FastH3 "
                             "Omni, is not supported: only MiniMax-H3-Image's")
        if pdd_steps > 1:
            if pdd_sigmas is None:  # a file without the grid in its metadata: the released one for the released heads
                pdd_sigmas = (H3_IMAGE_PDD_SIGMAS if pdd_steps == len(H3_IMAGE_PDD_SIGMAS) - 1
                              else pdd_grid(pdd_steps, SHIFT_VIDEO))
            pdd_sigmas = [float(s) for s in pdd_sigmas]
            if len(pdd_sigmas) != pdd_steps + 1 or any(a <= b for a, b in zip(pdd_sigmas, pdd_sigmas[1:])):
                raise ValueError(f"pdd_sigmas must be {pdd_steps + 1} decreasing sigmas, got {pdd_sigmas}")
        else:
            pdd_sigmas = None
        self.config = dict(hidden_size=hidden_size, num_layers=num_layers,
                           token_refiner_num_layers=token_refiner_num_layers, num_attention_heads=num_attention_heads,
                           attention_head_dim=attention_head_dim, ffn_hidden_size=ffn_hidden_size,
                           latents_dim=latents_dim, audio_latents_dim=audio_latents_dim, patch_size=list(patch_size),
                           text_dim=text_dim, timestep_input_dim=timestep_input_dim,
                           time_embed_hidden_size=time_embed_hidden_size, time_embed_dim=time_embed_dim,
                           rope_inv_freq_len=rope_inv_freq_len, rope_theta=rope_theta, norm_eps=norm_eps,
                           qk_norm_eps=qk_norm_eps, final_norm_eps=final_norm_eps, adaln_curve_grid=adaln_curve_grid,
                           adaln_rank=adaln_rank, pdd_steps=pdd_steps, pdd_sigmas=pdd_sigmas)
        self.latent_channels = latents_dim
        self.has_audio = audio_latents_dim is not None
        self.audio_channels = audio_latents_dim or 0
        self.text_dim = text_dim
        self.hidden_size = hidden_size
        self.freq_dim = timestep_input_dim
        self.rope_freq_dim, self.rope_theta = rope_inv_freq_len, rope_theta
        self.pruned = adaln_curve_grid is not None
        self.adaln_rank = adaln_rank
        self.audio_frames = ONE_FRAME_AUDIO_LATENTS if self.has_audio else 0
        self.shift_video, self.shift_audio = SHIFT_VIDEO, SHIFT_AUDIO
        self.pdd_steps, self.pdd_sigmas = pdd_steps, pdd_sigmas
        self.gradient_checkpointing = False
        self.is_distilled = True  # the released checkpoints are CFG-distilled (no guidance: sample at CFG 1)
        # the audio VAE's encoding of 1600 zero samples, normalized: [4, 32] rows (left f0, f1, right f0, f1). Set by
        # the loader (h3/loading.py); None: zeros (logged once)
        self.audio_silence: torch.Tensor | None = None
        # [2, frames, 32]: a 15 s zero waveform's encoding, normalized, per channel (clips: h3/loading.py)
        self.audio_silence_long: torch.Tensor | None = None
        self.audio_noise_seed = 0  # the placeholder's noise: a fresh draw per forward, reproducible per run
        apply_silu = not self.pruned and adaln_rank is None
        t_dim = adaln_rank + 1 if adaln_rank is not None else time_embed_dim
        video_dim = latents_dim * PATCH * PATCH
        self.video_patch_proj = nn.Linear(video_dim, hidden_size, bias=True)
        if self.has_audio:
            self.audio_patch_proj = nn.Linear(audio_latents_dim, hidden_size, bias=True)
        self.condition_proj = nn.Linear(text_dim, hidden_size, bias=True)
        if self.pruned:
            self.register_buffer("adaln_t_table", torch.zeros(adaln_curve_grid, time_embed_dim))
            self.time_embedder = None
        else:
            self.time_embedder = nn.Module()
            self.time_embedder.proj_in = nn.Linear(timestep_input_dim, time_embed_hidden_size, bias=True)
            self.time_embedder.proj_out = nn.Linear(time_embed_hidden_size, time_embed_dim, bias=True)
        if adaln_rank is not None:
            self.register_buffer("adaln_basis", torch.zeros(time_embed_dim, adaln_rank))
            self.register_buffer("adaln_mean", torch.zeros(time_embed_dim))
        self.token_refiner = TokenRefiner(token_refiner_num_layers, hidden_size, num_attention_heads,
                                          attention_head_dim, ffn_hidden_size, norm_eps, qk_norm_eps, final_norm_eps)
        self.blocks = nn.ModuleList([
            DiTBlock(hidden_size, num_attention_heads, attention_head_dim, ffn_hidden_size, t_dim, norm_eps,
                     qk_norm_eps, apply_silu) for _ in range(num_layers)])
        self.final_layer = FinalLayer(hidden_size, t_dim, video_dim, audio_latents_dim, final_norm_eps, apply_silu,
                                      pdd_steps)

    @property
    def layers(self) -> nn.ModuleList:
        """The main blocks under the name the trainer uses (block selection, block swap, model split)."""
        return self.blocks

    def split_tail_modules(self) -> list[nn.Module]:
        """Modules that run after the last block (they follow it in a model split)."""
        return [self.final_layer]

    @classmethod
    def from_config(cls, config: dict) -> "MiniMaxH3Transformer":
        return cls(**{k: config[k] for k in cls.CONFIG_KEYS if k in config})

    def _run(self, block, *args):
        return run_block(self, checkpointed, block, *args)

    # ---- time
    def time_embedding(self, t: torch.Tensor) -> torch.Tensor:
        """[M] model times t = 1 - sigma in [0, 1] -> [M, t_dim]: the sinusoidal embedding (cos first, unscaled t, as
        diffusers' Timesteps(flip_sin_to_cos=True)) through the fp32 time MLP, or the pruned curve table, linearly
        interpolated over 1025 points of t (ComfyUI), or (load-time pruning) the SiLU'd embedding's coefficients on
        the basis with a trailing constant 1 (musubi-tuner's --prune_adaln)."""
        t = t.to(torch.float32)
        if self.pruned:
            table = self.adaln_t_table.to(device=t.device, dtype=torch.float32)
            pos = t.clamp(0.0, 1.0) * (table.shape[0] - 1)
            i0 = pos.floor().long().clamp(max=table.shape[0] - 2)
            return torch.lerp(table[i0], table[i0 + 1], (pos - i0.to(pos.dtype)).unsqueeze(1))
        te = self.time_embedder
        emb = te.proj_out(F.silu(te.proj_in(timestep_embedding(t, self.freq_dim).to(_wdtype(te.proj_in)))))
        if self.adaln_rank is not None:
            mean = self.adaln_mean.to(emb.device, torch.float32)
            coeff = (F.silu(emb.float()) - mean) @ self.adaln_basis.to(emb.device, torch.float32)
            return F.pad(coeff, (0, 1), value=1.0)
        return emb

    # ---- layout
    def audio_frames_for(self, latent_frames: int = 1) -> int:
        """Audio latent frames per channel beside a target of `latent_frames` video latent frames (0 without audio):
        the one-frame layout's 2 for a still, the clip's length at 40 per second for a clip."""
        if not self.has_audio:
            return 0
        if latent_frames <= 1:
            return self.audio_frames
        return audio_latent_frames(pixel_frames(latent_frames))

    def positions(self, text_lens: torch.Tensor, text_len: int, height: int, width: int,
                  latent_frames: int = 1) -> torch.Tensor:
        """[B, S + 4 + N, 3] float64 RoPE positions of [text | audio | video] (see the module docstring); without an
        audio stream [B, S + N, 3] of [text | image], diffusers' build_image_packed_sequence for a text-to-image
        request. A clip (latent_frames above 1) is diffusers' build_packed_sequence for t2va: its latent frames
        frame-major at the rotary times of temporal_positions from L, its audio rows audio_frames_for(T) per
        channel."""
        batch = text_lens.shape[0]
        frames = self.audio_frames_for(latent_frames)
        n_audio = frames * AUDIO_CHANNELS
        grid, w_axis = frame_grid(height, width)
        per_frame = grid.shape[0]
        n_video = per_frame * int(latent_frames)
        pos = torch.zeros(batch, text_len + n_audio + n_video, 3, dtype=torch.float64)
        pos[:, :text_len, 0] = torch.arange(text_len, dtype=torch.float64)
        cursor = text_lens.detach().to("cpu", torch.float64).view(batch, 1)
        a0, v0 = text_len, text_len + n_audio
        if n_audio:
            pos[:, a0:v0, 0] = cursor + torch.arange(frames, dtype=torch.float64).repeat(AUDIO_CHANNELS)[None]
            pos[:, a0:v0, 2] = torch.cat([torch.full((frames,), float(w_axis[0]), dtype=torch.float64),
                                          torch.full((frames,), float(w_axis[-1]), dtype=torch.float64)])[None]
        times = temporal_positions(latent_frames).repeat_interleave(per_frame)  # [T * N], 0 for a still
        pos[:, v0:, 0] = cursor + times[None]
        pos[:, v0:, 1:] = grid.repeat(int(latent_frames), 1)[None]
        return pos

    def audio_placeholder(self, sigma_a: torch.Tensor, batch: int, device, noise: torch.Tensor | None = None,
                          frames: int | None = None):
        """[B, 2 * frames, 32] fp32 (frames: audio latent frames per channel, default the one-frame layout's 2): the
        silence latent noised to each sample's audio sigma. A clip's silence is the first `frames` of each channel
        of the long silence latent (audio_silence_long, a 15 s zero waveform encoded once), else its still one
        repeated."""
        frames = self.audio_frames if frames is None else int(frames)
        n_audio = frames * AUDIO_CHANNELS
        silence = self.audio_silence
        if frames != self.audio_frames and silence is not None:
            silence = self._clip_silence(frames)
        if silence is None:
            if not getattr(self, "_warned_silence", False):
                import logging

                logging.getLogger("rulztrainer").warning(
                    "MiniMax H3: no silence latent was set; the audio placeholder is zeros (load the audio VAE)")
                self._warned_silence = True
            silence = torch.zeros(n_audio, self.audio_channels)
        silence = silence.to(device, torch.float32).reshape(1, n_audio, self.audio_channels)
        if noise is None:
            gen = torch.Generator().manual_seed(int(self.audio_noise_seed))
            self.audio_noise_seed = int(self.audio_noise_seed) + 1
            noise = torch.randn(batch, n_audio, self.audio_channels, generator=gen)
        s = sigma_a.to(device, torch.float32).view(-1, 1, 1)
        return (1.0 - s) * silence + s * noise.to(device, torch.float32)

    def _clip_silence(self, frames: int) -> torch.Tensor:
        """[2 * frames, 32] channel-major silence for a clip: the long silence latent's first frames per channel;
        without one (or a clip longer than it), the still silence's last frame of each channel repeated."""
        long = self.audio_silence_long
        if long is not None and long.shape[1] >= frames:
            return long[:, :frames].reshape(-1, long.shape[-1])
        still = self.audio_silence.reshape(AUDIO_CHANNELS, -1, self.audio_channels)
        return still[:, -1:].expand(AUDIO_CHANNELS, frames, self.audio_channels).reshape(-1, self.audio_channels)

    def pdd_weights(self, sigma: torch.Tensor, sigma_next=None) -> torch.Tensor | None:
        """[B, pdd_steps] head weights for a forward at `sigma` [B] (None without PDD heads): the interval holding each
        sigma (training), or the intervals the step to sigma_next spans (sampling; a number or [B])."""
        if self.pdd_steps <= 1:
            return None
        sig = sigma.detach().float().reshape(-1).tolist()
        if sigma_next is None:
            nxt = [None] * len(sig)
        else:
            nxt = torch.as_tensor(sigma_next, dtype=torch.float32).reshape(-1).expand(len(sig)).tolist()
        return torch.stack([pdd_head_weights(self.pdd_sigmas, *pdd_span(self.pdd_sigmas, s, n))
                            for s, n in zip(sig, nxt)])

    def forward(self, hidden_states: torch.Tensor, timestep, encoder_hidden_states: torch.Tensor,
                encoder_attention_mask: torch.Tensor | None = None, skip_layers=None,
                audio_states: torch.Tensor | None = None, return_audio: bool = False, sigma_next=None,
                token_keep: torch.Tensor | None = None):
        """timestep: the video noise level in 0..1000 (sigma * 1000). audio_states: [B, 4, 32] audio rows at the
        matching audio sigma (None: the noised silence placeholder). Returns the noise-ward velocity [B, 24, h, w]
        (fp32), and with return_audio also the audio rows' [B, 4, 32]. sigma_next (PDD heads only): the sigma a
        sampling step goes to, for the heads it spans; None is a training forward.

        A clip [B, 24, T, h, w] (T = 5n + 2 latent frames: clip samples, video clip training; H3 with its audio stream
        only) comes back in that shape, its audio rows 2 * audio_frames_for(T). The alignment taps read stills only.

        token_keep (background_kept, rulztrainer/thinning.py; training only: one still, batch 1, even grid): sorted
        image-token indices (row-major over the (h/2, w/2) token grid). Only those tokens run, each with its own RoPE
        position; the text (and P-H3's silent-audio rows, drawn as on a full forward) are untouched. The prediction
        is then the kept tokens' 4 cells each, as a [1, 24, 1, 4K] "image" in thinning.token_cells' order (token,
        then dy, then dx)."""
        skip_layers = frozenset(skip_layers or ())
        clip = hidden_states.ndim == 5
        keep = None
        if token_keep is not None:  # refused before anything is drawn (the placeholder's counter stays put)
            if hidden_states.shape[0] != 1:
                raise ValueError("token_keep (background_kept) runs one picture at a time: batch size 1")
            if clip:
                raise ValueError("token_keep (background_kept) thins stills only, not a clip")
            if hidden_states.shape[-2] % PATCH or hidden_states.shape[-1] % PATCH:
                raise ValueError("token_keep (background_kept) needs whole 2x2 tokens: an even latent grid")
            if return_audio or audio_states is not None:
                raise ValueError("token_keep (background_kept) runs on the silent-audio placeholder only")
            if getattr(getattr(self, "_rz_taps", None), "armed", False):
                raise RuntimeError("background_kept leaves image tokens out, so the attention taps' token layout does "
                                   "not hold: the settings that read them are refused with it (config.py)")
            keep = token_keep.to(device=hidden_states.device, dtype=torch.long).reshape(-1)
        if hidden_states.ndim not in (4, 5) or hidden_states.shape[1] != self.latent_channels:
            raise ValueError(f"hidden_states must be latents [B, {self.latent_channels}, H/16, W/16] or a clip "
                             f"[B, {self.latent_channels}, T, H/16, W/16]")
        if clip and not self.has_audio:
            raise ValueError("this model renders stills only (MiniMax-H3-Image): no clips")
        if encoder_hidden_states.ndim != 3 or encoder_hidden_states.shape[2] != self.text_dim:
            raise ValueError(f"encoder_hidden_states must be [B, S, {self.text_dim}]")
        n_frames = hidden_states.shape[2] if clip else 1
        if not clip:
            hidden_states = hidden_states.unsqueeze(2)  # one layout below: [B, C, T, h, w]
        batch, out_h, out_w = hidden_states.shape[0], hidden_states.shape[-2], hidden_states.shape[-1]
        if out_h % PATCH or out_w % PATCH:  # not a 32 px image (a probe size): padded to whole tokens and cropped
            # after, as ComfyUI's pad_to_patch_size does (circular); training buckets are multiples of 32 px
            hidden_states = F.pad(hidden_states, (0, out_w % PATCH, 0, out_h % PATCH, 0, 0), mode="circular")
        height, width = hidden_states.shape[-2:]
        device = hidden_states.device
        dtype = _wdtype(self.condition_proj)
        text_len = encoder_hidden_states.shape[1]
        audio_frames = self.audio_frames_for(n_frames)
        n_audio = audio_frames * AUDIO_CHANNELS

        sigma_v = torch.as_tensor(timestep, device=device, dtype=torch.float32).reshape(-1).expand(batch) / 1000.0
        if self.has_audio:
            sigma_a = audio_sigma(sigma_v, self.shift_video, self.shift_audio)
            temb = self.time_embedding(torch.cat([1.0 - sigma_v, 1.0 - sigma_a]))  # [2B, t_dim]: video, then audio
            if audio_states is None:
                audio_states = self.audio_placeholder(sigma_a, batch, device, frames=audio_frames)
            if audio_states.shape != (batch, n_audio, self.audio_channels):
                raise ValueError(f"audio_states must be [B, {n_audio}, {self.audio_channels}]")
        else:
            if audio_states is not None or return_audio:
                raise ValueError("this model has no audio stream (MiniMax-H3-Image)")
            temb = self.time_embedding(1.0 - sigma_v)  # [B, t_dim]: text and image rows run at the one time

        if encoder_attention_mask is not None:
            valid = encoder_attention_mask.to(device=device, dtype=torch.bool)
            text_lens = valid.sum(dim=1)
            padded = not bool(valid.all())
        else:
            valid, padded = None, False
            text_lens = torch.full((batch,), text_len, device=device, dtype=torch.long)
        n_video = n_frames * (height // PATCH) * (width // PATCH)
        if keep is not None:
            n_video = keep.numel()
        key_mask = txt_mask = None
        if padded:
            key_mask = torch.cat([valid, valid.new_ones(batch, n_audio + n_video)], dim=1)[:, None, None, :]
            txt_mask = valid[:, None, None, :]
        pos = self.positions(text_lens, text_len, height, width, n_frames).to(device)
        if keep is not None:  # the kept tokens' own positions, from the full grid's
            v0 = text_len + n_audio
            pos = torch.cat([pos[:, :v0], pos[:, v0:][:, keep]], dim=1)
        cos, sin = rope_tables(pos, inv_freq(self.rope_freq_dim, self.rope_theta, device))

        txt = self.token_refiner(self.condition_proj(encoder_hidden_states.to(device, dtype)), txt_mask)
        # frame-major rows, each frame row-major (diffusers' patchify_video_latents with a 1x2x2 patch)
        rows = patchify(hidden_states.transpose(1, 2).flatten(0, 1)).unflatten(0, (batch, n_frames)).flatten(1, 2)
        if keep is not None:
            rows = rows[:, keep]
        vid = self.video_patch_proj(rows.to(_wdtype(self.video_patch_proj))).to(txt.dtype)
        if self.has_audio:
            aud = self.audio_patch_proj(audio_states.to(device, _wdtype(self.audio_patch_proj))).to(txt.dtype)
            x = torch.cat([txt, aud, vid], dim=1)
            del aud
        else:
            x = torch.cat([txt, vid], dim=1)
        del rows, vid, txt  # copied into x: without gradients they would sit beside it through every block

        split = getattr(self, "split_devices", None)  # blocks may live on several devices (model split)
        taps = getattr(self, "_rz_taps", None)  # rulztrainer.alignment (training-only losses), on the latent cells
        if clip:
            taps = None
        if keep is not None and taps is not None:  # unarmed taps (armed ones were refused above): the kept tokens
            taps = None  # are no grid, so none is set, and the one a full forward left is cleared (an unarmed tap
            for blk in self.blocks:  # would else spread K tokens over that grid when K happens to match its size)
                blk.attn.rz_grid = None
        hp, wp = height // PATCH, width // PATCH
        if taps is not None:
            for blk in self.blocks:
                blk.attn.rz_grid = (text_len + n_audio, hp, wp)
        if taps is not None and taps.armed:
            taps.set_layout(0, (text_len + n_audio, height * width), (0, text_len), valid)

        def cells(rows):  # [B, N, D] token states -> [B, h * w, D], each token's state on its 4 cells
            return rows.unflatten(1, (hp, wp)).repeat_interleave(PATCH, 1).repeat_interleave(PATCH, 2).flatten(1, 2)
        for i, block in enumerate(self.blocks):
            if i in skip_layers:
                continue
            if split:
                bdev = _module_device(block)
                if bdev is not None and x.device != bdev:
                    x, temb, cos, sin = x.to(bdev), temb.to(bdev), cos.to(bdev), sin.to(bdev)
                    key_mask = key_mask.to(bdev) if key_mask is not None else None
            x = self._run(block, x, temb, cos, sin, key_mask, text_len, n_audio)
            if taps is not None and taps.armed and taps.recording and i in taps.hidden_layers:
                taps.record_hidden(i, cells(x[:, text_len + n_audio:]))

        if split:
            fdev = _module_device(self.final_layer)
            if fdev is not None and x.device != fdev:
                x, temb = x.to(fdev), temb.to(fdev)
        video, audio = self.final_layer(x, temb, text_len, n_audio, self.pdd_weights(sigma_v, sigma_next))
        if keep is not None:  # rows [1, K, (c, ph, pw)] -> [1, C, 1, 4K], cells ordered token, dy, dx
            k, c = keep.numel(), self.latent_channels
            return -video.float().reshape(1, k, c, PATCH, PATCH).permute(0, 2, 1, 3, 4).reshape(
                1, c, 1, PATCH * PATCH * k).to(device)
        if clip:  # frame-major rows -> [B, C, T, h, w]
            frames = unpatchify(video.float().unflatten(1, (n_frames, hp * wp)).flatten(0, 1), self.latent_channels,
                                height, width)
            out = -frames.unflatten(0, (batch, n_frames)).transpose(1, 2)[..., :out_h, :out_w].to(device)
        else:
            out = -unpatchify(video.float(), self.latent_channels, height, width)[:, :, :out_h, :out_w].to(device)
        if return_audio:
            return out, -audio.float().to(device)
        return out
