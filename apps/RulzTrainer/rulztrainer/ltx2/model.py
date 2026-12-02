"""Training port of Lightricks' LTX-2.3 audio-video transformer (ltx-core `LTXModel`), with the checkpoint's names.

Parameter names are the single file's names under `model.diffusion_model.`, so `load_state_dict` takes
`single_file.split_all_in_one(state)["transformer"]` as it is. The two embeddings connectors (and the text projection
before them) belong to the text side: `video_embeds` / `audio_embeds` are their outputs.

Two configurations are built: LTX-2.3 (the single file's metadata config: split RoPE in float64 frequencies, gated
attention, text cross-attention AdaLN with a timestep-dependent prompt modulation, biased feed-forwards) and LTX-2.5
(diffusers' LTX-2.5 config: the same blocks with a bias-free video feed-forward, the learned keyframe position
embedding `keyframes_abs_pos_embedding` (used only when a keyframe mask is passed: text-to-video never passes one) and
`perturbed_attn`, which adds no parameter and changes nothing without a perturbation mask: spatio-temporal guidance is
not ported). `from_config` takes either config and refuses anything else.

Timesteps: ltx-core's `Modality.timesteps` hold sigma (0..1) and its preprocessor multiplies them by
`timestep_scale_multiplier` (1000) before every AdaLN (transformer_args.py 199, 305, 427, 433). The trainer passes
`timestep` = sigma * 1000 already, so it goes to the AdaLNs as it is: the main and prompt modulation of both streams,
the a2v / v2a scale-shift, and (times av_ca_timestep_scale_multiplier / timestep_scale_multiplier = 1) the a2v / v2a
gates. Video and audio share the timestep (one sigma per sample).

Without audio (`audio=None`) the model does what ltx-core does when the audio modality is absent (model.py 503-504,
transformer_args.py 381-383, transformer.py 217-221 and 284-289): no audio stream, no a2v / v2a attention and none of
the audio or cross-modal AdaLNs; the video stream keeps its self-attention, its text cross-attention with the AdaLN
(query 6..8, prompt key / value table) and its feed-forward.

Block calling convention (gradient checkpointing, block swap and model splits wrap the blocks as they are):

    vx, ax = block(vx, ax, video, audio, cross)

    vx     [B, N_video, dim] video tokens            ax     [B, N_audio, audio_dim] audio tokens, or None
    video  (context [B, S, dim], text bias [B, 1, 1, S] or None, modulation [B, 1, 9 * dim] fp32,
            prompt modulation [B, 1, 2 * dim] fp32 or None (no prompt AdaLN: the static table alone), rope cos,
            rope sin [1, heads, N_video, head_dim / 2] fp32)
    audio  the same for the audio stream (audio_dim, audio heads), or None
    cross  (video a2v/v2a scale-shift [B, 1, 4 * dim], a2v gate [B, 1, dim], audio a2v/v2a scale-shift
            [B, 1, 4 * audio_dim], v2a gate [B, 1, audio_dim], video cross rope cos, sin, audio cross rope cos, sin),
           all fp32, or None (no audio)

Precision: the AdaLN embeddings, every modulation, the norms and the rotary rotation are computed in fp32 (the
residual adds too, cast back to the stream's dtype after each), the attention, feed-forward and projections in the
weights' dtype. ltx-core applies the RoPE and the modulation in the latent dtype; in fp32 the two are the same.
"""
from __future__ import annotations

import math
import re

import torch
import torch.nn.functional as F
from torch import nn

from ..attention import sdpa
from ..checkpointing import checkpointed
from ..compiling import thread_prepare
from ..lora import mark_text_inputs
from ..pan2.model import timestep_embedding, _wdtype, _module_device

VAE_SCALE = (8, 32, 32)  # video VAE (time, height, width) downsampling: SpatioTemporalScaleFactors.default()
AUDIO_SAMPLE_RATE, AUDIO_HOP, AUDIO_DOWNSAMPLE = 16000, 160, 4  # AudioPatchifier defaults (patchifiers.py 168-176)
# module names of the audio stream, a2v / v2a and their AdaLNs, and the video text keys / values
NON_IMAGE = re.compile(r'(^|\.)(audio_|av_ca_|video_to_audio_attn|scale_shift_table_a2v_ca_)|(^|\.)attn2\.to_[kv](\.|$)')


def _rms(x, eps):
    """rms_norm without a weight (ltx_core.utils.rms_norm), in fp32."""
    x = x.float()
    return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + eps)


class RMSNorm(nn.Module):
    """torch.nn.RMSNorm with a weight (the q / k norms), computed in fp32."""

    def __init__(self, dim, eps):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(dim))
        self.eps = eps

    def forward(self, x):
        return (_rms(x, self.eps) * self.weight.float()).to(x.dtype)


def _rotate(x, cos, sin):
    """Split RoPE (rope.py apply_split_rotary_emb) on [B, heads, T, head_dim]: the first half of each head's channels
    pairs with the second half."""
    a, b = x.float().chunk(2, dim=-1)
    return torch.cat((a * cos - b * sin, b * cos + a * sin), dim=-1).to(x.dtype)


class Attention(nn.Module):
    """ltx-core Attention (attention.py 482-590) with per-head gating: q / k RMS-normed over all heads, RoPE on q and
    k (k_pe for the keys when given), the output scaled per head by 2 * sigmoid(to_gate_logits(x))."""

    def __init__(self, query_dim, context_dim, heads, dim_head, eps):
        super().__init__()
        inner = heads * dim_head
        self.heads, self.dim_head = heads, dim_head
        self.q_norm, self.k_norm = RMSNorm(inner, eps), RMSNorm(inner, eps)
        self.to_q = nn.Linear(query_dim, inner)
        self.to_k = nn.Linear(context_dim, inner)
        self.to_v = nn.Linear(context_dim, inner)
        self.to_gate_logits = nn.Linear(query_dim, heads)
        self.to_out = nn.Sequential(nn.Linear(inner, query_dim), nn.Identity())

    def forward(self, x, context=None, mask=None, pe=None, k_pe=None):
        source = x if context is None else context
        q = self.q_norm(self.to_q(x)).unflatten(-1, (self.heads, -1)).transpose(1, 2)
        k = self.k_norm(self.to_k(source)).unflatten(-1, (self.heads, -1)).transpose(1, 2)
        v = self.to_v(source).unflatten(-1, (self.heads, -1)).transpose(1, 2)
        if pe is not None:
            q = _rotate(q, *pe)
            k = _rotate(k, *(pe if k_pe is None else k_pe))
        out = sdpa(q, k, v, None if mask is None else mask.to(q.dtype))  # [B, heads, T, head_dim]
        gate = 2.0 * torch.sigmoid(self.to_gate_logits(x).float())  # [B, T, heads]
        out = (out.transpose(1, 2).float() * gate.unsqueeze(-1)).flatten(2)
        return self.to_out(out.to(_wdtype(self.to_out[0])))


class GELUApprox(nn.Module):
    def __init__(self, dim_in, dim_out, bias=True):
        super().__init__()
        self.proj = nn.Linear(dim_in, dim_out, bias=bias)

    def forward(self, x):
        return F.gelu(self.proj(x), approximate="tanh")


class FeedForward(nn.Module):
    """feed_forward.py: Linear(dim, 4 dim) + tanh GELU, Linear(4 dim, dim); `net.0.proj` and `net.2` as in the file."""

    def __init__(self, dim, mult=4, bias=True):
        super().__init__()
        self.net = nn.Sequential(GELUApprox(dim, dim * mult, bias), nn.Identity(),
                                 nn.Linear(dim * mult, dim, bias=bias))

    def forward(self, x):
        return self.net(x)


class TimestepEmbedder(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.linear_1 = nn.Linear(256, dim)
        self.linear_2 = nn.Linear(dim, dim)


class _Emb(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.timestep_embedder = TimestepEmbedder(dim)


class AdaLayerNormSingle(nn.Module):
    """adaln.py / timestep_embedding.py: sinusoid(256, cos first) -> linear_1 -> SiLU -> linear_2 = the embedding;
    linear(SiLU(embedding)) = `coefficient` modulation rows. Both come back fp32."""

    def __init__(self, dim, coefficient):
        super().__init__()
        self.emb = _Emb(dim)
        self.linear = nn.Linear(dim, coefficient * dim)

    def forward(self, t):
        e = self.emb.timestep_embedder
        h = e.linear_1(timestep_embedding(t, 256).to(_wdtype(e.linear_1)))
        h = e.linear_2(F.silu(h).to(_wdtype(e.linear_2)))
        mod = self.linear(F.silu(h).to(_wdtype(self.linear)))
        return mod.float(), h.float()


def _table(rows, dim):
    """A per-block modulation table. ltx-core leaves them uninitialized (torch.empty: the checkpoint fills them);
    a random start like diffusers' keeps a freshly built model finite."""
    return nn.Parameter(torch.randn(rows, dim) / dim ** 0.5)


class Block(nn.Module):
    """BasicAVTransformerBlock (transformer.py 24-375) for the 2.3 configuration: 9-row AdaLN tables (self-attention
    0-2, feed-forward 3-5, text query 6-8, each shift, scale, gate), a 2-row prompt key / value table (shift, scale)
    and 5-row a2v / v2a tables (a2v scale, shift, v2a scale, shift, gate)."""

    def __init__(self, dim, heads, d_head, context_dim, audio_dim, audio_heads, audio_d_head, audio_context_dim, eps,
                 ff_bias=True, audio_ff_bias=True):
        super().__init__()
        self.eps = eps
        self.attn1 = Attention(dim, dim, heads, d_head, eps)
        self.attn2 = Attention(dim, context_dim, heads, d_head, eps)
        self.ff = FeedForward(dim, bias=ff_bias)
        self.scale_shift_table = _table(9, dim)
        self.audio_attn1 = Attention(audio_dim, audio_dim, audio_heads, audio_d_head, eps)
        self.audio_attn2 = Attention(audio_dim, audio_context_dim, audio_heads, audio_d_head, eps)
        self.audio_ff = FeedForward(audio_dim, bias=audio_ff_bias)
        self.audio_scale_shift_table = _table(9, audio_dim)
        # Q: video, K/V: audio; and Q: audio, K/V: video, both with the audio heads
        self.audio_to_video_attn = Attention(dim, audio_dim, audio_heads, audio_d_head, eps)
        self.video_to_audio_attn = Attention(audio_dim, dim, audio_heads, audio_d_head, eps)
        self.scale_shift_table_a2v_ca_audio = _table(5, audio_dim)
        self.scale_shift_table_a2v_ca_video = _table(5, dim)
        self.prompt_scale_shift_table = _table(2, dim)
        self.audio_prompt_scale_shift_table = _table(2, audio_dim)

    @property
    def q_proj(self):
        return self.attn1.to_q

    def _stream_attention(self, x, args, attn1, attn2, table, prompt_table):
        """Self-attention and the text cross-attention of one stream (transformer.py 223-281, 378-404)."""
        context, mask, mod, prompt, cos, sin = args
        m = table.float() + mod.unflatten(-1, (9, -1))  # [B, 1, 9, dim]
        y = (_rms(x, self.eps) * (1 + m[:, :, 1]) + m[:, :, 0]).to(x.dtype)
        x = (x.float() + attn1(y, pe=(cos, sin)).float() * m[:, :, 2]).to(x.dtype)
        if prompt is None:  # no prompt AdaLN (use_prompt_adaln_single false): the static per-block table alone
            kv = prompt_table.float()[None, None]  # [1, 1, 2, dim]: shift, scale
        else:
            kv = prompt_table.float() + prompt.unflatten(-1, (2, -1))  # [B, 1, 2, dim]: shift, scale
        y = (_rms(x, self.eps) * (1 + m[:, :, 7]) + m[:, :, 6]).to(x.dtype)
        context = (context.float() * (1 + kv[:, :, 1]) + kv[:, :, 0]).to(x.dtype)
        return (x.float() + attn2(y, context, mask=mask).float() * m[:, :, 8]).to(x.dtype)

    def _feed_forward(self, x, mod, table, ff):
        m = table.float()[3:6] + mod.unflatten(-1, (9, -1))[:, :, 3:6]
        y = (_rms(x, self.eps) * (1 + m[:, :, 1]) + m[:, :, 0]).to(x.dtype)
        return (x.float() + ff(y).float() * m[:, :, 2]).to(x.dtype)

    def forward(self, vx, ax, video, audio=None, cross=None):
        vx = self._stream_attention(vx, video, self.attn1, self.attn2, self.scale_shift_table,
                                    self.prompt_scale_shift_table)
        if ax is not None:
            ax = self._stream_attention(ax, audio, self.audio_attn1, self.audio_attn2, self.audio_scale_shift_table,
                                        self.audio_prompt_scale_shift_table)
            # a2v and v2a both read the streams as they were before either cross attention (transformer.py 284-355)
            v_ss, v_gate, a_ss, a_gate, vc_cos, vc_sin, ac_cos, ac_sin = cross
            tv, ta = self.scale_shift_table_a2v_ca_video.float(), self.scale_shift_table_a2v_ca_audio.float()
            vm = tv[:4] + v_ss.unflatten(-1, (4, -1))  # [B, 1, 4, dim]: a2v scale, shift, v2a scale, shift
            am = ta[:4] + a_ss.unflatten(-1, (4, -1))
            vn, an = _rms(vx, self.eps), _rms(ax, self.eps)
            q = (vn * (1 + vm[:, :, 0]) + vm[:, :, 1]).to(vx.dtype)
            kv = (an * (1 + am[:, :, 0]) + am[:, :, 1]).to(ax.dtype)
            a2v = self.audio_to_video_attn(q, kv, pe=(vc_cos, vc_sin), k_pe=(ac_cos, ac_sin))
            q = (an * (1 + am[:, :, 2]) + am[:, :, 3]).to(ax.dtype)
            kv = (vn * (1 + vm[:, :, 2]) + vm[:, :, 3]).to(vx.dtype)
            v2a = self.video_to_audio_attn(q, kv, pe=(ac_cos, ac_sin), k_pe=(vc_cos, vc_sin))
            vx = (vx.float() + a2v.float() * (tv[4] + v_gate)).to(vx.dtype)
            ax = (ax.float() + v2a.float() * (ta[4] + a_gate)).to(ax.dtype)
        vx = self._feed_forward(vx, video[2], self.scale_shift_table, self.ff)
        if ax is not None:
            ax = self._feed_forward(ax, audio[2], self.audio_scale_shift_table, self.audio_ff)
        return vx, ax


def rope_tables(bounds, max_pos, dim, heads, theta, double_precision):
    """precompute_freqs_cis (rope.py 85-230, split type, middle of each patch's bounds): `bounds` [N, axes, 2] fp32
    -> (cos, sin) [1, heads, N, dim / heads / 2] fp32. Frequencies theta ** linspace(0, 1) * pi / 2 (float64 when the
    config's frequencies_precision is float64), axis-interleaved, padded at the front with cos 1 / sin 0."""
    pos = (bounds[..., 0] + bounds[..., 1]) / 2.0
    frac = torch.stack([pos[:, i] / max_pos[i] for i in range(pos.shape[1])], dim=-1)  # [N, axes]
    axes = frac.shape[-1]
    dtype = torch.float64 if double_precision else torch.float32
    grid = torch.pow(theta, torch.linspace(0.0, 1.0, dim // (2 * axes), dtype=dtype, device=bounds.device))
    grid = (grid * math.pi / 2).to(torch.float32)
    freqs = (grid * (frac.unsqueeze(-1) * 2 - 1)).transpose(-1, -2).flatten(-2)  # [N, axes * F]
    pad = dim // 2 - freqs.shape[-1]
    cos, sin = freqs.cos(), freqs.sin()
    if pad:
        cos = torch.cat((torch.ones_like(cos[:, :pad]), cos), dim=-1)
        sin = torch.cat((torch.zeros_like(sin[:, :pad]), sin), dim=-1)
    n = bounds.shape[0]
    return tuple(z.reshape(n, heads, -1).transpose(0, 1).unsqueeze(0) for z in (cos, sin))


def video_bounds(frames, height, width, fps, device, causal=True):
    """[N, 3, 2] pixel bounds of the latent patches (tools.py 131-173, patchifiers.py 64-164): latent cells times the
    VAE scale, the time axis shifted for the causal first frame (+1 - 8, clamped at 0) and divided by fps."""
    grids = torch.meshgrid(*(torch.arange(n, device=device) for n in (frames, height, width)), indexing="ij")
    starts = torch.stack([g.reshape(-1) * s for g, s in zip(grids, VAE_SCALE)], dim=1)  # [N, 3]
    bounds = torch.stack((starts, starts + torch.tensor(VAE_SCALE, device=device)), dim=-1)  # [N, 3, 2]
    if causal:
        bounds[:, 0] = (bounds[:, 0] + 1 - VAE_SCALE[0]).clamp(min=0)
    bounds = bounds.float()
    bounds[:, 0] = bounds[:, 0] / fps
    return bounds


def audio_bounds(frames, device):
    """[N, 1, 2] start / end seconds of the audio latents (patchifiers.py 209-278): mel frame = latent * 4, shifted
    for causal alignment (+1 - 4, clamped at 0), times hop 160 / 16 kHz."""
    def seconds(start):
        mel = torch.arange(start, start + frames, dtype=torch.float32, device=device) * AUDIO_DOWNSAMPLE
        return (mel + 1 - AUDIO_DOWNSAMPLE).clip(min=0) * AUDIO_HOP / AUDIO_SAMPLE_RATE
    return torch.stack((seconds(0), seconds(1)), dim=-1).unsqueeze(1)


def _move(obj, device):
    if obj is None:
        return None
    if isinstance(obj, tuple):
        return tuple(_move(o, device) for o in obj)
    return obj.to(device)


class LtxTransformer(nn.Module):
    CONFIG_KEYS = ('num_attention_heads', 'attention_head_dim', 'in_channels', 'out_channels', 'num_layers',
                   'cross_attention_dim', 'norm_eps', 'positional_embedding_theta', 'positional_embedding_max_pos',
                   'timestep_scale_multiplier', 'av_ca_timestep_scale_multiplier', 'audio_num_attention_heads',
                   'audio_attention_head_dim', 'audio_in_channels', 'audio_out_channels', 'audio_cross_attention_dim',
                   'audio_positional_embedding_max_pos', 'frequencies_precision', 'causal_temporal_positioning',
                   'ff_bias', 'audio_ff_bias', 'use_prompt_adaln_single', 'use_keyframes_abs_pos_embedding',
                   'perturbed_attn')
    # what the 2.3 port supports, and its value in model_configurator.py when the config leaves the key out
    REQUIRED = (('rope_type', 'split', 'split'), ('apply_gated_attention', True, False),
                ('cross_attention_adaln', True, False), ('use_prompt_adaln_single', True, True),
                ('ff_bias', True, True), ('audio_ff_bias', True, True), ('use_middle_indices_grid', True, True),
                ('use_keyframes_abs_pos_embedding', False, False), ('positional_embedding_type', 'rope', 'rope'))
    # LTX-2.5's diffusers config (the transformer_full/ folder): what the port supports, with diffusers' defaults for a
    # key the config leaves out. The rest of the config's keys name the same numbers as the 2.3 metadata config does
    # (from_diffusers_config)
    REQUIRED_25 = (('rope_type', 'split', 'interleaved'), ('gated_attn', True, False), ('cross_attn_mod', True, False),
                   ('audio_gated_attn', True, False), ('audio_cross_attn_mod', True, False),
                   ('use_prompt_embeddings', False, True), ('qk_norm', 'rms_norm_across_heads', 'rms_norm_across_heads'),
                   ('activation_fn', 'gelu-approximate', 'gelu-approximate'), ('attention_bias', True, True),
                   ('attention_out_bias', True, True), ('norm_elementwise_affine', False, False),
                   ('patch_size', 1, 1), ('patch_size_t', 1, 1), ('audio_patch_size', 1, 1),
                   ('audio_patch_size_t', 1, 1), ('audio_ff_bias', True, True),
                   ('vae_scale_factors', [8, 32, 32], [8, 32, 32]), ('audio_scale_factor', 4, 4),
                   ('audio_sampling_rate', 16000, 16000), ('audio_hop_length', 160, 160))

    def __init__(self, num_attention_heads=32, attention_head_dim=128, in_channels=128, out_channels=128,
                 num_layers=48, cross_attention_dim=4096, norm_eps=1e-6, positional_embedding_theta=10000.0,
                 positional_embedding_max_pos=(20, 2048, 2048), timestep_scale_multiplier=1000,
                 av_ca_timestep_scale_multiplier=1000, audio_num_attention_heads=32, audio_attention_head_dim=64,
                 audio_in_channels=128, audio_out_channels=128, audio_cross_attention_dim=2048,
                 audio_positional_embedding_max_pos=(20,), frequencies_precision='float64',
                 causal_temporal_positioning=True, ff_bias=True, audio_ff_bias=True, use_prompt_adaln_single=True,
                 use_keyframes_abs_pos_embedding=False, perturbed_attn=False):
        super().__init__()
        if num_attention_heads != audio_num_attention_heads:  # model_configurator.py 43 checks the same
            raise ValueError('LTX-2 needs the same number of video and audio attention heads')
        dim, audio_dim = num_attention_heads * attention_head_dim, audio_num_attention_heads * audio_attention_head_dim
        self.config = dict(num_attention_heads=num_attention_heads, attention_head_dim=attention_head_dim,
                           in_channels=in_channels, out_channels=out_channels, num_layers=num_layers,
                           cross_attention_dim=cross_attention_dim, norm_eps=norm_eps,
                           positional_embedding_theta=positional_embedding_theta,
                           positional_embedding_max_pos=list(positional_embedding_max_pos),
                           timestep_scale_multiplier=timestep_scale_multiplier,
                           av_ca_timestep_scale_multiplier=av_ca_timestep_scale_multiplier,
                           audio_num_attention_heads=audio_num_attention_heads,
                           audio_attention_head_dim=audio_attention_head_dim, audio_in_channels=audio_in_channels,
                           audio_out_channels=audio_out_channels, audio_cross_attention_dim=audio_cross_attention_dim,
                           audio_positional_embedding_max_pos=list(audio_positional_embedding_max_pos),
                           frequencies_precision=frequencies_precision,
                           causal_temporal_positioning=causal_temporal_positioning, ff_bias=ff_bias,
                           audio_ff_bias=audio_ff_bias, use_prompt_adaln_single=use_prompt_adaln_single,
                           use_keyframes_abs_pos_embedding=use_keyframes_abs_pos_embedding,
                           perturbed_attn=perturbed_attn)
        self.has_prompt_adaln = bool(use_prompt_adaln_single)
        self.hidden_size, self.audio_hidden_size, self.eps = dim, audio_dim, norm_eps
        self.heads, self.audio_heads = num_attention_heads, audio_num_attention_heads
        self.latent_channels, self.audio_channels, self.text_dim = out_channels, audio_out_channels, cross_attention_dim
        self.audio_text_dim = audio_cross_attention_dim
        self.gradient_checkpointing = False
        self.patchify_proj = nn.Linear(in_channels, dim)
        if use_keyframes_abs_pos_embedding:  # zero at the start, as diffusers builds it; text-to-video never uses it
            self.keyframes_abs_pos_embedding = nn.Parameter(torch.zeros(1, dim))
        self.adaln_single = AdaLayerNormSingle(dim, 9)
        if self.has_prompt_adaln:
            self.prompt_adaln_single = AdaLayerNormSingle(dim, 2)
        self.scale_shift_table = nn.Parameter(torch.randn(2, dim) / dim ** 0.5)
        self.norm_out = nn.LayerNorm(dim, eps=norm_eps, elementwise_affine=False)
        self.proj_out = nn.Linear(dim, out_channels)
        self.audio_patchify_proj = nn.Linear(audio_in_channels, audio_dim)
        self.audio_adaln_single = AdaLayerNormSingle(audio_dim, 9)
        if self.has_prompt_adaln:
            self.audio_prompt_adaln_single = AdaLayerNormSingle(audio_dim, 2)
        self.audio_scale_shift_table = nn.Parameter(torch.randn(2, audio_dim) / audio_dim ** 0.5)
        self.audio_norm_out = nn.LayerNorm(audio_dim, eps=norm_eps, elementwise_affine=False)
        self.audio_proj_out = nn.Linear(audio_dim, audio_out_channels)
        self.av_ca_video_scale_shift_adaln_single = AdaLayerNormSingle(dim, 4)
        self.av_ca_audio_scale_shift_adaln_single = AdaLayerNormSingle(audio_dim, 4)
        self.av_ca_a2v_gate_adaln_single = AdaLayerNormSingle(dim, 1)
        self.av_ca_v2a_gate_adaln_single = AdaLayerNormSingle(audio_dim, 1)
        self.transformer_blocks = nn.ModuleList([
            Block(dim, num_attention_heads, attention_head_dim, cross_attention_dim, audio_dim,
                  audio_num_attention_heads, audio_attention_head_dim, audio_cross_attention_dim, norm_eps, ff_bias,
                  audio_ff_bias)
            for _ in range(num_layers)])

    @classmethod
    def from_config(cls, config):
        """From the transformer section of the single file's metadata config (single_file.config_from_metadata: LTX-2.3)
        or from a diffusers transformer config (LTX-2.5's transformer_full/config.json), told apart by its keys."""
        if 'gated_attn' in config or 'pos_embed_max_pos' in config or 'cross_attn_mod' in config:
            return cls.from_diffusers_config(config)
        for key, want, default in cls.REQUIRED:
            if config.get(key, default) != want:
                raise ValueError(f'LTX transformer config {key}={config.get(key, default)!r} is not supported '
                                 f'(only LTX-2.3: {key}={want!r})')
        # a key the config leaves out takes model_configurator.py's default (lines 64, 66), not this class's
        config = {'av_ca_timestep_scale_multiplier': 1, 'frequencies_precision': 'float32', **config}
        return cls(**{k: config[k] for k in cls.CONFIG_KEYS if k in config})

    @classmethod
    def from_diffusers_config(cls, config):
        """From a diffusers LTX2VideoTransformer3DModel config (LTX-2.5's transformer_full/config.json): the same
        numbers under diffusers' names (rope_theta, pos_embed_max_pos with base_height / base_width,
        cross_attn_timestep_scale_multiplier, rope_double_precision, causal_offset), plus the 2.5 flags ff_bias,
        use_keyframes_abs_pos_embedding, perturbed_attn and use_prompt_adaln_single. Anything this port does not build
        is refused."""
        d = dict(config)
        for key, want, default in cls.REQUIRED_25:
            got = d.get(key, default)
            if isinstance(want, list):
                got = list(got) if isinstance(got, (list, tuple)) else got
            if got != want:
                raise ValueError(f'LTX transformer config {key}={got!r} is not supported (only {key}={want!r})')
        if int(d.get('causal_offset', 1)) not in (0, 1):
            raise ValueError(f'LTX transformer config causal_offset={d["causal_offset"]!r} is not supported (0 or 1)')
        heads, audio_in = d.get('num_attention_heads', 32), d.get('audio_in_channels', 128)
        return cls(
            num_attention_heads=heads, attention_head_dim=d.get('attention_head_dim', 128),
            in_channels=d.get('in_channels', 128), out_channels=d.get('out_channels') or d.get('in_channels', 128),
            num_layers=d.get('num_layers', 48), cross_attention_dim=d.get('cross_attention_dim', 4096),
            norm_eps=d.get('norm_eps', 1e-6), positional_embedding_theta=d.get('rope_theta', 10000.0),
            positional_embedding_max_pos=(d.get('pos_embed_max_pos', 20), d.get('base_height', 2048),
                                          d.get('base_width', 2048)),
            timestep_scale_multiplier=d.get('timestep_scale_multiplier', 1000),
            av_ca_timestep_scale_multiplier=d.get('cross_attn_timestep_scale_multiplier', 1000),
            audio_num_attention_heads=d.get('audio_num_attention_heads', 32),
            audio_attention_head_dim=d.get('audio_attention_head_dim', 64), audio_in_channels=audio_in,
            audio_out_channels=d.get('audio_out_channels') or audio_in,
            audio_cross_attention_dim=d.get('audio_cross_attention_dim', 2048),
            audio_positional_embedding_max_pos=(d.get('audio_pos_embed_max_pos', 20),),
            frequencies_precision='float64' if d.get('rope_double_precision', True) else 'float32',
            causal_temporal_positioning=bool(int(d.get('causal_offset', 1))), ff_bias=d.get('ff_bias', True),
            audio_ff_bias=d.get('audio_ff_bias', True),
            use_prompt_adaln_single=d.get('use_prompt_adaln_single', True),
            use_keyframes_abs_pos_embedding=d.get('use_keyframes_abs_pos_embedding', False),
            perturbed_attn=d.get('perturbed_attn', False))

    @property
    def layers(self):
        return self.transformer_blocks

    def split_tail_modules(self):
        return [self.norm_out, self.proj_out, self.audio_norm_out, self.audio_proj_out]

    def non_image_modules(self):
        """The layers that never take the video tokens alone as their input: everything of the audio stream, a2v
        and v2a (their keys and values or queries are audio) and the a2v / v2a AdaLNs, and the video text
        cross-attention's keys / values. Looked up by name on every call, so a LoRA wrapping a layer is found."""
        return [m for name, m in self.named_modules() if NON_IMAGE.search(name)]

    def _run(self, block, *args):
        thread_prepare()
        if self.gradient_checkpointing and self.training and torch.is_grad_enabled() and not getattr(block, 'keep_activations', False):
            return checkpointed(self, block, *args)
        return block(*args)

    def _head(self, x, table, emb, norm, proj):
        """_process_output (model.py 469-488): LayerNorm, then shift / scale from the table plus the embedding."""
        table = table.to(x.device).float()
        emb = emb.to(x.device)
        shift, scale = table[0] + emb[:, None], table[1] + emb[:, None]
        y = F.layer_norm(x.float(), (x.shape[-1],), eps=norm.eps) * (1 + scale) + shift
        return proj(y.to(_wdtype(proj))).float()

    def _text_bias(self, mask, dtype):
        """The text mask as an additive bias [B, 1, 1, S] (transformer_args.py 221-228). A float mask is read as 0 / 1
        here (ltx-core would take a float mask as a bias already)."""
        if mask is None:
            return None
        keep = mask > 0.5 if torch.is_floating_point(mask) else mask.bool()
        bias = torch.zeros(keep.shape, dtype=dtype, device=keep.device).masked_fill(~keep, torch.finfo(dtype).min)
        return bias[:, None, None, :]

    def forward(self, video, timestep, video_embeds, video_mask=None, audio=None, audio_embeds=None, fps=24.0,
                return_audio=False, skip_layers=None, keyframes_mask=None):
        """video [B, 128, T, H, W] latents ([B, 128, H, W]: a still, T = 1), timestep [B] = sigma * 1000,
        video_embeds [B, S, 4096] and video_mask [B, S] (bool or 0 / 1: the connector's mask, used for the audio
        text too), audio [B, t, 128] patchified audio latents or None, audio_embeds [B, S, 2048].
        Returns the video velocity like `video` (fp32); with audio (or return_audio) the tuple (video, audio
        [B, t, 128] or None).

        video_embeds may also be the trainer's cached concatenation [B, S, 4096 + 2048] (the video connector's output,
        then the audio connector's) with audio_embeds None: it is split here, so every caller that passes the cached
        features as they are (the training step, probes, sweeps, the sampler) reaches both streams' texts.

        keyframes_mask [B, N_video, 1] (LTX-2.5 only; nothing in the trainer passes one): the tokens that encode a
        single pixel frame get the learned `keyframes_abs_pos_embedding` added after the input projection, as
        diffusers does."""
        if audio_embeds is None and video_embeds.shape[-1] == self.text_dim + self.audio_text_dim:
            video_embeds, audio_embeds = video_embeds.split([self.text_dim, self.audio_text_dim], dim=-1)
        still = video.ndim == 4
        if still:
            video = video.unsqueeze(2)
        device = video.device
        batch, _, frames, height, width = video.shape
        cfg = self.config
        t = torch.as_tensor(timestep, device=device, dtype=torch.float32).reshape(-1).expand(batch)
        vx = self.patchify_proj(video.flatten(2).transpose(1, 2).to(_wdtype(self.patchify_proj)))
        if keyframes_mask is not None and cfg['use_keyframes_abs_pos_embedding']:
            marker = (keyframes_mask.to(device) > 0).to(vx.dtype)
            vx = vx + marker * self.keyframes_abs_pos_embedding.to(vx.dtype)
        v_mod, v_emb = self.adaln_single(t)
        v_prompt = self.prompt_adaln_single(t)[0][:, None] if self.has_prompt_adaln else None
        double = cfg['frequencies_precision'] == 'float64'
        theta = cfg['positional_embedding_theta']
        vb = video_bounds(frames, height, width, fps, device, cfg['causal_temporal_positioning'])
        v_cos, v_sin = rope_tables(vb, cfg['positional_embedding_max_pos'], self.hidden_size, self.heads, theta, double)
        bias = self._text_bias(None if video_mask is None else video_mask.to(device), vx.dtype)
        context = video_embeds.to(device)
        video_args = (context, bias, v_mod[:, None], v_prompt, v_cos, v_sin)
        ax = audio_args = cross = a_emb = None
        if audio is not None:
            ax = self.audio_patchify_proj(audio.to(device, _wdtype(self.audio_patchify_proj)))
            a_mod, a_emb = self.audio_adaln_single(t)
            a_prompt = self.audio_prompt_adaln_single(t)[0][:, None] if self.has_prompt_adaln else None
            ab = audio_bounds(audio.shape[1], device)
            a_cos, a_sin = rope_tables(ab, cfg['audio_positional_embedding_max_pos'], self.audio_hidden_size,
                                       self.audio_heads, theta, double)
            audio_args = (audio_embeds.to(device), bias, a_mod[:, None], a_prompt, a_cos, a_sin)
            # a2v / v2a: scale-shift from the stream's own timestep, the gate from the other stream's sigma
            # (transformer_args.py 415-438); the streams share it
            gate_t = t * (cfg['av_ca_timestep_scale_multiplier'] / cfg['timestep_scale_multiplier'])
            cross_max = [max(cfg['positional_embedding_max_pos'][0], cfg['audio_positional_embedding_max_pos'][0])]
            dim = cfg['audio_cross_attention_dim']  # the a2v / v2a attention width (audio heads x audio head dim)
            vc = rope_tables(vb[:, :1], cross_max, dim, self.audio_heads, theta, double)
            ac = rope_tables(ab, cross_max, dim, self.audio_heads, theta, double)
            cross = (self.av_ca_video_scale_shift_adaln_single(t)[0][:, None],
                     self.av_ca_a2v_gate_adaln_single(gate_t)[0][:, None],
                     self.av_ca_audio_scale_shift_adaln_single(t)[0][:, None],
                     self.av_ca_v2a_gate_adaln_single(gate_t)[0][:, None], *vc, *ac)
        taps = getattr(self, '_rz_taps', None)
        if taps is not None:
            # no token layout yet (taps.layout stays None): Keel's face tap and Hull's region gains stay off on LTX;
            # the audio and cross-modal layers and the text keys / values are marked as never image tokens
            mark_text_inputs(self.non_image_modules())
        for i, block in enumerate(self.transformer_blocks):
            if i in (skip_layers or ()):
                continue
            if getattr(self, 'split_devices', None):
                bdev = _module_device(block)
                if bdev is not None and vx.device != bdev:
                    vx, ax, video_args, audio_args, cross = _move((vx, ax, video_args, audio_args, cross), bdev)
            vx, ax = self._run(block, vx, ax, video_args, audio_args, cross)
        out = self._head(vx, self.scale_shift_table, v_emb, self.norm_out, self.proj_out)
        out = out.reshape(batch, frames, height, width, -1).permute(0, 4, 1, 2, 3).to(device)
        if still:
            out = out.squeeze(2)
        if ax is None and not return_audio:
            return out
        audio_out = None if ax is None else self._head(ax, self.audio_scale_shift_table, a_emb, self.audio_norm_out,
                                                       self.audio_proj_out).to(device)
        return out, audio_out


LTXTransformer = LtxTransformer
