"""Anima (CircleStone Labs): the Cosmos-Predict2 MiniTrainDIT with its LLM adapter, for training in RulzTrainer's
conventions.

Ported from kohya-ss/sd-scripts `library/anima_models.py` (commit 88ff6b5, Apache-2.0; the original code is NVIDIA's
Cosmos-Predict2, Copyright NVIDIA CORPORATION & AFFILIATES, Apache-2.0). What changed:
  - the module and parameter names are the released file's with its `net.` / `model.diffusion_model.` prefix stripped
    (blocks.N.self_attn.q_proj, blocks.N.cross_attn.*, blocks.N.mlp.layer1 / layer2, blocks.N.adaln_modulation_*,
    x_embedder.proj.1, t_embedder.1.linear_1 / linear_2, t_embedding_norm, final_layer.*, llm_adapter.*), so a stripped
    state dict loads with strict key checking, and LoRA module names come out `blocks.N.self_attn.q_proj` (kohya's
    `lora_unet_blocks_N_self_attn_q_proj`). The RoPE tables are computed per forward on the input's device and are not
    buffers: the file has none (the original registered them persistent and ComfyUI's file leaves them out);
  - sd-scripts' block swap, offloader, attention backends and its own checkpointing are gone: attention is
    rulztrainer.attention.sdpa, blocks run through rulztrainer.checkpointing like the other families;
  - the forward takes what the trainer and sampler give every family (see AnimaTransformer.forward): the 2x2-patchified
    Qwen-Image latents [B, 64, H/16, W/16], sigma * 1000, and the *cached* text context (the LLM adapter's output),
    and returns the velocity (noise - x0) in the input's layout. The adapter is not run inside the forward: it is
    never trained, so its output is cached (adapter_context makes it);
  - the text context is padded to exactly 512 rows with zeros and is attended unmasked, as ComfyUI and sd-scripts feed
    the DiT (the zero rows are part of the softmax);
  - the original's autocast wrapper in the RMSNorms is gone (it changed nothing: autocast does not touch these ops);
    so is its fp16 path (fp32 residual stream and AdaLN under autocast), which only works inside a global fp16
    autocast: RulZ trains bf16 / fp32. The timestep's sinusoid is made in fp32 and cast to the weight dtype, where the
    reference keeps the sigma's own dtype (bf16 in sampling), which rounds the sigma.

Timestep and target (verified in sd-scripts anima_train.py / anima_train_network.py and anima_train_utils.do_sample, and
Fizgig's anima/driver.py): the model's time input is sigma in [0, 1] (`timesteps / 1000.0`), x_t = (1 - sigma) x0 +
sigma noise, and the output is the velocity noise - x0 (sampling steps x + (sigma_next - sigma) * output). So the
facade divides the trainer's sigma * 1000 by 1000 and returns the output unchanged.
"""
from __future__ import annotations

import fnmatch
import math

import torch
import torch.nn.functional as F
from torch import nn

from ..attention import sdpa
from ..checkpointing import checkpointed
from ..compiling import thread_prepare
from .single_file import strip_prefix

PATCH = 2
TEXT_ROWS = 512  # the DiT's text context length: every caption is zero-padded to this many rows
SIGMA_SCALE = 1000.0

# Fizgig's DIT_CONFIG (the released Anima Base / Turbo values; the 2.9B preview has num_blocks 40). The adapter's sizes
# are options only so tests can build a tiny one; the released adapter is source 1024, model 1024, 6 layers, 16 heads,
# T5's 32128 tokens.
ANIMA_CONFIG = dict(
    max_img_h=512, max_img_w=512, max_frames=128, in_channels=16, out_channels=16, model_channels=2048,
    num_blocks=28, num_heads=16, mlp_ratio=4.0, crossattn_emb_channels=1024, adaln_lora_dim=256,
    rope_h_extrapolation_ratio=4.0, rope_w_extrapolation_ratio=4.0, rope_t_extrapolation_ratio=1.0,
    adapter_source_dim=1024, adapter_model_dim=1024, adapter_layers=6, adapter_heads=16, adapter_vocab=32128,
)
# What the released models fix (patch 2, no temporal patch, the padding-mask channel, AdaLN-LoRA, no fps modulation,
# the LLM adapter): kept visible in `config`, refused when overridden.
FIXED_CONFIG = dict(patch_spatial=PATCH, patch_temporal=1, concat_padding_mask=True, use_adaln_lora=True,
                    rope_enable_fps_modulation=False, use_llm_adapter=True, pos_emb_cls="rope3d")

# Linears that quantization must leave in full precision (matched by `matches`): the embedders, the final layer, the
# adapter, the norms and each block's AdaLN modulation (small, and every block's scale / shift / gate hangs on them).
# Quantization takes the blocks' attention and MLP projections only.
FULL_PRECISION = ("x_embedder", "t_embedder", "t_embedding_norm", "final_layer", "llm_adapter", "pos_embedder",
                  "blocks.*.adaln_modulation_*", "*.q_norm", "*.k_norm")
# Modules block swap must never move: everything outside the blocks (they run before and after the block loop).
RESIDENT = ("x_embedder", "t_embedder", "t_embedding_norm", "final_layer", "pos_embedder", "llm_adapter")


def matches(name: str, patterns) -> bool:
    """Whether the dotted `name` is one of `patterns` or inside one, or fits an fnmatch pattern with a wildcard."""
    for p in patterns:
        if "*" in p or "?" in p:
            if fnmatch.fnmatchcase(name, p) or fnmatch.fnmatchcase(name, p + ".*"):
                return True
        elif name == p or name.startswith(p + "."):
            return True
    return False


def block_count(keys_or_state) -> int:
    """The DiT's block count from its weight names (blocks.N.* once the file's prefix is stripped): 28 for Anima Base
    and Turbo, 40 for the 2.9B preview. 0 when there are none. The adapter's own blocks (llm_adapter.blocks.N) do not
    count."""
    ids = set()
    for k in keys_or_state:
        k = strip_prefix(k)
        if k.startswith("blocks."):
            n = k.split(".")[1]
            if n.isdigit():
                ids.add(int(n))
    return max(ids) + 1 if ids else 0


def _wdtype(m: nn.Module) -> torch.dtype:
    d = getattr(m, "compute_dtype", None)
    return d if d is not None else m.weight.dtype


def _module_device(m: nn.Module) -> torch.device | None:
    p = next(m.parameters(), None)
    if p is not None:
        return p.device
    b = next(m.buffers(), None)
    return b.device if b is not None else None


# ---------------------------------------------------------------- latent layouts


def patchify(latents: torch.Tensor) -> torch.Tensor:
    """[B, 16, h, w] latents -> [B, 64, h/2, w/2], channel index c * 4 + dy * 2 + dx (the house order, what
    krea2.loading.encode_images makes)."""
    b, c, h, w = latents.shape
    if h % PATCH or w % PATCH:
        raise ValueError(f"latent size {h}x{w} is not a multiple of {PATCH}")
    x = latents.reshape(b, c, h // PATCH, PATCH, w // PATCH, PATCH).permute(0, 1, 3, 5, 2, 4)
    return x.reshape(b, c * PATCH * PATCH, h // PATCH, w // PATCH)


def unpatchify(x: torch.Tensor) -> torch.Tensor:
    """[B, 64, h, w] -> [B, 16, 2h, 2w]: the inverse of patchify."""
    b, cc, h, w = x.shape
    c = cc // (PATCH * PATCH)
    x = x.reshape(b, c, PATCH, PATCH, h, w).permute(0, 1, 4, 2, 5, 3)
    return x.reshape(b, c, h * PATCH, w * PATCH)


def tokens_to_house(t: torch.Tensor, h: int, w: int) -> torch.Tensor:
    """The final layer's tokens [B, h * w, 64], each patch's features ordered (dy, dx, c) (the DiT's own unpatchify,
    "(p1 p2 t C)"), -> [B, 64, h, w] in the house order (c, dy, dx)."""
    b, n, cc = t.shape
    c = cc // (PATCH * PATCH)
    t = t.reshape(b, h, w, PATCH, PATCH, c).permute(0, 5, 3, 4, 1, 2)
    return t.reshape(b, cc, h, w)


# ---------------------------------------------------------------- building blocks


class RMSNorm(nn.Module):
    """RMS normalization of the DiT: the statistics in fp32, the product in the weight's dtype promotion."""

    def __init__(self, dim: int, eps: float = 1e-5) -> None:
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        xf = x.float()
        out = (xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + self.eps)).type_as(x)
        return out * self.weight


class GPT2FeedForward(nn.Module):
    """GELU feed-forward."""

    def __init__(self, d_model: int, d_ff: int) -> None:
        super().__init__()
        self.activation = nn.GELU()
        self.layer1 = nn.Linear(d_model, d_ff, bias=False)
        self.layer2 = nn.Linear(d_ff, d_model, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.layer2(self.activation(self.layer1(x)))


def _rotate_half(x: torch.Tensor) -> torch.Tensor:
    x1, x2 = torch.chunk(x, 2, dim=-1)
    return torch.cat((-x2, x1), dim=-1)


def apply_rope(t: torch.Tensor, rope: torch.Tensor) -> torch.Tensor:
    """t [B, L, H, D]; rope [2, 1, L, 1, D] (cos, sin in fp32): the tables are cast to t's dtype before the product, as
    the original does."""
    cos, sin = rope[0].to(t.dtype), rope[1].to(t.dtype)
    return t * cos + _rotate_half(t) * sin


class Attention(nn.Module):
    """Multi-head attention with RMSNorm on q and k (eps 1e-6); RoPE on self-attention only. The cross-attention reads
    the text context unmasked (see the module docstring)."""

    def __init__(self, query_dim: int, context_dim: int | None, n_heads: int, head_dim: int) -> None:
        super().__init__()
        self.is_selfattn = context_dim is None
        context_dim = query_dim if context_dim is None else context_dim
        inner = head_dim * n_heads
        self.n_heads, self.head_dim = n_heads, head_dim
        self.q_proj = nn.Linear(query_dim, inner, bias=False)
        self.q_norm = RMSNorm(head_dim, eps=1e-6)
        self.k_proj = nn.Linear(context_dim, inner, bias=False)
        self.k_norm = RMSNorm(head_dim, eps=1e-6)
        self.v_proj = nn.Linear(context_dim, inner, bias=False)
        self.output_proj = nn.Linear(inner, query_dim, bias=False)

    def forward(self, x: torch.Tensor, context: torch.Tensor | None = None, rope: torch.Tensor | None = None,
                tap=None) -> torch.Tensor:
        ctx = x if context is None else context
        q = self.q_proj(x).unflatten(-1, (self.n_heads, self.head_dim))
        k = self.k_proj(ctx).unflatten(-1, (self.n_heads, self.head_dim))
        v = self.v_proj(ctx).unflatten(-1, (self.n_heads, self.head_dim))
        q, k = self.q_norm(q), self.k_norm(k)
        if self.is_selfattn and rope is not None:
            q, k = apply_rope(q, rope), apply_rope(k, rope)
        q, k = q.to(v.dtype), k.to(v.dtype)
        tap = tap or getattr(self, "_rz_tap", None)  # rulztrainer.alignment: the trigger's attention (training-only)
        if tap is not None:
            tap(q.transpose(1, 2), k.transpose(1, 2))
        out = sdpa(q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2))
        return self.output_proj(out.transpose(1, 2).flatten(2))


class VideoRopePosition3DEmb(nn.Module):
    """3D rotary position embedding over (T, H, W) patches. Holds no tensors: the tables are made per call, in fp32, on
    the device asked for (a model built on the meta device needs no fix-up)."""

    def __init__(self, *, head_dim: int, len_h: int, len_w: int, len_t: int, h_extrapolation_ratio: float = 1.0,
                 w_extrapolation_ratio: float = 1.0, t_extrapolation_ratio: float = 1.0) -> None:
        super().__init__()
        self.max_h, self.max_w, self.max_t = len_h, len_w, len_t
        dim_h = head_dim // 6 * 2
        dim_w = dim_h
        dim_t = head_dim - 2 * dim_h
        if head_dim != dim_h + dim_w + dim_t or dim_h < 4 or dim_t < 4:
            raise ValueError(f"head dimension {head_dim} cannot be split into the t / h / w axes")
        self.head_dim, self._dim_h, self._dim_t = head_dim, dim_h, dim_t
        self.h_ntk_factor = h_extrapolation_ratio ** (dim_h / (dim_h - 2))
        self.w_ntk_factor = w_extrapolation_ratio ** (dim_w / (dim_w - 2))
        self.t_ntk_factor = t_extrapolation_ratio ** (dim_t / (dim_t - 2))

    def forward(self, t: int, h: int, w: int, device) -> torch.Tensor:
        """[(t h w), 1, 1, head_dim] fp32 angles in the original's order [t, h, w, t, h, w]."""
        if h > self.max_h or w > self.max_w or t > self.max_t:
            raise ValueError(f"image of {h}x{w} patches ({h * 2 * 8}x{w * 2 * 8} px) is over the model's "
                             f"{self.max_h}x{self.max_w} patches")
        dev = torch.device(device)
        seq = torch.arange(max(self.max_h, self.max_w, self.max_t), dtype=torch.float32, device=dev)
        spatial = torch.arange(0, self._dim_h, 2, dtype=torch.float32, device=dev)[: self._dim_h // 2] / self._dim_h
        temporal = torch.arange(0, self._dim_t, 2, dtype=torch.float32, device=dev)[: self._dim_t // 2] / self._dim_t
        h_freqs = 1.0 / ((10000.0 * self.h_ntk_factor) ** spatial)
        w_freqs = 1.0 / ((10000.0 * self.w_ntk_factor) ** spatial)
        t_freqs = 1.0 / ((10000.0 * self.t_ntk_factor) ** temporal)
        emb_t = torch.outer(seq[:t], t_freqs)[:, None, None, :].expand(t, h, w, -1)
        emb_h = torch.outer(seq[:h], h_freqs)[None, :, None, :].expand(t, h, w, -1)
        emb_w = torch.outer(seq[:w], w_freqs)[None, None, :, :].expand(t, h, w, -1)
        em = torch.cat([emb_t, emb_h, emb_w] * 2, dim=-1)
        return em.reshape(t * h * w, 1, 1, self.head_dim).float()


class Timesteps(nn.Module):
    """Sinusoidal features of the sigma, cos then sin, in fp32."""

    def __init__(self, num_channels: int):
        super().__init__()
        self.num_channels = num_channels

    def forward(self, timesteps_B_T: torch.Tensor) -> torch.Tensor:
        b, n = timesteps_B_T.shape
        half = self.num_channels // 2
        exponent = -math.log(10000) * torch.arange(half, dtype=torch.float32, device=timesteps_B_T.device) / half
        emb = timesteps_B_T.flatten().float()[:, None] * torch.exp(exponent)[None, :]
        emb = torch.cat([torch.cos(emb), torch.sin(emb)], dim=-1)
        return emb.reshape(b, n, -1)


class TimestepEmbedding(nn.Module):
    """The sinusoid -> the AdaLN-LoRA's shared 3 * D vector. Returns (the sinusoid itself, which goes through
    t_embedding_norm and into every modulation, and the 3 * D vector)."""

    def __init__(self, in_features: int, out_features: int) -> None:
        super().__init__()
        self.linear_1 = nn.Linear(in_features, out_features, bias=False)
        self.activation = nn.SiLU()
        self.linear_2 = nn.Linear(out_features, 3 * out_features, bias=False)

    def forward(self, sample: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        return sample, self.linear_2(self.activation(self.linear_1(sample)))


class _PatchRearrange(nn.Module):
    """b c t (h m) (w n) -> b t h w (c m n) (no temporal patch: the original's `r` is 1)."""

    def __init__(self, p: int):
        super().__init__()
        self.p = p

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, c, t, h, w = x.shape
        p = self.p
        if h % p or w % p:
            raise ValueError(f"H, W {(h, w)} must be divisible by the patch size {p}")
        x = x.reshape(b, c, t, h // p, p, w // p, p).permute(0, 2, 3, 5, 1, 4, 6)
        return x.reshape(b, t, h // p, w // p, c * p * p)


class PatchEmbed(nn.Module):
    def __init__(self, spatial_patch_size: int, in_channels: int, out_channels: int):
        super().__init__()
        self.proj = nn.Sequential(_PatchRearrange(spatial_patch_size),
                                  nn.Linear(in_channels * spatial_patch_size ** 2, out_channels, bias=False))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.proj(x)


class FinalLayer(nn.Module):
    def __init__(self, hidden_size: int, patch: int, out_channels: int, adaln_lora_dim: int):
        super().__init__()
        self.hidden_size = hidden_size
        self.layer_norm = nn.LayerNorm(hidden_size, elementwise_affine=False, eps=1e-6)
        self.linear = nn.Linear(hidden_size, patch * patch * out_channels, bias=False)
        self.adaln_modulation = nn.Sequential(nn.SiLU(), nn.Linear(hidden_size, adaln_lora_dim, bias=False),
                                              nn.Linear(adaln_lora_dim, 2 * hidden_size, bias=False))

    def forward(self, x: torch.Tensor, emb: torch.Tensor, adaln_lora: torch.Tensor) -> torch.Tensor:
        shift, scale = (self.adaln_modulation(emb) + adaln_lora[:, :, : 2 * self.hidden_size]).chunk(2, dim=-1)
        x = self.layer_norm(x) * (1 + scale) + shift
        return self.linear(x)


class Block(nn.Module):
    """Self-attention, cross-attention to the text context and an MLP, each modulated by AdaLN:
    x = x + gate * sublayer(norm(x) * (1 + scale) + shift). The modulation's (shift, scale, gate) come from the
    block's own small MLP plus the timestep's shared AdaLN-LoRA vector."""

    def __init__(self, x_dim: int, context_dim: int, num_heads: int, mlp_ratio: float, adaln_lora_dim: int):
        super().__init__()
        head = x_dim // num_heads
        self.x_dim = x_dim
        self.layer_norm_self_attn = nn.LayerNorm(x_dim, elementwise_affine=False, eps=1e-6)
        self.self_attn = Attention(x_dim, None, num_heads, head)
        self.layer_norm_cross_attn = nn.LayerNorm(x_dim, elementwise_affine=False, eps=1e-6)
        self.cross_attn = Attention(x_dim, context_dim, num_heads, head)
        self.layer_norm_mlp = nn.LayerNorm(x_dim, elementwise_affine=False, eps=1e-6)
        self.mlp = GPT2FeedForward(x_dim, int(x_dim * mlp_ratio))

        def modulation():
            return nn.Sequential(nn.SiLU(), nn.Linear(x_dim, adaln_lora_dim, bias=False),
                                 nn.Linear(adaln_lora_dim, 3 * x_dim, bias=False))

        self.adaln_modulation_self_attn = modulation()
        self.adaln_modulation_cross_attn = modulation()
        self.adaln_modulation_mlp = modulation()

    def forward(self, x: torch.Tensor, emb: torch.Tensor, context: torch.Tensor, rope: torch.Tensor,
                adaln_lora: torch.Tensor) -> torch.Tensor:
        """x [B, L, D]; emb [B, 1, D]; context [B, 512, text_dim]; adaln_lora [B, 1, 3 * D]."""
        sh_sa, sc_sa, g_sa = (self.adaln_modulation_self_attn(emb) + adaln_lora).chunk(3, dim=-1)
        sh_ca, sc_ca, g_ca = (self.adaln_modulation_cross_attn(emb) + adaln_lora).chunk(3, dim=-1)
        sh_ml, sc_ml, g_ml = (self.adaln_modulation_mlp(emb) + adaln_lora).chunk(3, dim=-1)
        x = x + g_sa * self.self_attn(self.layer_norm_self_attn(x) * (1 + sc_sa) + sh_sa, None, rope)
        # the trigger-attention tap is installed on the block (alignment.attention_module finds no `attn` here): it
        # belongs to the cross-attention, whose queries are the image tokens and whose keys are the caption rows
        x = x + g_ca * self.cross_attn(self.layer_norm_cross_attn(x) * (1 + sc_ca) + sh_ca, context,
                                       tap=getattr(self, "_rz_tap", None))
        return x + g_ml * self.mlp(self.layer_norm_mlp(x) * (1 + sc_ml) + sh_ml)


# ---------------------------------------------------------------- the LLM adapter (Qwen3 features -> T5-token context)


class LLMAdapterRMSNorm(nn.Module):
    """T5-style RMSNorm (no mean subtraction)."""

    def __init__(self, hidden_size: int, eps: float = 1e-6):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(hidden_size))
        self.variance_epsilon = eps

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        variance = hidden_states.to(torch.float32).pow(2).mean(-1, keepdim=True)
        hidden_states = hidden_states * torch.rsqrt(variance + self.variance_epsilon)
        if self.weight.dtype in (torch.float16, torch.bfloat16):
            hidden_states = hidden_states.to(self.weight.dtype)
        return self.weight * hidden_states


def _adapter_rotate_half(x: torch.Tensor) -> torch.Tensor:
    x1, x2 = x[..., : x.shape[-1] // 2], x[..., x.shape[-1] // 2:]
    return torch.cat((-x2, x1), dim=-1)


def _adapter_apply_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    cos, sin = cos.unsqueeze(1), sin.unsqueeze(1)
    return (x * cos) + (_adapter_rotate_half(x) * sin)


class AdapterRotaryEmbedding(nn.Module):
    def __init__(self, head_dim: int):
        super().__init__()
        self.head_dim, self.rope_theta = head_dim, 10000.0
        self.register_buffer("inv_freq", self._inv_freq(head_dim, "cpu"), persistent=False)

    @staticmethod
    def _inv_freq(head_dim: int, device) -> torch.Tensor:
        return 1.0 / (10000.0 ** (torch.arange(0, head_dim, 2, dtype=torch.int64, device=device).float() / head_dim))

    @torch.no_grad()
    def forward(self, x: torch.Tensor, position_ids: torch.Tensor):
        inv = self.inv_freq
        if inv.device.type == "meta" or inv.device != x.device:  # (built on the meta device, or left on another one)
            inv = self._inv_freq(self.head_dim, x.device)
        inv = inv[None, :, None].float().expand(position_ids.shape[0], -1, 1)
        pos = position_ids[:, None, :].float()
        freqs = (inv @ pos).transpose(1, 2)
        emb = torch.cat((freqs, freqs), dim=-1)
        return emb.cos().to(x.dtype), emb.sin().to(x.dtype)


class LLMAdapterAttention(nn.Module):
    """q / k RMSNorm (per head), RoPE on both, no gate."""

    def __init__(self, query_dim: int, context_dim: int, n_heads: int, head_dim: int):
        super().__init__()
        inner = head_dim * n_heads
        self.n_heads, self.head_dim = n_heads, head_dim
        self.q_proj = nn.Linear(query_dim, inner, bias=False)
        self.q_norm = LLMAdapterRMSNorm(head_dim)
        self.k_proj = nn.Linear(context_dim, inner, bias=False)
        self.k_norm = LLMAdapterRMSNorm(head_dim)
        self.v_proj = nn.Linear(context_dim, inner, bias=False)
        self.o_proj = nn.Linear(inner, query_dim, bias=False)

    def forward(self, x, mask=None, context=None, position_embeddings=None, position_embeddings_context=None):
        context = x if context is None else context
        q = self.q_norm(self.q_proj(x).view(*x.shape[:-1], self.n_heads, self.head_dim)).transpose(1, 2)
        k = self.k_norm(self.k_proj(context).view(*context.shape[:-1], self.n_heads, self.head_dim)).transpose(1, 2)
        v = self.v_proj(context).view(*context.shape[:-1], self.n_heads, self.head_dim).transpose(1, 2)
        if position_embeddings is not None:
            q = _adapter_apply_rope(q, *position_embeddings)
            k = _adapter_apply_rope(k, *position_embeddings_context)
        out = sdpa(q, k, v, attn_mask=mask)
        return self.o_proj(out.transpose(1, 2).reshape(*x.shape[:-1], -1).contiguous())


class LLMAdapterTransformerBlock(nn.Module):
    def __init__(self, source_dim: int, model_dim: int, num_heads: int, mlp_ratio: float = 4.0):
        super().__init__()
        self.norm_self_attn = LLMAdapterRMSNorm(model_dim)
        self.self_attn = LLMAdapterAttention(model_dim, model_dim, num_heads, model_dim // num_heads)
        self.norm_cross_attn = LLMAdapterRMSNorm(model_dim)
        self.cross_attn = LLMAdapterAttention(model_dim, source_dim, num_heads, model_dim // num_heads)
        self.norm_mlp = LLMAdapterRMSNorm(model_dim)
        self.mlp = nn.Sequential(nn.Linear(model_dim, int(model_dim * mlp_ratio)), nn.GELU(),
                                 nn.Linear(int(model_dim * mlp_ratio), model_dim))

    def forward(self, x, context, target_attention_mask=None, source_attention_mask=None, position_embeddings=None,
                position_embeddings_context=None):
        x = x + self.self_attn(self.norm_self_attn(x), mask=target_attention_mask,
                               position_embeddings=position_embeddings, position_embeddings_context=position_embeddings)
        x = x + self.cross_attn(self.norm_cross_attn(x), mask=source_attention_mask, context=context,
                                position_embeddings=position_embeddings,
                                position_embeddings_context=position_embeddings_context)
        return x + self.mlp(self.norm_mlp(x))


class LLMAdapter(nn.Module):
    """Qwen3 hidden states (source) -> a T5-token-length context: the T5 token ids are embedded, then cross-attend to the
    Qwen3 states. Never trained."""

    def __init__(self, source_dim: int = 1024, target_dim: int = 1024, model_dim: int = 1024, num_layers: int = 6,
                 num_heads: int = 16, vocab_size: int = 32128):
        super().__init__()
        self.embed = nn.Embedding(vocab_size, target_dim)
        self.in_proj = nn.Linear(target_dim, model_dim) if model_dim != target_dim else nn.Identity()
        self.rotary_emb = AdapterRotaryEmbedding(model_dim // num_heads)
        self.blocks = nn.ModuleList([LLMAdapterTransformerBlock(source_dim, model_dim, num_heads)
                                     for _ in range(num_layers)])
        self.out_proj = nn.Linear(model_dim, target_dim)
        self.norm = LLMAdapterRMSNorm(target_dim)

    def forward(self, source_hidden_states, target_input_ids, target_attention_mask=None, source_attention_mask=None):
        if target_attention_mask is not None:
            target_attention_mask = target_attention_mask.to(torch.bool)
            if target_attention_mask.ndim == 2:
                target_attention_mask = target_attention_mask[:, None, None, :]
        if source_attention_mask is not None:
            source_attention_mask = source_attention_mask.to(torch.bool)
            if source_attention_mask.ndim == 2:
                source_attention_mask = source_attention_mask[:, None, None, :]
        x = self.in_proj(self.embed(target_input_ids))
        context = source_hidden_states.to(x.dtype)
        pos = torch.arange(x.shape[1], device=x.device).unsqueeze(0)
        pos_ctx = torch.arange(context.shape[1], device=x.device).unsqueeze(0)
        position_embeddings = self.rotary_emb(x, pos)
        position_embeddings_context = self.rotary_emb(x, pos_ctx)
        for block in self.blocks:
            x = block(x, context, target_attention_mask=target_attention_mask,
                      source_attention_mask=source_attention_mask, position_embeddings=position_embeddings,
                      position_embeddings_context=position_embeddings_context)
        return self.norm(self.out_proj(x))


def build_adapter(config: dict | None = None) -> LLMAdapter:
    """The adapter alone, as the DiT builds it (config: ANIMA_CONFIG's adapter_* options and crossattn_emb_channels)."""
    cfg = {**ANIMA_CONFIG, **(config or {})}
    return LLMAdapter(source_dim=cfg["adapter_source_dim"], target_dim=cfg["crossattn_emb_channels"],
                      model_dim=cfg["adapter_model_dim"], num_layers=cfg["adapter_layers"],
                      num_heads=cfg["adapter_heads"], vocab_size=cfg["adapter_vocab"])


def adapter_context(adapter: nn.Module, qwen_hidden: torch.Tensor, qwen_mask: torch.Tensor | None,
                    t5_ids: torch.Tensor, t5_mask: torch.Tensor | None = None) -> torch.Tensor:
    """The DiT's text context: qwen_hidden [B, Lq, 1024], qwen_mask [B, Lq] | None, t5_ids [B, Lt], t5_mask [B, Lt] |
    None -> [B, Lt, 1024] with the masked rows zeroed (sd-scripts' _preprocess_text_embeds)."""
    out = adapter(qwen_hidden, t5_ids, target_attention_mask=t5_mask, source_attention_mask=qwen_mask)
    if t5_mask is not None:
        out = out.masked_fill(~t5_mask.to(torch.bool)[..., None], 0)
    return out


# ---------------------------------------------------------------- the model


class AnimaTransformer(nn.Module):
    """Anima's DiT with the trainer's conventions. hidden_states: [B, 64, H/16, W/16], the normalized, 2x2-patchified
    Qwen-Image latents (patchify)."""

    CONFIG_KEYS = tuple(ANIMA_CONFIG)

    def __init__(self, **overrides):
        super().__init__()
        unknown = set(overrides) - set(ANIMA_CONFIG) - set(FIXED_CONFIG)
        if unknown:
            raise TypeError(f"unknown AnimaTransformer option(s): {', '.join(sorted(unknown))}")
        for k, v in overrides.items():
            if k in FIXED_CONFIG and v != FIXED_CONFIG[k]:
                raise ValueError(f"{k}={v!r}: only the released model's value ({FIXED_CONFIG[k]!r}) is supported")
        cfg = {**ANIMA_CONFIG, **{k: v for k, v in overrides.items() if k in ANIMA_CONFIG}}
        dim, heads = cfg["model_channels"], cfg["num_heads"]
        if dim % heads:
            raise ValueError(f"model_channels {dim} is not a multiple of num_heads {heads}")
        self.config = {**cfg, **FIXED_CONFIG}
        self.latent_channels = cfg["out_channels"] * PATCH * PATCH  # 64: the trainer's (patchified) layout
        self.text_dim = cfg["crossattn_emb_channels"]
        self.dim = dim
        self.gradient_checkpointing = False
        self.is_distilled = False  # Turbo: the loaders set it from the file name (its keys are Base's)
        self.anima_shift = 3.0  # the sampler's flow shift (anima.sampler.SHIFT)
        self.kohya_plain_names = True  # lora.attach_extra_lora reads kohya's lora_unet_blocks_0_... with no unet. in front

        self.x_embedder = PatchEmbed(PATCH, cfg["in_channels"] + 1, dim)  # + the padding-mask channel
        self.pos_embedder = VideoRopePosition3DEmb(
            head_dim=dim // heads, len_h=cfg["max_img_h"] // PATCH, len_w=cfg["max_img_w"] // PATCH,
            len_t=cfg["max_frames"], h_extrapolation_ratio=cfg["rope_h_extrapolation_ratio"],
            w_extrapolation_ratio=cfg["rope_w_extrapolation_ratio"],
            t_extrapolation_ratio=cfg["rope_t_extrapolation_ratio"])
        self.t_embedder = nn.Sequential(Timesteps(dim), TimestepEmbedding(dim, dim))
        self.llm_adapter = build_adapter(cfg)
        self.blocks = nn.ModuleList([Block(dim, self.text_dim, heads, cfg["mlp_ratio"], cfg["adaln_lora_dim"])
                                     for _ in range(cfg["num_blocks"])])
        self.final_layer = FinalLayer(dim, PATCH, cfg["out_channels"], cfg["adaln_lora_dim"])
        self.t_embedding_norm = RMSNorm(dim, eps=1e-6)

    @classmethod
    def from_config(cls, config: dict) -> "AnimaTransformer":
        return cls(**{k: config[k] for k in cls.CONFIG_KEYS if k in config})

    @property
    def layers(self) -> nn.ModuleList:
        """The blocks (what the trainer, LoRA and block swap iterate); the same list as `blocks`, not a second one."""
        return self.blocks

    def split_tail_modules(self) -> list[nn.Module]:
        """Modules that run after the last block (they follow it in a model split)."""
        return [self.final_layer]

    def adapter_context(self, qwen_hidden, qwen_mask, t5_ids, t5_mask=None) -> torch.Tensor:
        """The text context for the cache: see the module function."""
        return adapter_context(self.llm_adapter, qwen_hidden, qwen_mask, t5_ids, t5_mask)

    def _run(self, block, *args):
        thread_prepare()  # dynamo's limits in this thread (autograd recompute, data-parallel workers)
        if (self.gradient_checkpointing and self.training and torch.is_grad_enabled()
                and not getattr(block, "keep_activations", False)):  # see rulztrainer.checkpointing
            return checkpointed(self, block, *args)
        return block(*args)

    def _context(self, enc: torch.Tensor, valid: torch.Tensor, dtype) -> torch.Tensor:
        """Each row's valid rows in order, zero-padded to exactly TEXT_ROWS."""
        counts = valid.sum(dim=1).tolist()
        if counts and max(counts) > TEXT_ROWS:
            raise ValueError(f"a caption has {max(counts)} text rows; Anima's DiT takes at most {TEXT_ROWS}")
        ctx = enc.new_zeros((enc.shape[0], TEXT_ROWS, enc.shape[2]), dtype=dtype)
        for i, n in enumerate(counts):
            if n:
                ctx[i, :n] = enc[i][valid[i]].to(dtype)
        return ctx

    def forward(self, hidden_states: torch.Tensor, timestep, encoder_hidden_states: torch.Tensor,
                encoder_attention_mask: torch.Tensor | None = None, skip_layers=None,
                token_keep: torch.Tensor | None = None) -> torch.Tensor:
        """timestep: noise level in 0..1000 (sigma * 1000), scalar or [B]. encoder_hidden_states: the cached adapter
        context [B, S, 1024] with a [B, S] bool mask (None: every row valid). Returns the velocity (noise - x0) in the
        input's layout.

        token_keep (background_kept, rulztrainer/thinning.py; training only, batch 1): sorted image-token indices
        (row-major over (H/16, W/16)). Only those image tokens run the self-attention, each with its own RoPE row; the
        text context is cross-attended as always. The prediction is then the kept tokens' alone, as a [1, 64, 1, K]
        "image"."""
        skip_layers = frozenset(skip_layers or ())
        if hidden_states.ndim != 4 or hidden_states.shape[1] != self.latent_channels:
            raise ValueError(f"hidden_states must be [B, {self.latent_channels}, H/16, W/16]")
        if encoder_hidden_states.ndim != 3 or encoder_hidden_states.shape[2] != self.text_dim:
            raise ValueError(f"encoder_hidden_states must be [B, S, {self.text_dim}]")
        batch, _, h, w = hidden_states.shape
        device = hidden_states.device
        dtype = _wdtype(self.x_embedder.proj[1])
        keep = None
        if token_keep is not None:
            if batch != 1:
                raise ValueError("token_keep (background_kept) runs one picture at a time: batch size 1")
            taps = getattr(self, "_rz_taps", None)
            if taps is not None and taps.armed:
                raise RuntimeError("background_kept leaves image tokens out, so the attention taps' token layout "
                                   "does not hold: the settings that read them are refused with it (config.py)")
            keep = token_keep.to(device=device, dtype=torch.long).reshape(-1)

        # 1. time: the model reads sigma in [0, 1]; the sinusoid is made in fp32
        sigma = torch.as_tensor(timestep, device=device, dtype=torch.float32).reshape(-1).expand(batch) / SIGMA_SCALE
        t_feat = self.t_embedder[0](sigma[:, None]).to(dtype)
        t_feat, adaln_lora = self.t_embedder[1](t_feat)
        emb = self.t_embedding_norm(t_feat)

        # 2. the text context: exactly TEXT_ROWS rows, zero padded, attended unmasked
        if encoder_attention_mask is None:
            valid = torch.ones(encoder_hidden_states.shape[:2], dtype=torch.bool, device=device)
        else:
            valid = encoder_attention_mask.to(device=device, dtype=torch.bool)
        ctx = self._context(encoder_hidden_states.to(device), valid, dtype)

        # 3. image tokens: the latents as the DiT sees them [B, 16 (+1 padding mask), 1, H/8, W/8], patch embedded
        lat = unpatchify(hidden_states.to(dtype)).unsqueeze(2)
        lat = torch.cat([lat, lat.new_zeros((batch, 1) + tuple(lat.shape[2:]))], dim=1)  # the padding mask: zeros
        x = self.x_embedder(lat).reshape(batch, h * w, self.dim)
        rope = self.pos_embedder(1, h, w, device)  # [h * w, 1, 1, head_dim]
        rope = rope.reshape(1, h * w, 1, -1)
        rope = torch.stack([rope.cos(), rope.sin()])  # [2, 1, L, 1, head_dim], fp32
        if keep is not None:  # the kept image tokens (embedded per token), each with its own RoPE row
            x, rope = x[:, keep], rope[:, :, keep]

        taps = getattr(self, "_rz_taps", None)  # rulztrainer.alignment (training-only losses)
        if taps is not None and taps.armed:  # the cross-attention reads the caption row by row (image queries only)
            taps.set_layout(0, (0, h * w), (0, TEXT_ROWS), (torch.arange(TEXT_ROWS, device=device)[None]
                                                              < valid.sum(dim=1, keepdim=True)))

        # 4. blocks
        split = getattr(self, "split_devices", None)  # blocks may live on several devices (model split)
        for lid, block in enumerate(self.blocks):
            if lid in skip_layers:
                continue
            if split:
                ldev = _module_device(block)
                if ldev is not None and x.device != ldev:
                    x, emb, ctx = x.to(ldev), emb.to(ldev), ctx.to(ldev)
                    rope, adaln_lora = rope.to(ldev), adaln_lora.to(ldev)
            x = self._run(block, x, emb, ctx, rope, adaln_lora)
            if taps is not None and taps.armed:
                taps.record_hidden(lid, x)

        # 5. final layer, then the DiT's (dy, dx, c) patch features back to the house layout
        if split:
            fdev = _module_device(self.final_layer)
            if fdev is not None and x.device != fdev:
                x, emb, adaln_lora = x.to(fdev), emb.to(fdev), adaln_lora.to(fdev)
        out = self.final_layer(x, emb, adaln_lora)
        if keep is not None:  # the kept tokens as a 1 x K "image", features back to the house order
            return tokens_to_house(out, 1, keep.numel()).to(device)
        return tokens_to_house(out, h, w).to(device)
