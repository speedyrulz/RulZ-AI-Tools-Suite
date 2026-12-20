"""Ostris MGIT's transformer for training, in RulzTrainer's conventions: 36 Qwen3 blocks that write a picture as a grid
of codes. Masked generation (MaskGIT): no noise, no timestep.

Ported from ai-toolkit's extensions_built_in/diffusion_models/ostris_mgit/src/transformer.py (Copyright Ostris, MIT),
which trains the model, and the model card's modeling_ostris_mgit.py (Copyright Ostris, Apache-2.0); the same numbers.

    in    each code is its digits (one learned vector per level per digit, summed) or, when hidden, one learned "hidden"
          vector; the 2 x 2 positions x 8 codes of a 32 px image token are summed into it (code_in, one Linear over the
          token's multi-hot digit features)
    out   the final normed token -> code_proj -> one state per code -> code_head -> logits over the 64000 codes

What is different here:
  - `layers`, `norm`, `code_in`, `code_proj`, `code_head` sit at the top (the file: model.language_model.layers / norm,
    model.code_*; mgit.loading renames). The file's table of prompt tokens is not part of the model: the text cache
    holds its rows (mgit.loading.encode_prompts), so `encoder_hidden_states` enters the blocks as it is;
  - the forward takes the trainer's latents: the codes as [B, G, H/16, W/16] float32 with -1 on the hidden ones
    (mgit.codes.corrupt), and gives one state per code, [B, G, H/16, W/16, D]. Logits for a whole picture are 8 GB, so
    `code_logits` makes them for a few codes at a time (mgit.losses, mgit.sampler);
  - gradient checkpointing, kept blocks, block swap, the model split and torch.compile of the blocks work like the other
    families (checkpointed, split_tail_modules, `layers`).

Sequence: [text] [image tokens]. Text is causal over the text alone; an image token sees all the text and every image
token. So there are two ways to run it, the same function: `forward` runs both as one sequence (training: one kind of
block call, one compile); `encode_text` + `forward_image` run the text once and the image tokens over its keys and
values (sampling).

Precision: the linears and the attention run in the weights' dtype (bf16). The residual stream, the norms, the rope
rotation and the logits are fp32. No fp16: the activations overflow it (the model card refuses it).
"""
from __future__ import annotations

import math

import torch
import torch.nn.functional as F
from torch import nn

from ..attention import sdpa
from ..checkpointing import checkpointed
from ..compiling import thread_prepare
from .codes import HIDDEN, check_codes, hidden_mask
from .tokenizer import from_house

ROPE_THETA = 5000000.0
MROPE_SECTION = (24, 20, 20)  # rope frequencies per axis (t, h, w), interleaved
NORM_EPS = 1e-6
IMAGE_POS = 4096  # rope offset of the image grid on all three axes


def config_from_shapes(shapes: dict[str, tuple], code_levels, code_groups: int) -> dict:
    """MGITTransformer's options from the model's tensor shapes (names as here) and the two values no shape gives:
    code_levels (the levels of each digit) and code_groups (codes per position)."""
    try:
        head_dim = shapes["layers.0.self_attn.q_norm.weight"][0]
        hidden, dim = shapes["layers.0.mlp.gate_proj.weight"]
        return dict(dim=dim, n_layers=1 + max(int(k.split(".")[1]) for k in shapes if k.startswith("layers.")),
                    head_dim=head_dim, n_heads=shapes["layers.0.self_attn.q_proj.weight"][0] // head_dim,
                    n_kv_heads=shapes["layers.0.self_attn.k_proj.weight"][0] // head_dim, hidden_dim=hidden,
                    token_features=shapes["code_in.weight"][1], state_features=shapes["code_proj.weight"][0],
                    state_dim=shapes["code_head.weight"][1], codebook_size=shapes["code_head.weight"][0],
                    code_levels=tuple(int(v) for v in code_levels), code_groups=int(code_groups))
    except KeyError as e:
        raise ValueError(f"not an Ostris MGIT checkpoint: it has no {e.args[0]}") from None


def mrope(pos: torch.Tensor, head_dim: int) -> tuple[torch.Tensor, torch.Tensor]:
    """pos (3, B, N): (t, h, w) per token -> fp32 cos, sin (B, 1, N, head_dim): Qwen3-VL's interleaved 3 axis rope."""
    inv_freq = 1.0 / (ROPE_THETA ** (torch.arange(0, head_dim, 2, device=pos.device, dtype=torch.float32) / head_dim))
    freqs = pos.float().unsqueeze(-1) * inv_freq  # (3, B, N, head_dim / 2)
    mixed = freqs[0].clone()
    for axis in (1, 2):
        index = slice(axis, MROPE_SECTION[axis] * 3, 3)
        mixed[..., index] = freqs[axis][..., index]
    angles = torch.cat((mixed, mixed), -1).unsqueeze(1)
    return angles.cos(), angles.sin()


def _rotate(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    half = x.shape[-1] // 2
    return x * cos + torch.cat((-x[..., half:], x[..., :half]), -1) * sin


def _cells_to_tokens(x: torch.Tensor, side: int) -> torch.Tensor:
    """(B, h, w, F) per code position -> (B, h/side * w/side, side^2 * F): the positions of each token, row major."""
    b, h, w, f = x.shape
    x = x.view(b, h // side, side, w // side, side, f).permute(0, 1, 3, 2, 4, 5)
    return x.reshape(b, (h // side) * (w // side), side * side * f)


def _tokens_to_cells(x: torch.Tensor, height: int, width: int, side: int) -> torch.Tensor:
    """(B, height * width, side^2 * F) per token -> (B, height * side, width * side, F) per code position."""
    b = x.shape[0]
    x = x.view(b, height, width, side, side, -1).permute(0, 1, 3, 2, 4, 5)
    return x.reshape(b, height * side, width * side, -1)


class RMSNorm(nn.Module):
    def __init__(self, dim: int):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor, out_dtype: torch.dtype) -> torch.Tensor:
        x = x.float()
        x = x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + NORM_EPS)
        return (x * self.weight.float()).to(out_dtype)


class Attention(nn.Module):
    def __init__(self, dim: int, heads: int, kv_heads: int, head_dim: int):
        super().__init__()
        self.head_dim = head_dim
        self.kv_groups = heads // kv_heads
        self.q_proj = nn.Linear(dim, heads * head_dim, bias=False)
        self.k_proj = nn.Linear(dim, kv_heads * head_dim, bias=False)
        self.v_proj = nn.Linear(dim, kv_heads * head_dim, bias=False)
        self.o_proj = nn.Linear(heads * head_dim, dim, bias=False)
        self.q_norm = RMSNorm(head_dim)
        self.k_norm = RMSNorm(head_dim)


class MLP(nn.Module):
    def __init__(self, dim: int, hidden: int):
        super().__init__()
        self.gate_proj = nn.Linear(dim, hidden, bias=False)
        self.up_proj = nn.Linear(dim, hidden, bias=False)
        self.down_proj = nn.Linear(hidden, dim, bias=False)


class Block(nn.Module):
    def __init__(self, dim: int, heads: int, kv_heads: int, head_dim: int, hidden: int):
        super().__init__()
        self.self_attn = Attention(dim, heads, kv_heads, head_dim)
        self.mlp = MLP(dim, hidden)
        self.input_layernorm = RMSNorm(dim)
        self.post_attention_layernorm = RMSNorm(dim)

    def forward(self, x, cos, sin, mask, ctx_k=None, ctx_v=None):
        """x (B, N, dim) fp32 stream; cos / sin (B, 1, N, head_dim) fp32; mask bool, broadcastable to (B, heads, N, T +
        N), True = may attend; ctx_k / ctx_v (B, kv_heads, T, head_dim): keys / values put before the tokens' own (the
        text of a sample), or None -> (x, this block's own keys, values (B, kv_heads, N, head_dim) in the weights'
        dtype)."""
        attn, mlp = self.self_attn, self.mlp
        dtype = self.input_layernorm.weight.dtype  # (a norm's: the linears may be quantized or wrapped by a LoRA)
        y = self.input_layernorm(x, dtype)
        shape = (y.shape[0], y.shape[1], -1, attn.head_dim)
        q = _rotate(attn.q_norm(attn.q_proj(y).view(shape), torch.float32).transpose(1, 2), cos, sin).to(dtype)
        k = _rotate(attn.k_norm(attn.k_proj(y).view(shape), torch.float32).transpose(1, 2), cos, sin).to(dtype)
        v = attn.v_proj(y).view(shape).transpose(1, 2).to(dtype)
        keys, values = (k, v) if ctx_k is None else (torch.cat((ctx_k, k), 2), torch.cat((ctx_v, v), 2))
        keys = keys.repeat_interleave(attn.kv_groups, 1)
        values = values.repeat_interleave(attn.kv_groups, 1)
        tap = getattr(self, "_rz_tap", None)  # rulztrainer.alignment: the trigger's attention (the training maps')
        if tap is not None and ctx_k is None:  # (the whole sequence, text then image: the sampler's pass has no layout)
            tap(q, keys)
        out = sdpa(q, keys, values, attn_mask=mask)
        x = x + attn.o_proj(out.transpose(1, 2).flatten(2)).float()
        y = self.post_attention_layernorm(x, dtype)
        x = x + mlp.down_proj(F.silu(mlp.gate_proj(y)) * mlp.up_proj(y)).float()
        return x, k, v


class MGITTransformer(nn.Module):
    """hidden_states: [B, code_groups, H/16, W/16] codes, float32, -1 = hidden (see the module docstring).
    code_groups (int), code_levels (tuple of ints) and codebook_size (int) describe the codes; code_side is the code
    positions per image token side (2: an image token is 32 px)."""

    def __init__(self, *, dim: int, n_layers: int, n_heads: int, n_kv_heads: int, head_dim: int, hidden_dim: int,
                 token_features: int, state_features: int, state_dim: int, codebook_size: int, code_levels,
                 code_groups: int):
        super().__init__()
        self.code_levels = tuple(int(v) for v in code_levels)
        self.code_groups = int(code_groups)
        self.codebook_size = int(codebook_size)
        self.state_dim = int(state_dim)
        self.config = dict(dim=dim, n_layers=n_layers, n_heads=n_heads, n_kv_heads=n_kv_heads, head_dim=head_dim,
                           hidden_dim=hidden_dim, token_features=token_features, state_features=state_features,
                           state_dim=state_dim, codebook_size=codebook_size, code_levels=self.code_levels,
                           code_groups=code_groups)
        features = sum(self.code_levels) + 1  # of one code: its digits' levels, and "hidden"
        self.code_side = math.isqrt(token_features // features // self.code_groups)
        cells = self.code_side ** 2 * self.code_groups  # codes per image token
        if (math.prod(self.code_levels) != codebook_size or cells * features != token_features
                or cells * state_dim != state_features):
            raise ValueError(f"the checkpoint's code layers do not fit together: levels {list(self.code_levels)}, "
                             f"{self.code_groups} codes per position, {token_features} token features, "
                             f"{state_features} state features of {state_dim}, {codebook_size} codes")
        if head_dim != 2 * sum(MROPE_SECTION):
            raise ValueError(f"MGIT's rope needs heads of {2 * sum(MROPE_SECTION)}, not {head_dim}")
        self.dim = self.text_dim = dim
        self.head_dim = head_dim
        self.latent_channels = self.in_channels = self.code_groups
        self.gradient_checkpointing = False
        self.is_distilled = False
        self.code_in = nn.Linear(token_features, dim)
        self.layers = nn.ModuleList([Block(dim, n_heads, n_kv_heads, head_dim, hidden_dim) for _ in range(n_layers)])
        self.norm = RMSNorm(dim)
        self.code_proj = nn.Linear(dim, state_features)
        self.code_head = nn.Linear(state_dim, codebook_size, bias=False)

    @property
    def dtype(self) -> torch.dtype:
        return self.norm.weight.dtype

    def split_tail_modules(self) -> list[nn.Module]:
        """Modules that run after the last block (they follow it in a model split)."""
        return [self.norm, self.code_proj, self.code_head]

    # ---------------------------------------------------------------- the blocks

    def _run(self, block, *args):
        thread_prepare()  # dynamo's limits in this thread (autograd recompute, data-parallel workers)
        if (self.gradient_checkpointing and self.training and torch.is_grad_enabled()
                and not getattr(block, "keep_activations", False)):  # see rulztrainer.checkpointing
            return checkpointed(self, block, *args)
        return block(*args)

    def _blocks(self, x, cos, sin, mask, text=None, keep: bool = False, skip_layers=()):
        """Every block in turn -> (x, the blocks' keys, their values) (the last two only with `keep`)."""
        keys, values = [], []
        split = getattr(self, "split_devices", None)  # blocks may live on several devices (model split)
        for index, block in enumerate(self.layers):
            if index in skip_layers:
                continue
            if split:
                where = block.input_layernorm.weight.device
                if x.device != where:
                    x, cos, sin, mask = x.to(where), cos.to(where), sin.to(where), mask.to(where)
            args = (x, cos, sin, mask) if text is None else (x, cos, sin, mask, text["k"][index], text["v"][index])
            x, k, v = self._run(block, *args)
            if keep:
                keys.append(k)
                values.append(v)
        return x, keys, values

    # ---------------------------------------------------------------- text

    def _text_inputs(self, embeds: torch.Tensor, mask: torch.Tensor | None, device):
        """-> (fp32 embeds (B, T, dim), their positions (3, B, T): counting up on all three axes, bool mask (B, T))."""
        if embeds is None or embeds.ndim != 3 or embeds.shape[2] != self.text_dim:
            raise ValueError(f"encoder_hidden_states must be [B, S, {self.text_dim}]")
        batch, length = embeds.shape[:2]
        pos = torch.arange(length, device=device).expand(3, batch, length)
        valid = (torch.ones(batch, length, dtype=torch.bool, device=device) if mask is None
                 else mask.to(device=device, dtype=torch.bool))
        return embeds.to(device).float(), pos, valid

    def encode_text(self, embeds: torch.Tensor, mask: torch.Tensor | None = None) -> dict:
        """The prompt's token embeddings (B, T, dim), RIGHT padded, and their [B, T] mask -> {"k", "v": per block (B,
        kv_heads, T, head_dim), "valid" (B, T)}: all forward_image needs of the text. Causal, so the padding after a
        prompt never reaches it."""
        x, pos, valid = self._text_inputs(embeds, mask, self.code_in.weight.device)
        length = x.shape[1]
        cos, sin = mrope(pos, self.head_dim)
        causal = torch.ones(length, length, dtype=torch.bool, device=x.device).tril().view(1, 1, length, length)
        _, keys, values = self._blocks(x, cos, sin, causal, keep=True)
        return {"k": keys, "v": values, "valid": valid}

    # ---------------------------------------------------------------- codes

    def _code_features(self, indices: torch.Tensor) -> torch.Tensor:
        """indices (...) int64, -1 = hidden -> (..., sum(levels) + 1) fp32: one 1 per digit of a known code, or the last
        feature alone on a hidden one."""
        levels = torch.tensor(self.code_levels, device=indices.device)
        basis = torch.cumprod(torch.cat((levels.new_ones(1), levels[:-1])), 0)
        hidden = hidden_mask(indices)
        digits = torch.div(indices.clamp_min(0).unsqueeze(-1), basis, rounding_mode="floor") % levels
        offset = torch.cumsum(levels, 0) - levels
        hot = torch.zeros(*indices.shape, sum(self.code_levels) + 1, device=indices.device)
        hot.scatter_(-1, digits + offset, 1.0)
        hot = hot * (~hidden).unsqueeze(-1)
        hot[..., -1] = hidden.float()
        return hot

    def _embed_codes(self, codes: torch.Tensor) -> tuple[torch.Tensor, int, int]:
        """The trainer's codes -> the image tokens entering the blocks (B, height * width, dim) fp32, height, width."""
        if codes.ndim != 4 or codes.shape[1] != self.code_groups:
            raise ValueError(f"hidden_states must be [B, {self.code_groups}, H/16, W/16] codes, not "
                             f"{tuple(codes.shape)}")
        side = self.code_side
        if codes.shape[2] % side or codes.shape[3] % side:
            raise ValueError(f"the code grid {codes.shape[2]} x {codes.shape[3]} is not a multiple of {side}: MGIT "
                             f"pictures are multiples of {16 * side} px")
        check_codes(codes, self.codebook_size, HIDDEN, "model input")
        features = self._code_features(from_house(codes)).flatten(-2)  # a position's codes side by side
        x = self.code_in(_cells_to_tokens(features, side).to(self.dtype)).float()
        return x, codes.shape[2] // side, codes.shape[3] // side

    @staticmethod
    def _image_positions(batch: int, height: int, width: int, device) -> torch.Tensor:
        """(3, B, height * width): (t, h, w) = (IMAGE_POS, IMAGE_POS + row, IMAGE_POS + col)."""
        rows = torch.arange(height, device=device).repeat_interleave(width)
        cols = torch.arange(width, device=device).repeat(height)
        pos = torch.stack((torch.zeros_like(rows), rows, cols)) + IMAGE_POS
        return pos.unsqueeze(1).expand(3, batch, -1)

    def _states(self, x: torch.Tensor, height: int, width: int, device) -> torch.Tensor:
        """The last block's image tokens -> one state per code, [B, G, h, w, state_dim] on `device`."""
        x = x.to(self.norm.weight.device)
        cells = _tokens_to_cells(self.code_proj(self.norm(x, self.dtype)), height, width, self.code_side)
        return cells.unflatten(-1, (self.code_groups, self.state_dim)).permute(0, 3, 1, 2, 4).to(device)

    def code_logits(self, states: torch.Tensor) -> torch.Tensor:
        """states (..., state_dim) -> fp32 logits (..., codebook_size), on code_head's device (the last GPU of a split).
        256 KB per code: call it with a few thousand codes at a time."""
        return self.code_head(states.to(self.code_head.weight.device, self.dtype)).float()

    # ---------------------------------------------------------------- forward

    def forward_image(self, codes: torch.Tensor, text: dict) -> torch.Tensor:
        """One pass of the image tokens over encode_text's result -> the states, as forward gives them."""
        x, height, width = self._embed_codes(codes)
        cos, sin = mrope(self._image_positions(x.shape[0], height, width, x.device), self.head_dim)
        image = torch.ones(x.shape[:2], dtype=torch.bool, device=x.device)
        mask = torch.cat((text["valid"].to(x.device), image), 1)[:, None, None, :]
        x, _, _ = self._blocks(x, cos, sin, mask, text)
        return self._states(x, height, width, codes.device)

    def forward(self, hidden_states: torch.Tensor, timestep=None, encoder_hidden_states: torch.Tensor | None = None,
                encoder_attention_mask: torch.Tensor | None = None, skip_layers=None, **kw) -> torch.Tensor:
        """The text and the image tokens as one sequence: forward_image(hidden_states, encode_text(...)) -> one state
        per code, [B, G, H/16, W/16, state_dim] in the weights' dtype. `timestep` is ignored (the hidden codes say how
        far the picture is). Another family's options (a reference picture, kept tokens) are refused, not dropped."""
        extra = sorted(k for k, v in kw.items() if v is not None)
        if extra:
            raise TypeError(f"MGIT does not take {', '.join(extra)}")
        x, height, width = self._embed_codes(hidden_states)
        batch, tokens, device = x.shape[0], x.shape[1], x.device
        text, text_pos, valid = self._text_inputs(encoder_hidden_states, encoder_attention_mask, device)
        length = text.shape[1]
        x = torch.cat((text, x), 1)
        cos, sin = mrope(torch.cat((text_pos, self._image_positions(batch, height, width, device)), 2), self.head_dim)
        total = length + tokens
        taps = getattr(self, "_rz_taps", None)  # rulztrainer.alignment (the training maps' attention taps)
        if taps is not None and taps.armed:
            taps.set_layout(0, (length, tokens), (0, length), valid)
        # text rows: causal over the text (padding included, so no row is empty); image rows: the valid text + the image
        mask = torch.zeros(batch, 1, total, total, dtype=torch.bool, device=device)
        mask[:, :, :length, :length] = torch.ones(length, length, dtype=torch.bool, device=device).tril()
        mask[:, :, length:, :length] = valid[:, None, None, :]
        mask[:, :, length:, length:] = True
        x, _, _ = self._blocks(x, cos, sin, mask, skip_layers=frozenset(skip_layers or ()))
        return self._states(x[:, length:], height, width, hidden_states.device)
