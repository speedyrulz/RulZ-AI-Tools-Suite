# Adapted from heartlib (https://github.com/HeartMuLa/heartlib), src/heartlib/heartmula/modeling_heartmula.py and
# configuration_heartmula.py, Apache-2.0 (LICENSE in this folder). RulZ changes: torchtune's llama3_2 decoder is
# rewritten in plain PyTorch with the same parameter names (so the released checkpoint loads as it is), the model is a
# plain nn.Module (no transformers PreTrainedModel), a training forward is added (heartlib has inference only), the
# decoder runs without a KV cache (it never reads more than 9 positions) and gradient checkpointing is optional.
"""HeartMuLa: a Llama-3.2 backbone that reads text and audio frames and predicts codebook 0 of the next 12.5 Hz frame,
and a small Llama decoder that predicts codebooks 1-7 of that frame from the backbone's state."""
from __future__ import annotations

import math
from dataclasses import dataclass

import torch
import torch.nn.functional as F
from torch import nn
from torch.utils.checkpoint import checkpoint

TEXT_BOS, TEXT_EOS = 128000, 128001
AUDIO_EOS = 8193
EMPTY_ID = 0
NUM_CODEBOOKS = 8
PARALLEL = NUM_CODEBOOKS + 1  # 8 audio columns and the text column
FRAME_RATE = 12.5
MUQ_DIM = 512


@dataclass(frozen=True)
class LlamaSpec:
    num_layers: int
    num_heads: int
    num_kv_heads: int
    embed_dim: int
    intermediate_dim: int
    max_seq_len: int
    norm_eps: float = 1e-5
    rope_base: float = 500_000.0
    scale_factor: float = 32.0


FLAVORS = {
    "llama-3B": LlamaSpec(28, 24, 8, 3072, 8192, 8192),
    "llama-300M": LlamaSpec(3, 8, 4, 3072, 8192, 2048),
    "llama-7B": LlamaSpec(32, 32, 8, 4096, 14336, 8192),
    "llama-400M": LlamaSpec(4, 8, 4, 3072, 8192, 2048),
}


@dataclass
class HeartMuLaConfig:
    backbone_flavor: str = "llama-3B"
    decoder_flavor: str = "llama-300M"
    text_vocab_size: int = 128256
    audio_vocab_size: int = 8197
    audio_num_codebooks: int = NUM_CODEBOOKS
    muq_dim: int = MUQ_DIM
    backbone: LlamaSpec | None = None  # explicit specs (tests); else from the flavor names
    decoder: LlamaSpec | None = None

    @classmethod
    def from_json(cls, data: dict) -> "HeartMuLaConfig":
        keys = ("backbone_flavor", "decoder_flavor", "text_vocab_size", "audio_vocab_size", "audio_num_codebooks",
                "muq_dim")
        return cls(**{k: data[k] for k in keys if k in data})

    def backbone_spec(self) -> LlamaSpec:
        return self.backbone or FLAVORS[self.backbone_flavor]

    def decoder_spec(self) -> LlamaSpec:
        return self.decoder or FLAVORS[self.decoder_flavor]


# ---- torchtune's Llama 3.2, in plain PyTorch
def rope_theta(head_dim: int, base: float, scale_factor: float, low_freq_factor: float = 1.0,
               high_freq_factor: float = 4.0, old_context_len: int = 8192) -> torch.Tensor:
    """torchtune Llama3ScaledRoPE.apply_scaling (always computed on the CPU, also under a meta device)."""
    freqs = 1.0 / (base ** (torch.arange(0, head_dim, 2, device="cpu")[: head_dim // 2].float() / head_dim))
    low_wavelen, high_wavelen = old_context_len / low_freq_factor, old_context_len / high_freq_factor
    out = []
    for freq in freqs.tolist():
        wavelen = 2 * math.pi / freq
        if wavelen < high_wavelen:
            out.append(freq)
        elif wavelen > low_wavelen:
            out.append(freq / scale_factor)
        else:
            smooth = (old_context_len / wavelen - low_freq_factor) / (high_freq_factor - low_freq_factor)
            out.append((1 - smooth) * freq / scale_factor + smooth * freq)
    return torch.tensor(out, dtype=torch.float32, device="cpu")


def apply_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    """x [b, s, h, d] with interleaved pairs (torchtune's layout); cos / sin [b, s, d/2]."""
    xs = x.float().reshape(*x.shape[:-1], -1, 2)
    c, s = cos[:, :, None, :], sin[:, :, None, :]
    out = torch.stack([xs[..., 0] * c - xs[..., 1] * s, xs[..., 1] * c + xs[..., 0] * s], -1)
    return out.flatten(3).type_as(x)


class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float) -> None:
        super().__init__()
        self.eps = eps
        self.scale = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        xf = x.float()
        return (xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + self.eps)).type_as(x) * self.scale


class Attention(nn.Module):
    def __init__(self, spec: LlamaSpec) -> None:
        super().__init__()
        self.num_heads, self.num_kv_heads = spec.num_heads, spec.num_kv_heads
        self.head_dim = spec.embed_dim // spec.num_heads
        d = spec.embed_dim
        self.q_proj = nn.Linear(d, self.num_heads * self.head_dim, bias=False)
        self.k_proj = nn.Linear(d, self.num_kv_heads * self.head_dim, bias=False)
        self.v_proj = nn.Linear(d, self.num_kv_heads * self.head_dim, bias=False)
        self.output_proj = nn.Linear(d, d, bias=False)

    def forward(self, x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor,
                cache: tuple[torch.Tensor, torch.Tensor] | None = None
                ) -> tuple[torch.Tensor, tuple[torch.Tensor, torch.Tensor]]:
        b, s, _ = x.shape
        q = apply_rope(self.q_proj(x).view(b, s, self.num_heads, self.head_dim), cos, sin).transpose(1, 2)
        k = apply_rope(self.k_proj(x).view(b, s, self.num_kv_heads, self.head_dim), cos, sin).transpose(1, 2)
        v = self.v_proj(x).view(b, s, self.num_kv_heads, self.head_dim).transpose(1, 2)
        if cache is not None:
            k, v = torch.cat([cache[0], k], 2), torch.cat([cache[1], v], 2)
        new_cache = (k, v)
        rep = self.num_heads // self.num_kv_heads
        if rep > 1:  # query head i reads key/value head i // rep, as torchtune expands them
            k, v = k.repeat_interleave(rep, dim=1), v.repeat_interleave(rep, dim=1)
        past = k.shape[2] - s
        if past == 0:
            out = F.scaled_dot_product_attention(q, k, v, is_causal=s > 1)
        else:
            mask = torch.ones(s, k.shape[2], dtype=torch.bool, device=x.device).tril(diagonal=past)
            out = F.scaled_dot_product_attention(q, k, v, attn_mask=mask)
        return self.output_proj(out.transpose(1, 2).reshape(b, s, -1)), new_cache


class MLP(nn.Module):
    def __init__(self, spec: LlamaSpec) -> None:
        super().__init__()
        self.w1 = nn.Linear(spec.embed_dim, spec.intermediate_dim, bias=False)
        self.w2 = nn.Linear(spec.intermediate_dim, spec.embed_dim, bias=False)
        self.w3 = nn.Linear(spec.embed_dim, spec.intermediate_dim, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.w2(F.silu(self.w1(x)) * self.w3(x))


class Layer(nn.Module):
    def __init__(self, spec: LlamaSpec) -> None:
        super().__init__()
        self.sa_norm = RMSNorm(spec.embed_dim, spec.norm_eps)
        self.attn = Attention(spec)
        self.mlp_norm = RMSNorm(spec.embed_dim, spec.norm_eps)
        self.mlp = MLP(spec)

    def forward(self, x, cos, sin, cache=None):
        h, new_cache = self.attn(self.sa_norm(x), cos, sin, cache)
        x = x + h
        return x + self.mlp(self.mlp_norm(x)), new_cache


class Llama(nn.Module):
    """torchtune TransformerDecoder with Identity token embeddings and output (as heartlib's _prepare_transformer)."""

    def __init__(self, spec: LlamaSpec) -> None:
        super().__init__()
        self.spec = spec
        self.layers = nn.ModuleList(Layer(spec) for _ in range(spec.num_layers))
        self.norm = RMSNorm(spec.embed_dim, spec.norm_eps)
        theta = rope_theta(spec.embed_dim // spec.num_heads, spec.rope_base, spec.scale_factor)
        self.register_buffer("theta", theta, persistent=False)
        self.gradient_checkpointing = False

    def rope(self, pos: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        angles = pos.float()[..., None] * self.theta.to(pos.device)
        return torch.cos(angles), torch.sin(angles)

    def forward(self, h: torch.Tensor, pos: torch.Tensor, caches: list | None = None, use_cache: bool = False):
        """h [b, s, d], pos [b, s]. Returns the normed states and, with use_cache, the layers' key/value caches.
        `caches` is used up: its entries are None afterwards."""
        cos, sin = self.rope(pos)
        new = []
        for i, layer in enumerate(self.layers):
            cache = None
            if caches is not None:  # taken out of the list, so each old cache is freed once its layer has grown it
                cache, caches[i] = caches[i], None
            if self.gradient_checkpointing and torch.is_grad_enabled() and cache is None:
                h, kv = checkpoint(layer, h, cos, sin, None, use_reentrant=False)
            else:
                h, kv = layer(h, cos, sin, cache)
            del cache
            if use_cache:
                new.append(kv)
        return self.norm(h), (new if use_cache else None)


# ---- HeartMuLa
class HeartMuLa(nn.Module):
    def __init__(self, config: HeartMuLaConfig) -> None:
        super().__init__()
        self.config = config
        bspec, dspec = config.backbone_spec(), config.decoder_spec()
        self.backbone = Llama(bspec)
        self.decoder = Llama(dspec)
        self.text_embeddings = nn.Embedding(config.text_vocab_size, bspec.embed_dim)
        self.audio_embeddings = nn.Embedding(config.audio_vocab_size * config.audio_num_codebooks, bspec.embed_dim)
        self.unconditional_text_embedding = nn.Embedding(1, bspec.embed_dim)
        self.projection = nn.Linear(bspec.embed_dim, dspec.embed_dim, bias=False)
        self.codebook0_head = nn.Linear(bspec.embed_dim, config.audio_vocab_size, bias=False)
        self.audio_head = nn.Parameter(torch.empty(config.audio_num_codebooks - 1, dspec.embed_dim,
                                                   config.audio_vocab_size))
        nn.init.normal_(self.audio_head, std=0.02)
        self.muq_linear = nn.Linear(config.muq_dim, bspec.embed_dim)

    @property
    def dtype(self) -> torch.dtype:
        return self.codebook0_head.weight.dtype

    @property
    def device(self) -> torch.device:
        return self.codebook0_head.weight.device

    def enable_gradient_checkpointing(self) -> None:
        self.backbone.gradient_checkpointing = True
        self.decoder.gradient_checkpointing = True

    @classmethod
    def load_from_state_dict(cls, config: HeartMuLaConfig, sd: dict, dtype: torch.dtype = torch.bfloat16
                             ) -> "HeartMuLa":
        with torch.device("meta"):
            model = cls(config)
        model.load_state_dict({k: v.to(dtype) for k, v in sd.items()}, strict=True, assign=True)
        for llama in (model.backbone, model.decoder):  # buffers were made on meta
            spec = llama.spec
            llama.theta = rope_theta(spec.embed_dim // spec.num_heads, spec.rope_base, spec.scale_factor)
        return model

    # ---- embeddings (heartlib's _embed_tokens / _embed_audio)
    def embed_audio(self, codebook: int, tokens: torch.Tensor) -> torch.Tensor:
        return self.audio_embeddings(tokens + codebook * self.config.audio_vocab_size)

    def embed_rows(self, tokens: torch.Tensor, tokens_mask: torch.Tensor, uncond: torch.Tensor | None,
                   muq_index: int | None = None, muq: torch.Tensor | None = None) -> torch.Tensor:
        """tokens / tokens_mask [b, s, 9] -> the backbone input [b, s, d]: the masked sum of the 8 audio embeddings and
        the text embedding (the unconditional embedding where `uncond` [b] is True); row `muq_index` holds the
        MuQ-MuLan projection (zeros: no reference audio)."""
        b, s, _ = tokens.shape
        cfg = self.config
        text = self.text_embeddings(tokens[:, :, -1])
        if uncond is not None:
            text = torch.where(uncond.view(b, 1, 1), self.unconditional_text_embedding.weight[0].view(1, 1, -1)
                               .to(text.dtype), text)
        offsets = cfg.audio_vocab_size * torch.arange(cfg.audio_num_codebooks, device=tokens.device)
        audio = self.audio_embeddings((tokens[:, :, :-1] + offsets).reshape(-1)).reshape(b, s, cfg.audio_num_codebooks,
                                                                                         -1)
        embeds = torch.cat([audio, text.unsqueeze(-2)], dim=-2)
        h = (embeds * tokens_mask.unsqueeze(-1).to(embeds.dtype)).sum(dim=2, dtype=embeds.dtype)
        if muq_index is not None:
            if muq is None:
                muq = torch.zeros(b, cfg.muq_dim, dtype=h.dtype, device=h.device)
            seg = self.muq_linear(muq.to(h.dtype))
            if uncond is not None:
                seg = torch.where(uncond.view(b, 1), self.unconditional_text_embedding.weight[0].view(1, -1)
                                  .to(seg.dtype), seg)
            h = h.clone()
            h[:, muq_index] = seg
        return h

    # ---- training
    def decoder_logits(self, last_h: torch.Tensor, codes: torch.Tensor) -> torch.Tensor:
        """last_h [n, d] (the backbone state that predicted codebook 0) and the frame's codes [n, 8] ->
        logits of codebooks 1..7 [n, 7, V], each read after the codebooks before it (teacher forcing)."""
        k = self.config.audio_num_codebooks
        embeds = [last_h.unsqueeze(1)] + [self.embed_audio(i, codes[:, i:i + 1]) for i in range(k - 1)]
        h = torch.cat(embeds, dim=1).to(last_h.dtype)  # [n, 8, d]
        pos = torch.arange(h.shape[1], device=h.device).unsqueeze(0).expand(h.shape[0], -1)
        out, _ = self.decoder(self.projection(h), pos)
        return torch.einsum("nkd,kdv->nkv", out[:, 1:], self.audio_head.to(out.dtype))

    def train_logits(self, tokens: torch.Tensor, tokens_mask: torch.Tensor, muq_index: int, prompt_len: int,
                     uncond: torch.Tensor | None, decoder_rows: torch.Tensor | None = None
                     ) -> tuple[torch.Tensor, torch.Tensor | None]:
        """tokens [1, P + N, 9]: the prompt rows, then N audio frames. Returns codebook-0 logits [N, V] for frames
        1..N (row P - 1 + i predicts frame i; the last input frame's prediction is the end-of-audio slot) and, for the
        frames listed in `decoder_rows` (indices into the N frames), codebook 1-7 logits [len, 7, V]."""
        h = self.embed_rows(tokens, tokens_mask, uncond, muq_index)
        pos = torch.arange(h.shape[1], device=h.device).unsqueeze(0)
        out, _ = self.backbone(h, pos)
        states = out[0, prompt_len - 1:]  # [N + 1, d]: the state before each frame and after the last one
        c0 = self.codebook0_head(states)
        dec = None
        if decoder_rows is not None and decoder_rows.numel():
            codes = tokens[0, prompt_len:, :-1][decoder_rows]  # [n, 8]
            dec = self.decoder_logits(states[decoder_rows], codes)
        return c0, dec

    # ---- generation (heartlib's generate_frame, without torchtune's caches)
    @torch.no_grad()
    def generate(self, tokens: torch.Tensor, tokens_mask: torch.Tensor, muq_index: int, max_frames: int,
                 temperature: float = 1.0, topk: int = 50, cfg_scale: float = 1.5,
                 generator: torch.Generator | None = None) -> torch.Tensor:
        """tokens [1, P, 9] (the prompt) -> codes [8, frames] until codebook 0 says end of audio."""
        cfg = self.config
        guided = cfg_scale != 1.0
        b = 2 if guided else 1
        uncond = torch.tensor([False, True][:b], device=tokens.device)
        toks, mask = tokens.expand(b, -1, -1), tokens_mask.expand(b, -1, -1)
        h = self.embed_rows(toks, mask, uncond if guided else None, muq_index)
        pos = torch.arange(h.shape[1], device=h.device).unsqueeze(0).expand(b, -1)
        out, caches = self.backbone(h, pos, use_cache=True)
        frames = []
        next_pos = h.shape[1]
        limit = min(max_frames, self.backbone.spec.max_seq_len - h.shape[1])
        for _ in range(max(0, limit)):
            last = out[:, -1]
            frame = self._sample_frame(last, guided, cfg_scale, temperature, topk, generator)  # [b, 8]
            if bool((frame[0] >= AUDIO_EOS).any()):
                break
            frames.append(frame[0])
            row = torch.full((b, 1, PARALLEL), EMPTY_ID, dtype=torch.long, device=h.device)
            row[:, 0, :-1] = frame
            row_mask = torch.ones_like(row, dtype=torch.bool)
            row_mask[..., -1] = False
            hx = self.embed_rows(row, row_mask, None)
            out, caches = self.backbone(hx, torch.full((b, 1), next_pos, device=h.device), caches, use_cache=True)
            next_pos += 1
        if not frames:
            return torch.zeros(cfg.audio_num_codebooks, 0, dtype=torch.long)
        return torch.stack(frames, dim=1).cpu()

    def _sample_frame(self, last_h, guided, cfg_scale, temperature, topk, generator) -> torch.Tensor:
        def pick(logits):
            if guided:
                logits = logits[1:] + (logits[:1] - logits[1:]) * cfg_scale
            sample = sample_topk(logits.float(), topk, temperature, generator)
            return sample.expand(last_h.shape[0], -1) if guided else sample

        c0 = pick(self.codebook0_head(last_h))
        codes = [c0]
        h = torch.cat([last_h.unsqueeze(1), self.embed_audio(0, c0)], dim=1)
        for i in range(1, self.config.audio_num_codebooks):
            pos = torch.arange(h.shape[1], device=h.device).unsqueeze(0).expand(h.shape[0], -1)
            out, _ = self.decoder(self.projection(h.to(last_h.dtype)), pos)
            ci = pick(out[:, -1] @ self.audio_head[i - 1].to(out.dtype))
            codes.append(ci)
            h = torch.cat([h, self.embed_audio(i, ci)], dim=1)
        return torch.cat(codes, dim=1)


def sample_topk(logits: torch.Tensor, topk: int, temperature: float,
                generator: torch.Generator | None = None) -> torch.Tensor:
    """heartlib's sample_topk ([n, V] -> [n, 1]), with an optional generator for repeatable renders."""
    logits = logits / max(float(temperature), 1e-5)
    k = min(int(topk), logits.shape[-1])
    kth = torch.topk(logits, k)[0][..., -1, None]
    logits = logits.masked_fill(logits < kth, -float("inf"))
    probs = torch.softmax(logits, dim=-1)
    return torch.multinomial(probs, 1, generator=generator)
