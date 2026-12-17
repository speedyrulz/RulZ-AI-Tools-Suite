"""MiniMax H3 transformer state-dict layouts and their conversion to the port's (the original checkpoint's) names.

Three layouts exist (key names read from the MiniMaxAI/MiniMax-H3 index files and Comfy-Org's safetensors headers):

  original   FL2VA/transformer/ and Ref2VA/transformer/ of MiniMaxAI/MiniMax-H3 (config "MiniMaxH3DiTModel") and every
             Comfy-Org single file: blocks.N.attn.qkv_proj, mlp.fc1 / fc2, adaln_proj.linear, token_refiner.blocks.N,
             video_patch_proj, condition_proj, time_embedder.proj_in / proj_out, final_layer.*, rope.inv_freq.
             The fused qkv rows are [q; k; v] stacked in Comfy-Org's files ("the reference model's post-load stack")
             and per-head interleaved ([head0: q k v, head1: ...]) in MiniMaxAI's own shards (diffusers'
             convert_minimax_h3_transformer_checkpoint_to_diffusers documents both: the shapes cannot tell them apart).
             fc1 rows are [gate; value]. Pruned files add adaln_t_table and drop time_embedder.
  diffusers  transformer/ and transformer_ref/ of MiniMaxAI/MiniMax-H3 (MiniMaxH3Transformer3DModel):
             transformer_blocks.N.attn.to_q / to_k / to_v / to_out.0, norm_q / norm_k, ff.net.0.proj ([value; gate],
             diffusers' SwiGLU order) / ff.net.2, token_refiner.refiner_blocks.N, proj_in, audio_proj_in,
             context_embedder, time_embedder.linear_1 / linear_2, norm_out.norm / linear, proj_out, audio_proj_out.
  port       the original names with [q; k; v] stacked (rulztrainer.h3.model), so Comfy-Org's files load as they are.

The mappings are exact inverses of diffusers' own converter, which the tests run against them."""
from __future__ import annotations

import re

import torch

from .. import quant as Q

DIT_PREFIXES = ("model.diffusion_model.", "diffusion_model.")
# a Comfy-Org / original H3 diffusion model (ComfyUI's model_detection keys on the first two)
MARKERS = ("video_patch_proj.weight", "audio_patch_proj.weight", "condition_proj.weight")

_TO_PORT = (
    (r"^transformer_blocks\.(\d+)\.", r"blocks.\1."),
    (r"^token_refiner\.refiner_blocks\.(\d+)\.", r"token_refiner.blocks.\1."),
    (r"\.attn\.norm_q\.", ".attn.q_norm."),
    (r"\.attn\.norm_k\.", ".attn.k_norm."),
    (r"\.attn\.to_out\.0\.", ".attn.out_proj."),
    (r"\.ff\.net\.0\.proj\.", ".mlp.fc1."),
    (r"\.ff\.net\.2\.", ".mlp.fc2."),
    (r"^proj_in\.", "video_patch_proj."),
    (r"^audio_proj_in\.", "audio_patch_proj."),
    (r"^context_embedder\.", "condition_proj."),
    (r"^time_embedder\.linear_1\.", "time_embedder.proj_in."),
    (r"^time_embedder\.linear_2\.", "time_embedder.proj_out."),
    (r"^norm_out\.norm\.", "final_layer.norm."),
    (r"^norm_out\.linear\.", "final_layer.adaln_proj.linear."),
    (r"^proj_out\.", "final_layer.video_out."),
    (r"^audio_proj_out\.", "final_layer.audio_out."),
)


def is_h3_state(keys) -> bool:
    keys = set(keys)
    return all(m in keys for m in MARKERS)


def is_h3_image_state(keys) -> bool:
    """A MiniMax-H3-Image diffusion model: H3's layout without the audio stream (ComfyUI's model_detection rule)."""
    keys = set(keys)
    return ("video_patch_proj.weight" in keys and "condition_proj.weight" in keys
            and "audio_patch_proj.weight" not in keys)


def is_diffusers_state(keys) -> bool:
    keys = set(keys)
    return "proj_in.weight" in keys and "audio_proj_in.weight" in keys and "context_embedder.weight" in keys


# ---------------------------------------------------------------- MiniMax-H3-Image's per-step (PDD) output heads
# Three layouts of the same heads (compared on the released bytes, 10 Nov 2026):
#   fused      MiniMaxAI's pdd_fused_heads.safetensors: video_out.weight [n, 96, hidden], video_out.bias [n, 96], each a
#              full head (they replace transformer/'s own final_layer.video_out, which is none of them)
#   diffusers  pdd_proj_out.k.weight / .bias = fused head k
#   stacked    Comfy-Org's final_layer.video_out [n * 96, hidden]: block 0 = head 0, block k = head k - head 0 (the port)

PDD_HEAD = re.compile(r"^pdd_proj_out\.(\d+)\.(weight|bias)$")


def stack_pdd_heads(weight: torch.Tensor, bias: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Full heads [n, out, hidden] / [n, out] -> the stacked bank [n * out, hidden] / [n * out] (fp32)."""
    w, b = weight.float().clone(), bias.float().clone()
    w[1:] -= w[:1]
    b[1:] -= b[:1]
    return w.flatten(0, 1).contiguous(), b.flatten(0, 1).contiguous()


def unstack_pdd_heads(weight: torch.Tensor, bias: torch.Tensor, n: int) -> tuple[torch.Tensor, torch.Tensor]:
    """The stacked bank -> full heads [n, out, hidden] / [n, out] (the inverse of stack_pdd_heads)."""
    w, b = weight.float().unflatten(0, (n, -1)).clone(), bias.float().unflatten(0, (n, -1)).clone()
    w[1:] += w[:1]
    b[1:] += b[:1]
    return w, b


def fold_diffusers_pdd_heads(state: dict) -> dict:
    """diffusers' pdd_proj_out.k.* of a MiniMaxH3ImageTransformer2DModel state -> final_layer.video_out.* (stacked),
    in place; a state without them is returned as it is."""
    heads: dict[int, dict[str, torch.Tensor]] = {}
    for k in [k for k in state if PDD_HEAD.match(k)]:
        m = PDD_HEAD.match(k)
        heads.setdefault(int(m.group(1)), {})[m.group(2)] = state.pop(k)
    if not heads:
        return state
    order = sorted(heads)
    if order != list(range(len(order))) or any(set(h) != {"weight", "bias"} for h in heads.values()):
        raise ValueError(f"pdd_proj_out: incomplete output heads {order}")
    w, b = stack_pdd_heads(torch.stack([heads[i]["weight"] for i in order]),
                           torch.stack([heads[i]["bias"] for i in order]))
    state["final_layer.video_out.weight"], state["final_layer.video_out.bias"] = w, b
    return state


def _ceil_half(n: int) -> int:
    return -(-n // 2)


def _swapped_rows(w, n: int, h: int, i: int, j: int, low_rank: bool = True) -> torch.Tensor:
    """Rows i..j of [b; a] in fp32, where a = rows 0..h and b = rows h..n of the nvfp4 weight w (low_rank=False: of
    its residual alone, without an nvfp4 stabilizer's part)."""
    nb = n - h
    parts = []
    if i < nb:
        parts.append(w.dequantize_rows(h + i, h + min(j, nb), low_rank=low_rank))
    if j > nb:
        parts.append(w.dequantize_rows(max(i, nb) - nb, j - nb, low_rank=low_rank))
    return parts[0] if len(parts) == 1 else torch.cat(parts)


def swap_halves(w):
    """[a; b] -> [b; a] by rows: diffusers' [value; gate] <-> the checkpoint's [gate; value] (a permutation of output
    rows, so an int8 weight with its per-row scales swaps as it is)."""
    if isinstance(w, Q.QuantWeight):
        if w.fmt == "nvfp4":  # requantized from [b; a] a row chunk at a time (a: torch.chunk's first, larger half)
            n, h = w.orig_shape[0], _ceil_half(w.orig_shape[0])
            if w.stabilized:  # the residual requantized swapped; the stabilizer's up factor swapped by rows as it is
                out = Q.quantize_rows(lambda i, j: _swapped_rows(w, n, h, i, j, low_rank=False), n, w.orig_shape[1],
                                      "nvfp4", device=w.qdata.device)
                out.lr_up, out.lr_down = torch.cat([w.lr_up[h:], w.lr_up[:h]]), w.lr_down
                return out
            return Q.quantize_rows(lambda i, j: _swapped_rows(w, n, h, i, j), n, w.orig_shape[1], "nvfp4",
                                   device=w.qdata.device)
        qa, qb = w.qdata.chunk(2, 0)
        sa, sb = w.scale.chunk(2, 0)
        return Q.QuantWeight(w.fmt, torch.cat([qb, qa]), torch.cat([sb, sa]), None, w.orig_shape, w.group)
    a, b = w.chunk(2, 0)
    return torch.cat([b, a])


def deinterleave_qkv(w: torch.Tensor, heads: int, head_dim: int) -> torch.Tensor:
    """MiniMaxAI's per-head interleaved fused qkv rows [head: q k v] -> [q_all; k_all; v_all]."""
    return w.reshape(heads, 3, head_dim, *w.shape[1:]).transpose(0, 1).reshape(w.shape)


def interleave_qkv(w: torch.Tensor, heads: int, head_dim: int) -> torch.Tensor:
    """The inverse of deinterleave_qkv."""
    return w.reshape(3, heads, head_dim, *w.shape[1:]).transpose(0, 1).reshape(w.shape)


def diffusers_to_port(state: dict) -> dict:
    """diffusers' MiniMaxH3Transformer3DModel state -> the port's names (consumes `state`): to_q / to_k / to_v fused
    into qkv_proj ([q; k; v]), ff.net.0.proj's halves swapped into fc1's [gate; value]."""
    out, qkv = {}, {}
    for k in list(state):
        v = state.pop(k)
        m = re.match(r"^(.*\.attn)\.to_([qkv])\.weight$", k)
        if m:
            qkv.setdefault(m.group(1), {})[m.group(2)] = v
            continue
        nk = k
        for pat, rep in _TO_PORT:
            nk = re.sub(pat, rep, nk)
        if nk.endswith(".mlp.fc1.weight"):
            v = swap_halves(v)
        out[nk] = v
    for stem, parts in qkv.items():
        nk = stem
        for pat, rep in _TO_PORT:
            nk = re.sub(pat, rep, nk)
        if set(parts) != {"q", "k", "v"}:
            raise ValueError(f"{stem}: to_q / to_k / to_v incomplete")
        if any(isinstance(p, Q.QuantWeight) for p in parts.values()):
            raise ValueError("a quantized diffusers-layout MiniMax H3 transformer is not supported (load bf16)")
        out[f"{nk}.qkv_proj.weight"] = torch.cat([parts["q"], parts["k"], parts["v"]])
    out.pop("rope.inv_freq", None)
    return out


def port_to_diffusers(state: dict) -> dict:
    """The port's state -> diffusers' names (the inverse of diffusers_to_port; tests and exports)."""
    back = [(r"^blocks\.(\d+)\.", r"transformer_blocks.\1."),
            (r"^token_refiner\.blocks\.(\d+)\.", r"token_refiner.refiner_blocks.\1."),
            (r"\.attn\.q_norm\.", ".attn.norm_q."), (r"\.attn\.k_norm\.", ".attn.norm_k."),
            (r"\.attn\.out_proj\.", ".attn.to_out.0."), (r"\.mlp\.fc1\.", ".ff.net.0.proj."),
            (r"\.mlp\.fc2\.", ".ff.net.2."), (r"^video_patch_proj\.", "proj_in."),
            (r"^audio_patch_proj\.", "audio_proj_in."), (r"^condition_proj\.", "context_embedder."),
            (r"^time_embedder\.proj_in\.", "time_embedder.linear_1."),
            (r"^time_embedder\.proj_out\.", "time_embedder.linear_2."), (r"^final_layer\.norm\.", "norm_out.norm."),
            (r"^final_layer\.adaln_proj\.linear\.", "norm_out.linear."), (r"^final_layer\.video_out\.", "proj_out."),
            (r"^final_layer\.audio_out\.", "audio_proj_out.")]
    out = {}
    for k, v in state.items():
        nk = k
        for pat, rep in back:
            nk = re.sub(pat, rep, nk)
        if nk.endswith(".attn.qkv_proj.weight"):
            q, kk, vv = v.chunk(3, 0)
            stem = nk[: -len(".qkv_proj.weight")]
            out[f"{stem}.to_q.weight"], out[f"{stem}.to_k.weight"], out[f"{stem}.to_v.weight"] = q, kk, vv
            continue
        if nk.endswith(".ff.net.0.proj.weight"):
            v = swap_halves(v)
        out[nk] = v
    return out


def original_to_port(state: dict, interleaved: bool, heads: int, head_dim: int) -> dict:
    """An original-layout state (Comfy-Org file or MiniMaxAI shards) -> the port's: prefixes stripped, MiniMaxAI's
    interleaved qkv de-interleaved (bf16 only: a quantized interleaved file does not exist). rope.inv_freq is kept for
    config_from_state (its length and base); the loader drops it (the port recomputes it)."""
    out = {}
    for k in list(state):
        v = state.pop(k)
        for p in DIT_PREFIXES:
            if k.startswith(p):
                k = k[len(p):]
                break
        if k.endswith("comfy_attention.config"):
            continue
        if interleaved and k.endswith(".attn.qkv_proj.weight"):
            if isinstance(v, Q.QuantWeight):
                raise ValueError("an interleaved-qkv quantized MiniMax H3 file is not supported")
            v = deinterleave_qkv(v, heads, head_dim)
        out[k] = v
    return out


def _count(keys, pattern: str) -> int:
    n = 0
    while pattern.format(n) in keys:
        n += 1
    return n


def config_from_state(state: dict) -> dict:
    """The port's config from an original-layout (maybe quantized, maybe pruned) state, as ComfyUI's model_detection
    reads it."""
    def shape(k):
        v = state[k]
        return tuple(v.orig_shape) if isinstance(v, Q.QuantWeight) else tuple(v.shape)

    keys = set(state)
    head_dim = shape("blocks.0.attn.q_norm.weight")[0]
    hidden, patch_dim = shape("video_patch_proj.weight")
    # a token is a 1x2x2 patch of the latent, in and out: more output rows than that are stacked per-step (PDD) heads
    pdd_steps = max(1, shape("final_layer.video_out.weight")[0] // patch_dim)
    cfg = dict(hidden_size=hidden, num_layers=_count(keys, "blocks.{}.norm1.weight"),
               token_refiner_num_layers=_count(keys, "token_refiner.blocks.{}.norm1.weight"),
               attention_head_dim=head_dim, num_attention_heads=shape("blocks.0.attn.qkv_proj.weight")[0] // (3 * head_dim),
               ffn_hidden_size=shape("blocks.0.mlp.fc1.weight")[0] // 2,
               latents_dim=patch_dim // 4,
               audio_latents_dim=(shape("final_layer.audio_out.weight")[0] if "final_layer.audio_out.weight" in keys
                                  else None),  # None: no audio stream (MiniMax-H3-Image)
               text_dim=shape("condition_proj.weight")[1], pdd_steps=pdd_steps)
    if "adaln_t_table" in keys:
        grid, t_dim = shape("adaln_t_table")
        cfg.update(adaln_curve_grid=grid, time_embed_dim=t_dim)
    else:
        cfg.update(timestep_input_dim=shape("time_embedder.proj_in.weight")[1],
                   time_embed_hidden_size=shape("time_embedder.proj_in.weight")[0],
                   time_embed_dim=shape("time_embedder.proj_out.weight")[0])
    if "rope.inv_freq" in keys:  # theta^(-k / F): F from its length, theta from its second value (ComfyUI reads F)
        freq = state["rope.inv_freq"]
        cfg["rope_inv_freq_len"] = shape("rope.inv_freq")[0]
        if freq.device.type != "meta" and cfg["rope_inv_freq_len"] > 1 and float(freq[1]) > 0:
            theta = float(freq[1].double() ** -cfg["rope_inv_freq_len"])
            cfg["rope_theta"] = float(round(theta)) if abs(theta - round(theta)) < 1e-4 * theta else theta
    return cfg


def diffusers_config_to_port(config: dict, audio: bool = True) -> dict:
    """diffusers' MiniMaxH3Transformer3DModel config.json -> the port's config (audio False: its
    MiniMaxH3ImageTransformer2DModel, which has no audio stream and num_pdd_heads output heads)."""
    return dict(hidden_size=config.get("hidden_size", 5376), num_layers=config.get("num_layers", 50),
                token_refiner_num_layers=config.get("num_refiner_layers", 2),
                num_attention_heads=config.get("num_attention_heads", 56),
                attention_head_dim=config.get("attention_head_dim", 128), ffn_hidden_size=config.get("ffn_dim", 14336),
                latents_dim=config.get("in_channels", 24),
                audio_latents_dim=config.get("audio_in_channels", 32) if audio else None,
                pdd_steps=1 if audio else int(config.get("num_pdd_heads", 1)),
                patch_size=list(config.get("patch_size", (1, 2, 2))), text_dim=config.get("text_dim", 5120),
                timestep_input_dim=config.get("freq_dim", 256),
                time_embed_hidden_size=config.get("time_embed_hidden_dim", 5376),
                time_embed_dim=config.get("time_embed_dim", 2688), rope_inv_freq_len=config.get("rope_freq_dim", 16),
                rope_theta=config.get("rope_theta", 10000.0), norm_eps=config.get("norm_eps", 1e-5),
                qk_norm_eps=config.get("qk_norm_eps", 1e-5), final_norm_eps=config.get("final_norm_eps", 1e-5))
