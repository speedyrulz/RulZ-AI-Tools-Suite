"""MiniMax H3 first / last frame conditioning ("fl2va") for clip samples: inference only.

The FL2VA checkpoint renders a clip that starts and/or ends on a given picture. The picture is not written into the
noisy clip: it rides as extra rows of the packed sequence, [text | keyframe rows | target audio | target video]
(diffusers' MiniMaxH3PrepareLayoutStep.build_packed_sequence with keyframe_anchors, ComfyUI's PackedLayout):

  - each keyframe is the picture's normalized H3 VAE latent [1, 24, h, w] on the clip's own grid, patchified like a
    target frame and blended with a trace of noise, rows = 0.999 * rows + 0.001 * noise (the released model's
    conditioning level, diffusers' keyframe_noise_aug, ComfyUI's VISUAL_COND_TIMESTEP). The noise is ComfyUI's rule:
    a CPU generator seeded with the render's seed, restarted for every keyframe, drawn in the patchified rows' shape
    (comfy/ldm/minimax/model.py _cond_video_rows). The rows go through video_patch_proj like the target's;
  - the rows sit at their own time t = max(1 - sigma, 0.999), near clean whatever the step, with the video tag, so
    each block's AdaLN modulates them as (keyframe time, video) where the target rows get (video time, video), the
    text (video time, text) and the audio (audio time, audio) (diffusers' build_row_timesteps);
  - rotary positions: the keyframe of pixel frame i has the target's (h, w) grid at t = L + 5/3 * i (L the real text
    length): frame 0 at the clip's first latent frame, the last pixel frame (17n + 4) at L + 5/3 * (17n + 4);
  - they are never denoised: the output heads read the target rows only.

Everything else is the plain forward (rulztrainer.h3.model.MiniMaxH3Transformer.forward): this module runs the same
modules in the same order, so with no keyframe it gives the plain forward's numbers bit for bit (tests/test_h3.py).
It is a separate path so the training forward, its checkpointing and its compiled graphs stay as they are: the blocks
are run through their submodules (norm1, attn, norm2, mlp, adaln_proj), never through the block's own (possibly
torch.compile'd) call, and the block's forward hooks (block swap streaming its weights in and out) are fired around
each block as its own call would. A model split's device hand-off works as in the forward.

Not here: the text encoder seeing the pictures. ComfyUI's MiniMaxH3ImageToVideo and diffusers' fl2va pipeline also
put each keyframe into the prompt as a "<Picture i>: " vision block of Qwen3-VL; RulZ AI Trainer encodes prompts as
text only (the vision tower is not loaded), so these samples are the text-only form of the same conditioning:
ComfyUI's plain text encode with MiniMaxH3AddGuide at frame 0 and -1, or Fizgig's clip previews (#376).

The Ref2VA base's reference pictures (h3/reference.py) ride on the same path: forward_keyframes' refs pack them after
the keyframes, each on its own grid, and text_tags mark the prompt's vision blocks; the text encoder does see those."""
from __future__ import annotations

import torch

from .model import (AUDIO_CHANNELS, AUDIO_TAG, PATCH, ROPE_FRAME_RESCALE, TEXT_TAG, VIDEO_TAG, _gated, _modulate,
                    _module_device, _wdtype, audio_sigma, frame_grid, inv_freq, patchify, pixel_frames, rope_tables,
                    unpatchify)
from .sampler import h3_sigmas, snap_frames, video_latent_frames

COND_TIME = 0.999  # the keyframe rows' noise blend and their floor on the model time (1 = clean)


def condition_rows(latent: torch.Tensor, seed: int, aug: float = COND_TIME) -> torch.Tensor:
    """[1, 24, h, w] normalized keyframe latent -> [h/2 * w/2, 96] fp32 rows, blended aug * rows + (1 - aug) * noise
    with noise from a CPU generator seeded `seed` in the rows' shape (ComfyUI's _cond_video_rows; each keyframe
    restarts the same seed)."""
    if latent.ndim != 4 or latent.shape[0] != 1:
        raise ValueError(f"a keyframe latent is [1, C, h, w], got {tuple(latent.shape)}")
    rows = patchify(latent.float())[0]
    if aug < 1.0:
        noise = torch.randn(rows.shape, generator=torch.Generator("cpu").manual_seed(int(seed)), dtype=torch.float32)
        rows = aug * rows + (1.0 - aug) * noise.to(rows.device)
    return rows


def reference_positions(model, text_lens: torch.Tensor, text_len: int, height: int, width: int, latent_frames: int,
                        indices, ref_grids) -> torch.Tensor:
    """[B, S + K * N + sum(R_i) + A + V, 3] float64 of [text | keyframes | references | audio | video] (Ref2VA,
    diffusers' build_ref2va_packed_sequence): reference picture i is one frame on its own (h_i, w_i) latent grid at
    t = L + i, and each picture moves the clock on by 1, so the keyframes and the clip start at L + R (R pictures)
    instead of L. ref_grids: [(h_i, w_i) latent cells, ...] in packed order; none gives keyframe_positions."""
    n_refs = len(ref_grids)
    pos = keyframe_positions(model, text_lens + n_refs, text_len, height, width, latent_frames, indices)
    if not n_refs:
        return pos
    batch = pos.shape[0]
    cursor = text_lens.detach().to("cpu", torch.float64).view(batch, 1)
    blocks = []
    for i, (rh, rw) in enumerate(ref_grids):
        grid, _ = frame_grid(int(rh), int(rw))
        g = torch.empty(batch, grid.shape[0], 3, dtype=torch.float64)
        g[:, :, 0] = cursor + float(i)
        g[:, :, 1:] = grid[None]
        blocks.append(g)
    n_kf = len(indices) * (height // PATCH) * (width // PATCH)
    cut = text_len + n_kf
    return torch.cat([pos[:, :cut], *blocks, pos[:, cut:]], dim=1)


def text_tag_runs(tags, n_text: int) -> list[tuple[int, int, int]]:
    """[(start, stop, tag), ...] of the text rows: one TEXT_TAG run without tags, else a run per stretch of equal
    tags (Ref2VA: a picture's vision block, its <|vision_start|> and <|vision_end|> too, is VIDEO_TAG)."""
    if tags is None:
        return [(0, n_text, TEXT_TAG)]
    tags = [int(t) for t in torch.as_tensor(tags).reshape(-1).tolist()]
    if len(tags) != n_text:
        raise ValueError(f"text_tags has {len(tags)} rows, the text {n_text}")
    if any(t not in (TEXT_TAG, VIDEO_TAG) for t in tags):
        raise ValueError(f"text_tags are {TEXT_TAG} (text) or {VIDEO_TAG} (a vision block)")
    runs, start = [], 0
    for i in range(1, n_text + 1):
        if i == n_text or tags[i] != tags[start]:
            runs.append((start, i, tags[start]))
            start = i
    return runs


def keyframe_positions(model, text_lens: torch.Tensor, text_len: int, height: int, width: int, latent_frames: int,
                       indices) -> torch.Tensor:
    """[B, S + K * N + A + V, 3] float64: the model's own [text | audio | video] positions with K keyframe blocks
    spliced in after the text, each the target's (h, w) grid at t = L + 5/3 * its pixel frame."""
    pos = model.positions(text_lens, text_len, height, width, latent_frames)
    if not indices:
        return pos
    grid, _ = frame_grid(height, width)
    batch, per_frame = pos.shape[0], grid.shape[0]
    cursor = text_lens.detach().to("cpu", torch.float64).view(batch, 1)
    blocks = []
    for idx in indices:
        g = torch.empty(batch, per_frame, 3, dtype=torch.float64)
        g[:, :, 0] = cursor + ROPE_FRAME_RESCALE * float(idx)
        g[:, :, 1:] = grid[None]
        blocks.append(g)
    return torch.cat([pos[:, :text_len], *blocks, pos[:, text_len:]], dim=1)


def _call_hooked(block, fn, *args):
    """fn(*args) wrapped in the block's forward pre-hooks and forward hooks, as block(*args) runs them (block swap's
    weight streaming: rulztrainer.blockswap), without the block's own call (a compiled block's graph)."""
    if block._forward_pre_hooks_with_kwargs or block._forward_hooks_with_kwargs:
        raise RuntimeError("a block with keyword forward hooks: the keyframe path does not know how to call it")
    for hook in tuple(block._forward_pre_hooks.values()):
        got = hook(block, args)
        if got is not None:
            args = got if isinstance(got, tuple) else (got,)
    out = fn(*args)
    for hook in tuple(block._forward_hooks.values()):
        got = hook(block, args, out)
        if got is not None:
            out = got
    return out


def _run_block(block, x, temb, temb_c, cos, sin, key_mask, n_text: int, n_cond: int, n_audio: int, runs=None):
    """rulztrainer.h3.model.DiTBlock.forward with the keyframe / reference segment between the text and the audio (its
    own time, the video tag). runs: text_tag_runs (None: all text). With n_cond 0 and no runs the segments, and the
    numbers, are the DiTBlock's."""
    batch = x.shape[0]
    mod = block.adaln_proj(temb)  # [2B, 3, 6, hidden]: video time, then audio time
    mv, ma = mod[:batch], mod[batch:]
    if runs is None:
        mods = [mv[:, TEXT_TAG]]
        bounds = [(0, n_text)]
    else:  # the text's vision blocks: the video tag at the video time (ComfyUI's text_token_tags)
        mods = [mv[:, tag] for _, _, tag in runs]
        bounds = [(a, b) for a, b, _ in runs]
    if n_cond:
        mods.append(block.adaln_proj(temb_c)[:, VIDEO_TAG])
        bounds.append((n_text, n_text + n_cond))
    a0 = n_text + n_cond
    mods += [ma[:, AUDIO_TAG], mv[:, VIDEO_TAG]]
    bounds += [(a0, a0 + n_audio), (a0 + n_audio, x.shape[1])]
    h = _modulate(block.norm1(x), bounds, mods, 1, 0)
    x = _gated(x, block.attn(h, cos, sin, key_mask), bounds, mods, 2)
    h = _modulate(block.norm2(x), bounds, mods, 4, 3)
    return _gated(x, block.mlp(h), bounds, mods, 5)


@torch.no_grad()
def forward_keyframes(model, hidden_states: torch.Tensor, timestep, encoder_hidden_states: torch.Tensor,
                      encoder_attention_mask: torch.Tensor | None = None, keyframes=(),
                      audio_states: torch.Tensor | None = None, return_audio: bool = False, refs=(), text_tags=None):
    """The forward of a clip [B, 24, T, h, w] (T = 5n + 2) with keyframe rows; inference only (no gradients).

    keyframes: [(pixel frame, rows [h/2 * w/2, 96] fp32), ...] in packed order, rows from condition_rows (already
    blended with their noise), the same for every sample of the batch. timestep, the masks, audio_states and the
    return value are the forward's (the noise-ward velocity, and with return_audio the audio rows').

    Ref2VA (h3/reference.py): refs [((h_i, w_i) latent cells, rows [h_i/2 * w_i/2, 96] fp32), ...] the reference
    pictures' rows (condition_rows, each on its own grid), packed after the keyframes with the keyframes' time and
    tag; text_tags [S] the text rows' tags (1 text, 0 a picture's vision block), the same for every sample."""
    if hidden_states.ndim != 5 or hidden_states.shape[1] != model.latent_channels or hidden_states.shape[2] < 2:
        raise ValueError(f"keyframes condition a clip [B, {model.latent_channels}, T, h, w] (T = 5n + 2)")
    if not model.has_audio:
        raise ValueError("this model renders stills only (MiniMax-H3-Image): no keyframes")
    if encoder_hidden_states.ndim != 3 or encoder_hidden_states.shape[2] != model.text_dim:
        raise ValueError(f"encoder_hidden_states must be [B, S, {model.text_dim}]")
    batch, _, n_frames, height, width = hidden_states.shape
    if height % PATCH or width % PATCH:
        raise ValueError("keyframes need a clip on whole 32 px (an even latent grid)")
    hp, wp = height // PATCH, width // PATCH
    last = pixel_frames(n_frames) - 1
    indices = []
    for idx, rows in keyframes:
        if not 0 <= int(idx) <= last:
            raise ValueError(f"keyframe at pixel frame {idx}: the clip has frames 0-{last}")
        if tuple(rows.shape) != (hp * wp, model.latent_channels * PATCH * PATCH):
            raise ValueError(f"keyframe rows {tuple(rows.shape)} are not the clip's grid ({hp * wp} rows): encode "
                             "the picture at the clip's own size")
        indices.append(int(idx))
    ref_grids = []
    for grid, rows in refs:
        rh, rw = int(grid[0]), int(grid[1])
        if rh < PATCH or rw < PATCH or rh % PATCH or rw % PATCH:
            raise ValueError(f"a reference picture's latent grid {(rh, rw)} is not whole 32 px")
        if tuple(rows.shape) != ((rh // PATCH) * (rw // PATCH), model.latent_channels * PATCH * PATCH):
            raise ValueError(f"reference rows {tuple(rows.shape)} are not its grid {(rh, rw)}")
        ref_grids.append((rh, rw))
    device = hidden_states.device
    dtype = _wdtype(model.condition_proj)
    text_len = encoder_hidden_states.shape[1]
    runs = None if text_tags is None else text_tag_runs(text_tags, text_len)
    audio_frames = model.audio_frames_for(n_frames)
    n_audio = audio_frames * AUDIO_CHANNELS
    n_cond = len(indices) * hp * wp + sum((rh // PATCH) * (rw // PATCH) for rh, rw in ref_grids)

    sigma_v = torch.as_tensor(timestep, device=device, dtype=torch.float32).reshape(-1).expand(batch) / 1000.0
    sigma_a = audio_sigma(sigma_v, model.shift_video, model.shift_audio)
    temb = model.time_embedding(torch.cat([1.0 - sigma_v, 1.0 - sigma_a]))  # [2B, t_dim]: video, then audio
    temb_c = model.time_embedding((1.0 - sigma_v).clamp(min=COND_TIME)) if n_cond else None
    if audio_states is None:
        audio_states = model.audio_placeholder(sigma_a, batch, device, frames=audio_frames)
    if audio_states.shape != (batch, n_audio, model.audio_channels):
        raise ValueError(f"audio_states must be [B, {n_audio}, {model.audio_channels}]")

    if encoder_attention_mask is not None:
        valid = encoder_attention_mask.to(device=device, dtype=torch.bool)
        text_lens = valid.sum(dim=1)
        padded = not bool(valid.all())
    else:
        valid, padded = None, False
        text_lens = torch.full((batch,), text_len, device=device, dtype=torch.long)
    n_video = n_frames * hp * wp
    key_mask = txt_mask = None
    if padded:
        key_mask = torch.cat([valid, valid.new_ones(batch, n_cond + n_audio + n_video)], dim=1)[:, None, None, :]
        txt_mask = valid[:, None, None, :]
    if ref_grids:
        pos = reference_positions(model, text_lens, text_len, height, width, n_frames, indices, ref_grids).to(device)
    else:
        pos = keyframe_positions(model, text_lens, text_len, height, width, n_frames, indices).to(device)
    cos, sin = rope_tables(pos, inv_freq(model.rope_freq_dim, model.rope_theta, device))

    txt = model.token_refiner(model.condition_proj(encoder_hidden_states.to(device, dtype)), txt_mask)
    rows = patchify(hidden_states.transpose(1, 2).flatten(0, 1)).unflatten(0, (batch, n_frames)).flatten(1, 2)
    vid = model.video_patch_proj(rows.to(_wdtype(model.video_patch_proj))).to(txt.dtype)
    aud = model.audio_patch_proj(audio_states.to(device, _wdtype(model.audio_patch_proj))).to(txt.dtype)
    parts = [txt]
    if n_cond:
        cond = torch.cat([r.to(device, torch.float32) for _, r in list(keyframes) + list(refs)])
        cond = model.video_patch_proj(cond.to(_wdtype(model.video_patch_proj))).to(txt.dtype)
        parts.append(cond.unsqueeze(0).expand(batch, -1, -1))
    x = torch.cat(parts + [aud, vid], dim=1)

    split = getattr(model, "split_devices", None)
    for block in model.blocks:
        if split:
            bdev = _module_device(block)
            if bdev is not None and x.device != bdev:
                x, temb, cos, sin = x.to(bdev), temb.to(bdev), cos.to(bdev), sin.to(bdev)
                temb_c = temb_c.to(bdev) if temb_c is not None else None
                key_mask = key_mask.to(bdev) if key_mask is not None else None
        x = _call_hooked(block, lambda h, b=block: _run_block(b, h, temb, temb_c, cos, sin, key_mask, text_len,
                                                               n_cond, n_audio, runs), x)

    if n_cond:  # the keyframe rows are context: the heads read text, audio and video as the forward lays them out
        x = torch.cat([x[:, :text_len], x[:, text_len + n_cond:]], dim=1)
    if split:
        fdev = _module_device(model.final_layer)
        if fdev is not None and x.device != fdev:
            x, temb = x.to(fdev), temb.to(fdev)
    video, audio = model.final_layer(x, temb, text_len, n_audio, model.pdd_weights(sigma_v, None))
    frames = unpatchify(video.float().unflatten(1, (n_frames, hp * wp)).flatten(0, 1), model.latent_channels,
                        height, width)
    out = -frames.unflatten(0, (batch, n_frames)).transpose(1, 2).to(device)
    if return_audio:
        return out, -audio.float().to(device)
    return out


@torch.no_grad()
def sample_keyframes(model, pos_embeds, pos_mask, neg_embeds, neg_mask, *, width, height, keyframes, steps=30,
                     cfg=1.0, shift=None, seed=0, skip_layer=-1, device="cuda", progress=None, sigmas=None,
                     frames=1, refs=(), pos_tags=None, with_audio=False):
    """rulztrainer.h3.sampler.sample for a clip that starts and/or ends on a picture: the same noise (the same seed
    gives the same clip noise as a text-only render), schedule and Euler steps, each step's forward with the
    keyframe rows. keyframes: [(pixel frame, normalized latent [1, 24, H/16, W/16]), ...] at the clip's rounded size
    (whole 32 px), pixel frame 0 (first) or frames - 1 (last); a negative index counts from the end. Their noise
    blend uses `seed` (ComfyUI's rule). A CFG above 1 gives the uncond pass the same keyframes (Fizgig's previews).
    Returns the clip's normalized latents [1, 24, 5n + 2, H/16, W/16] (fp32).

    Ref2VA (h3/reference.py): refs [normalized latent [1, 24, h_i, w_i], ...] the reference pictures (each at its own
    size), blended with noise by the same rule; pos_tags [S] the positive text's row tags (its "<Picture i>" vision
    blocks). A CFG above 1 runs the uncond pass on the negative text alone, without the pictures, as ComfyUI does
    (its MiniMax H3 Reference to Video node puts them on the positive conditioning only).

    with_audio: returns (latents, audio [1, 2 * A, 32] fp32) as h3/sampler.sample does; the default return and the
    noise are unchanged."""
    gen = torch.Generator("cpu").manual_seed(seed)
    h, w = max(2, height // 32 * 2), max(2, width // 32 * 2)
    t = video_latent_frames(snap_frames(frames))
    if t <= 1:
        raise ValueError("keyframes condition clip samples only (sample_frames above 1)")
    last = pixel_frames(t) - 1
    cond = []
    for idx, z in keyframes:
        idx = int(idx) + (last + 1 if int(idx) < 0 else 0)
        if tuple(z.shape[-2:]) != (h, w):
            raise ValueError(f"keyframe latent {tuple(z.shape[-2:])} is not the clip's grid {(h, w)}: encode it at "
                             f"{w * 16}x{h * 16}")
        cond.append((idx, condition_rows(z.reshape(1, -1, h, w), seed).to(device)))
    ref_rows = []
    for z in refs:  # (each restarts the seed, as the keyframes do: ComfyUI's _cond_video_rows)
        rh, rw = int(z.shape[-2]), int(z.shape[-1])
        ref_rows.append(((rh, rw), condition_rows(z.reshape(1, -1, rh, rw), seed).to(device)))
    shape = (1, model.latent_channels, t, h, w)
    latents = torch.randn(shape, generator=gen).to(device)
    n_audio = model.audio_frames_for(t) * AUDIO_CHANNELS
    audio = torch.randn((1, n_audio, model.audio_channels), generator=gen).to(device)
    sigmas = (h3_sigmas(steps, model.shift_video) if sigmas is None else torch.as_tensor(sigmas, dtype=torch.float32))
    sigmas = sigmas.to(device)
    pos_embeds, pos_mask = pos_embeds.to(device), pos_mask.to(device)
    if neg_embeds is not None:
        neg_embeds, neg_mask = neg_embeds.to(device), neg_mask.to(device)
    n = len(sigmas) - 1
    for i in range(n):
        sigma, sigma_next = sigmas[i], sigmas[i + 1]
        ts = sigma * 1000.0
        x = latents.to(torch.bfloat16)
        pred, pred_audio = forward_keyframes(model, x, ts, pos_embeds, pos_mask, cond, audio_states=audio,
                                             return_audio=True, refs=ref_rows, text_tags=pos_tags)
        if cfg != 1.0 and neg_embeds is not None:
            un, un_audio = forward_keyframes(model, x, ts, neg_embeds, neg_mask, cond, audio_states=audio,
                                             return_audio=True)
            pred, pred_audio = un + cfg * (pred - un), un_audio + cfg * (pred_audio - un_audio)
        latents = latents + (sigma_next - sigma) * pred.float()
        a, a_next = (audio_sigma(s, model.shift_video, model.shift_audio) for s in (sigma, sigma_next))
        audio = audio + (a_next - a) * pred_audio.float()
        if progress:
            progress(i + 1, n)
    return (latents, audio.float()) if with_audio else latents


def encode_keyframe(arch, vae, path, width: int, height: int) -> torch.Tensor:
    """A picture (or a video's first frame) centre-cropped to the clip's rounded size (whole 32 px, as the sampler
    rounds) and encoded through the H3 VAE: the normalized latent [1, 24, H/16, W/16] on the CPU, fp32."""
    from pathlib import Path

    import numpy as np
    from PIL import Image, ImageOps

    from ..config import VIDEO_EXTS
    from ..dataset import load_image_fit

    w, h = max(32, int(width) // 32 * 32), max(32, int(height) // 32 * 32)
    if Path(path).suffix.lower() in VIDEO_EXTS:
        from .. import clips

        img = ImageOps.fit(clips.first_frame(path), (w, h), method=Image.Resampling.LANCZOS, centering=(0.5, 0.5))
    else:
        img = load_image_fit(Path(path), w, h)
    pixels = torch.from_numpy(np.asarray(img.convert("RGB")).copy()).permute(2, 0, 1).float() / 127.5 - 1.0
    return arch.encode_images(vae, pixels.unsqueeze(0)).float().cpu()
