# Contains work from LTX-2 (https://github.com/Lightricks/LTX-2), Copyright (c) 2025 Lightricks, Apache License 2.0.
# Changed by Crisálida Pictures (MIT License) for crisalida-studio and again for RulZ Video Upscaler. See THIRD_PARTY_NOTICES.md.
"""Per-step tiled fusion for the LTX-2.5 detail IC-LoRAs (Refine Details, Restore) in WanGP.

Lightricks trained these IC-LoRAs on fixed windows (Refine Details 1024x576, Restore 960x544) and runs them above that size with
per-step tiled fusion (ComfyUI ``LTXVTiledFusionSampler``; LTX-2 ``TiledDiffusionModel`` in
``ltx_pipelines/utils/tiled_diffusion.py``): one full-canvas latent, and at every denoising
step the transformer runs on overlapping fixed-size windows whose predictions are blended back.
WanGP runs the whole frame in one call, which puts the LoRA outside its training window.

This module ports ``TiledDiffusionModel`` / ``VideoModalityTilingHelper`` onto WanGP's LTX-2
code (no WanGP file is edited). ``apply_patches`` wraps, in ``models.ltx2``:

- ``LTX2.generate``: activates when a tiled detail IC-LoRA is selected with an IC-LoRA control video.
- ``ltx_pipelines.distilled.denoise_audio_video``: remember the canvas size and phase of the stage.
- ``ltx_pipelines.distilled.simple_denoising_func``: hand it a transformer wrapper that tiles
  every call. Each window keeps its generated tokens plus the IC-LoRA guide tokens that
  overlap it (same positions, downscale factor 1), gets positions shifted to start at zero and
  its own runtime cache, sees the full audio stream, and is blended with trapezoidal weights
  (guide tokens and audio are averaged), as in Lightricks' code.
- ``ltx_pipelines.utils.helpers.video_conditionings_by_control_video``: adds the photo of a cut-out box.
- ``ltx_pipelines.distilled.DistilledPipeline.__call__``: a ``plain`` render runs the way Lightricks describes for Refine
  Details: ordinary Euler steps instead of WanGP's ancestral ones, which add fresh noise at every step, and no sound made
  beside the picture. With ``from_video`` it starts from the clip itself instead of from noise.

With 2 Phases, phase 1 is a half-size draft. When that draft is at most 1.6x the trained window
(2560x1408 -> 1280x704), it runs as one window instead of 2-4 heavily overlapping ones.

The job that runs says how (``own_job``, set by job.py): ``tiles`` is ``quality`` (windows overlap by half, Lightricks'
default; 9 windows at 1920x1088), ``balanced`` (>= 128 px overlap; 6 at 1080p) or ``fast`` (>= 32 px; 4 at 1080p, thinnest
seams). A timing line is printed after each detail render.
"""

import dataclasses
import math
import os
import sys
import threading


class _LazyTorch:
    """torch is imported on first use, so the engine can answer the app before WanGP is loaded."""

    def __getattr__(self, name):
        import torch as real
        globals()["torch"] = real
        return getattr(real, name)


torch = _LazyTorch()

# Each IC-LoRA runs on the window it was trained on (model cards): Refine Details 1024x576, Restore 960x544.
TILE_WINDOWS = {"ic-lora-refine-details": (1024, 576), "ic-lora-restore": (960, 544)}
TILED_LORA_PATTERNS = tuple(TILE_WINDOWS)
TILE_LONG, TILE_SHORT = TILE_WINDOWS["ic-lora-refine-details"]  # default window, in pixels
SPATIAL_SCALE, TEMPORAL_SCALE = 32, 8  # LTX-2 video VAE
LOG = "[tiled refine]"
# Minimum overlap between neighbouring windows, in latent cells (32 px). 1920x1088: quality 9, balanced 6, fast 4 windows.
TILE_MODES = {"quality": None, "balanced": 4, "fast": 1}  # None = at least half a window (Lightricks' default)
# Phase 1 of 2 Phases is the low-res draft (half the final size). When it is at most this many trained windows
# in area (2K: 1280x704 = 1.53), one pass over the whole draft replaces 2-4 heavily overlapping windows.
PHASE1_SINGLE_WINDOW_MAX_AREA = 1.6

_lock = threading.RLock()
_state = threading.local()
_patched = False
# Renders of this app in flight. WanGP holds renders that do not come from its
# main form to 1920x1088; the fused windows keep the transformer on 1024x576 at any size, so these may go above it.
own_renders = {"count": 0}
# What is being rendered right now, set by job.py before the job is sent and cleared after it: "kind" ("room" for the whole
# picture, "area" for a cut-out box), "tiles" (a key of TILE_MODES), "reference" (the box's photo on its canvas, a PNG),
# "still" (where to save the middle frame as a PNG, for a picture), "plain" (ordinary steps, no sound), "from_video" (start
# from the clip: the job's own sigmas must then begin below 1) and "spare" (frames made after the last one and cut off again).
own_job = {}


def _tiles_mode():
    mode = own_job.get("tiles")
    return mode if mode in TILE_MODES else "quality"


def _tiled_lora(loras_selected):
    for lora in loras_selected or ():
        name = os.path.basename(str(lora).split("|", 1)[0]).lower()
        if any(pattern in name for pattern in TILED_LORA_PATTERNS):
            return name
    return None


def _axis_tiles(length, size, min_overlap=None):
    """Fixed-size windows overlapping by at least ``min_overlap`` cells (default: half a window);
    first and last pinned to the canvas edges, the rest spread evenly."""
    if length <= size:
        return [(0, length)]
    min_overlap = size // 2 if min_overlap is None else max(1, min(int(min_overlap), size // 2))
    step = size - min_overlap
    count = math.ceil((length - size) / step) + 1
    return [(round(index * (length - size) / (count - 1)), size) for index in range(count)]


def _axis_weights(tiles):
    """Trapezoidal ramps across each overlap, flat elsewhere and at the canvas edges."""
    weights = []
    for index, (start, size) in enumerate(tiles):
        weight = torch.ones(size)
        position = torch.arange(size, dtype=torch.float32)
        if index > 0:
            overlap = tiles[index - 1][0] + tiles[index - 1][1] - start
            if overlap > 0:
                weight = torch.minimum(weight, (position + 0.5) / overlap)
        if index < len(tiles) - 1:
            overlap = start + size - tiles[index + 1][0]
            if overlap > 0:
                weight = torch.minimum(weight, (size - position - 0.5) / overlap)
        weights.append(weight)
    return weights


class TiledRefineTransformer:
    """Stands in for the X0 transformer inside ``simple_denoising_func``; everything but the
    call is forwarded to the wrapped transformer (LoRA step, preprocessors, ...)."""

    def __init__(self, module, frames, height, width, tile_height, tile_width, min_overlap=None):
        self._module = module
        self._frames, self._height, self._width = frames, height, width
        rows, cols = _axis_tiles(height, tile_height, min_overlap), _axis_tiles(width, tile_width, min_overlap)
        self.min_overlap_px = min([start + size - nxt for axis in (rows, cols) for (start, size), (nxt, _) in zip(axis, axis[1:])] or [0]) * SPATIAL_SCALE
        row_weights, col_weights = _axis_weights(rows), _axis_weights(cols)
        self._tiles = [(row, col, row_weight[:, None] * col_weight[None, :])
                       for row, row_weight in zip(rows, row_weights) for col, col_weight in zip(cols, col_weights)]
        self._caches = {}

    def __getattr__(self, name):
        return getattr(self._module, name)

    @property
    def tile_count(self):
        return len(self._tiles)

    def _generated_indices(self, tile_index, device):
        (row, height), (col, width), _ = self._tiles[tile_index]
        frames = torch.arange(self._frames, device=device)
        rows = torch.arange(row, row + height, device=device)
        cols = torch.arange(col, col + width, device=device)
        return (frames[:, None, None] * self._height * self._width + rows[None, :, None] * self._width + cols[None, None, :]).reshape(-1)

    def _runtime_cache(self, tile_index, entry_index):
        from models.ltx2.ltx_core.types import LatentStateRuntimeCache

        return self._caches.setdefault((tile_index, entry_index), LatentStateRuntimeCache())

    def _tile_modality(self, modality, tile_index, entry_index, generated):
        token_count = modality.latent.shape[1]
        generated_count = self._frames * self._height * self._width
        positions = modality.positions
        keep, conditioning = generated, None
        if token_count > generated_count:
            tile_positions = positions[:, :, generated]
            starts, ends = tile_positions[..., 0].amin(dim=2), tile_positions[..., 1].amax(dim=2)  # (B, 3)
            cond_positions = positions[:, :, generated_count:]
            per_axis = (cond_positions[..., 0] < ends[..., None]) & (cond_positions[..., 1] > starts[..., None])  # (B, 3, N)
            overlaps = per_axis.all(dim=1)
            # A reference image sits before the clip (negative time). The LoRA learned it cropped to the tile that
            # holds the subject, so a tile keeps only the part of the reference that lies over it.
            reference = (cond_positions[:, 0, :, 0] < 0) & per_axis[:, 1:].all(dim=1)
            conditioning = generated_count + (overlaps | reference).any(dim=0).nonzero(as_tuple=False).squeeze(1)
            keep = torch.cat([generated, conditioning])
        tile_positions = positions[:, :, keep]
        offset = tile_positions[:, :, : generated.numel(), 0].amin(dim=2, keepdim=True).unsqueeze(-1)
        changes = {
            "latent": modality.latent[:, keep],
            "positions": tile_positions - offset,
            "runtime_cache": self._runtime_cache(tile_index, entry_index),
        }
        if modality.frame_indices is not None:
            changes["frame_indices"] = modality.frame_indices[:, keep]
        elif torch.is_tensor(modality.timesteps) and modality.timesteps.ndim >= 2 and modality.timesteps.shape[1] == token_count:
            changes["timesteps"] = modality.timesteps[:, keep]
        if modality.attention_mask is not None:
            changes["attention_mask"] = modality.attention_mask[:, keep][:, :, keep]
        for name in ("keyframes_mask", "cross_attention_mask", "context_mask"):
            value = getattr(modality, name, None)
            if torch.is_tensor(value) and value.ndim >= 2 and value.shape[1] == token_count:
                changes[name] = value[:, keep]
        return dataclasses.replace(modality, **changes), conditioning

    def __call__(self, video=None, audio=None, perturbations=None, **kwargs):
        entries = list(video) if isinstance(video, (list, tuple)) else [video]
        generated_count = self._frames * self._height * self._width
        if video is None or any(entry is None or entry.latent.shape[1] < generated_count for entry in entries):
            return self._module(video=video, audio=audio, perturbations=perturbations, **kwargs)
        device = entries[0].latent.device
        video_sums = [None] * len(entries)
        video_weights = [torch.zeros(entry.latent.shape[1], device=device, dtype=torch.float32) for entry in entries]
        audio_sums = [None] * len(entries)
        for tile_index in range(len(self._tiles)):
            generated = self._generated_indices(tile_index, device)
            tiled, conditionings = [], []
            for entry_index, entry in enumerate(entries):
                tile_entry, conditioning = self._tile_modality(entry, tile_index, entry_index, generated)
                tiled.append(tile_entry)
                conditionings.append(conditioning)
            out_video, out_audio = self._module(video=tiled if isinstance(video, (list, tuple)) else tiled[0],
                                                audio=audio, perturbations=perturbations, **kwargs)
            if out_video is None and out_audio is None:
                return None, None
            out_videos = list(out_video) if isinstance(video, (list, tuple)) else [out_video]
            out_audios = list(out_audio) if isinstance(video, (list, tuple)) else [out_audio]
            weight = self._tiles[tile_index][2].to(device)[None].expand(self._frames, -1, -1).reshape(-1)
            for entry_index, tile_video in enumerate(out_videos):
                if tile_video is None:
                    continue
                if video_sums[entry_index] is None:
                    video_sums[entry_index] = torch.zeros((tile_video.shape[0], entries[entry_index].latent.shape[1], tile_video.shape[2]),
                                                          device=device, dtype=torch.float32)
                count = generated.numel()
                video_sums[entry_index][:, generated] += tile_video[:, :count].float() * weight[None, :, None]
                video_weights[entry_index][generated] += weight
                conditioning = conditionings[entry_index]
                if conditioning is not None and conditioning.numel():
                    video_sums[entry_index][:, conditioning] += tile_video[:, count:].float()
                    video_weights[entry_index][conditioning] += 1.0
                tile_audio = out_audios[entry_index] if entry_index < len(out_audios) else None
                if tile_audio is not None:
                    audio_sums[entry_index] = tile_audio.float() if audio_sums[entry_index] is None else audio_sums[entry_index] + tile_audio.float()
            del out_video, out_audio, out_videos, out_audios, tiled
        dtype = entries[0].latent.dtype
        results_video, results_audio = [], []
        for entry_index in range(len(entries)):
            total = video_sums[entry_index]
            if total is not None:
                total = (total / video_weights[entry_index].clamp_min(1e-6)[None, :, None]).to(dtype)
            results_video.append(total)
            audio_total = audio_sums[entry_index]
            results_audio.append(None if audio_total is None else (audio_total / len(self._tiles)).to(dtype))
        if isinstance(video, (list, tuple)):
            return results_video, results_audio
        return results_video[0], results_audio[0]


def _timed(label, function):
    """Stopwatch for one pipeline job while a detail-LoRA render runs; totals are printed at the end."""
    import time

    def wrapper(*args, **kwargs):
        timings = getattr(_state, "timings", None)
        if timings is None:
            return function(*args, **kwargs)
        start = time.perf_counter()
        try:
            return function(*args, **kwargs)
        finally:
            if torch.cuda.is_available():
                torch.cuda.synchronize()
            timings.append((label, time.perf_counter() - start))
    return wrapper


def _print_timings(total):
    timings = getattr(_state, "timings", None) or []
    merged = {}
    phase = 0
    for label, seconds in timings:
        if label == "denoise":
            phase += 1
            label = f"phase {phase} denoising"
        merged[label] = merged.get(label, 0.0) + seconds
    other = total - sum(merged.values())
    parts = [f"{label} {seconds:.0f}s" for label, seconds in merged.items()] + [f"other {other:.0f}s"]
    print(f"{LOG} timing: total {total:.0f}s = " + " | ".join(parts))


def _save_still(result):
    """A picture comes in as a short still clip: its middle frame is also saved as a PNG, straight from the model's own
    pixels, where job.py asked for it."""
    target = own_job.get("still")
    try:
        if not target or not isinstance(result, dict) or not torch.is_tensor(result.get("x")):
            return result
        video = result["x"]  # C, F, H, W
        frame = video[:, video.shape[1] // 2]
        if frame.dtype != torch.uint8:  # LTX returns uint8 0..255 or float -1..1
            frame = ((frame.float() + 1.0) * 127.5).round().clamp(0, 255).to(torch.uint8)
        from PIL import Image
        Image.fromarray(frame.permute(1, 2, 0).cpu().numpy()).save(target)
    except Exception as error:  # never lose a render over the picture: job.py takes the frame from the clip instead
        print(f"{LOG} could not save the picture: {error}")
    return result


def _caller_locals(function_name):
    frame = sys._getframe(2)
    while frame is not None and frame.f_code.co_name != function_name:
        frame = frame.f_back
    return frame.f_locals if frame is not None else None


def _hold_last_frame(tensor, frames, padding):
    if tensor is None or not torch.is_tensor(tensor) or tensor.ndim < 2 or tensor.shape[1] != frames:
        return tensor
    return torch.cat([tensor, tensor[:, -1:].expand(-1, padding, *tensor.shape[2:])], dim=1)


def _whole_length(frames, spare_limit, latent_size, frame_offset):
    """frames, with the job's spare frames when they fit, as a length that LTX can make (8n+1)."""
    def up(count):
        return count + (frame_offset - count) % latent_size
    longer = up(frames + int(own_job.get("spare") or 0))
    return longer if longer <= spare_limit else up(frames)


def _last_window_padding(video_guides, video_masks, pre_video_guide):
    """WanGP shrinks a sliding window to the length of its control clip (and then stops generating), but LTX
    control clips after the first window leave out the overlap frames (all but one). So the window came out
    overlap - 1 frames short and every later window was skipped; on the last window up to 7 more frames were
    dropped to reach a valid frame count (~20 frames, 0.8 s, lost at 24 fps on a two-window clip).
    Hold the last control frame so WanGP keeps the right window length; frames past the end of the control
    video are trimmed after generation. Returns padded (guides, masks), or None to leave WanGP unchanged."""
    caller = _caller_locals("generate_media")
    if caller is None or pre_video_guide is not None or "control_frames_offset" in caller:  # unknown WanGP or already fixed there
        return None
    if "ltx2" not in str(caller.get("base_model_type", "")) or not caller.get("control_video_trim"):
        return None
    if not caller.get("sliding_window"):
        return _single_window_padding(caller, video_guides, video_masks)
    if not caller.get("dont_cat_preguide"):
        return None
    keep_frames, window_frames = caller.get("keep_frames_parsed"), caller.get("current_video_length")
    latent_size, frame_offset = int(caller.get("latent_size", 8) or 8), int(caller.get("frames_offset", 1) or 1)
    guide = video_guides[0] if video_guides else None
    if keep_frames is None or window_frames is None or guide is None or not torch.is_tensor(guide):
        return None
    available = int(guide.shape[1])
    uncovered = int(window_frames) - len(keep_frames)
    if not 0 < available <= len(keep_frames) or uncovered <= 0 or uncovered % latent_size:
        return None
    needed = available + uncovered
    valid = _whole_length(needed, int(window_frames), latent_size, frame_offset)
    if valid > window_frames:
        return None
    padding = valid - available
    _state.trim_tail = valid - needed
    _state.trim_fps = caller.get("fps")
    if available < len(keep_frames):
        print(f"{LOG} last window: control video ends after {available} frames; holding its last frame for {padding} more "
              f"so the window keeps all of them ({_state.trim_tail} held frames trimmed from the output)")
    return ([_hold_last_frame(t, available, padding) for t in video_guides],
            [_hold_last_frame(t, available, padding) for t in video_masks])


def _single_window_padding(caller, video_guides, video_masks):
    """One-window clip whose length is not 8n+1 (e.g. 142 frames): LTX would round it down (137) and drop the tail.
    Hold the last control frame up to the next 8n+1 length, with the job's spare frames, and trim the held frames after generation."""
    window_frames = caller.get("current_video_length")
    latent_size, frame_offset = int(caller.get("latent_size", 8) or 8), int(caller.get("frames_offset", 1) or 1)
    guide = video_guides[0] if video_guides else None
    if window_frames is None or guide is None or not torch.is_tensor(guide) or guide.ndim < 2:
        return None
    available = int(guide.shape[1])
    valid = _whole_length(available, int(window_frames), latent_size, frame_offset)
    if valid == available or valid > int(window_frames):
        return None
    padding = valid - available
    _state.trim_tail = padding
    _state.trim_fps = caller.get("fps")
    print(f"{LOG} control video has {available} frames: holding its last frame for {padding} more, "
          f"trimmed from the output so all {available} frames are kept")
    return ([_hold_last_frame(t, available, padding) for t in video_guides],
            [_hold_last_frame(t, available, padding) for t in video_masks])


def _trim_tail(result):
    tail, fps = getattr(_state, "trim_tail", 0), getattr(_state, "trim_fps", None)
    _state.trim_tail = 0
    if not tail or not isinstance(result, dict) or not torch.is_tensor(result.get("x")) or result["x"].shape[1] <= tail:
        return result
    result["x"] = result["x"][:, :-tail]
    audio, rate = result.get("audio"), result.get("audio_sampling_rate")
    if audio is not None and rate and fps:
        cut = int(round(tail * rate / fps))
        if 0 < cut < audio.shape[0]:
            result["audio"] = audio[:-cut]
    return result


def _start_from_the_clip(shape, conditionings):
    """The clip's own latent, as WanGP encoded it for the guide, in the shape of the video that is made: a start with little
    noise on it keeps faces and movement closer to the clip than a start from noise alone. In a later window of a long clip the
    guide begins after the frames that are carried over (the window before holds those, so their place stays empty) and may
    end after the video."""
    frames = (int(shape.frames) - 1) // TEMPORAL_SCALE + 1
    size = (int(shape.height) // SPATIAL_SCALE, int(shape.width) // SPATIAL_SCALE)
    for item in conditionings or ():
        latent, at = getattr(item, "keyframes", None), getattr(item, "frame_idx", None)
        if at is None or getattr(item, "num_pixel_frames", None) == 1 or not torch.is_tensor(latent) or latent.ndim != 5 or tuple(latent.shape[3:]) != size:
            continue
        if at == 0 and latent.shape[2] == frames:
            return latent
        first = (-at + TEMPORAL_SCALE - 1) // TEMPORAL_SCALE  # of the latents that stay: its first one is a repeat (keyframe_cond.py)
        if at < 0 and 0 < first < frames <= first + latent.shape[2] - 1:
            start = latent.new_zeros((*latent.shape[:2], frames, *size))
            start[:, :, first:] = latent[:, :, 1:1 + frames - first]
            return start
    raise RuntimeError("The clip does not fit the video that is made from it, so it cannot be the start")


def _hdr_two_phase_request(model, kwargs):
    """LTX-2.5 "Convert SDR to HDR (IC-LoRA)" with Phases set to 2: run it as HDR 2 Phases (hdr_two_phase.py).
    WanGP itself always converts in one phase; with Phases at 1 nothing changes."""
    try:
        from shared.utils.hdr import VIDEO_PROMPT_HDR_OUTPUT_FLAG
    except ImportError:
        return None
    model_def = getattr(model, "model_def", None) or {}
    if int(kwargs.get("guide_phases", 1) or 1) < 2 or model_def.get("ltx2_hdr_transform") != "acescct":
        return None
    if VIDEO_PROMPT_HDR_OUTPUT_FLAG not in (kwargs.get("video_prompt_type") or ""):
        return None
    upsampler = getattr(model, "spatial_upsampler", None)
    if upsampler is None:
        print(f"{LOG} HDR 2 Phases needs LTX's spatial upscaler, which is not loaded; converting in one phase (WanGP)")
        return None
    return {"upsampler": upsampler, "ltx2_22B_class": bool(model_def.get("ltx2_22B_class", False))}


def _hdr_tiles(transformer, frames, height, width):
    """Phase 2 of HDR 2 Phases: the same tiles (tiles mode, 1024x576 windows) on the full-size canvas, in latent cells."""
    mode = _tiles_mode()
    tile_long, tile_short = getattr(_state, "window", None) or (TILE_LONG, TILE_SHORT)
    portrait = height > width
    tile_height = (tile_long if portrait else tile_short) // SPATIAL_SCALE
    tile_width = (tile_short if portrait else tile_long) // SPATIAL_SCALE
    wrapped = TiledRefineTransformer(transformer, frames, height, width, tile_height, tile_width, TILE_MODES[mode])
    if wrapped.tile_count <= 1:
        return transformer, f"in one window ({width * SPATIAL_SCALE}x{height * SPATIAL_SCALE} fits one tile)"
    return wrapped, (f"{wrapped.tile_count} windows of {tile_width * SPATIAL_SCALE}x{tile_height * SPATIAL_SCALE} fused every step "
                     f"(tiles: {mode}, smallest overlap {wrapped.min_overlap_px}px)")


def apply_patches():
    global _patched
    with _lock:
        if _patched:
            return
        from models.ltx2 import ltx2 as ltx2_module
        from models.ltx2.ltx_pipelines import distilled, ti2vid_two_stages
        from models.ltx2.ltx_pipelines.utils import helpers

        original_generate = ltx2_module.LTX2.generate
        original_denoise = distilled.denoise_audio_video
        original_denoising_func = distilled.simple_denoising_func
        original_control_video = helpers.video_conditionings_by_control_video
        original_pipeline = distilled.DistilledPipeline.__call__
        original_convert_hdr = getattr(ltx2_module, "convert_sdr_to_hdr", None)  # WanGP 17.10+: LTX-2.5 SDR to HDR
        from shared.utils import utils as wangp_utils

        original_prepare = wangp_utils.prepare_video_guide_and_mask

        def video_conditionings_by_control_video(*args, **kwargs):
            """The photo of a cut-out box at the -1 token, chained after the clip guide: the LoRA learned to copy real
            detail from a picture that lies over the subject."""
            conditionings = original_control_video(*args, **kwargs)
            path = own_job.get("reference") if getattr(_state, "active", False) and own_job.get("kind") == "area" else None
            if not path:
                return conditionings
            try:
                if not os.path.isfile(path):
                    raise FileNotFoundError(path)
                extra = helpers.image_conditionings_by_adding_guiding_latent(
                    images=[(path, -1, 1.0, "lanczos", True)], height=kwargs["height"], width=kwargs["width"],
                    video_encoder=kwargs["video_encoder"], dtype=kwargs["dtype"], device=kwargs["device"],
                    tiling_config=kwargs.get("tiling_config"))
                print(f"{LOG} photo at the -1 token: {os.path.basename(path)} ({kwargs['width']}x{kwargs['height']})")
                return list(conditionings) + extra
            except Exception as error:  # never break a generation over the photo
                print(f"{LOG} photo skipped: {error}")
                return conditionings

        def prepare_video_guide_and_mask(video_guides, video_masks, pre_video_guide, *args, **kwargs):
            _state.trim_tail = 0
            try:
                padded = _last_window_padding(video_guides, video_masks, pre_video_guide)
            except Exception as error:  # never break a generation over this fix
                print(f"{LOG} last window fix skipped: {error}")
                padded = None
            if padded is not None:
                video_guides, video_masks = padded
            return original_prepare(video_guides, video_masks, pre_video_guide, *args, **kwargs)

        def generate(self, *args, **kwargs):
            _state.hdr_request = _hdr_two_phase_request(self, kwargs)
            try:
                return _save_still(_trim_tail(tiled_generate(self, *args, **kwargs)))
            finally:
                _state.hdr_request = None

        def convert_sdr_to_hdr(*args, **kwargs):
            request = getattr(_state, "hdr_request", None)
            if request is None:
                return original_convert_hdr(*args, **kwargs)
            from .hdr_two_phase import convert_sdr_to_hdr_two_phase

            return convert_sdr_to_hdr_two_phase(*args, **kwargs, upsampler=request["upsampler"], make_tiles=_hdr_tiles,
                                                ltx2_22B_class=request["ltx2_22B_class"], log=LOG)

        def tiled_generate(self, *args, **kwargs):
            lora = _tiled_lora(kwargs.get("loras_selected"))
            video_prompt_type = kwargs.get("video_prompt_type") or ""
            if args or lora is None or not ("V" in video_prompt_type and "G" in video_prompt_type) or kwargs.get("input_frames") is None:
                return original_generate(self, *args, **kwargs)
            if "~" in video_prompt_type:  # WanGP's own spatial tiling of phase 2 is on: don't tile the same canvas twice
                print(f"{LOG} WanGP's own phase 2 tiling is on; the tiled refine stands aside for this render")
                return original_generate(self, *args, **kwargs)
            if int(kwargs.get("guide_phases", 1) or 1) != 1:
                print(f"{LOG} {lora} with {kwargs.get('guide_phases')} Phases: stages above 1024x576 are tiled")
            import time

            _state.active = True
            _state.window = next(window for pattern, window in TILE_WINDOWS.items() if pattern in lora)
            _state.timings = []
            _state.phase = 0
            _state.guide_phases = int(kwargs.get("guide_phases", 1) or 1)
            _state.sound_rate = int(getattr(getattr(self, "vocoder", None), "output_sampling_rate", None) or 48000)
            start = time.perf_counter()
            if own_job.get("plain") and kwargs.get("input_waveform") is not None:
                kwargs["input_waveform"] = None  # the silence of the window before
            try:
                return original_generate(self, *args, **kwargs)
            finally:
                _print_timings(time.perf_counter() - start)
                _state.active = False
                _state.shape = None
                _state.timings = None
                _state.window = None

        def run_pipeline(self, *args, **kwargs):
            if not getattr(_state, "active", False) or not own_job.get("plain"):
                return original_pipeline(self, *args, **kwargs)
            made = original_pipeline(self, *args, **{**kwargs, "skip_audio": True, "use_ancestral_sampler": False})
            if made[0] is None or made[1] is not None:
                return made
            # LTX2.generate takes a video without sound for one that was stopped: silence stands in, the app lays the clip's sound under it.
            samples = max(int(kwargs["num_frames"] / kwargs["frame_rate"] * _state.sound_rate), 3)
            return (made[0], torch.zeros(2, samples), *made[2:])

        def denoise_audio_video(*args, **kwargs):
            if not getattr(_state, "active", False):
                return original_denoise(*args, **kwargs)
            _state.shape = kwargs.get("output_shape")
            _state.phase = getattr(_state, "phase", 0) + 1
            if own_job.get("from_video") and kwargs.get("initial_video_latent") is None:
                kwargs["initial_video_latent"] = _start_from_the_clip(_state.shape, kwargs.get("conditionings"))
                print(f"{LOG} starts from the clip, with {float(kwargs['noise_scale']):.0%} noise")
            try:
                return original_denoise(*args, **kwargs)
            finally:
                _state.shape = None

        def simple_denoising_func(*args, **kwargs):
            shape = getattr(_state, "shape", None)
            transformer = kwargs.get("transformer")
            if getattr(_state, "active", False) and shape is not None and transformer is not None:
                frames = (int(shape.frames) - 1) // TEMPORAL_SCALE + 1
                height, width = int(shape.height) // SPATIAL_SCALE, int(shape.width) // SPATIAL_SCALE
                portrait = shape.height > shape.width
                tile_long, tile_short = getattr(_state, "window", None) or (TILE_LONG, TILE_SHORT)
                tile_height = (tile_long if portrait else tile_short) // SPATIAL_SCALE
                tile_width = (tile_short if portrait else tile_long) // SPATIAL_SCALE
                mode = _tiles_mode()
                wrapped = TiledRefineTransformer(transformer, frames, height, width, tile_height, tile_width, TILE_MODES[mode])
                area = height * width / (tile_height * tile_width)
                draft = getattr(_state, "guide_phases", 1) >= 2 and getattr(_state, "phase", 0) == 1
                if wrapped.tile_count > 1 and draft and area <= PHASE1_SINGLE_WINDOW_MAX_AREA:
                    print(f"{LOG} {shape.width}x{shape.height}, {shape.frames} frames: phase 1 draft in one window "
                          f"({area:.2f}x the trained window) instead of {wrapped.tile_count} tiles")
                elif wrapped.tile_count > 1:
                    print(f"{LOG} {shape.width}x{shape.height}, {shape.frames} frames: {wrapped.tile_count} windows of "
                          f"{tile_width * SPATIAL_SCALE}x{tile_height * SPATIAL_SCALE} fused every step "
                          f"(tiles: {mode}, smallest overlap {wrapped.min_overlap_px}px)")
                    kwargs["transformer"] = wrapped
            return original_denoising_func(*args, **kwargs)

        ltx2_module.LTX2.generate = generate
        distilled.DistilledPipeline.__call__ = run_pipeline
        if original_convert_hdr is not None:
            ltx2_module.convert_sdr_to_hdr = convert_sdr_to_hdr
            from .hdr_two_phase import guard_nad_keyframe_blocks

            guard_nad_keyframe_blocks(LOG)  # HDR decode (WanGP's one phase too) when VRAM runs short
        distilled.denoise_audio_video = denoise_audio_video
        distilled.simple_denoising_func = simple_denoising_func
        timed_control_video = _timed("clip encoding", video_conditionings_by_control_video)
        for module in (helpers, distilled, ti2vid_two_stages):
            module.video_conditionings_by_control_video = timed_control_video
        distilled.denoise_audio_video = _timed("denoise", denoise_audio_video)
        distilled.upsample_video = _timed("phase 1->2 upscale", distilled.upsample_video)
        distilled.vae_decode_video_to_tensor = _timed("video decoding", distilled.vae_decode_video_to_tensor)
        distilled.vae_decode_audio = _timed("audio decoding", distilled.vae_decode_audio)
        from shared import resolutions as resolution_module

        original_agent_resolution = resolution_module.validate_agent_resolution

        def validate_agent_resolution(model_def, resolution, *args, **kwargs):
            if own_renders["count"] > 0:  # the size was picked in the app: only the model's hard limits apply
                return resolution_module.validate_resolution(model_def, resolution)
            return original_agent_resolution(model_def, resolution, *args, **kwargs)

        resolution_module.validate_agent_resolution = validate_agent_resolution
        wangp_utils.prepare_video_guide_and_mask = prepare_video_guide_and_mask  # wgp imports it at every window
        _patched = True
