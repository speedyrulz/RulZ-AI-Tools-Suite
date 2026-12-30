# Contains work from LTX-2 (https://github.com/Lightricks/LTX-2), Copyright (c) 2025 Lightricks, Apache License 2.0.
# Changed by Crisálida Pictures (MIT License) for crisalida-studio and again for RulZ Video Upscaler. See THIRD_PARTY_NOTICES.md.
"""HDR in 2 phases with windows, for WanGP's LTX-2.5 "Convert SDR to HDR (IC-LoRA)" mode (experimental).

WanGP converts SDR to HDR in one phase: the 8 distilled steps on the whole frame at full size
(``models/ltx2/ltx_pipelines/hdr_ic_lora.py``). With Phases set to 2 the conversion runs here instead,
the way the 2-Phase refine runs:

- phase 1: WanGP's conversion at half size (8 steps, the whole frame in one window), so the HDR exposure is
  decided once on the whole frame;
- the phase-1 latent and its generated seam keyframes are upscaled x2 with LTX's spatial upscaler;
- phase 2: the distilled phase-2 steps (3) at full size, starting from that latent, with the HDR IC-LoRA guided
  by the full-size SDR clip, every step fused over the windows of ltx_tiled.py.

Everything else is WanGP's own: ACEScct working space, scene embedding, seam keyframes, keyframe-aware decode
(NAD decoder), HDR10 output. No WanGP file is edited.
"""

import dataclasses
import functools
import time

import torch
import torch.nn.functional as F

from models.ltx2.ltx_core.model.upsampler import upsample_video
from models.ltx2.ltx_pipelines import hdr_ic_lora as hdr
from models.ltx2.ltx_pipelines.utils.constants import (
    DISTILLED_8_STEPS_STAGE_2_SIGMA_VALUES,
    LTX23_USE_DISTILLED_8_STEPS_STAGE_2_SIGMAS,
    STAGE_2_DISTILLED_SIGMA_VALUES,
)


class _SeededKeyframeSlots(hdr.VideoGeneratedKeyframeSlots):
    """WanGP's generated seam keyframe slots, started from the upscaled phase-1 keyframes instead of zeros."""

    def __init__(self, pixel_frame_indices, initial=None):
        super().__init__(pixel_frame_indices)
        self.initial = initial  # (B, C, K, H, W) latent, or None for WanGP's empty slots

    def apply_to(self, latent_state, latent_tools):
        state = super().apply_to(latent_state, latent_tools)
        if self.initial is None:
            return state
        layout = state.generated_keyframe_layout
        tokens = torch.cat([latent_tools.patchifier.patchify(self.initial[:, :, k:k + 1]) for k in range(self.initial.shape[2])], dim=1)
        if tokens.shape[1] != layout.token_slice.stop - layout.token_slice.start or tokens.shape[2] != state.latent.shape[2]:
            return state  # size mismatch: keep WanGP's empty slots
        latent = state.latent.clone()
        latent[:, layout.token_slice] = tokens.to(device=latent.device, dtype=latent.dtype)
        return dataclasses.replace(state, latent=latent)


def _working_space(video, num_frames, height, width, device, dtype):
    """``(C, F, H, W)`` SDR control video in [-1, 1] (or uint8) to ``(1, C, F, height, width)`` ACEScct in the VAE range,
    resized if needed and converted on the GPU by chunks; kept in system RAM (the VAE moves its tiles to the GPU)."""
    frames = min(int(num_frames), int(video.shape[1]))
    out = torch.empty((1, int(video.shape[0]), frames, height, width), dtype=dtype)
    for start in range(0, frames, hdr._CONVERSION_CHUNK_FRAMES):
        chunk = hdr.guide_to_float(video[:, start:min(frames, start + hdr._CONVERSION_CHUNK_FRAMES)]).to(device=device, dtype=torch.float32)
        if tuple(chunk.shape[-2:]) != (height, width):
            chunk = F.interpolate(chunk.permute(1, 0, 2, 3), size=(height, width), mode="bilinear", antialias=True, align_corners=False)
            chunk = chunk.permute(1, 0, 2, 3).clamp_(-1.0, 1.0)
        out[0, :, start:start + chunk.shape[1]] = hdr.sdr_to_vae_range(chunk, transform=hdr.HDR_TRANSFORM, channel_dim=0).to(dtype).cpu()
        chunk = None
    return out


def _conditionings(sdr_video, prefix_frames_count, prefix_images, num_frames, height, width, video_encoder, tiling_config,
                   device, dtype, interrupt_check, slots_initial=None):
    """What the model is shown in one phase, at that phase's size: the frames of the window before, the whole clip in
    normal colours as the reference, and one picture at every seam with an empty (or seeded) place for its HDR twin."""
    def encode(frames):
        return hdr.vae_encode_video(frames, video_encoder, tiling_config, device=device, dtype=dtype).to(device=device, dtype=dtype)

    shown = hdr.image_conditionings_by_replacing_latent(images=prefix_images, height=height, width=width, video_encoder=video_encoder,
                                                        tiling_config=tiling_config, device=device, dtype=dtype)
    with hdr.control_video_encoding():
        shown.append(hdr.VideoConditionByReferenceLatent(latent=encode(sdr_video), strength=1.0, frame_idx=-prefix_frames_count))
    # In a later window the clip starts one frame before the first new one.
    shift = max(prefix_frames_count - 1, 0)
    in_clip = {frame: frame - shift for frame in hdr.seam_pixel_frames(num_frames) if frame >= prefix_frames_count}
    in_clip = {frame: place for frame, place in in_clip.items() if place < sdr_video.shape[2]}
    for frame, place in in_clip.items():
        if interrupt_check is not None and interrupt_check():
            return None, list(in_clip)
        shown.append(hdr.VideoConditionByKeyframeIndex(keyframes=encode(sdr_video[:, :, place:place + 1]), frame_idx=frame,
                                                       num_pixel_frames=1, strength=hdr.KEYFRAME_STRENGTH))
    if in_clip:
        shown.append(_SeededKeyframeSlots(list(in_clip), slots_initial))
    return shown, list(in_clip)


def _denoise(windows, transformer, scene_context, conditionings, noiser, sigmas, components, num_frames, height, width,
             frame_rate, device, dtype, callback, interrupt_check, pass_no, initial_latent=None):
    """One phase of the sampler. windows: what predicts a step (the transformer itself, or its tiled stand-in)."""
    predict = hdr.simple_denoising_func(transformer=windows, audio_context=None, video_context=scene_context.to(device=device, dtype=dtype))
    sampler = functools.partial(hdr.euler_denoising_loop, denoise_fn=predict, transformer=transformer, pass_no=pass_no, callback=callback,
                                interrupt_check=interrupt_check)
    if callback is not None:  # the progress bar of this phase
        callback(-1, None, True, override_num_inference_steps=len(sigmas) - 1, pass_no=pass_no)
    clock = min(float(frame_rate), hdr.MAX_CONDITIONING_FPS)  # for the positions only, the video keeps its own speed
    canvas = hdr.VideoPixelShape(batch=1, frames=num_frames, height=height, width=width, fps=clock)
    state, _ = hdr.denoise_audio_video(canvas, conditionings, noiser, sigmas, hdr.EulerDiffusionStep(), sampler, components, dtype, device,
                                       skip_audio=True, noise_scale=float(sigmas[0]), initial_video_latent=initial_latent)
    return state


def _sync():
    if torch.cuda.is_available():
        torch.cuda.synchronize()


def guard_nad_keyframe_blocks(log="[tiled refine]"):
    """The NAD decoder runs its diffusion blocks through ``forward_with_keyframes`` when it decodes with seam keyframes (HDR).
    mmgp moves an offloaded block into VRAM only when one of its modules is called (it hooks ``forward``), and
    ``DiffusionNABlock.forward_with_keyframes`` first reads its own ``scale_shift_table``: once VRAM runs short and the
    decoder's preloaded blocks are released, that table is still in RAM ("found at least two devices, cuda:0 and cpu").
    Calling the block's own norm first (a hooked call) loads the block, as ``forward`` does. No cost while blocks are in VRAM."""
    try:
        from models.ltx2.ltx_core.model.video_vae import diffusion_video_decoder as nad
    except Exception:
        return False
    block_class = getattr(nad, "DiffusionNABlock", None)
    original = getattr(block_class, "forward_with_keyframes", None)
    if original is None or getattr(original, "_loads_offloaded_block", False):
        return False
    reported = []

    def forward_with_keyframes(self, context, x, *args, **kwargs):
        if self.scale_shift_table.device != x.device:
            self.norm1(x.new_zeros((1, x.shape[-1])))  # hooked call: mmgp loads this block into VRAM
            if not reported:
                reported.append(True)
                print(f"{log} NAD decoder: keyframe pass loads its blocks into VRAM one by one (VRAM was short)")
        return original(self, context, x, *args, **kwargs)

    forward_with_keyframes._loads_offloaded_block = True
    block_class.forward_with_keyframes = forward_with_keyframes
    return True


@torch.inference_mode()
def convert_sdr_to_hdr_two_phase(
    transformer,
    video_encoder,
    video_decoder,
    components,
    device,
    control_video,
    prefix_frames_count,
    prefix_images,
    scene_context,
    num_frames,
    height,
    width,
    frame_rate,
    seed,
    tiling_config=None,
    loras_slists=None,
    callback=None,
    set_progress_status=None,
    interrupt_check=None,
    custom_sigmas=None,
    *,
    upsampler,
    make_tiles,
    ltx2_22B_class=True,
    log="[tiled refine]",
):
    """Same inputs and output as WanGP's ``convert_sdr_to_hdr``; ``make_tiles(transformer, frames, height, width)`` returns the
    tiled transformer for the full-size canvas (in latent cells) and a short description."""
    dtype = torch.bfloat16
    timings = {}
    started = time.perf_counter()
    height1, width1 = height // 2, width // 2
    time_scale, space_scale = int(components.video_scale_factors.time), int(components.video_scale_factors.height)
    latent_frames = (int(num_frames) - 1) // time_scale + 1
    noiser = hdr.GaussianNoiser(generator=torch.Generator(device=device).manual_seed(seed))
    hdr.bind_interrupt_check(transformer, interrupt_check)

    sigmas1 = torch.tensor(hdr.DISTILLED_SIGMA_VALUES, device=device, dtype=torch.float32)
    if custom_sigmas and custom_sigmas[0] is not None:
        sigmas1 = torch.tensor([*custom_sigmas[0], 0.0], device=device, dtype=torch.float32)
    stage_2_values = DISTILLED_8_STEPS_STAGE_2_SIGMA_VALUES if LTX23_USE_DISTILLED_8_STEPS_STAGE_2_SIGMAS and ltx2_22B_class else STAGE_2_DISTILLED_SIGMA_VALUES
    sigmas2 = torch.tensor(stage_2_values, device=device, dtype=torch.float32)
    if custom_sigmas and len(custom_sigmas) > 1 and custom_sigmas[1] is not None:
        sigmas2 = torch.tensor([*custom_sigmas[1], 0.0], device=device, dtype=torch.float32)

    # Phase 1: half size, whole frame in one window.
    tick = time.perf_counter()
    if set_progress_status is not None:
        set_progress_status("Encoding Control Video")
    sdr_video = _working_space(control_video, num_frames, height1, width1, device, dtype)
    conditionings, seams = _conditionings(sdr_video, prefix_frames_count, prefix_images, num_frames, height1, width1, video_encoder,
                                          tiling_config, device, dtype, interrupt_check)
    sdr_video = None
    timings["clip encoding"] = time.perf_counter() - tick
    if conditionings is None or interrupt_check is not None and interrupt_check():
        return None
    print(f"{log} HDR 2 Phases: phase 1 {width1}x{height1} in one window ({len(sigmas1) - 1} steps), "
          f"phase 2 {width}x{height} ({len(sigmas2) - 1} steps) fused over tiles; {len(seams)} seam keyframes")
    if loras_slists is not None:
        steps = len(sigmas1) - 1
        hdr.update_loras_slists(transformer, loras_slists, steps, phase_switch_step=steps, phase_switch_step2=steps)
    if set_progress_status is not None:
        set_progress_status("Converting SDR to HDR (phase 1)")
    tick = time.perf_counter()
    video_state = _denoise(transformer, transformer, scene_context, conditionings, noiser, sigmas1, components, num_frames, height1, width1,
                           frame_rate, device, dtype, callback, interrupt_check, pass_no=1)
    conditionings = None
    _sync()
    timings["phase 1 denoising"] = time.perf_counter() - tick
    if video_state is None or interrupt_check is not None and interrupt_check():
        return None

    # Phase 1 -> 2: LTX's spatial upscaler on the latent and on each generated seam keyframe (one frame each).
    tick = time.perf_counter()
    if set_progress_status is not None:
        set_progress_status("Upscaling phase 1")
    upscaled = upsample_video(latent=video_state.latent[:1], video_encoder=video_encoder, upsampler=upsampler)
    slots_initial = None
    keyframes1 = video_state.generated_keyframes
    if keyframes1 is not None and seams:
        try:
            slots_initial = torch.cat([upsample_video(latent=keyframes1[:1, :, k:k + 1], video_encoder=video_encoder, upsampler=upsampler)
                                       for k in range(keyframes1.shape[2])], dim=2)
        except Exception as error:  # keep WanGP's empty slots
            print(f"{log} HDR 2 Phases: seam keyframes not upscaled ({error}); phase 2 generates them from scratch")
            slots_initial = None
    video_state = keyframes1 = None
    _sync()
    hdr.cleanup_memory()
    timings["phase 1->2 upscale"] = time.perf_counter() - tick
    if interrupt_check is not None and interrupt_check():
        return None

    # Phase 2: full size from the upscaled latent, tiled every step.
    tick = time.perf_counter()
    if set_progress_status is not None:
        set_progress_status("Encoding Control Video")
    sdr_video = _working_space(control_video, num_frames, height, width, device, dtype)
    conditionings, seams = _conditionings(sdr_video, prefix_frames_count, prefix_images, num_frames, height, width, video_encoder,
                                          tiling_config, device, dtype, interrupt_check, slots_initial)
    sdr_video = slots_initial = None
    timings["clip encoding"] += time.perf_counter() - tick
    if conditionings is None or interrupt_check is not None and interrupt_check():
        return None
    tiled, description = make_tiles(transformer, latent_frames, height // space_scale, width // space_scale)
    print(f"{log} HDR 2 Phases: phase 2 {description}")
    if loras_slists is not None:
        steps = len(sigmas2) - 1
        hdr.update_loras_slists(transformer, loras_slists, steps, phase_switch_step=0, phase_switch_step2=steps)
    if set_progress_status is not None:
        set_progress_status("Converting SDR to HDR (phase 2)")
    tick = time.perf_counter()
    video_state = _denoise(tiled, transformer, scene_context, conditionings, noiser, sigmas2, components, num_frames, height, width,
                           frame_rate, device, dtype, callback, interrupt_check, pass_no=2, initial_latent=upscaled)
    conditionings = upscaled = tiled = None
    _sync()
    timings["phase 2 denoising"] = time.perf_counter() - tick
    if video_state is None or interrupt_check is not None and interrupt_check():
        return None

    keyframes = None
    if video_state.generated_keyframes is not None and getattr(video_decoder, "is_diffusion_decoder", False):
        keyframes = hdr.DecodeKeyframes(video_state.generated_keyframes, video_state.generated_keyframe_layout.pixel_frame_indices)
    hdr.cleanup_memory()
    if set_progress_status is not None:
        set_progress_status("VAE Decoding")
    tick = time.perf_counter()
    latent = [video_state.latent]
    video_state = None
    try:
        return hdr.vae_decode_video_to_tensor(latent, video_decoder, tiling_config, expected_frames=num_frames, expected_height=height,
                                              expected_width=width, interrupt_check=interrupt_check, hdr_transform=hdr.HDR_TRANSFORM,
                                              output_dtype=torch.float16, generator=torch.Generator(device=device).manual_seed(seed),
                                              keyframes=keyframes)
    finally:
        _sync()
        timings["video decoding"] = time.perf_counter() - tick
        total = time.perf_counter() - started
        other = total - sum(timings.values())
        print(f"{log} HDR 2 Phases timing: total {total:.0f}s = " + " | ".join(f"{label} {seconds:.0f}s" for label, seconds in timings.items())
              + f" | other {other:.0f}s")
