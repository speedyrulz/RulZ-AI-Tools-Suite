"""Euler flow-matching sampler for MiniMax H3 one-frame images, matching diffusers' MiniMaxH3Scheduler pair.

Schedule: `steps` model evaluations on the grid linspace(1, 0, steps + 1) pushed through the video shift (12), with
float32 duplicates collapsed, ending at 0. That is the released scheduler's set_timesteps(steps + 1) (which counts grid
points: its 50 is 49 evaluations; musubi-tuner's --infer_steps N is the same grid as num_inference_steps N + 1), and
the lightx2v Turbo LoRAs' grid q_i = (N - i) / N (their model card: FL2VA Turbo 8-step v1.0 at video shift 12, audio
shift 3, so it samples on this schedule with 8 steps). The audio stream follows the same base grid on its own shift (3):
its sigma at every step is the video sigma's (h3.model.audio_sigma), as in ComfyUI's model and both released schedulers.

One-frame generation is a single-frame video: the 4 audio rows (2 latent frames x 2 channels) start as noise and are
stepped with the audio prediction alongside the video, as musubi's one-frame generation does (the audio is never
decoded). The update is the scheduler's x_next = r x + (1 - r) x0 with r = sigma_next / sigma, written as the plain
Euler step on the noise-ward velocity the port returns.

The checkpoints are guidance-distilled: sample at CFG 1 (no negative prompt). A CFG above 1 applies the trainer's
convention uncond + cfg * (cond - uncond) to both streams, for experiments only.

Under the preview recipe (model.preview_recipe "fizgig", set by the trainer) both samplers render as Fizgig's H3
previews do (minimax/sampling.py): ComfyUI's "simple" schedule at the video shift, the second-order res_multistep
step, and the audio carried on the video's schedule as ComfyUI's ModelSamplingAV carries it (Stepper)."""
from __future__ import annotations

import torch

from ..sampler import multistep_coeffs, simple_sigmas
from .model import AUDIO_CHANNELS, SHIFT_VIDEO, audio_sigma, shift_sigma, snap_frames, video_latent_frames  # noqa: F401


def h3_sigmas(steps: int, shift: float = SHIFT_VIDEO) -> torch.Tensor:
    """The video sigmas for `steps` evaluations, ending in 0."""
    base = torch.linspace(1.0, 0.0, max(1, int(steps)) + 1, dtype=torch.float32)
    return torch.unique_consecutive(shift_sigma(base, float(shift)))


def uses_distilled_schedule(model) -> bool:
    """H3's turbo LoRAs sample on the base schedule with fewer steps: nothing to switch (kept for the Arch API)."""
    return False


class Stepper:
    """One denoising step of the video and audio streams, for sample() and keyframes.sample_keyframes().

    Own recipe: plain Euler, each stream on its own shift's sigmas. Preview recipe: res_multistep on both, and the audio
    state is y = x_a * sigma_v / sigma_a (x_a the stream's own latent), which the sampler steps on the video's sigmas:
    the model is fed x_a = y * sigma_a / sigma_v, and at sigma 0 y is x_a * shift_v / shift_a (audio_out)."""

    def __init__(self, model):
        self.recipe = getattr(model, "preview_recipe", "") == "fizgig"
        self.shift_video, self.shift_audio = model.shift_video, model.shift_audio
        self.previous = None  # res_multistep's last clean estimates (video, audio)

    def sigmas(self, steps: int) -> torch.Tensor:
        return (simple_sigmas if self.recipe else h3_sigmas)(steps, self.shift_video)

    def _audio_sigma(self, sigma):
        return audio_sigma(sigma, self.shift_video, self.shift_audio)

    def audio_input(self, audio: torch.Tensor, sigma) -> torch.Tensor:
        """The audio latents the model is given at video sigma `sigma`."""
        return audio * (self._audio_sigma(sigma) / sigma) if self.recipe else audio

    def step(self, latents, audio, pred, pred_audio, sigmas, i):
        """The state after step i; pred / pred_audio: the streams' velocities, guidance applied."""
        sigma, sigma_next = sigmas[i], sigmas[i + 1]
        if not self.recipe:
            a, a_next = self._audio_sigma(sigma), self._audio_sigma(sigma_next)
            return latents + (sigma_next - sigma) * pred, audio + (a_next - a) * pred_audio
        scale = self.shift_video / self.shift_audio
        sa = self._audio_sigma(sigma)
        # dy / dsigma_v in closed form (exact at any step count), from the audio latents and their velocity
        dy = (1.0 - scale) * self.audio_input(audio, sigma) + (1.0 + (scale - 1.0) * sa) * pred_audio
        clean = (latents - sigma * pred, audio - sigma * dy)
        if self.previous is not None and float(sigma_next) > 0:
            a, b1, b2 = multistep_coeffs(float(sigma), float(sigma_next), float(sigmas[i - 1]))
            latents, audio = (a * x + b1 * now + b2 * before
                              for x, now, before in zip((latents, audio), clean, self.previous))
        else:
            latents, audio = latents + (sigma_next - sigma) * pred, audio + (sigma_next - sigma) * dy
        self.previous = clean
        return latents, audio

    def audio_out(self, audio: torch.Tensor) -> torch.Tensor:
        """The finished audio latents."""
        return audio * (self.shift_audio / self.shift_video) if self.recipe else audio


@torch.no_grad()
def sample(model, pos_embeds, pos_mask, neg_embeds, neg_mask, *, width, height, steps=30, cfg=1.0, shift=None,
           seed=0, skip_layer=-1, device="cuda", progress=None, sigmas=None, frames=1, with_audio=False):
    """Returns normalized latents [1, 24, H/16, W/16] (fp32), the trainer's layout. `shift` (the trainer's sample_shift)
    and `skip_layer` are accepted for the shared signature and ignored: H3's shifts are its own (12 video, 3 audio).
    Width and height are rounded down to whole 32 px (each token covers 2 x 2 latent cells). sigmas: the video schedule
    (ending in 0) instead of h3_sigmas(steps) (P-H3-Image's own 8-step grid).

    frames above 1 (snapped up to 17n + 5): a text-to-video clip [1, 24, 5n + 2, H/16, W/16] at 24 fps, its audio rows
    (40 latents per second per channel) stepped along and never decoded, as for a still. The released model makes
    5-15 s clips (121-360 frames); shorter ones are what the trainer's clip samples and probes can afford.

    with_audio (a clip's sound is kept, for the sample's MP4): returns (latents, audio [1, 2 * A, 32] fp32, the
    normalized audio latents, channel-major) instead of the latents alone. The noise, the steps and the RNG are the
    same either way."""
    gen = torch.Generator("cpu").manual_seed(seed)
    h, w = max(2, height // 32 * 2), max(2, width // 32 * 2)
    t = video_latent_frames(snap_frames(frames))
    shape = (1, model.latent_channels, h, w) if t <= 1 else (1, model.latent_channels, t, h, w)
    latents = torch.randn(shape, generator=gen).to(device)
    n_audio = model.audio_frames_for(t) * AUDIO_CHANNELS
    audio = torch.randn((1, n_audio, model.audio_channels), generator=gen).to(device)
    stepper = Stepper(model)
    sigmas = stepper.sigmas(steps) if sigmas is None else torch.as_tensor(sigmas, dtype=torch.float32)
    sigmas = sigmas.to(device)
    pos_embeds, pos_mask = pos_embeds.to(device), pos_mask.to(device)
    if neg_embeds is not None:
        neg_embeds, neg_mask = neg_embeds.to(device), neg_mask.to(device)
    n = len(sigmas) - 1
    for i in range(n):
        sigma = sigmas[i]
        t = sigma * 1000.0
        x = latents.to(torch.bfloat16)
        a_in = stepper.audio_input(audio, sigma)
        pred, pred_audio = model(x, t, pos_embeds, pos_mask, audio_states=a_in, return_audio=True)
        if cfg != 1.0 and neg_embeds is not None:
            un, un_audio = model(x, t, neg_embeds, neg_mask, audio_states=a_in, return_audio=True)
            pred, pred_audio = un + cfg * (pred - un), un_audio + cfg * (pred_audio - un_audio)
        latents, audio = stepper.step(latents, audio, pred.float(), pred_audio.float(), sigmas, i)
        if progress:
            progress(i + 1, n)
    return (latents, stepper.audio_out(audio).float()) if with_audio else latents
