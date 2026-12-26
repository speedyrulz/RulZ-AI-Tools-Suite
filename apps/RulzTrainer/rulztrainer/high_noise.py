"""Smaller latents on high-noise steps (high_noise_downscale; arXiv 2608.04448, "When does training on downscaled images
yield the same gradients?").

At a high noise level the fine detail of a picture is buried in the noise, so a batch whose sigmas are all above a gate
(high_noise_sigma) can train on a smaller latent of the same pictures: the picture scaled down in pixel space to the
bucket's width and height x high_noise_downscale (rounded to the bucket grid), then VAE-encoded and cached beside the
normal latents. The sigma is drawn as always (with the native latent's token count), then the swap happens: the noise is
drawn at the small latent's shape and the target is computed from the small latent; the loss, its weighting and the
optimizer are unchanged. The first high_noise_from share of the run's steps trains full size. Pure functions here, so the
decisions can be tested without a GPU; the cache names and the batch loading are in dataset.py, the swap in trainer.py.
"""
from __future__ import annotations

import logging
import math
from collections import Counter
from pathlib import Path

import torch
import torch.nn.functional as F

log = logging.getLogger("rulztrainer")


def enabled(cfg) -> bool:
    return float(getattr(cfg, "high_noise_downscale", 0.0) or 0.0) > 0.0


def small_size(width: int, height: int, factor: float, multiple: int = 16) -> tuple[int, int]:
    """The small latent's picture size: the bucket's edges x factor, each rounded to a multiple of `multiple` (the
    dataset's bucket grid; 32 for the families whose tokens are 2 x 2 cells), never below one multiple and never above
    the bucket itself."""
    def edge(v: int) -> int:
        return max(multiple, min(v, int(round(v * factor / multiple)) * multiple))

    return edge(int(width)), edge(int(height))


def small_path(path: Path, w: int, h: int, factor: float, tag: str = "") -> Path:
    """The cache file of a latent file's small twin: <stem>_small<factor in 1/1000>_<w>x<h><tag>.safetensors (the factor
    is in the name, so another factor is cached again; the plain and the flipped latent each have one)."""
    path = Path(path)
    end = f"{tag}.safetensors"
    base = path.name[: -len(end)] if path.name.endswith(end) else path.name[: -len(".safetensors")]
    return path.with_name(f"{base}_small{int(round(factor * 1000))}_{w}x{h}{tag}.safetensors")


def downscale_pixels(t: torch.Tensor, w: int, h: int) -> torch.Tensor:
    """A picture [3, H, W] in [-1, 1] scaled to w x h in pixel space (bicubic with antialiasing)."""
    out = F.interpolate(t.unsqueeze(0).float(), size=(h, w), mode="bicubic", align_corners=False, antialias=True)
    return out[0].clamp(-1.0, 1.0)


def refusal(cfg, arch, items=None) -> str | None:
    """Why this run cannot train smaller latents (a message that names the setting), else None."""
    if not enabled(cfg):
        return None
    name = getattr(arch, "label", "this family")
    if getattr(arch, "i2v", False):
        return (f"high_noise_downscale is not available for {name}: its first-frame conditions are cached at the full "
                "size (set high_noise_downscale to 0)")
    if hasattr(arch, "wants_features") and arch.wants_features(cfg):
        return (f"high_noise_downscale is not available for {name}: its loss reads cached picture features at the full "
                "size (set high_noise_downscale to 0)")
    if not getattr(arch, "velocity_target", True):
        return (f"high_noise_downscale is not available for {name}: it does not train on a noise-to-latent velocity "
                "(set high_noise_downscale to 0)")
    if items is not None and not any(eligible(it) for it in items):
        return ("high_noise_downscale needs pictures to scale down, and this run has none (video clips, sound "
                "recordings and edit pairs train at full size): set high_noise_downscale to 0")
    return None


def eligible(it) -> bool:
    """A picture that gets a small latent: a plain still. Not a video clip, a sound recording, an edit pair (reference
    picture), a LoRA Isolation pair or a picture with a DOP caption (they need the native grid). A photo with ignored
    areas (ignore_mask) is one: its mask is averaged onto the small grid like the region weights."""
    return (it.frames <= 1 and not getattr(it, "audio_only", False) and it.ref is None
            and not getattr(it, "pair_side", "") and getattr(it, "loss_mask", None) is None
            and getattr(it, "dop_text_path", None) is None)


def attach(items, cfg, arch) -> int:
    """Give every eligible item its small latent paths (small_latent_path, small_latent_flip_path, small_width,
    small_height). An item whose small size would be its own size gets none. Returns how many items got one."""
    if not enabled(cfg):
        return 0
    factor = float(cfg.high_noise_downscale)
    tag = getattr(arch, "latent_tag", "")
    multiple = max(16, int(getattr(arch, "size_multiple", 16)))
    n = 0
    for it in items:
        if not eligible(it):
            continue
        sw, sh = small_size(it.width, it.height, factor, multiple)
        if (sw, sh) == (it.width, it.height):
            continue
        it.small_width, it.small_height = sw, sh
        it.small_latent_path = small_path(it.latent_path, sw, sh, factor, tag)
        it.small_latent_flip_path = (small_path(it.latent_flip_path, sw, sh, factor, tag)
                                     if it.latent_flip_path else None)
        n += 1
    return n


def small_missing(it) -> bool:
    """An item whose small latent (or its flipped one) is not cached yet."""
    p = getattr(it, "small_latent_path", None)
    if p is None:
        return False
    f = getattr(it, "small_latent_flip_path", None)
    return not p.exists() or bool(f is not None and not f.exists())


def native_reason(cfg, regions, *, id_loss_on: bool = False, region_watch_on: bool = False, face_gain_on: bool = False,
                  thinning_on: bool = False, audio: bool = False, refs: bool = False) -> str | None:
    """Why this batch must train on its native latent grid (the per-step features that read it), else None. Region
    weights and the prior mask alone are fine: they are resized to the small grid (resize_regions), and so is a parts
    map that is only carried: the region sweeps and held-out photos make one, but read it in passes of their own. What
    reads it in the training step has a setting, checked here. face_gain_on: Keel's face gain is above 0."""
    if audio:
        return "sound"
    if refs:
        return "reference pictures or conditions"
    if cfg.id_loss_weight > 0 and id_loss_on:
        return "identity loss"
    if cfg.id_align or cfg.body_align:
        return "identity alignment"
    if cfg.attn_localize:
        return "attention localization"
    if cfg.element_boost:
        return "element boost"
    if getattr(cfg, "isolation", False) and getattr(cfg, "dop_weight", 0) > 0:
        return "LoRA Isolation DOP"
    if regions is None:
        return None
    if thinning_on or getattr(regions, "keep", None) is not None:
        return "background_kept"
    if region_watch_on or face_gain_on or cfg.wants_parts() or str(getattr(cfg, "region_class_weights", "") or "").strip():
        return "region features"
    return None


def config_reasons(cfg) -> list[str]:
    """The settings of this run that keep batches at full size while they are active (native_reason's, known before the
    first step), as their names; empty when none does. For the start-of-run warning only: native_reason decides per
    batch, and a feature can turn itself off later (an identity loss without reference faces)."""
    from .config import KEEL, effective_optimizer
    from .thinning import share

    found = (
        ("background_kept", share(getattr(cfg, "background_kept", "all")) is not None),
        ("id_loss_weight", cfg.id_loss_weight > 0),
        ("id_align", cfg.id_align),
        ("body_align", cfg.body_align),
        ("attn_localize", cfg.attn_localize),
        ("element_boost", cfg.element_boost),
        ("isolation with dop_weight", getattr(cfg, "isolation", False) and getattr(cfg, "dop_weight", 0) > 0),
        ("region_steer" if cfg.region_steer else "region_watch", cfg.wants_region_watch()),
        ("region_class_weights", str(getattr(cfg, "region_class_weights", "") or "").strip()),
        ("keel_face_gain", effective_optimizer(cfg)[0] in KEEL and cfg.keel_face_gain > 0),
        ("hull_regions", cfg.wants_parts()),
    )
    return [name for name, on in found if on]


def start_step(cfg, total_steps: int) -> int:
    """The steps trained at full size before the first batch can train small (past_start's boundary)."""
    return math.ceil(float(cfg.high_noise_from) * max(1, int(total_steps)))


def past_start(cfg, step: int, total_steps: int) -> bool:
    """The setting is on and `step` (steps done) is at or past high_noise_from x total_steps: only then are the small
    latents read from disk at all."""
    return enabled(cfg) and step >= float(cfg.high_noise_from) * max(1, int(total_steps))


def trains_small(cfg, step: int, total_steps: int, sigma: torch.Tensor, small_latents, reason: str | None) -> bool:
    """Does this batch train on its small latents? The setting is on, `step` (steps done) is at or past
    high_noise_from x total_steps, every sigma of the batch is above high_noise_sigma, the batch has its small latents
    (None when any picture lacks one) and no feature needs the native grid (`reason` from native_reason)."""
    if small_latents is None or reason is not None or not past_start(cfg, step, total_steps):
        return False
    return bool((sigma > float(cfg.high_noise_sigma)).all())


def full_size_reason(cfg, small_latents, reason: str | None) -> str:
    """Why a batch past the start that did not train small stayed at full size, for the log: the feature that needs the
    native grid, a picture without a small latent, or else its noise level."""
    if reason is not None:
        return reason
    return "a picture without a small latent" if small_latents is None else f"noise not above {cfg.high_noise_sigma:g}"


def resize_regions(regions, size: tuple[int, int]):
    """The batch's region maps on the small latent grid: the weight map by area averaging (kept at mean 1 per
    picture, as the full-size map is), the prior mask by nearest, the ignored areas by area averaging. A new RegionBatch;
    the original is untouched."""
    import dataclasses

    if tuple(regions.weight.shape[-2:]) == tuple(size):
        return regions
    weight = F.interpolate(regions.weight.float(), size=size, mode="area")
    weight = weight / weight.mean(dim=(1, 2, 3), keepdim=True).clamp_min(1e-6)
    prior = F.interpolate(regions.prior.float(), size=size, mode="nearest") > 0.5
    trains = getattr(regions, "trains", None)
    if trains is not None:
        trains = F.adaptive_avg_pool2d(trains, size)  # (as losses.apply_loss_mask does)
    return dataclasses.replace(regions, weight=weight, prior=prior, trains=trains)


class Stats:
    """Batches trained small and full size since the small latents could start, and why the full-size ones were."""

    def __init__(self) -> None:
        self.small = 0
        self.full = 0
        self.why: Counter = Counter()

    def add(self, small: bool, why: str = "") -> None:
        if small:
            self.small += 1
        else:
            self.full += 1
            if why:
                self.why[why] += 1

    def text(self, start: int = 0) -> str:
        """The log line's part. start: the step the small latents start after, named until a batch has passed it."""
        total = self.small + self.full
        if not total:
            return f"small latents start after step {start}" if start else "no batches yet"
        kept = ", ".join(f"{n} {why}" for why, n in self.why.most_common())
        return f"{self.small} of {total} batches on small latents" + (f" (full size: {kept})" if kept else "")


def announce(cfg, n_items: int) -> str:
    """The one line that says the setting is on."""
    start = start_step(cfg, cfg.steps)
    return (f"Smaller latents on high-noise steps: pictures scaled to x{cfg.high_noise_downscale:g} of their bucket "
            f"({n_items} items have a small latent) for batches whose sigmas are all above {cfg.high_noise_sigma:g}, "
            f"after step {start} of {cfg.steps}; the sigma draw, loss and optimizer are unchanged")
