"""Model architectures the trainer can train: MOSS-Image, Bria FIBO 2.0, Krea 2, Qwen-Image 2.1 and the others below.

Everything the training loop, sampler, caches and LoRA export need to know about a model family lives in an `Arch`. All
families but Ostris MGIT share the training loss (flow matching, velocity target), and all share the 16-pixel latent
cell (so region maps and the likeness code are the same) and the model call convention: `model(latents, sigma * 1000,
embeds, mask)` with latents in a normalized 2x2-patchified layout [B, C, H/16, W/16]. Ostris MGIT's latents are whole
code numbers and its "noise" is the order they are hidden in: Arch.draw_noise, corrupt and loss_map are where a family
says how a training step spoils a picture and reads the model's answer. MOSS-Image and FIBO 2.0 share the Flux2 VAE (C =
128); Krea 2 uses the Qwen-Image VAE (C = 64) and caches its latents under their own names (`latent_tag`). Qwen-Image
2.1 has its own RGBA VAE, 16x with 64 channels, read unpatched: the same [B, 64, H/16, W/16] layout, on a 32 px grid
(`size_multiple`: its image tokens come in 2x2 groups). FLUX 3 Klein and FLUX.2 Klein 9B use the Flux2 VAE too and share
MOSS-Image's / FIBO 2.0's latents (C = 128, 16 px grid).

    get_arch(cfg)              the Arch for a config (model_arch, or guessed from the model path)
    detect_arch(cfg, model_dir) the Arch from a resolved model directory's transformer/config.json
"""
from __future__ import annotations

import json
import logging
import math
import re
from pathlib import Path
from typing import Iterable

import torch
from torch import nn

from .config import ARCH_DEFAULT_TARGETS, ARCH_FULL_SAMPLE, TrainConfig, is_undistill_adapter, preview_recipe_for

log = logging.getLogger("rulztrainer")

ARCH_NAMES = ("moss_image", "fibo2", "krea2", "qwen_image21", "flux3_klein")
ARCH_NAMES += ("flux2_klein",)
ARCH_NAMES += ("flux2_klein4b",)
ARCH_NAMES += ("ideogram4",)
ARCH_NAMES += ("ideogram46",)
ARCH_NAMES += ("minimax_h3",)
ARCH_NAMES += ("p_h3_image",)
ARCH_NAMES += ("minimax_h3_image",)
ARCH_NAMES += ("pan2",)
ARCH_NAMES += ("sdxl",)
ARCH_NAMES += ("zimage",)
ARCH_NAMES += ("anima",)
ARCH_NAMES += ("wan22_5b",)
ARCH_NAMES += ("ltx2",)
ARCH_NAMES += ("ltx25",)
ARCH_NAMES += ("wan22_14b", "wan22_14b_i2v")
ARCH_NAMES += ("ostris_mgit",)


def refuse_without_velocity(arch, what: str) -> None:
    """Stop a feature that mixes noise into latents by hand, or reads the model's answer as noise - x0, on a family that
    does neither (Arch.velocity_target False: Ostris MGIT). The settings are refused by name long before
    (capabilities.py); this is the last guard, at the place the formula sits, so a route nobody thought of stops with
    the reason instead of training on garbage. A stand-in arch without the flag is a velocity model."""
    if not getattr(arch, "velocity_target", True):
        raise ValueError(f"{what} is not available for {arch.label}: it mixes noise into a picture or reads a "
                         "predicted noise, and this model does neither (it hides picture codes and guesses them)")


def _match_suffix(name: str, suffixes: Iterable[str]) -> bool:
    return any(name == s or name.endswith("." + s) for s in suffixes)


def contains_word(text: str, word: str) -> bool:
    """Does `text` hold `word` as a whole word ("ana" is not in "banana")? No word character may touch it on either
    side: lookarounds rather than word boundaries, which would miss a trigger that starts or ends with punctuation
    ("<sks>")."""
    return bool(word) and re.search(rf"(?<!\w){re.escape(word)}(?!\w)", text) is not None


class Arch:
    name = ""
    label = ""
    modelspec = ""  # modelspec.architecture metadata in saved LoRAs
    lora_format = "comfy"  # comfy (diffusion_model.<module>.lora_down/up) | peft (transformer.<module>.lora_A/B)
    n_blocks = 0  # blocks of the reference checkpoint (the trainer uses len(model.layers))
    target_groups: dict[str, str] = {}  # lora_targets name -> description (for the UI)
    default_targets: tuple[str, ...] = ()
    supports_single_files = False
    supports_edit = False
    supports_video = False  # trains on video clips (train_frames) and renders clips (sample_frames / probe_frames)
    video_fps = 24
    expert_pair = False  # two experts (Wan 2.2 A14B's high- and low-noise transformers) that the trainer holds as a WanExpertPair
    i2v = False  # image-to-video: the model reads a first-frame condition next to the noisy latents (model_kwargs)
    empty_prompt = ""  # what caption dropout trains on
    default_negative = ""  # negative prompt for samples/probes when none is given
    default_sample_steps = 20
    default_sample_cfg = 3.0
    distilled_sample_steps: int | None = None  # a model distilled for one fixed step grid reads it at in-between points
    #   at any other step count: the trainer warns when samples or probes use another count (None: any count is fine)
    block_token_px = 16  # pixels per latent cell (an 8x VAE, 2x2 patches)
    latent_tag = ""  # latent cache file suffix: families with another VAE must not reuse each other's latents
    size_multiple = 16  # training buckets are multiples of this many pixels
    # the longest side in pixels the model has positions for (dataset.bucket_size keeps buckets within it); None: the
    # positions are computed for any size
    max_side: int | None = None
    # sound (LTX-2.3, LTX-2.5, MiniMax H3): clips carry their own sound (dataset: has_audio, LoadedBatch.audio), the
    # model's audio stream trains on it, and sample clips are saved with sound
    trains_audio = False
    # plain sound recordings (wav, mp3, ...) in the dataset folder train a voice (dataset: Item.audio_only): MiniMax H3
    trains_recordings = False
    audio_in_latent_file = True  # a clip's audio latents sit in its latent file (LTX); False: a side file beside it (H3)
    audio_read_rate = 16000  # the sampling rate a clip's sound is read at for encode_audio
    audio_rate = 48000  # what decode_audio returns
    text_parts: tuple[int, ...] | None = None  # the widths of separate text features joined in one cached row (cep.py)

    def audio_sigma(self, sigma: torch.Tensor) -> torch.Tensor:
        """The noise level a batch's audio latents are noised to, from the video's sigma [B]: the same one (LTX), unless the
        model runs its audio on another schedule (MiniMax H3: shift 3 beside the video's 12)."""
        return sigma

    def flip_audio(self, rows: torch.Tensor) -> torch.Tensor:
        """A clip's audio latents as they are for the mirrored clip: unchanged (LTX's sound has no left and right pinned
        to the picture); MiniMax H3 swaps its two channels."""
        return rows

    # ---- loading / encoding (see rulztrainer.moss.loading / rulztrainer.fibo.loading)
    def resolve_for_config(self, cfg: TrainConfig) -> Path | None: ...
    def get_transformer(self, cfg: TrainConfig, model_dir: Path | None, device: str | None = None):
        """The frozen transformer (the family's _get_transformer) with cfg.merge_loras merged into its weights as it
        loads, before any quantize-on-load (lora_merge.load_merged), stamped with what was merged. Every transformer
        the trainer, its replicas, the probe worker, a check run and the intruder check load comes from here: a family
        implements _get_transformer and never overrides this (tests/test_lora_merge.py checks that)."""
        from . import lora_merge

        return lora_merge.load_merged(self, cfg, lambda: self._get_transformer(cfg, model_dir, device))

    def _get_transformer(self, cfg: TrainConfig, model_dir: Path | None, device: str | None = None): ...
    def get_vae(self, cfg: TrainConfig, model_dir: Path | None): ...
    def get_text_encoder(self, cfg: TrainConfig, model_dir: Path | None): ...
    def load_any_transformer(self, path: str, device, quant: str = "auto", models_dir: str = "models"): ...
    def encode_prompt(self, text_encoder, tokenizer, prompt: str, max_length: int) -> torch.Tensor: ...

    def model_kwargs(self, ref_latents):
        if ref_latents is not None:
            raise ValueError("reference latents are only supported for FIBO 2.0")
        return {}

    def encode_prompts(self, text_encoder, tokenizer, prompts: list[str], max_length: int, images=None) -> list[torch.Tensor]:
        """encode_prompt for several prompts in one text-encoder forward (right-padded; each row cut back to its own
        length), when the family's loading module has a batched encoder; one prompt at a time otherwise."""
        if images is not None and any(image is not None for image in images):
            raise ValueError("edit training is only supported for FIBO 2.0")
        batched = getattr(getattr(self, "_loading", None), "encode_prompts", None)
        if batched is None:
            return [self.encode_prompt(text_encoder, tokenizer, p, max_length) for p in prompts]
        return batched(text_encoder, tokenizer, prompts, max_length)

    def pad_embeds(self, rows: list[torch.Tensor]) -> tuple[torch.Tensor, torch.Tensor]: ...

    def thin_text_len(self, embeds, mask) -> int:
        """background_kept (thinning.py): how many rows that are not image tokens share the model's sequence with
        them (one picture). The picker rounds image + these rows to a multiple of 64, so compiled blocks see few
        shapes. It only rounds: a wrong value costs compile shapes, never correctness."""
        return int(embeds.shape[1])

    def get_tokenizer(self, cfg: TrainConfig, model_dir: Path | None):
        """The text encoder's tokenizer alone (a few MB), for finding the trigger word's tokens."""
        return self._loading.get_tokenizer(cfg, model_dir)

    def prompt_tokens(self, tokenizer, prompt: str, max_length: int | None = None) -> tuple[str, list, int, int]:
        """(text, token offsets, leading tokens the cache drops, cached length) of a prompt as encode_prompt forms it
        at max_length (the run's max_token_length; None: the config's default), so a word's tokens can be found in
        the cached features: a long caption is cut where its cache was cut, and its positions stay inside it."""
        return self._loading.prompt_tokens(tokenizer, prompt,
                                           TrainConfig.max_token_length if max_length is None else int(max_length))

    def encode_images(self, vae, images: torch.Tensor) -> torch.Tensor:
        from .moss.loading import encode_images

        return encode_images(vae, images)

    def decode_latents(self, vae, latents: torch.Tensor) -> torch.Tensor:
        from .moss.loading import decode_latents

        return decode_latents(vae, latents)

    def decode_latents_grad(self, vae, latents: torch.Tensor) -> torch.Tensor:
        from .moss.loading import decode_latents_grad

        return decode_latents_grad(vae, latents)

    def grad_vae(self, vae):
        """The VAE copy decode_latents_grad runs on (bf16, gradient checkpointing)."""
        from .moss.loading import grad_vae

        return grad_vae(vae)

    def sample(self, model, pos_e, pos_m, neg_e, neg_m, **kw) -> torch.Tensor: ...

    # ---- video (supports_video: clips to train on, clip samples and probes)
    def snap_frames(self, frames: int) -> int:
        """The clip length the VAE takes for a request (stills: 1)."""
        return 1

    def latent_frames(self, frames: int) -> int:
        """Latent frames of a clip of `frames` pixel frames (as snap_frames gives them)."""
        return 1

    def encode_video(self, vae, frames: torch.Tensor) -> torch.Tensor:
        """frames [B, 3, F, H, W] in [-1, 1] -> normalized latents [B, C, T, H/16, W/16]."""
        raise NotImplementedError(f"{self.label} does not train on video clips")

    def decode_video(self, vae, latents: torch.Tensor) -> torch.Tensor:
        """A clip's latents [1, C, T, h, w] -> its frames [F, 3, H, W] in [-1, 1]."""
        raise NotImplementedError(f"{self.label} does not render clips")

    def render_prompt(self, prompt: str, frames: int = 1) -> str:
        """A prompt as a render (or a training clip) of `frames` frames reads it."""
        return prompt

    def preview_prompt(self, cfg: TrainConfig, prompt: str) -> str:
        """The prompt of a sample, probe or LoRA test as the text encoder is given it (and the text cache holds it)."""
        return prompt

    def preview_negative(self, cfg: TrainConfig, frames: int = 1) -> str:
        """The negative prompt of a sample or probe: the config's (sample_negative), else the preview recipe's, else
        the family's own (of the render's length)."""
        text = cfg.sample_negative or preview_recipe_for(self.name, cfg.preview_recipe).get("negative", "")
        if text:
            return text
        return self.render_negative(frames) if frames > 1 else self.default_negative

    def render_negative(self, frames: int = 1) -> str:
        return self.default_negative

    def sampling_text_cfg(self, cfg: TrainConfig) -> TrainConfig:
        """The config whose text cache the samples and probes read (text_cache_path(arch.sampling_text_cfg(cfg), prompt)):
        the config itself, unless the model that renders them reads text another way than the model that trains (Anima:
        the cache holds the LLM adapter's output, and a Turbo sampling model's adapter is not Base's). Captions for
        training always use `cfg`."""
        return cfg

    def sampling_lora_rename(self, cfg: TrainConfig):
        """The renaming of a sampling-only LoRA's module names (lora.attach_extra_lora), or None."""
        return getattr(self, "lora_module_name", None)

    def check_lora_file(self, path, model=None, cfg: TrainConfig | None = None) -> None:
        """Refuse a LoRA file that cannot belong to this model (a file made for a model with more blocks, a layer the
        family never trains): raises ValueError. The default accepts every file; `model` is the transformer it is going
        onto when known, else the config's own model is read."""

    def fetch_for_text_cache(self, cfg: TrainConfig) -> None:
        """Make local whatever text_cache_path reads to name a cache file, so a path taken now is the one the renderer
        reads once its model has loaded (Anima: the DiT files whose LLM adapter tags the cache). Default: nothing."""

    def check_sample_model(self, cfg: TrainConfig, path: str) -> None:
        """Refuse a sampling model (sample_model_path) that cannot render with the training model's cached prompts and
        VAE: raises ValueError. Asked at the start of a run and once the model has loaded. Default: nothing."""

    def distilled_sample_model(self, path: str) -> bool:
        """Does sample_model_path name a distilled (few-step, no guidance) model? By name: a turbo model."""
        return "turbo" in (path or "").lower()

    def sample_sigmas(self, model, steps: int, height: int, width: int, shift: float) -> torch.Tensor:
        """The sampler's noise schedule (ending in 0) for an image of height x width pixels."""
        from .sampler import moss_sigmas

        return moss_sigmas(steps, shift)

    # ---- prompts
    def clean_prompt(self, prompt: str) -> str:
        return prompt

    def add_trigger(self, caption: str, trigger: str) -> str:
        if not trigger:
            return caption
        return f"{trigger}, {caption}" if caption else trigger

    def rewrite_caption(self, caption: str, change) -> str:
        """The caption with change(text) in the place of its description: all of a plain caption, one field of a
        structured one. Default: the whole caption (Ideogram merges the text around a JSON caption itself)."""
        return change(caption)

    def caption_file(self, image: Path, cfg: TrainConfig) -> Path:
        return image.with_suffix(cfg.caption_ext)

    # ---- LoRA
    def lora_module_names(self, model: nn.Module, targets: Iterable[str], blocks: Iterable[int] | None,
                          include_text_embedder: bool = False) -> list[str]: ...

    def lora_file_view(self, injected: dict) -> dict:
        """The LoRA's modules under the names a saved file gives them: the model's own, unless other tools know the
        model by longer ones (Ostris MGIT). Only the names change, the modules are the same objects;
        lora.load_lora_weights finds both."""
        return injected

    def compile_blocks(self, model: nn.Module) -> list[nn.Module]:
        return list(model.layers)

    text_prefixes: tuple[str, ...] = ()  # LoRA modules on the text side (automagic_groups: by_type)

    def param_group_of(self, name: str) -> str:
        """The layer type of a LoRA module: text / attn / mlp / other (automagic_groups: by_type gives each type its
        own adaptive learning rate)."""
        if name.startswith(self.text_prefixes):
            return "text"
        parts = name.split(".")
        if {"t_embedder", "time_embed", "time_text_embed", "time_embedding"} & set(parts):
            return "other"  # the timestep path (FIBO's t_embedder.mlp is not a feed-forward layer)
        if {"attn", "attention", "cross_attention"} & set(parts) or parts[-1] in ("q", "k", "v", "o"):
            return "attn"
        if {"ff", "feed_forward", "mlp", "img_mlp"} & set(parts) or parts[-1].startswith("ffn"):
            return "mlp"
        return "other"

    # ---- timesteps
    # True: reference_sigmas returns the exact sigmas to train on (a step-distilled model's own sampling sigmas), so
    # the trainer uses them as drawn: no logit shift, timestep_shift, sigma range or 1000-step rounding
    reference_sigmas_exact = False

    def resolution_mu(self, tokens: int) -> float:
        """resolution_shift's mu for an image of `tokens` latent cells: the noise levels are shifted by exp(mu) (the
        flow-matching samplers' dynamic shifting). The FLUX / SD3 line, 0.5 at 256 tokens to 1.15 at 4096, extended
        past both ends as the samplers do; families whose sampler has its own override this."""
        return 0.5 + (1.15 - 0.5) * (tokens - 256) / (4096 - 256)

    def reference_sigmas(self, n: int, gen: torch.Generator, tokens: int) -> torch.Tensor:
        """The family's own training noise-level distribution (timestep_sampling: reference)."""
        raise NotImplementedError(f"{self.name} has no reference timestep recipe")

    # True (with reference_sigmas_exact): the exact sigmas still follow the run's curriculum, so trainer.sample_sigmas
    # calls reference_sigmas(n, gen, tokens, logit_shift, u=<strata draw or None>, timestep_shift=..., cfg=cfg)
    reference_exact_curriculum = False

    def reference_exact_note(self, cfg: TrainConfig) -> list[tuple[str, str]]:
        """What the trainer says once at the start of a run on an exact reference recipe, as (level, text) lines
        (level: warning or info; the default is the step-distilled families' own wording)."""
        label = self.label
        if cfg.timestep_sampling != "reference":
            return [("warning", f"{label} has one output head per sampling step, each distilled at its one noise "
                                f"level. timestep_sampling: {cfg.timestep_sampling} trains at noise levels between "
                                "them, which sampling never uses; timestep_sampling: reference trains on the "
                                "sampling steps themselves (ai-toolkit's rule)")]
        out = []
        if cfg.timestep_shift != 1.0 or cfg.sigma_min > 0.0 or cfg.sigma_max < 1.0:
            out.append(("warning", f"timestep_sampling: reference trains {label} on its own sampling noise levels "
                                   "only: timestep_shift and sigma_min / sigma_max do not move them"))
        if cfg.clean_share:
            out.append(("info", f"clean_share on {label}: the share is the steps at its last noise level (0.232, "
                                "where skin, eyes and fine detail are made), the rest split evenly over the other "
                                "five; even is 16.7%"))
        return out

    # ---- noise levels and loss: the flow-matching convention (noisy = (1 - s) x0 + s noise, velocity target) for
    # every family but SDXL, whose facade (rulztrainer.sdxl.model) keeps the convention over a DDPM UNet
    def sigma_bounds(self, cfg: TrainConfig | None = None) -> tuple[float, float]:
        """The lowest and highest sigma a training or sampling step may use (trainer.sample_sigmas remaps into it)."""
        return 0.0, 1.0

    def loss_weight(self, cfg: TrainConfig, sigma: torch.Tensor) -> torch.Tensor:
        """The per-sample weight on the training loss (loss_weighting) for these sigmas."""
        from .trainer import loss_weight

        return loss_weight(cfg, sigma)

    # ---- the training step's own maths: what is drawn per picture, what the model is given and what its answer is held
    # to. The defaults are the flow-matching formulas every family but Ostris MGIT trains with; a family with another
    # kind of target sets velocity_target False and overrides all of them
    velocity_target = True  # the model's answer is noise - x0 of a noised latent (refuse_without_velocity reads it)

    def draw_noise(self, latents: torch.Tensor, gen: torch.Generator) -> torch.Tensor:
        """What a batch is spoiled with, drawn once with the batch in the main loop from the run's CPU generator (a
        retry of the step uses it again): unit Gaussian noise in the latents' shape."""
        return torch.randn(latents.shape, generator=gen)

    def noised(self, latents: torch.Tensor, noise: torch.Tensor, sigma: torch.Tensor) -> torch.Tensor:
        """(1 - sigma) x0 + sigma noise in the latents' own precision (the identity loss reads x0 back out of it).
        sigma: one level per row [B], for a picture [B, C, h, w] or a clip [B, C, T, h, w]."""
        s = sigma.view(-1, *([1] * (latents.ndim - 1)))
        return (1 - s) * latents + s * noise

    def corrupt(self, latents: torch.Tensor, noise: torch.Tensor,
                sigma: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor | None]:
        """(what the model is given, what its answer is held to) for fp32 latents at sigma [B]: the noised latents in
        bf16 and the velocity noise - x0. A family whose input must not be rounded returns it in fp32."""
        return self.noised(latents, noise, sigma).to(torch.bfloat16), noise - latents

    def loss_map(self, cfg: TrainConfig, model, pred: torch.Tensor, target: torch.Tensor | None,
                 model_input: torch.Tensor, latents: torch.Tensor, noise: torch.Tensor, sigma: torch.Tensor,
                 refs: torch.Tensor | None = None, tools=None) -> tuple[torch.Tensor, torch.Tensor | None]:
        """(the unreduced loss per latent cell, a second loss per picture [B] or None). The map is what the region
        weights and masks multiply and its mean over a picture is the picture's loss; the second loss is added after the
        loss watch has read the first, and logged apart from it. pred: the model's fp32 answer; model_input: what
        corrupt gave it; refs: what rode with the batch (LoadedBatch.condition); tools: loss_tools' for this device. The
        trainer calls elementwise_loss itself for the velocity families (with background_kept's cells); this default is
        that loss."""
        from .losses import elementwise_loss

        return elementwise_loss(cfg.loss_type, pred, target, latents, noise, sigma), None

    def reader(self):
        """How the region sweeps and the training maps read this family's model at fixed levels with fixed draws
        (rulztrainer.readings): the flow-matching families' noise formula here, a family with another kind of target
        returns its own."""
        from .readings import DEFAULT

        return DEFAULT

    def loss_tools(self, cfg: TrainConfig, model_dir: Path | None, device):
        """Frozen models the loss runs on a training device (loaded once before the memory is measured, held for the
        run), or None. Default: none."""
        return None

    def calibration_sigma(self, cfg: TrainConfig) -> float:
        """The level the memory calibration's step trains at (trainer._calibrate_checkpointing)."""
        return 0.5

    def calibration_loss(self, cfg: TrainConfig, model, pred: torch.Tensor, model_input: torch.Tensor,
                         latents: torch.Tensor, refs: torch.Tensor | None = None, tools=None) -> torch.Tensor:
        """The scalar the memory calibration runs backward from. Its value means nothing, only what it holds in memory:
        a plain MSE needs next to nothing beside the model, so the default is the cheapest one."""
        return pred.pow(2).mean()

    # ---- caches beside the latents
    def wants_features(self, cfg: TrainConfig) -> bool:
        """Whether a run caches features of the real pictures beside their latents (feature_path) for its loss."""
        return False

    def feature_path(self, latent_path: Path) -> Path:
        """Where the features of a latent's picture are cached: beside the latent; a flipped latent has its own."""
        raise NotImplementedError(f"{self.label} caches no picture features")

    def feature_extractor(self, cfg: TrainConfig, device):
        """A function images [B, 3, H, W] in [-1, 1] -> their features [B, ...] on `device` (wants_features)."""
        raise NotImplementedError(f"{self.label} caches no picture features")

    def latent_fingerprint(self, cfg: TrainConfig, model_dir: Path | None) -> str | None:
        """What made the cached latents, for a family whose encoder ships inside its checkpoint and may change with it:
        the latents folder remembers it, and latents made by another one are encoded again (dataset.drop_other_latents).
        None: the encoder is fixed, its file name tag (latent_tag) is enough."""
        return None

    # ---- renders
    def sample_options(self, cfg: TrainConfig) -> dict:
        """Extra keywords for sample() from the run's settings, for every picture the run renders."""
        return {}

    def init_noise_scale(self, sigma0: float) -> float:
        """What a sampler's pure-noise start is multiplied by when it starts at sigma0 (the flow families: 1)."""
        return 1.0

    def lora_metadata(self) -> dict:
        """The architecture entries of a saved LoRA's metadata."""
        return {"modelspec.architecture": self.modelspec}

    weighted_dop = False  # DOP's loss is weighted by loss_weight (the families whose loss weight is part of the loss)
    supports_kept_blocks = True  # checkpoint_keep_blocks / the memory calibration (blocks that keep their activations)
    supports_compile = True  # torch.compile of compile_blocks
    linear_blocks = True  # model.layers is a chain: blocks before the first trained one need no backward (SDXL: a UNet)
    max_text_tokens: int | None = None  # a text encoder that reads this many tokens only (SDXL: 77)


class MossArch(Arch):
    name = "moss_image"
    label = "MOSS-Image"
    modelspec = "moss-image"
    lora_format = "comfy"
    n_blocks = 42
    target_groups = {"q": "attention query", "k": "attention key", "v": "attention value", "o": "attention out",
                     "ffn_up_gate": "feed-forward up/gate", "ffn_down": "feed-forward down"}
    default_targets = ARCH_DEFAULT_TARGETS["moss_image"]
    text_prefixes = ("text_embedder.",)
    supports_single_files = True
    default_sample_steps, default_sample_cfg = ARCH_FULL_SAMPLE["moss_image"]  # full quality, without a turbo LoRA

    def __init__(self):
        from .moss import loading

        self._loading = loading

    def resolve_for_config(self, cfg):
        return self._loading.resolve_for_config(cfg)

    def _get_transformer(self, cfg, model_dir, device=None):
        return self._loading.get_transformer(cfg, model_dir, device)

    def get_vae(self, cfg, model_dir):
        return self._loading.get_vae(cfg, model_dir)

    def get_text_encoder(self, cfg, model_dir):
        return self._loading.get_text_encoder(cfg, model_dir)

    def load_any_transformer(self, path, device, quant="auto", models_dir="models"):
        return self._loading.load_any_transformer(path, device, quant, models_dir)

    def encode_prompt(self, text_encoder, tokenizer, prompt, max_length):
        return self._loading.encode_prompt(text_encoder, tokenizer, prompt, max_length)

    def pad_embeds(self, rows):
        return self._loading.pad_embeds(rows)

    def thin_text_len(self, embeds, mask) -> int:
        # the model keeps only the masked text rows (moss/model.py:216)
        return int(mask.sum()) if mask is not None else int(embeds.shape[1])

    def sampling_lora_rename(self, cfg):
        """Under a preview recipe also a kohya file's text-adapter layers (text_embedder_blocks_0_qkv), which the
        recipe's look LoRA has."""
        if not cfg.preview_recipe:
            return super().sampling_lora_rename(cfg)
        return lambda name: re.sub(r"^text_embedder_blocks_(\d+)_", r"text_embedder.blocks.\1.", name)

    def sample_sigmas(self, model, steps, height, width, shift):
        if getattr(model, "preview_recipe", "") == "fizgig":  # ComfyUI's "simple" schedule, as sampler.sample takes
            from .sampler import simple_sigmas

            return simple_sigmas(steps, shift)
        return super().sample_sigmas(model, steps, height, width, shift)

    def sample(self, model, pos_e, pos_m, neg_e, neg_m, **kw):
        from .sampler import sample

        return sample(model, pos_e, pos_m, neg_e, neg_m, **kw)

    def lora_module_names(self, model, targets, blocks, include_text_embedder=False):
        from .lora import _is_linear_like, _target_matches

        targets = set(targets)
        block_set = None if blocks is None else {int(b) for b in blocks}
        text_targets = {"qkv", "proj", "ffn_gate", "ffn_up", "ffn_down"}
        names = []
        for name, module in model.named_modules():
            if not _is_linear_like(module):
                continue
            if name.startswith("layers."):
                if not _target_matches(name, targets):
                    continue
                if block_set is not None and int(name.split(".")[1]) not in block_set:
                    continue
            elif name.startswith("text_embedder."):
                if not include_text_embedder or not _target_matches(name, text_targets):
                    continue
            else:
                continue
            names.append(name)
        return names

    def compile_blocks(self, model):
        return [*model.layers, *model.text_embedder.blocks]

    def reference_sigmas(self, n, gen, tokens):
        # MOSS-Image report eq. 4: S = 1 - sigmoid(Z), Z ~ N(-1.09, 0.95^2), truncated to S <= 0.95 and rescaled;
        # with probability 0.01 uniform over the grid. About 11-13% of steps below sigma 0.5.
        z = torch.randn(n * 4, generator=gen) * 0.95 - 1.09
        s = torch.sigmoid(-z)
        s = s[s <= 0.95][:n] / 0.95
        while s.numel() < n:  # pathological draw: top up, truncated and rescaled the same way
            z = torch.randn(n * 4, generator=gen) * 0.95 - 1.09
            more = torch.sigmoid(-z)
            s = torch.cat([s, more[more <= 0.95] / 0.95])[:n]
        u = torch.rand(n, generator=gen)
        return torch.where(u < 0.01, torch.rand(n, generator=gen), s)


class FiboArch(Arch):
    def model_kwargs(self, ref_latents):
        return {"context_latents": [ref_latents]} if ref_latents is not None else {}

    supports_edit = True
    name = "fibo2"

    def encode_prompts(self, text_encoder, tokenizer, prompts, max_length, images=None):
        if images is None:
            return self._loading.encode_prompts(text_encoder, tokenizer, prompts, max_length)
        return self._loading.encode_prompts(text_encoder, tokenizer, prompts, max_length, images=images)
    label = "FIBO 2.0 (Bria)"
    modelspec = "bria-fibo2"
    lora_format = "peft"
    n_blocks = 44
    # groups map onto the module names inside each block; the extra groups cover what Bria's own trainer also adapts
    GROUPS = {
        "q": ("attention.to_q",), "k": ("attention.to_k",), "v": ("attention.to_v",), "o": ("attention.to_out.0",),
        "ffn_up_gate": ("feed_forward.w1", "feed_forward.w3"), "ffn_down": ("feed_forward.w2",),
        "cross_attn": ("cross_attention.to_q", "cross_attention.to_k", "cross_attention.to_v",
                       "cross_attention.to_out.0"),
        "adaln": ("adaLN_modulation.0",),
    }
    target_groups = {"q": "attention query", "k": "attention key", "v": "attention value", "o": "attention out",
                     "ffn_up_gate": "feed-forward w1/w3", "ffn_down": "feed-forward w2",
                     "cross_attn": "text cross-attention (5 injection blocks)", "adaln": "block modulation",
                     "refiner": "noise refiner blocks", "perceiver": "gist-token resampler",
                     "embed": "patch/timestep embedders and final layer"}
    default_targets = ARCH_DEFAULT_TARGETS["fibo2"]
    text_prefixes = ("perceiver.",)
    max_side = 8192  # its rope tables hold 512 rows and columns (axes_lens)
    supports_single_files = True  # ComfyUI's FIBO 2.0 diffusion model, Qwen3-VL-4B text encoder and Flux2 VAE files
    default_sample_steps, default_sample_cfg = ARCH_FULL_SAMPLE["fibo2"]

    def __init__(self):
        from .fibo import loading, prompts

        self._loading, self._prompts = loading, prompts
        self.empty_prompt = prompts.NULL_CAPTION
        self.default_negative = prompts.NULL_CAPTION

    def resolve_for_config(self, cfg):
        return self._loading.resolve_for_config(cfg)

    def _get_transformer(self, cfg, model_dir, device=None):
        return self._loading.get_transformer(cfg, model_dir, device)

    def get_vae(self, cfg, model_dir):
        return self._loading.get_vae(cfg, model_dir)

    def get_text_encoder(self, cfg, model_dir):
        return self._loading.get_text_encoder(cfg, model_dir, vision=True) if cfg.has_edit_data() else self._loading.get_text_encoder(cfg, model_dir)

    def load_any_transformer(self, path, device, quant="auto", models_dir="models"):
        return self._loading.load_any_transformer(path, device, quant, models_dir)

    def encode_prompt(self, text_encoder, tokenizer, prompt, max_length, image=None):
        if image is None:
            return self._loading.encode_prompt(text_encoder, tokenizer, prompt, max_length)
        return self._loading.encode_prompt(text_encoder, tokenizer, prompt, max_length, image=image)

    def pad_embeds(self, rows):
        return self._loading.pad_embeds(rows)

    def thin_text_len(self, embeds, mask) -> int:
        # embeds are [B, 6, S, D] (six text bundles, cross-attended): the sequence holds gist tokens, not the text.
        # FIBO 2.0 makes 256 to 512 of them in steps of 64, a multiple of the picker's rounding, so 0 rounds the same
        return 0

    def sample(self, model, pos_e, pos_m, neg_e, neg_m, **kw):
        from .fibo.sampler import sample

        refs = kw.get("context_latents")
        if isinstance(refs, (list, tuple)):  # the model's own form ([ref]); the sampler takes the one tensor
            if len(refs) != 1:
                raise ValueError("FIBO edit sampling takes exactly one control picture")
            kw["context_latents"] = refs[0]
        return sample(model, pos_e, pos_m, neg_e, neg_m, **kw)

    def sample_sigmas(self, model, steps, height, width, shift):
        from .fibo.sampler import fibo_sigmas

        return fibo_sigmas(steps, (height // 16) * (width // 16))

    def clean_prompt(self, prompt):
        return self._prompts.clean_prompt(prompt)

    def add_trigger(self, caption, trigger):
        return self._prompts.add_trigger(caption, trigger)

    def rewrite_caption(self, caption, change):
        return self._prompts.rewrite_caption(caption, change)

    @staticmethod
    def extra_lora_converter(state: dict) -> dict:
        """A sampling-only LoRA in ComfyUI's fused FIBO layout (Comfy-Org's Turbo LoRA) in the model's own layout."""
        from .fibo.single_file import lora_to_diffusers_layout

        return lora_to_diffusers_layout(state)

    def caption_file(self, image, cfg):
        j = image.with_suffix(".json")  # a structured (VGL) caption wins over the plain-sentence file
        return j if j.is_file() else image.with_suffix(cfg.caption_ext)

    def lora_module_names(self, model, targets, blocks, include_text_embedder=False):
        from .lora import _is_linear_like

        targets = set(targets)
        block_set = None if blocks is None else {int(b) for b in blocks}
        in_block = [s for t in targets for s in self.GROUPS.get(t, ())]
        names = []
        for name, module in model.named_modules():
            if not _is_linear_like(module):
                continue
            if name.startswith("layers."):
                if block_set is not None and int(name.split(".")[1]) not in block_set:
                    continue
                if _match_suffix(name, in_block):
                    names.append(name)
            elif name.startswith("noise_refiner."):
                if "refiner" in targets:
                    names.append(name)
            elif name.startswith("perceiver."):
                if "perceiver" in targets:
                    names.append(name)
            elif "embed" in targets and name.split(".")[0] in ("x_embedder", "t_embedder", "final_layer"):
                names.append(name)
        return names

    def compile_blocks(self, model):
        return [*model.noise_refiner, *model.layers]

    def resolution_mu(self, tokens):
        from .fibo.sampler import calculate_shift  # the sampler's own mu (linear in the token count, not clamped)

        return calculate_shift(tokens)

    def reference_sigmas(self, n, gen, tokens):
        # Bria's trainer: sigma ~ sigmoid(N(shift, 1)) with probability 0.9, else uniform;
        # shift = 0.5 + 0.65 * (tokens - 256) / 3840 (the image's token count, as the sampler's time shift)
        shift = 0.5 + (1.15 - 0.5) * (tokens - 256) / (4096 - 256)
        s = torch.sigmoid(torch.randn(n, generator=gen) + shift)
        u = torch.rand(n, generator=gen)
        return torch.where(u < 0.1, torch.rand(n, generator=gen), s)


class Krea2Arch(Arch):
    name = "krea2"
    label = "Krea 2"
    modelspec = "krea-2"
    lora_format = "peft"  # the diffusers / PEFT layout Krea's own Krea-2 LoRAs use (transformer.<module>.lora_A/B)
    n_blocks = 28
    GROUPS = {
        "q": ("attn.to_q",), "k": ("attn.to_k",), "v": ("attn.to_v",), "o": ("attn.to_out.0",),
        "ffn_up_gate": ("ff.gate", "ff.up"), "ffn_down": ("ff.down",), "attn_gate": ("attn.to_gate",),
    }
    EMBED = ("img_in", "txt_in", "time_embed", "time_mod_proj", "final_layer")
    target_groups = {"q": "attention query", "k": "attention key", "v": "attention value", "o": "attention out",
                     "ffn_up_gate": "feed-forward gate/up", "ffn_down": "feed-forward down",
                     "attn_gate": "attention output gate", "text_fusion": "text fusion blocks",
                     "text_in": "text projection (the fused text features into the model)",
                     "embed": "image/text/timestep projections and final layer"}
    default_targets = ARCH_DEFAULT_TARGETS["krea2"]  # + attention gate and text fusion (see config.py)
    text_prefixes = ("text_fusion.", "txt_in.")  # the text projection is text-side too
    supports_single_files = True  # ComfyUI's Krea 2 diffusion model, Qwen3-VL-4B text encoder and Qwen-Image VAE files
    default_sample_steps, default_sample_cfg = ARCH_FULL_SAMPLE["krea2"]
    latent_tag = "_qwenvae"

    @staticmethod
    def lora_module_name(name: str) -> str:
        """ComfyUI's Krea 2 module names (blocks.N.attn.wq, tproj.1, txtfusion...) -> ours, for LoRA files trained
        on ComfyUI's layout (turbo / distill LoRAs and others made for ComfyUI)."""
        from .krea2.single_file import comfy_key_to_diffusers

        return comfy_key_to_diffusers(name + ".weight")[: -len(".weight")]

    def __init__(self):
        from .krea2 import loading

        self._loading = loading

    def resolve_for_config(self, cfg):
        return self._loading.resolve_for_config(cfg)

    def _get_transformer(self, cfg, model_dir, device=None):
        return self._loading.get_transformer(cfg, model_dir, device)

    def get_vae(self, cfg, model_dir):
        return self._loading.get_vae(cfg, model_dir)

    def get_text_encoder(self, cfg, model_dir):
        return self._loading.get_text_encoder(cfg, model_dir)

    def load_any_transformer(self, path, device, quant="auto", models_dir="models"):
        return self._loading.load_any_transformer(path, device, quant, models_dir)

    def encode_prompt(self, text_encoder, tokenizer, prompt, max_length):
        return self._loading.encode_prompt(text_encoder, tokenizer, prompt, max_length)

    def pad_embeds(self, rows):
        return self._loading.pad_embeds(rows)

    def encode_images(self, vae, images):
        return self._loading.encode_images(vae, images)

    def decode_latents(self, vae, latents):
        return self._loading.decode_latents(vae, latents)

    def decode_latents_grad(self, vae, latents):
        return self._loading.decode_latents_grad(vae, latents)

    def grad_vae(self, vae):
        return self._loading.grad_vae(vae)

    def sample(self, model, pos_e, pos_m, neg_e, neg_m, **kw):
        from .krea2.sampler import sample

        return sample(model, pos_e, pos_m, neg_e, neg_m, **kw)

    def sample_sigmas(self, model, steps, height, width, shift):
        from .krea2.sampler import krea2_sigmas, uses_distilled_schedule

        return krea2_sigmas(steps, (height // 16) * (width // 16), uses_distilled_schedule(model))

    def lora_module_names(self, model, targets, blocks, include_text_embedder=False):
        from .lora import _is_linear_like

        targets = set(targets)
        block_set = None if blocks is None else {int(b) for b in blocks}
        in_block = [s for t in targets for s in self.GROUPS.get(t, ())]
        names = []
        for name, module in model.named_modules():
            if not _is_linear_like(module):
                continue
            if name.startswith("transformer_blocks."):
                if block_set is not None and int(name.split(".")[1]) not in block_set:
                    continue
                if _match_suffix(name, in_block):
                    names.append(name)
            elif name.startswith("text_fusion."):
                if "text_fusion" in targets:
                    names.append(name)
            elif "text_in" in targets and name.startswith("txt_in."):  # the text projection without the rest of "embed"
                names.append(name)
            elif "embed" in targets and name.split(".")[0] in self.EMBED:
                names.append(name)
        return names

    def compile_blocks(self, model):
        return list(model.transformer_blocks)

    def resolution_mu(self, tokens):
        from .krea2.sampler import calculate_shift  # the sampler's own mu (linear in the token count, not clamped)

        return calculate_shift(tokens)

    def reference_sigmas(self, n, gen, tokens):
        # Krea has not published its training noise distribution. This is the usual recipe for a model sampled with
        # a resolution-dependent shift: logit-normal sigmas shifted by the same mu as the sampler (0.5 at 256 tokens
        # to 1.15 at 6400).
        from .krea2.sampler import calculate_shift, time_shift

        s = torch.sigmoid(torch.randn(n, generator=gen))
        return time_shift(calculate_shift(tokens), s).clamp(0.0, 1.0)


class QwenImage21Arch(Arch):
    name = "qwen_image21"
    label = "Qwen-Image 2.1"
    modelspec = "qwen-image-2.1"
    # diffusers / PEFT names (transformer.<module>.lora_A/B): ComfyUI maps them, gate_layer / proj onto the halves of
    # its fused gate_up (only for bare or transformer.-prefixed keys), and diffusers loads them as they are
    lora_format = "peft"
    n_blocks = 32
    GROUPS = {
        "q": ("attn.to_q",), "k": ("attn.to_k",), "v": ("attn.to_v",), "o": ("attn.to_out.0",),
        "ffn_up_gate": ("img_mlp.gate_layer", "img_mlp.proj"), "ffn_down": ("img_mlp.out",),
    }
    EMBED = ("img_in", "time_text_embed", "modulation", "norm_out", "proj_out")
    target_groups = {"q": "attention query", "k": "attention key", "v": "attention value", "o": "attention out",
                     "ffn_up_gate": "feed-forward gate/up", "ffn_down": "feed-forward down",
                     "text_in": "text projection (the encoder's features into the model)",
                     "embed": "image / timestep projections, the shared modulation and the final layer"}
    default_targets = ARCH_DEFAULT_TARGETS["qwen_image21"]
    text_prefixes = ("txt_in.",)
    supports_single_files = True  # Comfy-Org's Qwen-Image 2.1 diffusion model, Qwen3-VL-8B text encoder and VAE
    default_sample_steps, default_sample_cfg = ARCH_FULL_SAMPLE["qwen_image21"]
    latent_tag = "_qi21vae"
    size_multiple = 32

    def __init__(self):
        from .qwen21 import loading

        self._loading = loading

    def resolve_for_config(self, cfg):
        return self._loading.resolve_for_config(cfg)

    def _get_transformer(self, cfg, model_dir, device=None):
        return self._loading.get_transformer(cfg, model_dir, device)

    def get_vae(self, cfg, model_dir):
        return self._loading.get_vae(cfg, model_dir)

    def get_text_encoder(self, cfg, model_dir):
        return self._loading.get_text_encoder(cfg, model_dir)

    def load_any_transformer(self, path, device, quant="auto", models_dir="models"):
        return self._loading.load_any_transformer(path, device, quant, models_dir)

    def encode_prompt(self, text_encoder, tokenizer, prompt, max_length):
        return self._loading.encode_prompt(text_encoder, tokenizer, prompt, max_length)

    def pad_embeds(self, rows):
        return self._loading.pad_embeds(rows)

    def encode_images(self, vae, images):
        return self._loading.encode_images(vae, images)

    def decode_latents(self, vae, latents):
        return self._loading.decode_latents(vae, latents)

    def decode_latents_grad(self, vae, latents):
        return self._loading.decode_latents_grad(vae, latents)

    def grad_vae(self, vae):
        return self._loading.grad_vae(vae)

    def sample(self, model, pos_e, pos_m, neg_e, neg_m, **kw):
        from .qwen21.sampler import sample

        return sample(model, pos_e, pos_m, neg_e, neg_m, **kw)

    def sample_sigmas(self, model, steps, height, width, shift):
        from .qwen21.sampler import qwen21_sigmas, uses_distilled_schedule

        return qwen21_sigmas(steps, (height // 16) * (width // 16), uses_distilled_schedule(model))

    @staticmethod
    def extra_lora_converter(state: dict) -> dict:
        """A LoRA trained on ComfyUI's fused feed-forward (img_mlp.gate_up) in the model's own layout: its up factor
        split into the gate_layer and proj halves, each with the shared down factor."""
        out = {}
        for k, v in state.items():
            if ".img_mlp.gate_up." not in k:
                out[k] = v
                continue
            for up, down in ((".lora_up.weight", ".lora_down.weight"), (".lora_B.weight", ".lora_A.weight")):
                if k.endswith(".img_mlp.gate_up" + up):
                    stem = k[: -len(".gate_up" + up)]
                    for half, w in zip(("gate_layer", "proj"), v.chunk(2, 0)):
                        out[f"{stem}.{half}{up}"] = w.contiguous()
                        out[f"{stem}.{half}{down}"] = state[f"{stem}.gate_up{down}"]
                        if f"{stem}.gate_up.alpha" in state:
                            out[f"{stem}.{half}.alpha"] = state[f"{stem}.gate_up.alpha"]
        return out

    def lora_module_names(self, model, targets, blocks, include_text_embedder=False):
        from .lora import _is_linear_like

        targets = set(targets)
        if include_text_embedder:
            targets.add("text_in")
        block_set = None if blocks is None else {int(b) for b in blocks}
        in_block = [s for t in targets for s in self.GROUPS.get(t, ())]
        names = []
        for name, module in model.named_modules():
            if not _is_linear_like(module):
                continue
            if name.startswith("transformer_blocks."):
                if block_set is not None and int(name.split(".")[1]) not in block_set:
                    continue
                if _match_suffix(name, in_block):
                    names.append(name)
            elif name.startswith("txt_in."):
                if "text_in" in targets:
                    names.append(name)
            elif "embed" in targets and name.split(".")[0] in self.EMBED:
                names.append(name)
        return names

    def compile_blocks(self, model):
        return list(model.transformer_blocks)

    def resolution_mu(self, tokens):
        from .qwen21.sampler import calculate_shift  # the sampler's own mu (linear in the token count, not clamped)

        return calculate_shift(tokens)

    def reference_sigmas(self, n, gen, tokens):
        # Qwen has not published its training noise distribution. Fizgig trains it with the usual recipe for a model
        # sampled with a resolution-dependent shift: logit-normal sigmas shifted by the sampler's mu (0.5 at 256
        # tokens to 0.9 at 8192), without the sampler's terminal stretch.
        from .qwen21.sampler import calculate_shift, time_shift

        s = torch.sigmoid(torch.randn(n, generator=gen))
        return time_shift(calculate_shift(tokens), s).clamp(0.0, 1.0)


class Flux3KleinArch(Arch):
    name = "flux3_klein"
    label = "FLUX 3 Klein"
    modelspec = "flux-3-image-klein"
    # Black Forest Labs' module names under diffusion_model. (the port keeps them), lora_A / lora_B with alpha folded
    # in: ComfyUI's loader maps them natively (and onto the fused qkv of its int8 files), and diffusers'
    # Flux3LoraLoaderMixin converts them, which refuses .alpha keys
    lora_format = "folded"
    n_blocks = 28
    GROUPS = {"q": ("q_proj",), "k": ("k_proj",), "v": ("v_proj",), "o": ("attn_out",), "ffn_up_gate": ("mlp_in",),
              "ffn_down": ("mlp_out",)}
    EMBED = ("emb_in", "time_in", "final_layer")
    target_groups = {"q": "attention query", "k": "attention key", "v": "attention value", "o": "attention out",
                     "ffn_up_gate": "feed-forward in (SwiGLU gate/up)", "ffn_down": "feed-forward out",
                     "mode_blocks": "the 5 text and 5 image per-mode blocks before the joint ones (the groups above)",
                     "modulation": "the per-mode shift / scale / gate projections of the timestep",
                     "text_in": "text projection (the encoder's 8 stacked layers into the model)",
                     "embed": "image / timestep embedders and the final layer"}
    default_targets = ARCH_DEFAULT_TARGETS["flux3_klein"]  # + the per-mode blocks (see config.py)
    text_prefixes = ("txt_mode_blocks.", "txt_in")
    supports_single_files = True  # black-forest-labs/flux-3-image-klein-comfy: diffusion model, Qwen3-VL-4B, Flux2 VAE
    default_sample_steps, default_sample_cfg = ARCH_FULL_SAMPLE["flux3_klein"]
    # latent_tag "": the Flux2 VAE, encoded and normalized as MOSS-Image and FIBO 2.0 do, so their latents are shared

    def __init__(self):
        from .flux3 import loading

        self._loading = loading

    def resolve_for_config(self, cfg):
        return self._loading.resolve_for_config(cfg)

    def _get_transformer(self, cfg, model_dir, device=None):
        return self._loading.get_transformer(cfg, model_dir, device)

    def get_vae(self, cfg, model_dir):
        return self._loading.get_vae(cfg, model_dir)

    def get_text_encoder(self, cfg, model_dir):
        return self._loading.get_text_encoder(cfg, model_dir)

    def load_any_transformer(self, path, device, quant="auto", models_dir="models"):
        return self._loading.load_any_transformer(path, device, quant, models_dir)

    def encode_prompt(self, text_encoder, tokenizer, prompt, max_length):
        return self._loading.encode_prompt(text_encoder, tokenizer, prompt, max_length)

    def pad_embeds(self, rows):
        return self._loading.pad_embeds(rows)

    def sample(self, model, pos_e, pos_m, neg_e, neg_m, **kw):
        from .flux3.sampler import sample

        return sample(model, pos_e, pos_m, neg_e, neg_m, **kw)

    def sample_sigmas(self, model, steps, height, width, shift):
        from .flux3.sampler import flux3_sigmas

        return flux3_sigmas(steps)

    def distilled_sample_model(self, path: str) -> bool:
        """The 16-step distilled Klein (flux-3-image-klein, flux3-image-klein-<quant>.safetensors): no "base"."""
        name = (path or "").replace("\\", "/").lower().rstrip("/").rsplit("/", 1)[-1]
        return "klein" in name and "base" not in name

    @staticmethod
    def lora_module_name(name: str) -> str:
        """diffusers' Flux3 module names (transformer.single_transformer_blocks.N.attn.to_q ...) -> ours, for LoRA
        files trained in diffusers' layout."""
        from .flux3.single_file import diffusers_module_to_bfl

        return diffusers_module_to_bfl(name)

    def lora_module_names(self, model, targets, blocks, include_text_embedder=False):
        from .lora import _is_linear_like

        targets = set(targets)
        if include_text_embedder:
            targets.add("text_in")
        block_set = None if blocks is None else {int(b) for b in blocks}
        in_block = [s for t in targets for s in self.GROUPS.get(t, ())]
        names = []
        for name, module in model.named_modules():
            if not _is_linear_like(module):
                continue
            if name.startswith("single_blocks."):
                if block_set is not None and int(name.split(".")[1]) not in block_set:
                    continue
                if _match_suffix(name, in_block):
                    names.append(name)
            elif name.startswith(("txt_mode_blocks.", "content_mode_blocks.")):
                if "mode_blocks" in targets and _match_suffix(name, in_block):
                    names.append(name)
            elif name.startswith(("early_stream_modulations.", "single_stream_modulations.")):
                if "modulation" in targets:
                    names.append(name)
            elif name == "txt_in":
                if "text_in" in targets:
                    names.append(name)
            elif "embed" in targets and name.split(".")[0] in self.EMBED:
                names.append(name)
        return names

    def param_group_of(self, name):
        if name.startswith(self.text_prefixes):
            return "text"
        last = name.rsplit(".", 1)[-1]
        if last in ("q_proj", "k_proj", "v_proj", "attn_out"):
            return "attn"
        if last in ("mlp_in", "mlp_out"):
            return "mlp"
        return "other"

    def compile_blocks(self, model):
        return [*model.mode_blocks, *model.single_blocks]

    def reference_sigmas(self, n, gen, tokens):
        # Black Forest Labs has not published Klein's training noise distribution. This is the usual recipe for a
        # model sampled with a constant shift: logit-normal sigmas shifted by the sampler's own 6.93.
        from .flux3.sampler import SHIFT

        s = torch.sigmoid(torch.randn(n, generator=gen))
        return (SHIFT * s / (1 + (SHIFT - 1) * s)).clamp(0.0, 1.0)


_ARCHS = {"moss_image": MossArch, "fibo2": FiboArch, "krea2": Krea2Arch, "qwen_image21": QwenImage21Arch,
          "flux3_klein": Flux3KleinArch}


class Flux2KleinArch(Arch):
    name = "flux2_klein"
    label = "FLUX.2 Klein 9B"
    modelspec = "Flux.2-klein-9b"
    # BFL's module names under diffusion_model. (the port keeps them), lora_A / lora_B with alpha folded in: what
    # ai-toolkit saves for Klein, what ComfyUI's generic diffusion_model. keys read, what diffusers converts
    lora_format = "folded"
    n_blocks = 32  # 8 double + 24 single, one list in `model.layers` (double_blocks.N = N, single_blocks.N = 8 + N)
    # q, k and v share one fused Linear, and a single block fuses its attention and MLP projections into linear1 and
    # linear2 (as in the checkpoint, ai-toolkit and Fizgig): any group that names a part trains the fused layer
    GROUPS = {"q": ("img_attn.qkv", "txt_attn.qkv", "linear1"), "k": ("img_attn.qkv", "txt_attn.qkv", "linear1"),
              "v": ("img_attn.qkv", "txt_attn.qkv", "linear1"), "o": ("img_attn.proj", "txt_attn.proj", "linear2"),
              "ffn_up_gate": ("img_mlp.0", "txt_mlp.0", "linear1"), "ffn_down": ("img_mlp.2", "txt_mlp.2", "linear2")}
    EMBED = ("img_in", "time_in", "final_layer")
    MODULATION = ("double_stream_modulation_img", "double_stream_modulation_txt", "single_stream_modulation")
    target_groups = {"q": "attention query (double blocks: the fused qkv; single blocks: the fused linear1)",
                     "k": "attention key (the same fused layers as q)", "v": "attention value (the same fused layers)",
                     "o": "attention out (double blocks: proj; single blocks: the fused linear2)",
                     "ffn_up_gate": "feed-forward in (double blocks: *_mlp.0; single blocks: the fused linear1)",
                     "ffn_down": "feed-forward out (double blocks: *_mlp.2; single blocks: the fused linear2)",
                     "modulation": "the shift / scale / gate projections of the timestep",
                     "text_in": "text projection (the encoder's 3 stacked layers into the model)",
                     "embed": "image / timestep embedders and the final layer"}
    default_targets = ARCH_DEFAULT_TARGETS["flux2_klein"]
    text_prefixes = ("txt_in",)
    supports_single_files = True  # BFL's fp8 / bf16 files; Comfy-Org's Qwen3-8B and Flux2 VAE
    default_sample_steps, default_sample_cfg = ARCH_FULL_SAMPLE["flux2_klein"]
    default_negative = ("blurry, low detail, noisy, washed out, oversaturated, distorted anatomy, extra limbs, "
                        "duplicate objects, text, watermark, logo, frame, cropped subject, flat lighting, muddy "
                        "colors")  # Fizgig's, for Base with CFG; the distilled model (CFG 1) ignores it
    # latent_tag "": the Flux2 VAE, encoded and normalized as MOSS-Image and FIBO 2.0 do, so their latents are shared

    def __init__(self):
        from .flux2 import loading

        self._loading = loading

    def resolve_for_config(self, cfg):
        return self._loading.resolve_for_config(cfg)

    def _get_transformer(self, cfg, model_dir, device=None):
        return self._loading.get_transformer(cfg, model_dir, device)

    def get_vae(self, cfg, model_dir):
        return self._loading.get_vae(cfg, model_dir)

    def get_text_encoder(self, cfg, model_dir):
        return self._loading.get_text_encoder(cfg, model_dir)

    def load_any_transformer(self, path, device, quant="auto", models_dir="models"):
        return self._loading.load_any_transformer(path, device, quant, models_dir)

    def encode_prompt(self, text_encoder, tokenizer, prompt, max_length):
        return self._loading.encode_prompt(text_encoder, tokenizer, prompt, max_length)

    def pad_embeds(self, rows):
        return self._loading.pad_embeds(rows)

    def sample(self, model, pos_e, pos_m, neg_e, neg_m, **kw):
        from .flux2.sampler import sample

        return sample(model, pos_e, pos_m, neg_e, neg_m, **kw)

    def sample_sigmas(self, model, steps, height, width, shift):
        from .flux2.sampler import model_sigmas

        return model_sigmas(model, steps, max(1, height // 16) * max(1, width // 16))

    def distilled_sample_model(self, path: str) -> bool:
        """The 4-step distilled Klein (FLUX.2-klein-9B, flux-2-klein-9b*.safetensors): no "base"."""
        from .flux2.single_file import is_distilled_name

        return is_distilled_name(path)

    @staticmethod
    def lora_module_name(name: str) -> str:
        """kohya's flattened names (double_blocks_0_img_attn_qkv, the lora_unet_ prefix already stripped) -> ours."""
        import re

        for pat, rep in ((r"^double_blocks_(\d+)_(img|txt)_attn_(qkv|proj)$", r"double_blocks.\1.\2_attn.\3"),
                         (r"^double_blocks_(\d+)_(img|txt)_mlp_(\d+)$", r"double_blocks.\1.\2_mlp.\3"),
                         (r"^single_blocks_(\d+)_(linear[12])$", r"single_blocks.\1.\2")):
            if re.match(pat, name):
                return re.sub(pat, rep, name)
        return name

    def lora_module_names(self, model, targets, blocks, include_text_embedder=False):
        from .lora import _is_linear_like

        targets = set(targets)
        if include_text_embedder:
            targets.add("text_in")
        block_set = None if blocks is None else {int(b) for b in blocks}
        in_block = sorted({s for t in targets for s in self.GROUPS.get(t, ())})
        n_double = len(model.double_blocks)
        names = []
        for name, module in model.named_modules():
            if not _is_linear_like(module):
                continue
            head = name.split(".")[0]
            if head in ("double_blocks", "single_blocks"):
                block = int(name.split(".")[1]) + (n_double if head == "single_blocks" else 0)
                if (block_set is None or block in block_set) and _match_suffix(name, in_block):
                    names.append(name)
            elif head in self.MODULATION:
                if "modulation" in targets:
                    names.append(name)
            elif name == "txt_in":
                if "text_in" in targets:
                    names.append(name)
            elif "embed" in targets and head in self.EMBED:
                names.append(name)
        return names

    def param_group_of(self, name):
        parts = name.split(".")
        if name.startswith(self.text_prefixes) or {"txt_attn", "txt_mlp"} & set(parts):
            return "text"
        if "img_mlp" in parts or parts[-1] == "linear2":
            return "mlp"  # linear2 ends both streams of a single block; most of its width is the MLP's
        if "img_attn" in parts or parts[-1] == "linear1":
            return "attn"
        return "other"

    def resolution_mu(self, tokens):
        # flux2_shift's mu (see reference_sigmas): linear in the latent token count, 0.5 at 256 tokens to 1.15 at 4096
        slope = (1.15 - 0.5) / (4096 - 256)
        return slope * tokens + 0.5 - slope * 256

    def reference_sigmas(self, n, gen, tokens):
        # flux2_shift, as Fizgig trains Klein: logit-normal sigmas, shifted by exp(mu), mu linear in the latent token
        # count from 0.5 at 256 tokens to 1.15 at 4096
        slope = (1.15 - 0.5) / (4096 - 256)
        shift = math.exp(slope * tokens + 0.5 - slope * 256)
        s = torch.sigmoid(torch.randn(n, generator=gen))
        return (shift * s / (1 + (shift - 1) * s)).clamp(0.0, 1.0)


_ARCHS["flux2_klein"] = Flux2KleinArch


class Flux2Klein4bArch(Flux2KleinArch):
    """FLUX.2 Klein 4B: the 9B's port, LoRA format and sampler with a 3072-wide DiT (5 double + 20 single blocks) and
    the Qwen3-4B text encoder (the same layers 9, 18, 27: 3 x 2560 = 7680 features). Only the size-dependent loading
    differs (flux2.loading.sized); the Flux2 VAE and its latents are shared with the 9B."""

    name = "flux2_klein4b"
    label = "FLUX.2 Klein 4B"
    modelspec = "Flux.2-klein-4b"
    n_blocks = 25  # 5 double + 20 single, double_blocks.N = N, single_blocks.N = 5 + N
    default_targets = ARCH_DEFAULT_TARGETS["flux2_klein4b"]
    supports_single_files = True  # BFL's bf16 files; Comfy-Org's Qwen3-4B and Flux2 VAE
    default_sample_steps, default_sample_cfg = ARCH_FULL_SAMPLE["flux2_klein4b"]
    default_negative = ""  # the 9B's is Fizgig's, which has no 4B

    def __init__(self):
        from .flux2 import loading

        self._loading = loading.sized("4b")

    def distilled_sample_model(self, path: str) -> bool:
        """The 4-step distilled Klein 4B (FLUX.2-klein-4B, flux-2-klein-4b*.safetensors): no "base"."""
        from .flux2.single_file import is_distilled_name

        return is_distilled_name(path)


_ARCHS["flux2_klein4b"] = Flux2Klein4bArch


class Ideogram4Arch(Arch):
    name = "ideogram4"
    label = "Ideogram 4"
    modelspec = "ideogram-4"
    # diffusion_model.<module>.lora_down/up + alpha in the checkpoint's own names (fused attention.qkv): ComfyUI has no
    # Ideogram 4 LoRA key mapping, so it reads only its own module names (the generic diffusion_model. keys), and
    # diffusers' Ideogram 4 loader converts this layout itself (qkv split into to_q / to_k / to_v); ai-toolkit saves
    # the same. A PEFT file with diffusers' names would not load in ComfyUI.
    lora_format = "comfy"
    n_blocks = 34
    # q, k and v share one fused Linear (as in the checkpoint, ComfyUI and ai-toolkit): any of them trains all three
    GROUPS = {
        "q": ("attention.qkv",), "k": ("attention.qkv",), "v": ("attention.qkv",), "o": ("attention.o",),
        "ffn_up_gate": ("feed_forward.w1", "feed_forward.w3"), "ffn_down": ("feed_forward.w2",),
        "adaln": ("adaln_modulation",),
    }
    EMBED = ("input_proj", "t_embedding", "adaln_proj", "final_layer")
    target_groups = {"q": "attention query (q, k and v are one fused layer: any of the three trains it)",
                     "k": "attention key (the fused qkv layer)", "v": "attention value (the fused qkv layer)",
                     "o": "attention out", "ffn_up_gate": "feed-forward w1/w3", "ffn_down": "feed-forward w2",
                     "adaln": "per-block modulation Linear (ai-toolkit's Ideogram 4 LoRAs train it too)",
                     "text_in": "text projection (the 13 Qwen3-VL layers into the model)",
                     "embed": "image / timestep projections and the final layer"}
    default_targets = ARCH_DEFAULT_TARGETS["ideogram4"]
    text_prefixes = ("llm_cond_proj",)
    supports_single_files = True  # Comfy-Org's Ideogram 4 diffusion models, Qwen3-VL-8B text encoder and Flux2 VAE
    default_sample_steps, default_sample_cfg = ARCH_FULL_SAMPLE["ideogram4"]
    latent_tag = "_ideo4"  # the Flux2 VAE, but Ideogram's own normalization and channel order (ideogram4/loading.py)

    def __init__(self):
        from .ideogram4 import loading, prompts

        self._loading, self._prompts = loading, prompts
        self.empty_prompt = prompts.EMPTY_CAPTION  # caption dropout: the smallest valid caption, empty
        self.default_negative = ""  # no text tokens: the pipeline's image-only unconditional branch

    @staticmethod
    def lora_module_name(name: str) -> str:
        """diffusers' Ideogram 4 names (to_q / to_k / to_v / to_out.0) and ai-toolkit's conditional_transformer.
        prefix -> the port's, for LoRA files made elsewhere."""
        from .ideogram4.single_file import lora_module_name

        return lora_module_name(name)

    @staticmethod
    def extra_lora_converter(state: dict) -> dict:
        """A diffusers-layout LoRA's q / k / v parts placed in their thirds of the fused qkv rows."""
        from .ideogram4.single_file import lora_to_fused_rows

        return lora_to_fused_rows(state)

    def resolve_for_config(self, cfg):
        return self._loading.resolve_for_config(cfg)

    def _get_transformer(self, cfg, model_dir, device=None):
        return self._loading.get_transformer(cfg, model_dir, device)

    def get_vae(self, cfg, model_dir):
        return self._loading.get_vae(cfg, model_dir)

    def get_text_encoder(self, cfg, model_dir):
        return self._loading.get_text_encoder(cfg, model_dir)

    def load_any_transformer(self, path, device, quant="auto", models_dir="models"):
        return self._loading.load_any_transformer(path, device, quant, models_dir)

    def encode_prompt(self, text_encoder, tokenizer, prompt, max_length):
        return self._loading.encode_prompt(text_encoder, tokenizer, prompt, max_length)

    def pad_embeds(self, rows):
        return self._loading.pad_embeds(rows)

    def encode_images(self, vae, images):
        return self._loading.encode_images(vae, images)

    def decode_latents(self, vae, latents):
        return self._loading.decode_latents(vae, latents)

    def decode_latents_grad(self, vae, latents):
        return self._loading.decode_latents_grad(vae, latents)

    def grad_vae(self, vae):
        return self._loading.grad_vae(vae)

    def sample(self, model, pos_e, pos_m, neg_e, neg_m, **kw):
        from .ideogram4.sampler import sample

        return sample(model, pos_e, pos_m, neg_e, neg_m, **kw)

    def sample_sigmas(self, model, steps, height, width, shift):
        from .ideogram4.sampler import sample_sigmas

        return sample_sigmas(model, steps, height, width)

    def clean_prompt(self, prompt):
        return self._prompts.clean_prompt(prompt)

    def add_trigger(self, caption, trigger):
        return self._prompts.add_trigger(caption, trigger)

    def caption_file(self, image, cfg):
        j = image.with_suffix(".json")  # a structured JSON caption wins over the plain caption file
        return j if j.is_file() else image.with_suffix(cfg.caption_ext)

    def lora_module_names(self, model, targets, blocks, include_text_embedder=False):
        from .lora import _is_linear_like

        targets = set(targets)
        if include_text_embedder:
            targets.add("text_in")
        block_set = None if blocks is None else {int(b) for b in blocks}
        in_block = sorted({s for t in targets for s in self.GROUPS.get(t, ())})
        names = []
        for name, module in model.named_modules():
            if not _is_linear_like(module):
                continue
            if name.startswith("layers."):
                if block_set is not None and int(name.split(".")[1]) not in block_set:
                    continue
                if _match_suffix(name, in_block):
                    names.append(name)
            elif name == "llm_cond_proj":
                if "text_in" in targets:
                    names.append(name)
            elif "embed" in targets and name.split(".")[0] in self.EMBED:
                names.append(name)
        return names

    def check_lora_file(self, path, model=None, cfg=None):
        """Ideogram 4 and 4.6 LoRAs use the same module names, so one of the other family attaches without an error and
        gives a wrong picture: a LoRA whose modelspec says the other family is warned about (not refused: the metadata
        can be missing or wrong, and the family of the weights is what counts)."""
        from safetensors import safe_open

        try:
            with safe_open(str(path), "pt") as f:
                spec = (f.metadata() or {}).get("modelspec.architecture", "")
        except Exception:  # noqa: BLE001 - not a readable safetensors file: the loader says so
            return
        theirs = str(spec or "").split("/")[0].strip().lower()
        ours = {"ideogram-4": "Ideogram 4", "ideogram-4.6": "Ideogram 4.6"}
        if theirs in ours and theirs != self.modelspec:
            log.warning("%s was made for %s (modelspec.architecture %r) but this run is %s: the two share their layer "
                        "names, so it loads without an error and is likely to give wrong pictures", Path(str(path)).name,
                        ours[theirs], spec, self.label)

    def compile_blocks(self, model):
        return list(model.layers)

    def resolution_mu(self, tokens):
        # the pipeline's resolution-aware logit mean (reference mu 0.5): 0.5 + 0.5 ln(pixels / 512^2), 16 px cells
        from .ideogram4.sampler import resolution_mean

        return resolution_mean(0.5, 16 * int(tokens), 16)

    def reference_sigmas(self, n, gen, tokens):
        # Ideogram has not published its training noise distribution. Its documented time distribution is the
        # logit-normal of the pipeline with the resolution-aware mean (docs/pipeline.md; the reference pipeline's
        # defaults mu 0.5, std 1): sigma = expit(0.5 + 0.5 ln(pixels / 512^2) + N(0, 1)), clamped to the schedule's
        # logSNR range. tokens are 16 x 16 px cells.
        from .ideogram4.sampler import LOGSNR_MAX, LOGSNR_MIN, resolution_mean

        mean = resolution_mean(0.5, 16 * int(tokens), 16)
        s = torch.sigmoid(torch.randn(n, generator=gen) + mean)
        t_min, t_max = 1.0 / (1.0 + math.exp(0.5 * LOGSNR_MAX)), 1.0 / (1.0 + math.exp(0.5 * LOGSNR_MIN))
        return s.clamp(1.0 - t_max, 1.0 - t_min)


_ARCHS["ideogram4"] = Ideogram4Arch


class Ideogram46Arch(Ideogram4Arch):
    """Ideogram 4.6 dev (ideogram-ai/Ideogram-4.6-dev; weights under the Ideogram 4.6 Non-Commercial licence, Ideogram's
    reference code Apache-2.0): the Ideogram 4 backbone plus a reference-picture path,
    sampled CFG-free in 12 steps (ideogram4/sampler46.py), trained with diffusers' official logit-normal noise levels
    and plain captions as written. Text-to-image only here: the reference path exists in the model (ideogram4/model.py)
    but nothing trains with it yet. Same layer names, text encoder, latents and LoRA layout as Ideogram 4."""

    name = "ideogram46"
    label = "Ideogram 4.6"
    modelspec = "ideogram-4.6"
    # the base class's trainable groups; "embed" also takes the reference-picture projection
    EMBED = ("input_proj", "t_embedding", "adaln_proj", "final_layer", "ref_latent_proj")
    default_targets = ARCH_DEFAULT_TARGETS["ideogram46"]
    default_sample_steps, default_sample_cfg = ARCH_FULL_SAMPLE["ideogram46"]
    # latent_tag stays "_ideo4": ideogram4/latent_norm's table equals the trainer's (tests/test_ideogram46.py proves all
    # 128 values), so a latent cache of one is the other's. The text cache is tagged by the arch name (separate).

    def __init__(self):
        from .ideogram4 import loading, prompts

        self._loading, self._prompts = loading.for_family("ideogram46"), prompts
        # caption dropout and the negative are the empty prompt put through the chat template, like any prompt (the
        # pipeline has no text-free branch: it has tokens, unlike Ideogram 4's zero-token sequence)
        self.empty_prompt = ""
        self.default_negative = ""

    def sample(self, model, pos_e, pos_m, neg_e, neg_m, **kw):
        from .ideogram4.sampler46 import sample

        return sample(model, pos_e, pos_m, neg_e, neg_m, **kw)

    def sample_sigmas(self, model, steps, height, width, shift):
        from .ideogram4.sampler46 import sample_sigmas

        return sample_sigmas(model, steps, height, width)

    def clean_prompt(self, prompt):
        return self._prompts.clean_prompt46(prompt)

    def add_trigger(self, caption, trigger):
        return self._prompts.add_trigger46(caption, trigger)

    def resolution_mu(self, tokens):
        # diffusers' official trainer: logit mean 1.0 + 0.5 ln(pixels / 512^2) (tokens are 16 x 16 px cells)
        from .ideogram4.sampler46 import train_mean

        return train_mean(16, 16 * int(tokens))

    def reference_sigmas(self, n, gen, tokens):
        # sigma = sigmoid(N(mean, 1)), mean as resolution_mu; clamped to the schedule's logSNR range as Ideogram 4's
        from .ideogram4.sampler import LOGSNR_MAX, LOGSNR_MIN
        from .ideogram4.sampler46 import TRAIN_STD, train_mean

        s = torch.sigmoid(torch.randn(n, generator=gen) * TRAIN_STD + train_mean(16, 16 * int(tokens)))
        t_min, t_max = 1.0 / (1.0 + math.exp(0.5 * LOGSNR_MAX)), 1.0 / (1.0 + math.exp(0.5 * LOGSNR_MIN))
        return s.clamp(1.0 - t_max, 1.0 - t_min)


_ARCHS["ideogram46"] = Ideogram46Arch


class MiniMaxH3Arch(Arch):
    """MiniMax H3, the 33B video + audio model, trained on stills as one-frame videos, on video clips with or without
    their own sound, and on plain sound recordings (rulztrainer.h3): a 16x VAE with 24 channels read unpatched
    [B, 24, H/16, W/16] on a 32 px grid (the model patchifies 2x2), its own latents. The audio stream is shared by
    every LoRA layer (no audio_module): sound trains the same layers as the picture."""
    name = "minimax_h3"
    label = "MiniMax H3"
    modelspec = "minimax-h3"
    # diffusion_model.<module>.lora_A/B without alpha (alpha = rank): what ai-toolkit and diffusion-pipe write for H3
    # and musubi-tuner, ComfyUI's loader and diffusers' MiniMaxH3LoraLoaderMixin read
    lora_format = "comfy_ab"
    n_blocks = 50
    # H3 fuses q / k / v into one attn.qkv_proj: q, k or v selects it whole (one LoRA on the fused layer, the layout
    # every published H3 LoRA and training adapter uses); fc1 holds gate and value
    GROUPS = {"q": ("attn.qkv_proj",), "k": ("attn.qkv_proj",), "v": ("attn.qkv_proj",), "o": ("attn.out_proj",),
              "ffn_up_gate": ("mlp.fc1",), "ffn_down": ("mlp.fc2",)}
    target_groups = {"q": "attention q/k/v (fused in one qkv_proj: any of q, k, v trains it whole)",
                     "k": "attention q/k/v (fused: see q)", "v": "attention q/k/v (fused: see q)",
                     "o": "attention out", "ffn_up_gate": "feed-forward fc1 (gate and value)",
                     "ffn_down": "feed-forward fc2",
                     "token_refiner": "the 2 token-refiner blocks over the text (musubi-tuner leaves them out)"}
    default_targets = ARCH_DEFAULT_TARGETS["minimax_h3"]
    text_prefixes = ("token_refiner.",)
    supports_single_files = True  # Comfy-Org's diffusion models, Qwen3-VL-32B text encoders and VAEs
    default_sample_steps, default_sample_cfg = ARCH_FULL_SAMPLE["minimax_h3"]
    latent_tag = "_h3vae"
    size_multiple = 32
    supports_video = True  # clips of 17n + 5 frames at 24 fps (5n + 2 latent frames), with their sound (or a silent stream)
    trains_audio = True  # a clip's own sound trains (audio_loss_weight), and sample clips are saved with sound
    trains_recordings = True  # plain sound recordings train a voice (h3/audio.py)
    audio_in_latent_file = False  # a clip's audio latents are a side file beside its (unchanged) latent file
    audio_read_rate = 32000  # the audio VAE's rate
    audio_rate = 32000  # decode_audio's waveform
    video_latent_channels = 24
    # sample clips can start / end on a picture (sample_start_images / sample_end_images: h3/keyframes.py)
    keyframe_samples = True
    # Ref2VA sample clips on reference pictures (sample_reference_images: h3/reference.py)
    reference_samples = True

    def __init__(self):
        from .h3 import loading

        self._loading = loading

    def snap_frames(self, frames):
        from .h3.sampler import snap_frames

        return snap_frames(frames)

    def latent_frames(self, frames):
        from .h3.model import video_latent_frames

        return video_latent_frames(frames)

    def encode_video(self, vae, frames):
        return self._loading.encode_video(vae, frames)

    def decode_video(self, vae, latents):
        return self._loading.decode_video(vae, latents)

    # ---- sound (h3/audio.py)
    def audio_sigma(self, sigma):
        """The audio stream runs on shift 3 beside the video's 12: the same base time, another sigma (the model's own
        audio time embedding reads it, so the noised audio rows must sit at exactly that level)."""
        from .h3.model import SHIFT_AUDIO, SHIFT_VIDEO, time_shift_sigma

        return time_shift_sigma(sigma, SHIFT_VIDEO, SHIFT_AUDIO)

    def audio_latents(self, frames, duration=None):
        """Audio latent frames per channel of a clip of `frames` pixel frames (the duration is not needed)."""
        from .h3.audio import audio_latents

        return audio_latents(frames)

    def flip_audio(self, rows):
        from .h3.audio import swap_channels

        return swap_channels(rows)

    def encode_audio(self, vae, wave, frames=None):
        """A waveform [2, n] at 32 kHz -> its normalized audio rows [2 * frames, 32] (frames: the audio latent frames per
        channel; the wave is cut or zero-padded to frames * 800 samples), channel-major."""
        from .h3.audio import encode_wave

        return encode_wave(vae, wave, frames)

    def decode_audio(self, vae, latents):
        """Audio rows [2 * A, 32] -> the waveform [2, A * 800] at 32 kHz."""
        from .h3.audio import decode_rows

        return decode_rows(vae, latents)

    def fit_audio(self, wave, clip_frames):
        """A decoded waveform cut or padded to exactly the clip's length (round(frames / 24 * 32000) samples)."""
        from .h3.audio import fit_to_clip

        return fit_to_clip(wave, clip_frames)

    def model_kwargs(self, ref_latents, audio=None):
        """The model call's extra arguments: a batch's noised audio rows [B, 2 * A, 32] (at audio_sigma), whose noise-ward
        velocities the model then returns beside the video's."""
        if ref_latents is not None:
            raise ValueError("reference latents are only supported for FIBO 2.0")
        return {} if audio is None else {"audio_states": audio, "return_audio": True}

    def resolve_for_config(self, cfg):
        return self._loading.resolve_for_config(cfg)

    def _get_transformer(self, cfg, model_dir, device=None):
        return self._loading.get_transformer(cfg, model_dir, device)

    def get_vae(self, cfg, model_dir):
        return self._loading.get_vae(cfg, model_dir)

    def get_text_encoder(self, cfg, model_dir):
        return self._loading.get_text_encoder(cfg, model_dir)

    def load_any_transformer(self, path, device, quant="auto", models_dir="models"):
        return self._loading.load_any_transformer(path, device, quant, models_dir)

    def encode_prompt(self, text_encoder, tokenizer, prompt, max_length):
        return self._loading.encode_prompt(text_encoder, tokenizer, prompt, max_length)

    def pad_embeds(self, rows):
        return self._loading.pad_embeds(rows)

    def encode_images(self, vae, images):
        return self._loading.encode_images(vae, images)

    def decode_latents(self, vae, latents):
        return self._loading.decode_latents(vae, latents)

    def decode_latents_grad(self, vae, latents):
        return self._loading.decode_latents_grad(vae, latents)

    def grad_vae(self, vae):
        return self._loading.grad_vae(vae)

    def sample(self, model, pos_e, pos_m, neg_e, neg_m, **kw):
        keyframes = kw.pop("keyframes", None)
        refs, pos_tags = kw.pop("refs", None), kw.pop("pos_tags", None)
        if keyframes or refs:  # a clip on its first / last frame or on reference pictures: its own inference path
            from .h3.keyframes import sample_keyframes

            return sample_keyframes(model, pos_e, pos_m, neg_e, neg_m, keyframes=keyframes or [], refs=refs or (),
                                    pos_tags=pos_tags if refs else None, **kw)
        from .h3.sampler import sample

        return sample(model, pos_e, pos_m, neg_e, neg_m, **kw)

    def encode_keyframe(self, vae, path, width, height):
        """A sample clip's first / last frame picture as the normalized latent its keyframe rows take."""
        from .h3.keyframes import encode_keyframe

        return encode_keyframe(self, vae, path, width, height)

    def encode_reference(self, vae, pixels):
        """A Ref2VA sample clip's reference picture ([H, W, 3] uint8, already at h3/reference.reference_size for the
        clip) as the normalized latent its condition rows take."""
        from .h3.reference import encode_reference_latent

        return encode_reference_latent(self, vae, pixels)

    def sample_sigmas(self, model, steps, height, width, shift):
        from .h3.sampler import h3_sigmas

        if getattr(model, "preview_recipe", "") == "fizgig":  # ComfyUI's "simple" schedule, as the samplers take
            from .sampler import simple_sigmas

            return simple_sigmas(steps, getattr(model, "shift_video", 12.0))
        return h3_sigmas(steps, getattr(model, "shift_video", 12.0))

    @staticmethod
    def lora_module_name(name: str) -> str:
        """musubi-tuner's flattened names (lora_unet_blocks_0_attn_qkv_proj, the prefix already stripped) -> ours."""
        import re

        for pat, rep in ((r"^blocks_(\d+)_attn_(qkv|out)_proj$", r"blocks.\1.attn.\2_proj"),
                         (r"^blocks_(\d+)_mlp_fc([12])$", r"blocks.\1.mlp.fc\2"),
                         (r"^blocks_(\d+)_adaln_proj_linear$", r"blocks.\1.adaln_proj.linear"),
                         (r"^token_refiner_blocks_(\d+)_attn_(qkv|out)_proj$", r"token_refiner.blocks.\1.attn.\2_proj"),
                         (r"^token_refiner_blocks_(\d+)_mlp_fc([12])$", r"token_refiner.blocks.\1.mlp.fc\2")):
            if re.match(pat, name):
                return re.sub(pat, rep, name)
        return name

    def lora_module_names(self, model, targets, blocks, include_text_embedder=False):
        from .lora import _is_linear_like

        targets = set(targets)
        if include_text_embedder:
            targets.add("token_refiner")
        block_set = None if blocks is None else {int(b) for b in blocks}
        in_block = sorted({s for t in targets for s in self.GROUPS.get(t, ())})
        refiner = ("attn.qkv_proj", "attn.out_proj", "mlp.fc1", "mlp.fc2")
        names = []
        for name, module in model.named_modules():
            if not _is_linear_like(module):
                continue
            if name.startswith("blocks."):
                if block_set is not None and int(name.split(".")[1]) not in block_set:
                    continue
                if _match_suffix(name, in_block):
                    names.append(name)
            elif name.startswith("token_refiner.blocks."):
                if "token_refiner" in targets and _match_suffix(name, refiner):
                    names.append(name)
        return names

    def compile_blocks(self, model):
        return list(model.blocks)

    def reference_sigmas(self, n, gen, tokens):
        # H3 (musubi-tuner's trainer, ai-toolkit's, after the released schedulers): one uniform base time per item;
        # the video sigma is its shift-12 image (the audio sigma, shift 3, follows inside the model)
        from .h3.model import SHIFT_VIDEO, shift_sigma

        return shift_sigma(torch.rand(n, generator=gen), SHIFT_VIDEO).clamp(0.0, 1.0)


_ARCHS["minimax_h3"] = MiniMaxH3Arch


class PH3ImageArch(MiniMaxH3Arch):
    """P-H3-Image (PrunaAI): MiniMax H3 fine-tuned into an 8-step, guidance-free text-to-image model (rulztrainer.ph3).
    H3's transformer, LoRA names and one-frame layout; its own Qwen3-VL-4B text encoder + connector, single-frame VAE
    decoder and 8-sigma grid. Its latents are cached apart from H3's (the VAE file is its own)."""
    name = "p_h3_image"
    label = "P-H3-Image"
    modelspec = "p-h3-image"
    default_targets = ARCH_DEFAULT_TARGETS["p_h3_image"]
    default_sample_steps, default_sample_cfg = ARCH_FULL_SAMPLE["p_h3_image"]
    latent_tag = "_ph3vae"
    supports_video = False  # an image model: H3's clip methods stay unused (the trainer reads supports_video)
    trains_audio = False  # (H3's sound arrives with its clips and recordings: P-H3 trains stills only)
    trains_recordings = False
    keyframe_samples = False
    reference_samples = False

    def __init__(self):
        from .ph3 import loading

        self._loading = loading

    def sample(self, model, pos_e, pos_m, neg_e, neg_m, **kw):
        from .ph3.sampler import sample

        return sample(model, pos_e, pos_m, neg_e, neg_m, **kw)

    def sample_sigmas(self, model, steps, height, width, shift):
        from .ph3.sampler import ph3_sigmas

        return ph3_sigmas(steps)

    def distilled_sample_model(self, path: str) -> bool:
        return True  # the released model is the 8-step distilled one: no turbo LoRA on top

    def thin_text_len(self, embeds, mask) -> int:
        # P-H3 keeps H3's audio stream: the one-frame layout's 4 silent-audio rows sit between the text and the image
        from .h3.model import AUDIO_CHANNELS, ONE_FRAME_AUDIO_LATENTS

        return int(embeds.shape[1]) + ONE_FRAME_AUDIO_LATENTS * AUDIO_CHANNELS


_ARCHS["p_h3_image"] = PH3ImageArch


def clean_end_weights(grid: torch.Tensor, logit_shift: float, clean_sigma: float = 0.5) -> torch.Tensor:
    """Draw weights for fixed noise levels moved by a logit shift: the levels below clean_sigma share
    sigmoid(logit(their count / all) - shift) evenly, the rest share the remainder evenly. Shift 0: every level alike;
    a larger shift: fewer clean steps, as it gives a curve. All levels at one end: every level alike."""
    clean = grid < clean_sigma
    k, m = int(clean.sum()), grid.numel()
    if k in (0, m):
        return torch.ones(m)
    p = 1.0 / (1.0 + math.exp(-(math.log(k / (m - k)) - float(logit_shift))))
    return torch.where(clean, torch.full((m,), p / k), torch.full((m,), (1.0 - p) / (m - k)))


class MiniMaxH3ImageArch(MiniMaxH3Arch):
    """MiniMax-H3-Image (MiniMaxAI): H3's transformer without the audio stream, distilled to 6 sampling steps with one
    output head per step and no guidance (rulztrainer.h3image). H3's LoRA names, text encoder and latent layout; its
    own image VAE (H3's encoder, a 2D ViT decoder), cached apart from H3's (the VAE file is its own)."""
    name = "minimax_h3_image"
    label = "MiniMax-H3-Image"
    modelspec = "minimax-h3-image"
    default_targets = ARCH_DEFAULT_TARGETS["minimax_h3_image"]
    default_sample_steps, default_sample_cfg = ARCH_FULL_SAMPLE["minimax_h3_image"]
    distilled_sample_steps = 6  # the checkpoint's own 6 sigmas, one output head each (h3image/sampler.py)
    latent_tag = "_h3ivae"
    supports_video = False  # no audio stream, no temporal decoder: stills only, unlike MiniMax H3
    trains_audio = False
    trains_recordings = False
    keyframe_samples = False
    reference_samples = False

    def __init__(self):
        from .h3image import loading

        self._loading = loading

    def sample(self, model, pos_e, pos_m, neg_e, neg_m, **kw):
        from .h3image.sampler import sample

        return sample(model, pos_e, pos_m, neg_e, neg_m, **kw)

    def sample_sigmas(self, model, steps, height, width, shift):
        from .h3image.sampler import h3image_sigmas

        return h3image_sigmas(steps, getattr(model, "pdd_sigmas", None))

    def distilled_sample_model(self, path: str) -> bool:
        return True  # the released model is the 6-step distilled one: no turbo LoRA on top

    reference_sigmas_exact = True

    def reference_exact_note(self, cfg):
        """The undistill adapter (config.MINIMAX_H3_IMAGE_UNDISTILL_ADAPTER) turns the advice round: it was made so the
        heads take the noise levels between the sampling steps too."""
        if not is_undistill_adapter(cfg.training_adapter):
            return super().reference_exact_note(cfg)
        if cfg.timestep_sampling != "reference":
            return [("info", f"{self.label} with the undistill adapter trains at any noise level, each through the "
                             "output head whose interval holds it (diffusion-pipe's recipe: timestep_sampling: "
                             "logit_normal, mean 0, std 1, timestep_shift 1, 1 MP or more)")]
        return [("warning", "the undistill training adapter is made for training at every noise level, but "
                            f"timestep_sampling: reference trains only the 6 levels {self.label} samples at; "
                            "diffusion-pipe trains with timestep_sampling: logit_normal (mean 0, std 1) and "
                            "timestep_shift 1"),
                *super().reference_exact_note(cfg)]

    def reference_sigmas(self, n, gen, tokens, logit_shift: float = 0.0):
        # ai-toolkit's rule for the model (its scheduler's fixed_train_sigmas, commit 5b1670a), which its training
        # adapter is made with: only the 6 sigmas the model samples at, picked evenly, each through its own output
        # head. A head was distilled at its one sigma, so no step lands between them. Exact values: rounded to the
        # 1000-step grid, 0.968, 0.888 and 0.533 would fall above their grid points, into the head before.
        # logit_shift (only with clean_share, trainer.sample_sigmas): moves steps between the clean end and the rest
        # the way it moves a curve, with the levels kept. The levels below sigma 0.5 (the last, 0.232) take a share
        # sigmoid(logit(their even share) - shift) of the steps, split evenly, the others the rest evenly: 0 is the
        # even draw, and clean_share's bisection finds the shift for a share (Fizgig's MiniMax-H3-Image presets: 40%)
        from .h3image.loading import PDD_SIGMAS

        grid = torch.tensor(PDD_SIGMAS[:-1], dtype=torch.float32)
        if not logit_shift:
            return grid[torch.randint(0, grid.numel(), (n,), generator=gen)]
        return grid[torch.multinomial(clean_end_weights(grid, logit_shift), n, replacement=True, generator=gen)]


_ARCHS["minimax_h3_image"] = MiniMaxH3ImageArch


class Pan2Arch(Arch):
    """PAN 2 (IFM), the 29B video model, trained on stills as one-frame videos (rulztrainer.pan2), which is how IFM's
    own trainer feeds images: the Wan 2.2 VAE's 16x latents with 48 channels read unpatched [B, 48, H/16, W/16] on a
    32 px grid (the model patchifies 2x2), its own latents; Qwen3.5-9B's hidden state two layers before the last."""
    name = "pan2"
    label = "PAN 2"
    modelspec = "pan2"
    # diffusion_model.<module>.lora_down/up + alpha under the checkpoint's own (diffusers) module names: what the
    # ComfyUI build with PAN 2 support maps for every weight of the model
    lora_format = "comfy"
    n_blocks = 44
    # the video stream's and the text stream's projections of each joint block go together (to_q with add_q_proj, ...)
    GROUPS = {"q": ("attn.to_q", "attn.add_q_proj"), "k": ("attn.to_k", "attn.add_k_proj"),
              "v": ("attn.to_v", "attn.add_v_proj"), "o": ("attn.to_out.0", "attn.to_add_out"),
              "ffn_up_gate": ("ff.net.0.proj", "ff_context.net.0.proj"), "ffn_down": ("ff.net.2", "ff_context.net.2")}
    target_groups = {"q": "attention q (video and text projections)", "k": "attention k (video and text)",
                     "v": "attention v (video and text)", "o": "attention out (video and text)",
                     "ffn_up_gate": "feed-forward in (video and text)", "ffn_down": "feed-forward out (video and text)",
                     "token_refiner": "the 4 text-refiner blocks over the caption"}
    default_targets = ARCH_DEFAULT_TARGETS["pan2"]
    text_prefixes = ("context_refiner.",)
    supports_single_files = True  # the files scripts/pan2/convert_pan2.py makes (nobody publishes them)
    empty_prompt = ""  # the reference's empty prompt template (cfg_drop_prob)
    default_sample_steps, default_sample_cfg = ARCH_FULL_SAMPLE["pan2"]
    latent_tag = "_wan22vae"
    size_multiple = 32
    supports_video = True

    def __init__(self):
        from .pan2 import loading

        self._loading = loading
        self.default_negative = loading.default_negative(0.0)  # the released structured negative, for a still

    def resolve_for_config(self, cfg):
        return self._loading.resolve_for_config(cfg)

    def _get_transformer(self, cfg, model_dir, device=None):
        return self._loading.get_transformer(cfg, model_dir, device)

    def get_vae(self, cfg, model_dir):
        return self._loading.get_vae(cfg, model_dir)

    def get_text_encoder(self, cfg, model_dir):
        return self._loading.get_text_encoder(cfg, model_dir)

    def load_any_transformer(self, path, device, quant="auto", models_dir="models"):
        return self._loading.load_any_transformer(path, device, quant, models_dir)

    def encode_prompt(self, text_encoder, tokenizer, prompt, max_length):
        return self._loading.encode_prompt(text_encoder, tokenizer, prompt, max_length)

    def pad_embeds(self, rows):
        return self._loading.pad_embeds(rows)

    def encode_images(self, vae, images):
        return self._loading.encode_images(vae, images)

    def decode_latents(self, vae, latents):
        return self._loading.decode_latents(vae, latents)

    def decode_latents_grad(self, vae, latents):
        return self._loading.decode_latents_grad(vae, latents)

    def grad_vae(self, vae):
        return self._loading.grad_vae(vae)

    def sample(self, model, pos_e, pos_m, neg_e, neg_m, **kw):
        from .pan2.sampler import sample

        return sample(model, pos_e, pos_m, neg_e, neg_m, **kw)

    def snap_frames(self, frames):
        from .pan2.sampler import snap_frames

        return snap_frames(frames)

    def latent_frames(self, frames):
        from .pan2.sampler import latent_frames

        return latent_frames(frames)

    def encode_video(self, vae, frames):
        return self._loading.encode_video(vae, frames)

    def render_prompt(self, prompt, frames=1):
        """A clip's prompt carries the clip's length in its time ranges, so a plain one is wrapped here, ahead of
        the text cache; a still's is wrapped when it is encoded (0 seconds), and JSON stays as it is."""
        if frames <= 1:
            return prompt
        return self._loading.structured(prompt, seconds=(frames - 1) / self.video_fps)

    def render_negative(self, frames=1):
        if frames <= 1:
            return self.default_negative
        return self._loading.default_negative((frames - 1) / self.video_fps)

    def decode_video(self, vae, latents):
        return self._loading.decode_video(vae, latents)

    def sample_sigmas(self, model, steps, height, width, shift):
        from .pan2.sampler import pan2_sigmas

        return pan2_sigmas(steps, getattr(model, "shift", 9.0))

    def add_trigger(self, caption, trigger):
        """A plain caption gets the trigger in front. A structured (JSON) caption stays valid JSON: the trigger goes
        in front of its first subject's display name; without a subject, in front of its first-frame description,
        else of its first event's description; with neither, it becomes the display name of a subject of its own
        (the skeleton's <|Subject1|>). A caption that names the trigger as a word already is left alone.

        Only a caption that does not parse as a JSON object gets the trigger in front: "trigger, {..." then reads as
        plain text and is wrapped (structured), since there is no field to put it in."""
        if not trigger or contains_word(caption or "", trigger):
            return caption
        text = (caption or "").strip()
        if text.startswith("{"):
            try:
                data = json.loads(text)
            except ValueError:
                data = None
            if isinstance(data, dict) and self._trigger_into(data, trigger):
                return json.dumps(data, ensure_ascii=False, separators=(",", ":"))
        return super().add_trigger(caption, trigger)

    def rewrite_caption(self, caption, change):
        """A structured caption's first-frame description, else its first event's; with neither, a first-frame
        description of its own."""
        try:
            data = json.loads(caption or "")
        except ValueError:
            data = None
        if not isinstance(data, dict):
            return change(caption)
        events = data.get("events")
        first = events[0] if isinstance(events, list) and events else None
        where, key = data, "init_frame_visual_description"
        if not isinstance(data.get(key), str) and isinstance(first, dict) \
                and isinstance(first.get("event_description"), str):
            where, key = first, "event_description"
        text = where.get(key)
        where[key] = change(text if isinstance(text, str) else "")
        return json.dumps(data, ensure_ascii=False, separators=(",", ":"))

    @staticmethod
    def _trigger_into(data: dict, trigger: str) -> bool:
        """Put the trigger into a structured caption (add_trigger's order); False when it has no place for it."""
        def front(text: str) -> str:
            return f"{trigger}, {text}" if text.strip() else trigger

        subjects = data.get("subjects_lifecycle")
        if isinstance(subjects, list) and subjects and isinstance(subjects[0], dict):
            name = subjects[0].get("display_name")
            subjects[0]["display_name"] = f"{trigger} {name if isinstance(name, str) else ''}".strip()
            return True
        if isinstance(data.get("init_frame_visual_description"), str):
            data["init_frame_visual_description"] = front(data["init_frame_visual_description"])
            return True
        events = data.get("events")
        first = events[0] if isinstance(events, list) and events else None
        if isinstance(first, dict) and isinstance(first.get("event_description"), str):
            first["event_description"] = front(first["event_description"])
            return True
        if subjects is None or subjects == []:
            data["subjects_lifecycle"] = [{"subject_id": "<|Subject1|>", "display_name": trigger,
                                           "subject_attribute": ""}]
            return True
        return False

    def lora_module_names(self, model, targets, blocks, include_text_embedder=False):
        from .lora import _is_linear_like

        targets = set(targets)
        if include_text_embedder:
            targets.add("token_refiner")
        block_set = None if blocks is None else {int(b) for b in blocks}
        in_block = sorted({s for t in targets for s in self.GROUPS.get(t, ())})
        refiner = ("attn.to_q", "attn.to_k", "attn.to_v", "attn.to_out.0", "ff.net.0.proj", "ff.net.2")
        # the last block's text stream is never read again: its text queries, its attention's text output and its
        # text feed-forward only write to the text tokens, which reach no output, so a LoRA there would get no
        # gradient (its text keys and values still feed the video tokens)
        last = f"transformer_blocks.{len(model.transformer_blocks) - 1}."
        dead = tuple(last + m for m in ("attn.add_q_proj", "attn.to_add_out", "ff_context.net.0.proj",
                                        "ff_context.net.2"))
        names = []
        for name, module in model.named_modules():
            if not _is_linear_like(module):
                continue
            if name.startswith("transformer_blocks."):
                if block_set is not None and int(name.split(".")[1]) not in block_set:
                    continue
                if _match_suffix(name, in_block) and name not in dead:
                    names.append(name)
            elif name.startswith("context_refiner."):
                if "token_refiner" in targets and _match_suffix(name, refiner):
                    names.append(name)
        return names

    def compile_blocks(self, model):
        return list(model.transformer_blocks)

    def reference_sigmas(self, n, gen, tokens):
        # IFM's fine-tuning recipe (config/sft_29B_720p.yaml): a uniform draw, kept 1e-5 inside (0, 1), through the
        # fixed shift 9 (pretraining drew a logit-normal instead, under the same shift)
        from .pan2.model import SHIFT, shift_sigma

        u = torch.rand(n, generator=gen) * (1.0 - 2e-5) + 1e-5
        return shift_sigma(u, SHIFT)


_ARCHS["pan2"] = Pan2Arch


class Wan22Arch(Pan2Arch):
    """Wan 2.2 TI2V-5B, using the same normalized VAE latents as PAN 2.

    LoRA targets: the six default groups are every Linear inside the 30 blocks (self- and cross-attention q, k, v, o
    and the feed-forward's two layers: 10 per block, 300 in all), which is what ai-toolkit adapts for Wan
    (transformer_only, get_transformer_block_names() == ["blocks"], every Linear under them). The patch, time and
    text embedders and the head stay frozen, as there; train_text_embedder adds the text projection (text_embedding.0
    and .2), which ai-toolkit leaves out."""
    name = modelspec = "wan22_5b"
    label = "Wan 2.2 TI2V-5B"
    n_blocks = 30
    GROUPS = {"q": ("self_attn.q", "cross_attn.q"), "k": ("self_attn.k", "cross_attn.k"),
              "v": ("self_attn.v", "cross_attn.v"), "o": ("self_attn.o", "cross_attn.o"),
              "ffn_up_gate": ("ffn.0",), "ffn_down": ("ffn.2",)}
    TEXT_EMBEDDER = ("text_embedding.0", "text_embedding.2")
    target_groups = {"q": "attention q (self- and cross-attention)", "k": "attention k (self and cross)",
                     "v": "attention v (self and cross)", "o": "attention out (self and cross)",
                     "ffn_up_gate": "feed-forward in", "ffn_down": "feed-forward out"}
    default_targets = ARCH_DEFAULT_TARGETS["wan22_5b"]
    default_sample_steps, default_sample_cfg = ARCH_FULL_SAMPLE["wan22_5b"]
    text_prefixes = ("text_embedding.",)
    default_negative = ""

    def __init__(self):
        from .wan22 import loading
        self._loading = loading

    def encode_prompt(self, text_encoder, tokenizer, prompt, max_length):
        return self._loading.encode_prompt(text_encoder, tokenizer, prompt, 512)

    def encode_prompts(self, text_encoder, tokenizer, prompts, max_length, images=None):
        if images is not None and any(image is not None for image in images):
            raise ValueError("edit training is only supported for FIBO 2.0")
        return self._loading.encode_prompts(text_encoder, tokenizer, prompts, 512)

    def prompt_tokens(self, tokenizer, prompt, max_length=None):
        return self._loading.prompt_tokens(tokenizer, prompt, 512)

    def sample(self, model, pos_e, pos_m, neg_e, neg_m, **kw):
        from .wan22.sampler import sample
        return sample(model, pos_e, pos_m, neg_e, neg_m, **kw)

    def sample_sigmas(self, model, steps, height, width, shift):
        from .wan22.sampler import sample_sigmas
        return sample_sigmas(steps)

    def snap_frames(self, frames):
        from .wan22.sampler import snap_frames
        return snap_frames(frames)

    def latent_frames(self, frames):
        from .wan22.sampler import latent_frames
        return latent_frames(frames)

    def render_prompt(self, prompt, frames=1):
        return prompt

    def render_negative(self, frames=1):
        return self.default_negative

    def add_trigger(self, caption, trigger):
        return Arch.add_trigger(self, caption, trigger)

    def lora_module_names(self, model, targets, blocks, include_text_embedder=False):
        from .lora import _is_linear_like
        suffixes = tuple(s for t in targets for s in self.GROUPS.get(t, ()))
        block_set = None if blocks is None else {int(b) for b in blocks}
        names = [name for name, module in model.named_modules()
                 if name.startswith("blocks.") and _is_linear_like(module)
                 and (block_set is None or int(name.split(".")[1]) in block_set)
                 and _match_suffix(name, suffixes)]
        if include_text_embedder:  # (whatever lora_blocks says: it is not a block)
            names += [name for name, module in model.named_modules()
                      if name in self.TEXT_EMBEDDER and _is_linear_like(module)]
        return names

    def param_group_of(self, name):
        if ".ffn." in name:  # blocks.N.ffn.0 / .2 (the base rule reads "ffn*" from the last part only)
            return "mlp"
        return super().param_group_of(name)

    def compile_blocks(self, model):
        return list(model.blocks)

    def reference_sigmas(self, n, gen, tokens):
        # ai-toolkit's Wan 2.2 training: sigma = sigmoid(N(0, 1)) with no shift (its custom_flowmatch_sampler's
        # "sigmoid" timesteps; the shift of 5 is its inference scheduler's only)
        return torch.sigmoid(torch.randn(n, generator=gen))


_ARCHS["wan22_5b"] = Wan22Arch


class Wan22A14BArch(Wan22Arch):
    """Wan 2.2 T2V-A14B: two 14B experts of the same architecture (rulztrainer.wan22, the 5B's transformer class with
    the A14B config: 40 blocks 5120 wide), a high-noise one for sigma >= boundary (0.875) and a low-noise one below it,
    on the Wan 2.1 VAE (16 latent channels, 8x spatial, 4x temporal; frames 4k + 1; sizes in multiples of 16 px; 16 fps)
    with the 5B's UMT5-XXL. The trainer holds them as a WanExpertPair (expert_pair) and trains a LoRA on each; the LoRA
    module names of a pair carry `high.` / `low.` ahead of the port's (high.blocks.3.self_attn.q): lora_module_names
    returns both experts' modules, and the trainer keeps the ones of the experts wan_experts trains.

    The same LoRA targets as the 5B (every Linear in the blocks), saved per expert in ComfyUI's key format. Samples run
    Wan's full sampling (40 steps, shift 12, CFG 4 high / 3 low) or, with the Lightning LoRA pair attached, the 4-step
    shift-5 recipe at CFG 1 (lightning_sigmas); the trainer draws training sigmas inside the active expert's range itself
    (reference_sigmas is not used for routing)."""
    name = modelspec = "wan22_14b"
    label = "Wan 2.2 T2V-A14B"
    n_blocks = 40  # per expert
    expert_pair = True
    i2v = False
    boundary = 0.875
    fps = video_fps = 16
    size_multiple = 16  # the 8x VAE's 2 x 2 patch: a token is 16 px
    latent_tag = "_wan21vae"  # the 16-channel Wan 2.1 VAE: never shares a cache with the 5B's _wan22vae
    region_maps = False  # 8 px latent cells: the 16 px region maps are not set up for the A14B (capabilities.py)
    supports_compile = False  # the experts alternate: a compiled graph would recompile at every swap
    supports_kept_blocks = False
    default_targets = ARCH_DEFAULT_TARGETS["wan22_14b"]
    default_sample_steps, default_sample_cfg = ARCH_FULL_SAMPLE["wan22_14b"]
    sample_shift_full = 12.0
    sample_cfg_full = (4.0, 3.0)  # (high, low) expert
    lightning = {"high": ("lightx2v/Wan2.2-Lightning",
                          "Wan2.2-T2V-A14B-4steps-lora-rank64-Seko-V1.1/high_noise_model.safetensors"),
                 "low": ("lightx2v/Wan2.2-Lightning",
                         "Wan2.2-T2V-A14B-4steps-lora-rank64-Seko-V1.1/low_noise_model.safetensors")}
    lightning_steps, lightning_shift = 4, 5.0
    repo = "Wan-AI/Wan2.2-T2V-A14B-Diffusers"
    condition_channels = 0

    # ---- loading
    def resolve_for_config(self, cfg):
        return self._loading.resolve_for_config_14b(cfg, self.name)

    def get_experts(self, cfg, model_dir, device=None):
        """(high, low), both built on the CPU, quantized per transformer_quant (wan22.loading.get_experts)."""
        return self._loading.get_experts(cfg, model_dir, device, self.name)

    def _get_transformer(self, cfg, model_dir, device=None):
        """The WanExpertPair of the two experts (wan22.pair), on the CPU until the trainer activates one."""
        from .wan22.pair import WanExpertPair

        high, low = self.get_experts(cfg, model_dir, device)
        return WanExpertPair(high, low, self.boundary, device or cfg.device)

    def get_vae(self, cfg, model_dir):
        return self._loading.get_wan21_vae(cfg, model_dir)

    def load_any_transformer(self, path, device, quant="auto", models_dir="models"):
        raise ValueError(f"{self.label} has two experts: a sampling model is not one transformer here (the Lightning "
                         "LoRA pair is turbo_lora / turbo_lora_2)")

    def model_kwargs(self, ref_latents, audio=None, condition=None):
        """The model call's extra arguments: I2V's condition ([B, 20, T, h, w], i2v.condition_latent)."""
        if ref_latents is not None:
            raise ValueError("reference latents are only supported for FIBO 2.0")
        return {} if condition is None else {"condition": condition}

    # ---- sampling
    def sample(self, model, pos_e, pos_m, neg_e, neg_m, **kw):
        """Wan's full sampling unless told otherwise: the schedule's shift (sample_shift_full) and the CFG of each
        expert (sample_cfg_full) are this family's own (the trainer's sample_shift is ignored: pass `sigmas`, e.g.
        lightning_sigmas(), for another schedule). `cfg` equal to the family's default_sample_cfg is read as unset;
        any other cfg (the Lightning path passes 1) applies to both experts; cfg_high / cfg_low given explicitly win.
        `condition`: I2V's [1, 20, T, h, w] (a still: [1, 20, h, w])."""
        from .wan22.sampler import sample

        kw = dict(kw)
        kw.pop("skip_layer", None)
        kw["shift"] = self.sample_shift_full  # (the trainer's sample_shift is MOSS-Image's: ignored; sigmas override)
        cfg = kw.pop("cfg", None)
        high, low = kw.pop("cfg_high", None), kw.pop("cfg_low", None)
        if cfg is None or cfg == self.default_sample_cfg:  # (unset: each expert not given gets the family's own)
            kw["cfg_high"] = self.sample_cfg_full[0] if high is None else high
            kw["cfg_low"] = self.sample_cfg_full[1] if low is None else low
        else:  # one cfg for both experts, unless an expert's own is given
            kw["cfg"] = cfg
            if high is not None:
                kw["cfg_high"] = high
            if low is not None:
                kw["cfg_low"] = low
        kw.setdefault("boundary", self.boundary)
        kw.setdefault("spatial", 8)
        return sample(model, pos_e, pos_m, neg_e, neg_m, **kw)

    def sample_sigmas(self, model, steps, height, width, shift):
        from .wan22.sampler import sample_sigmas

        return sample_sigmas(steps, self.sample_shift_full)

    def lightning_sigmas(self):
        """The Lightning LoRA pair's 4-step schedule, shift 5: 1, 0.9375, 0.8333, 0.625 and 0 (the high expert for the
        first two steps, the low one for the last two, at either boundary), to sample at CFG 1."""
        from .wan22.sampler import sample_sigmas

        return sample_sigmas(self.lightning_steps, self.lightning_shift)

    # ---- I2V
    def condition_latent(self, vae, first_frame, frames, height, width):
        raise NotImplementedError(f"{self.label} is text-to-video: it takes no first-frame condition")

    # ---- LoRA
    @staticmethod
    def _expert_base(name):
        """(expert prefix, the port's module name): high.blocks.3.self_attn.q -> ("high.", "blocks.3.self_attn.q")."""
        for prefix in ("high.", "low."):
            if name.startswith(prefix):
                return prefix, name[len(prefix):]
        return "", name

    def lora_module_names(self, model, targets, blocks, include_text_embedder=False):
        """The Wan 2.2 modules to adapt, as the 5B's (every Linear in the blocks of the chosen groups); on a
        WanExpertPair both experts' modules, named high.<module> and low.<module> (twice the single-expert count).
        Which expert trains is the trainer's filter (wan_experts) on the prefix."""
        from .lora import _is_linear_like
        suffixes = tuple(s for t in targets for s in self.GROUPS.get(t, ()))
        block_set = None if blocks is None else {int(b) for b in blocks}
        names = []
        for name, module in model.named_modules():
            _, base = self._expert_base(name)
            if base.startswith("blocks.") and _is_linear_like(module) \
                    and (block_set is None or int(base.split(".")[1]) in block_set) and _match_suffix(base, suffixes):
                names.append(name)
        if include_text_embedder:  # (whatever lora_blocks says: it is not a block)
            names += [name for name, module in model.named_modules()
                      if self._expert_base(name)[1] in self.TEXT_EMBEDDER and _is_linear_like(module)]
        return names

    def param_group_of(self, name):
        return super().param_group_of(self._expert_base(name)[1])

    def compile_blocks(self, model):
        return []  # the experts alternate (supports_compile is off)


class Wan22A14BI2VArch(Wan22A14BArch):
    """Wan 2.2 I2V-A14B: the T2V-A14B's experts with 36 input channels, the 16 noisy latents plus a 20-channel condition
    (the first frame's mask and VAE latent, wan22.i2v.condition_latent: bit for bit diffusers' WanImageToVideoPipeline),
    boundary 0.9, sampling shift 5 at CFG 3.5 for both experts. No image encoder. Pictures train too, with themselves as
    the start picture (frames 1)."""
    name = modelspec = "wan22_14b_i2v"
    label = "Wan 2.2 I2V-A14B"
    i2v = True
    boundary = 0.9
    default_targets = ARCH_DEFAULT_TARGETS["wan22_14b_i2v"]
    default_sample_steps, default_sample_cfg = ARCH_FULL_SAMPLE["wan22_14b_i2v"]
    sample_shift_full = 5.0
    sample_cfg_full = (3.5, 3.5)
    lightning = {"high": ("lightx2v/Wan2.2-Lightning",
                          "Wan2.2-I2V-A14B-4steps-lora-rank64-Seko-V1/high_noise_model.safetensors"),
                 "low": ("lightx2v/Wan2.2-Lightning",
                         "Wan2.2-I2V-A14B-4steps-lora-rank64-Seko-V1/low_noise_model.safetensors")}
    repo = "Wan-AI/Wan2.2-I2V-A14B-Diffusers"
    condition_channels = 20

    def condition_latent(self, vae, first_frame, frames, height, width):
        """first_frame [B, 3, H, W] in [-1, 1] -> the model's [B, 20, T, h, w] condition (frames: the clip's pixel
        frames, 4k + 1; 1 for a picture)."""
        from .wan22.i2v import condition_latent

        return condition_latent(vae, first_frame, frames, height, width)


_ARCHS["wan22_14b"] = Wan22A14BArch
_ARCHS["wan22_14b_i2v"] = Wan22A14BI2VArch


class LtxArch(Arch):
    """LTX-2.3 (Lightricks), the 22B audio-video model (rulztrainer.ltx2): 48 dual-stream blocks (video 32 x 128,
    audio 32 x 64, cross attention between the streams). Its video VAE is 32x spatial and 8x temporal with 128
    channels, read unpatched [B, 128, T, H/32, W/32] on a 32 px grid: the one family whose latent cell is 32 px, so the
    region maps (16 px cells) and the features built on them are off for it (capabilities.py).

    Sound: a clip with a sound stream (and a stills or spread clip without) is cached with its audio latents [t, 128]
    beside the video ones; batches are all with sound or all without (has_audio is in the bucket key). A batch with
    sound passes its noised audio to the model (model_kwargs) and adds the audio loss; without it the audio stream does
    not run, as Lightricks' trainer skips it.

    LoRA targets: the video attentions (self and text: attn1 / attn2), the video feed-forward, the audio attentions,
    the audio feed-forward, the cross attention between the streams (audio_to_video_attn / video_to_audio_attn) and
    the attentions' per-head gate logits. The default is Lightricks' t2v LoRA: to_q, to_k, to_v and to_out.0 of every
    attention, video and audio. Saved as Lightricks' (and ComfyUI's) diffusion_model.<module>.lora_A / lora_B."""
    name = modelspec = "ltx2"
    label = "LTX-2.3"
    text_parts = (4096, 2048)  # the video's and the audio's text features (ltx2.loading.split_embeds)
    lora_format = "comfy_ab"
    n_blocks = 48
    VIDEO_ATTN = ("attn1", "attn2")
    AUDIO_ATTN = ("audio_attn1", "audio_attn2")
    CROSS_ATTN = ("audio_to_video_attn", "video_to_audio_attn")
    ALL_ATTN = VIDEO_ATTN + AUDIO_ATTN + CROSS_ATTN

    GROUPS = {
        "q": tuple(f"{a}.to_q" for a in ("attn1", "attn2")),
        "k": tuple(f"{a}.to_k" for a in ("attn1", "attn2")),
        "v": tuple(f"{a}.to_v" for a in ("attn1", "attn2")),
        "o": tuple(f"{a}.to_out.0" for a in ("attn1", "attn2")),
        "ffn_up_gate": ("ff.net.0.proj",),
        "ffn_down": ("ff.net.2",),
        "audio_q": tuple(f"{a}.to_q" for a in ("audio_attn1", "audio_attn2")),
        "audio_k": tuple(f"{a}.to_k" for a in ("audio_attn1", "audio_attn2")),
        "audio_v": tuple(f"{a}.to_v" for a in ("audio_attn1", "audio_attn2")),
        "audio_o": tuple(f"{a}.to_out.0" for a in ("audio_attn1", "audio_attn2")),
        "audio_ffn_up": ("audio_ff.net.0.proj",),
        "audio_ffn_down": ("audio_ff.net.2",),
        "av_q": tuple(f"{a}.to_q" for a in ("audio_to_video_attn", "video_to_audio_attn")),
        "av_k": tuple(f"{a}.to_k" for a in ("audio_to_video_attn", "video_to_audio_attn")),
        "av_v": tuple(f"{a}.to_v" for a in ("audio_to_video_attn", "video_to_audio_attn")),
        "av_o": tuple(f"{a}.to_out.0" for a in ("audio_to_video_attn", "video_to_audio_attn")),
        "gate": tuple(f"{a}.to_gate_logits" for a in ("attn1", "attn2", "audio_attn1", "audio_attn2",
                                                       "audio_to_video_attn", "video_to_audio_attn")),
    }
    target_groups = {"q": "video attention q (self and text)", "k": "video attention k (self and text)",
                     "v": "video attention v (self and text)", "o": "video attention out (self and text)",
                     "ffn_up_gate": "video feed-forward in", "ffn_down": "video feed-forward out",
                     "audio_q": "audio attention q (self and text)", "audio_k": "audio attention k (self and text)",
                     "audio_v": "audio attention v (self and text)", "audio_o": "audio attention out (self and text)",
                     "audio_ffn_up": "audio feed-forward in", "audio_ffn_down": "audio feed-forward out",
                     "av_q": "audio-video cross attention q (both directions)",
                     "av_k": "audio-video cross attention k (both directions)",
                     "av_v": "audio-video cross attention v (both directions)",
                     "av_o": "audio-video cross attention out (both directions)",
                     "gate": "the attentions' per-head gate logits"}
    default_targets = ARCH_DEFAULT_TARGETS["ltx2"]
    supports_single_files = True
    supports_video = True
    default_sample_steps, default_sample_cfg = ARCH_FULL_SAMPLE["ltx2"]
    latent_tag = "_ltx2vae"
    size_multiple = 32
    block_token_px = 32
    region_maps = False  # 32 px latent cells: the 16 px region maps do not fit them
    trains_audio = True  # clips carry their sound (dataset: has_audio, LoadedBatch.audio)
    audio_read_rate = 16000  # (a clip's sound is read at the mel input's rate)
    sigma_tokens_all_frames = True  # the training sigma's shift reads every video token, not one frame's
    # the modules that see sound only: the audio stream and the cross attention between the streams. A batch without
    # sound does not run them (no gradient), so they are kept off its optimizer step (Trainer._audio_mask)
    AUDIO_ONLY = re.compile(r"(^|\.)(audio_attn1|audio_attn2|audio_ff|audio_to_video_attn|video_to_audio_attn)\.")

    def __init__(self):
        from .ltx2 import loading

        self._loading = loading

    def audio_module(self, name: str) -> bool:
        """A LoRA module that only a batch with sound trains."""
        return self.AUDIO_ONLY.search(name) is not None

    # ---- loading / encoding
    def resolve_for_config(self, cfg):
        return self._loading.resolve_for_config(cfg)

    def _get_transformer(self, cfg, model_dir, device=None):
        return self._loading.get_transformer(cfg, model_dir, device)

    def get_vae(self, cfg, model_dir):
        return self._loading.get_vae(cfg, model_dir)

    def get_text_encoder(self, cfg, model_dir):
        return self._loading.get_text_encoder(cfg, model_dir)

    def load_any_transformer(self, path, device, quant="auto", models_dir="models"):
        return self._loading.load_any_transformer(path, device, quant, models_dir)

    def encode_prompt(self, text_encoder, tokenizer, prompt, max_length):
        return self._loading.encode_prompt(text_encoder, tokenizer, prompt)

    def encode_prompts(self, text_encoder, tokenizer, prompts, max_length, images=None):
        if images is not None and any(image is not None for image in images):
            raise ValueError("edit training is only supported for FIBO 2.0")
        return self._loading.encode_prompts(text_encoder, tokenizer, prompts)

    def prompt_tokens(self, tokenizer, prompt, max_length=None):
        return self._loading.prompt_tokens(tokenizer, prompt)

    def pad_embeds(self, rows):
        return self._loading.pad_embeds(rows)

    def model_kwargs(self, ref_latents, audio=None):
        """The model call's extra arguments: a batch's noised audio latents [B, t, 128] (the text for the audio stream
        is the second part of the cached features, which the model splits off)."""
        if ref_latents is not None:
            raise ValueError("reference latents are only supported for FIBO 2.0")
        return {} if audio is None else {"audio": audio}

    def encode_images(self, vae, images):
        return self._loading.encode_images(vae, images)

    def decode_latents(self, vae, latents):
        return self._loading.decode_latents(vae, latents)

    def decode_latents_grad(self, vae, latents):
        return self._loading.decode_latents_grad(vae, latents)

    def grad_vae(self, vae):
        return self._loading.grad_vae(vae)

    def encode_video(self, vae, frames):
        return self._loading.encode_video(vae, frames)

    def decode_video(self, vae, latents):
        return self._loading.decode_video(vae, latents)

    def encode_audio(self, vae, wave, frames=None):
        """A clip's sound [2, n] at 16 kHz -> its audio latents [frames, 128]."""
        return self._loading.encode_audio(vae, wave, frames)

    def decode_audio(self, vae, latents):
        """Audio latents [t, 128] -> the waveform [2, n] at 48 kHz."""
        return self._loading.decode_audio(vae, latents)

    audio_rate = 48000  # what decode_audio returns

    def audio_latents(self, frames, duration=None):
        """Audio latent frames of a clip's sound window of `duration` seconds."""
        from .ltx2.sampler import audio_latent_frames

        return audio_latent_frames(duration)

    def snap_frames(self, frames):
        from .ltx2.sampler import snap_frames

        return snap_frames(frames)

    def latent_frames(self, frames):
        from .ltx2.sampler import latent_frames

        return latent_frames(frames)

    def sample(self, model, pos_e, pos_m, neg_e, neg_m, **kw):
        from .ltx2.sampler import sample

        return sample(model, pos_e, pos_m, neg_e, neg_m, **kw)

    def sample_sigmas(self, model, steps, height, width, shift):
        from .ltx2.sampler import sample_sigmas

        return sample_sigmas(model, steps, height, width)

    def distilled_sample_model(self, path: str) -> bool:
        """A distilled LTX full model (Lightricks' ltx-2.3-22b-distilled file), by its file or folder name (the last
        path part: single_file.is_distilled's rule, LoRAs aside). Never loaded: TrainConfig.validate_ltx2 refuses it
        as sample_model_path (the distilled LoRA on the dev model samples the distilled way) and the loader refuses it
        as the trained model, so no valid run samples on one."""
        name = Path(path or "").name.lower()
        return "distilled" in name and "lora" not in name

    # ---- LoRA
    def lora_module_names(self, model, targets, blocks, include_text_embedder=False):
        from .lora import _is_linear_like

        suffixes = tuple(s for t in targets for s in self.GROUPS.get(t, ()))
        block_set = None if blocks is None else {int(b) for b in blocks}
        return [name for name, module in model.named_modules()
                if name.startswith("transformer_blocks.") and _is_linear_like(module)
                and (block_set is None or int(name.split(".")[1]) in block_set)
                and _match_suffix(name, suffixes)]

    def param_group_of(self, name):
        parts = name.split(".")
        if {"ff", "audio_ff"} & set(parts):
            return "mlp"
        if any(p in self.ALL_ATTN for p in parts):
            return "attn"
        return super().param_group_of(name)

    def compile_blocks(self, model):
        return list(model.transformer_blocks)

    def reference_sigmas(self, n, gen, tokens):
        # Lightricks' trainer (ltx-trainer t2v config: shifted_logit_normal): sigmoid of N(mu, 1) with mu from the
        # clip's video tokens (all latent frames: the trainer passes them, sigma_tokens_all_frames), stretched, 10%
        # uniform; the audio shares the sigma
        from .ltx2.sampler import training_sigmas

        return training_sigmas(n, gen, max(1, int(tokens)))

    def lora_metadata(self):
        """modelspec, plus the base file's licence text and model_version: Lightricks' licence asks that a
        derivative (a LoRA) is distributed under it with a full copy."""
        out = {"modelspec.architecture": self.modelspec}
        for key, value in self._loading.BASE_META.items():
            out[key] = value
        return out

    supports_kept_blocks = True
    supports_compile = True


_ARCHS["ltx2"] = LtxArch


class Ltx25Arch(LtxArch):
    """LTX-2.5 (Lightricks): LtxArch's model, groups, targets, sound handling and sigmas on the 2.5 weights, read from
    the gated diffusers repo `Lightricks/LTX-2.5-Diffusers` (rulztrainer.ltx2.loading25; model_source hf only).
    transformer_full/ is the trainable full model; the distilled transformer/ is refused. Its latents get their own
    cache tag (the 2.5 VAE's weights may differ from 2.3's). Samples use the distilled LoRA of the repo's root (rank
    450) with diffusers' DISTILLED_SIGMA_VALUES and CFG 1, applied for samples only; a file in diffusers' LoRA names
    (`transformer_blocks.N...`, `proj_in`, `time_embed...`) or in the original ones (`diffusion_model.<module>`, as
    LtxArch saves) loads. A saved LoRA names the LTX-2.x Community License Agreement in its metadata."""
    name = modelspec = "ltx25"
    label = "LTX-2.5"
    default_targets = ARCH_DEFAULT_TARGETS["ltx25"]
    default_sample_steps, default_sample_cfg = ARCH_FULL_SAMPLE["ltx25"]
    latent_tag = "_ltx25vae"

    def __init__(self):
        from .ltx2 import loading25

        self._loading = loading25

    @staticmethod
    def lora_module_name(name: str) -> str:
        """A diffusers-style module name of a LoRA file (`proj_in`, `time_embed.linear`, `norm_q`...) -> the port's
        original name; called for the names the model does not have as they are (the transformer blocks' linears carry
        the same name in both styles)."""
        from .ltx2.single_file import orig_name

        for prefix in ("base_model.model.", "diffusion_model.", "transformer."):
            if name.startswith(prefix):
                name = name[len(prefix):]
        return orig_name(name)

    def distilled_sample_model(self, path: str) -> bool:
        """The distilled DiT: the repo's transformer/ folder, or a file / folder named distilled (LoRAs aside)."""
        name = Path(path or "").name.lower()
        return name == "transformer" or ("distilled" in name and "lora" not in name)

    def lora_metadata(self):
        """modelspec, plus the LTX-2.x Community License Agreement's name, link and the plain written notice its
        section 3.5 asks to travel with a LoRA (the files carry no licence text, and none is made up)."""
        return {"modelspec.architecture": self.modelspec, **self._loading.license_metadata()}


_ARCHS["ltx25"] = Ltx25Arch


class SdxlArch(Arch):
    """SDXL (Stability AI): a DDPM UNet with two CLIP text encoders, trained here as a LoRA (rulztrainer.sdxl). The
    trainer's convention (flow matching, velocity target, `model(latents, sigma * 1000, embeds, mask)`, 2x2-patchified
    latents [B, 16, H/16, W/16]) is kept by a facade around the UNet (sdxl.model.SdxlUNet), which converts to and from
    the model's epsilon / v-prediction; so this class only adds what the facade's maths changes: the noise levels the
    schedule covers (sigma_bounds), the loss weight that makes the weighted flow loss the model's own epsilon or
    v-prediction MSE (loss_weight), and the size of the sampler's pure-noise start (init_noise_scale)."""
    name = "sdxl"
    label = "SDXL"
    modelspec = "stable-diffusion-xl-v1-base"
    lora_format = "kohya"  # lora_unet_<diffusers path>.lora_down/up + alpha: what ComfyUI, A1111 and kohya read
    n_blocks = 70  # BasicTransformerBlocks of the base UNet
    # attention 1 (self) and 2 (cross) of every block, the feed-forward and each Transformer2DModel's projections go
    # together: the groups name what each projection is
    GROUPS = {
        "q": ("attn1.to_q", "attn2.to_q"), "k": ("attn1.to_k", "attn2.to_k"), "v": ("attn1.to_v", "attn2.to_v"),
        "o": ("attn1.to_out.0", "attn2.to_out.0"),
        "ffn_up_gate": ("ff.net.0.proj",), "ffn_down": ("ff.net.2",),
    }
    PROJ = ("proj_in", "proj_out")
    target_groups = {"q": "attention query (self and cross)", "k": "attention key (self and cross)",
                     "v": "attention value (self and cross)", "o": "attention out (self and cross)",
                     "ffn_up_gate": "feed-forward in (GEGLU)", "ffn_down": "feed-forward out",
                     "proj": "each transformer's proj_in / proj_out"}
    default_targets = ARCH_DEFAULT_TARGETS["sdxl"]
    supports_single_files = True  # the all-in-one checkpoint (CivitAI / Stability's sd_xl_base_1.0.safetensors)
    default_sample_steps, default_sample_cfg = ARCH_FULL_SAMPLE["sdxl"]
    latent_tag = "_sdxlvae"
    size_multiple = 64
    reference_sigmas_exact = True  # the UNet's own training timesteps, s(t), used as drawn
    reference_exact_curriculum = True  # ... through the run's logit shift and timestep_shift
    weighted_dop = True
    supports_kept_blocks = False  # diffusers' checkpointing is all or nothing
    supports_compile = True  # the 70 BasicTransformerBlocks only: diffusers' stage-wide compile took 880 s to warm up
    linear_blocks = False
    max_text_tokens = 77

    def __init__(self):
        from .sdxl import loading

        self._loading = loading
        # (model path / file, sdxl_prediction, sdxl_zero_terminal_snr) -> (prediction type, zero terminal SNR) as the
        # loaded model resolved them (bind_model); a config the model was not loaded for reads its own settings
        self._bound: dict[tuple, tuple[str, bool]] = {}

    # ---- prediction type: from the loaded model, else the config's own settings
    @staticmethod
    def _key(cfg: TrainConfig) -> tuple:
        file = cfg.transformer_file if cfg.model_source == "files" and cfg.transformer_file else ""
        return (cfg.model_path, file, cfg.sdxl_prediction, bool(cfg.sdxl_zero_terminal_snr))

    def bind_model(self, cfg: TrainConfig, model) -> None:
        """Remember what the loaded model predicts (its resolved prediction type and zero-terminal-SNR flag, which
        sdxl_prediction auto reads from the model's scheduler config or the file), for sigma_bounds and loss_weight."""
        pred, ztsnr = str(getattr(model, "prediction_type", "epsilon")), bool(getattr(model, "zero_terminal_snr", False))
        if pred == "epsilon" and ztsnr:  # x0 = (x - b eps) / a has a = 0 at the last timestep: inf / NaN
            raise ValueError("This SDXL model resolves to epsilon prediction with zero terminal SNR, which cannot "
                             "predict the clean image at zero SNR: set sdxl_prediction to v_prediction (a zero "
                             "terminal SNR model is a v-prediction model) or turn sdxl_zero_terminal_snr off")
        self._bound[self._key(cfg)] = (pred, ztsnr)

    def prediction(self, cfg: TrainConfig) -> tuple[str, bool]:
        """(prediction type, zero terminal SNR) for a config: the loaded model's when bind_model has seen it, else the
        config's settings (auto: epsilon)."""
        got = self._bound.get(self._key(cfg))
        if got is not None:
            return got
        pred = cfg.sdxl_prediction if cfg.sdxl_prediction != "auto" else "epsilon"
        return pred, bool(cfg.sdxl_zero_terminal_snr)

    def sigma_bounds(self, cfg=None):
        """The sigmas the schedule covers: s(t = 0) to s(t = 999), which is 1.0 with zero terminal SNR. The loaded
        model's prediction settings (bind_model); the config's before that."""
        if cfg is None:
            return 0.0, 1.0
        from .sdxl.model import sigma_bounds

        pred, ztsnr = self.prediction(cfg)
        lo, hi = sigma_bounds(pred, ztsnr)
        return float(lo), float(hi)

    def loss_weight(self, cfg, sigma):
        """Epsilon: (1 - s)^2, which turns the facade's velocity error into the epsilon error (a weighted flow MSE is
        the plain epsilon MSE); v-prediction: (1 - s)^2 + s^2 likewise. loss_weighting min_snr then multiplies the
        textbook weight: min(SNR, 5) / SNR for epsilon, min(SNR, 5) / (SNR + 1) for v-prediction, SNR = ((1 - s) / s)^2."""
        pred, _ = self.prediction(cfg)
        s = sigma.float() if sigma.dtype in (torch.float16, torch.bfloat16) else sigma
        base = (1 - s) ** 2 if pred == "epsilon" else (1 - s) ** 2 + s ** 2
        mode = cfg.loss_weighting
        if mode == "none":
            return base
        if mode == "min_snr":
            snr = ((1 - s) / s) ** 2
            return base * snr.clamp(max=5.0) / (snr if pred == "epsilon" else snr + 1)
        raise ValueError(f"loss_weighting {mode} is not available for SDXL (use none or min_snr)")

    def lora_metadata(self):
        # kohya's keys: the architecture as modelspec names a LoRA, and the base model the A1111 / kohya tools read
        return {"modelspec.architecture": f"{self.modelspec}/lora", "ss_base_model_version": "sdxl_base_v1-0"}

    def init_noise_scale(self, sigma0):
        from .sdxl.model import init_noise_scale

        return float(init_noise_scale(float(sigma0)))

    def reference_sigmas(self, n, gen, tokens, logit_shift: float = 0.0, u=None, timestep_shift: float = 1.0,
                         cfg=None):
        """The model's own recipe (OneTrainer, ai-toolkit, Fizgig): a uniform integer timestep t in 0..999, trained at
        its exact noise level s(t) (no 1000-grid rounding, no sigma range). The run's curriculum acts on the uniform
        draw before it becomes a timestep: the logit shift (likeness_curriculum, clean_share) and timestep_shift.
        `u`: the draw to use (timestep_buckets' strata) instead of a fresh uniform one."""
        from .sdxl.model import sigma_of_timestep
        from .trainer import _shift_logit

        u = torch.rand(n, generator=gen) if u is None else u.float()
        u = _shift_logit(u, logit_shift)
        if timestep_shift != 1.0:
            u = timestep_shift * u / (1 + (timestep_shift - 1) * u)
        t = (u * 1000).floor().clamp(0, 999).long()
        ztsnr = self.prediction(cfg)[1] if cfg is not None else False
        return sigma_of_timestep(t, ztsnr).float()

    def reference_exact_note(self, cfg):
        if cfg.timestep_sampling != "reference":
            lo, hi = self.sigma_bounds(cfg)
            return [("info", f"timestep_sampling: {cfg.timestep_sampling} draws continuous noise levels, remapped "
                             f"into SDXL's schedule ({lo:.3f} to {hi:.3f}) and rounded to the 1000-step grid; "
                             "timestep_sampling: reference trains the model's own uniform timesteps at their exact "
                             "levels (OneTrainer's, ai-toolkit's and Fizgig's rule)")]
        out = []
        if cfg.sigma_min > 0.0 or cfg.sigma_max < 1.0:
            out.append(("warning", "timestep_sampling: reference trains SDXL on its own 1000 timesteps: sigma_min / "
                                   "sigma_max do not narrow them (use timestep_shift or the logit curriculum)"))
        out.append(("info", "timestep_sampling: reference on SDXL: a uniform integer timestep 0-999 at its exact noise "
                            "level, through timestep_shift and the logit curriculum (likeness_curriculum, "
                            "clean_share)"))
        return out

    # ---- loading / encoding (rulztrainer.sdxl.loading)
    def resolve_for_config(self, cfg):
        return self._loading.resolve_for_config(cfg)

    def _get_transformer(self, cfg, model_dir, device=None):
        return self._loading.get_transformer(cfg, model_dir, device, quant=cfg.transformer_quant)

    def get_vae(self, cfg, model_dir):
        return self._loading.get_vae(cfg, model_dir)

    def get_text_encoder(self, cfg, model_dir):
        return self._loading.get_text_encoder(cfg, model_dir)

    def load_any_transformer(self, path, device, quant="auto", models_dir="models"):
        return self._loading.load_any_transformer(path, device, quant, models_dir)

    def encode_prompt(self, text_encoder, tokenizer, prompt, max_length):
        return self._loading.encode_prompt(text_encoder, tokenizer, prompt, max_length)

    def pad_embeds(self, rows):
        return self._loading.pad_embeds(rows)

    def encode_images(self, vae, images):
        return self._loading.encode_images(vae, images)

    def decode_latents(self, vae, latents):
        return self._loading.decode_latents(vae, latents)

    def decode_latents_grad(self, vae, latents):
        return self._loading.decode_latents_grad(vae, latents)

    def grad_vae(self, vae):
        return self._loading.grad_vae(vae)

    def sample(self, model, pos_e, pos_m, neg_e, neg_m, **kw):
        from .sdxl.sampler import sample

        kw.pop("skip_layer", None)  # sample_skip_layer is MOSS-Image's (default 22); like the other families, unused
        return sample(model, pos_e, pos_m, neg_e, neg_m, **kw)

    def preview_prompt(self, cfg, prompt):
        """Read whole under a preview recipe, as preview_negative (a training caption keeps its one 77-token window)."""
        return self._loading.chunked(prompt) if cfg.preview_recipe == "fizgig" and prompt else prompt

    def preview_negative(self, cfg, frames=1):
        """Under a preview recipe the negative is read whole, in 77-token chunks, as Fizgig encodes it: the marked text
        is its own text cache entry, so neither way reads the other's embedding."""
        text = super().preview_negative(cfg, frames)
        return self._loading.chunked(text) if cfg.preview_recipe == "fizgig" else text

    def sample_sigmas(self, model, steps, height, width, shift):
        from .sdxl.sampler import sdxl_sigmas

        return sdxl_sigmas(steps, getattr(model, "prediction_type", "epsilon"),
                           bool(getattr(model, "zero_terminal_snr", False)))

    # ---- LoRA: the facade's own module names ("unet.down_blocks.1.attentions.0.transformer_blocks.0.attn1.to_q")
    def lora_module_names(self, model, targets, blocks, include_text_embedder=False):
        from .lora import _is_linear_like

        targets = set(targets)
        block_set = None if blocks is None else {int(b) for b in blocks}
        in_block = [s for t in targets for s in self.GROUPS.get(t, ())]
        mods = dict(model.named_modules())
        owner = {id(b): i for i, b in enumerate(model.layers)}  # a block's index = its place in the compute order
        index_of = {name: owner[id(m)] for name, m in mods.items() if id(m) in owner}
        names = []
        for name, module in mods.items():
            if not _is_linear_like(module):
                continue
            parent, _, leaf = name.rpartition(".")
            if leaf in self.PROJ and f"{parent}.transformer_blocks.0" in index_of:
                # proj_in / proj_out of a Transformer2DModel go with that transformer's first block
                idx = index_of[f"{parent}.transformer_blocks.0"]
                if "proj" in targets and (block_set is None or idx in block_set):
                    names.append(name)
                continue
            if not (in_block and _match_suffix(name, in_block)) or ".transformer_blocks." not in name:
                continue
            head, _, rest = name.partition(".transformer_blocks.")
            idx = index_of.get(f"{head}.transformer_blocks.{rest.split('.', 1)[0]}")
            if idx is None or (block_set is not None and idx not in block_set):
                continue
            names.append(name)
        return names

    def compile_blocks(self, model):
        # block.compile() on each BasicTransformerBlock instance: diffusers' Transformer2DModel (and its gradient
        # checkpointing) call the modules, so the compiled forward is picked up. The resnets / samplers stay eager.
        return list(model.layers)


_ARCHS["sdxl"] = SdxlArch


class ZImageArch(Arch):
    """Z-Image (Tongyi-MAI): the S3-DiT of Z-Image Base and Z-Image-Turbo as one family (rulztrainer.zimage; the
    variant is the loaded checkpoint, model.is_distilled), Qwen3-4B text features (35 layers, hidden_states[-2]) and the
    FLUX.1 VAE read in 2x2 patches [B, 64, H/16, W/16]."""

    name = "zimage"
    label = "Z-Image"
    modelspec = "Z-Image"
    # diffusers' module names under diffusion_model. (the facade keeps them; ComfyUI's z_image_to_diffusers map slices
    # to_q / to_k / to_v onto its fused attention.qkv and maps to_out.0 to attention.out), lora_A / lora_B with alpha
    # folded into lora_B and no .alpha key (read at alpha = rank, scale 1): ai-toolkit and Fizgig write the same names
    lora_format = "comfy_ab"
    n_blocks = 30
    GROUPS = {
        "q": ("attention.to_q",), "k": ("attention.to_k",), "v": ("attention.to_v",), "o": ("attention.to_out.0",),
        "ffn_up_gate": ("feed_forward.w1", "feed_forward.w3"), "ffn_down": ("feed_forward.w2",),
        "modulation": ("adaLN_modulation.0",),
    }
    EMBED = ("t_embedder", "all_x_embedder", "all_final_layer")
    TEXT_IN = "cap_embedder"
    target_groups = {"q": "attention query", "k": "attention key", "v": "attention value", "o": "attention out",
                     "ffn_up_gate": "feed-forward w1 / w3 (gate and up)", "ffn_down": "feed-forward w2 (down)",
                     "modulation": "each layer's timestep modulation Linear (not trained by default)",
                     "text_in": "caption embedder (the encoder's features into the model)",
                     "embed": "timestep embedder, caption embedder, image patch embedder and the final layer (not "
                              "trained by default; Fizgig saw a LoRA on the timestep embedder break rendering)"}
    default_targets = ARCH_DEFAULT_TARGETS["zimage"]
    text_prefixes = ("cap_embedder",)
    supports_single_files = True  # Comfy-Org/z_image_turbo and z_image: DiT, Qwen3-4B text encoder, FLUX.1 VAE
    default_sample_steps, default_sample_cfg = ARCH_FULL_SAMPLE["zimage"]
    default_negative = ("blurry, low detail, noisy, washed out, oversaturated, distorted anatomy, extra limbs, "
                        "duplicate objects, text, watermark, logo, frame, cropped subject, flat lighting, muddy "
                        "colors")  # Base samples with it (CFG 4); Turbo, at CFG 1, ignores it
    latent_tag = "_flux1vae"  # the FLUX.1 VAE's latents (not the FLUX.2 VAE's: those are the untagged ones)
    size_multiple = 16
    max_side = 8192  # its rope tables hold 512 rows and columns (axes_lens)

    def __init__(self):
        from .zimage import loading

        self._loading = loading

    def thin_text_len(self, embeds, mask) -> int:
        # the model pads the caption's real tokens (every row without a mask) to a multiple of 32 (zimage/model.py
        # SEQ_MULTI_OF)
        n = int(mask.sum()) if mask is not None else int(embeds.shape[1])
        return n + (-n) % 32

    def resolve_for_config(self, cfg):
        return self._loading.resolve_for_config(cfg)

    def _get_transformer(self, cfg, model_dir, device=None):
        return self._loading.get_transformer(cfg, model_dir, device)

    def get_vae(self, cfg, model_dir):
        return self._loading.get_vae(cfg, model_dir)

    def get_text_encoder(self, cfg, model_dir):
        return self._loading.get_text_encoder(cfg, model_dir)

    def load_any_transformer(self, path, device, quant="auto", models_dir="models"):
        return self._loading.load_any_transformer(path, device, quant, models_dir)

    def encode_prompt(self, text_encoder, tokenizer, prompt, max_length):
        return self._loading.encode_prompt(text_encoder, tokenizer, prompt, max_length)

    def pad_embeds(self, rows):
        return self._loading.pad_embeds(rows)

    def encode_images(self, vae, images):
        return self._loading.encode_images(vae, images)

    def decode_latents(self, vae, latents):
        return self._loading.decode_latents(vae, latents)

    def decode_latents_grad(self, vae, latents):
        return self._loading.decode_latents_grad(vae, latents)

    def grad_vae(self, vae):
        return self._loading.grad_vae(vae)

    def sample(self, model, pos_e, pos_m, neg_e, neg_m, **kw):
        from .zimage.sampler import sample

        return sample(model, pos_e, pos_m, neg_e, neg_m, **kw)

    def sample_sigmas(self, model, steps, height, width, shift):
        from .zimage.sampler import model_shift, zimage_sigmas

        return zimage_sigmas(steps, model_shift(model))

    def distilled_sample_model(self, path: str) -> bool:
        """Z-Image Turbo by its name (Z-Image-Turbo, z_image_turbo_bf16.safetensors), not ostris' De-Turbo, which a
        plain "turbo" in the name would call distilled."""
        from .config import zimage_name_is_turbo

        return zimage_name_is_turbo(path)

    def lora_module_names(self, model, targets, blocks, include_text_embedder=False):
        from .lora import _is_linear_like

        targets = set(targets)
        if include_text_embedder:
            targets.add("text_in")
        block_set = None if blocks is None else {int(b) for b in blocks}
        in_block = [s for t in targets for s in self.GROUPS.get(t, ())]
        names = []
        for name, module in model.named_modules():
            if not _is_linear_like(module):
                continue
            head = name.split(".")[0]
            if head == "layers":  # the 30 main layers only: the noise / context refiners are never targeted
                if block_set is not None and int(name.split(".")[1]) not in block_set:
                    continue
                if _match_suffix(name, in_block):
                    names.append(name)
            elif head == self.TEXT_IN:
                if "text_in" in targets or "embed" in targets:
                    names.append(name)
            elif "embed" in targets and head in self.EMBED:
                names.append(name)
        return names

    def reference_sigmas(self, n, gen, tokens):
        # Z-Image's training noise levels: logit-normal sigmas with the static shift 3 of its sampler (Fizgig;
        # ai-toolkit and Tongyi use shift 3), not exact: the model is not trained on its sampling steps only
        from .config import ZIMAGE_VARIANT_DATA

        shift = ZIMAGE_VARIANT_DATA["base"]["train_shift"]
        s = torch.sigmoid(torch.randn(n, generator=gen))
        return (shift * s / (1 + (shift - 1) * s)).clamp(0.0, 1.0)


_ARCHS["zimage"] = ZImageArch


class AnimaArch(Arch):
    """Anima (CircleStone Labs): a 2B Cosmos-Predict2 DiT with an LLM adapter, Qwen3 0.6B text features and the Qwen-Image
    VAE (rulztrainer.anima). Anima 2.9B (Gazingstars123's 40-block expansion) is this same family: the block count comes
    from the file. The text cache holds the adapter's output context, so it is tagged by the adapter's weights, and the
    adapter is never a LoRA target (it is baked into every cached caption). Samples and probes may render on Anima Turbo
    (sample_model_path), whose adapter differs from Base's: sampling_text_cfg gives them a cache of their own."""

    name = "anima"
    label = "Anima"
    modelspec = "anima"
    lora_format = "kohya"  # lora_unet_blocks_0_self_attn_q_proj.lora_down/up + alpha, as sd-scripts writes Anima LoRAs; ComfyUI
    #                        maps lora_unet_blocks_N_... to diffusion_model.blocks.N.... (comfy/lora.py model_lora_keys_unet)
    n_blocks = 28  # Base and Turbo; the 2.9B preview has 40 (read from the file)
    # q / k / v / output of both attentions and the MLP's two layers: 10 Linear layers a block (Fizgig's targets)
    GROUPS = {
        "q": ("self_attn.q_proj", "cross_attn.q_proj"), "k": ("self_attn.k_proj", "cross_attn.k_proj"),
        "v": ("self_attn.v_proj", "cross_attn.v_proj"), "o": ("self_attn.output_proj", "cross_attn.output_proj"),
        "ffn_up_gate": ("mlp.layer1",), "ffn_down": ("mlp.layer2",),
        "modulation": ("adaln_modulation_self_attn.1", "adaln_modulation_self_attn.2",
                       "adaln_modulation_cross_attn.1", "adaln_modulation_cross_attn.2",
                       "adaln_modulation_mlp.1", "adaln_modulation_mlp.2"),
    }
    EMBED = ("x_embedder", "t_embedder", "final_layer")
    target_groups = {"q": "attention query (self- and cross-attention)", "k": "attention key (self and cross)",
                     "v": "attention value (self and cross)", "o": "attention out (self and cross)",
                     "ffn_up_gate": "MLP in (layer1)", "ffn_down": "MLP out (layer2)",
                     "modulation": "each block's three AdaLN modulation layers (not trained by default)",
                     "embed": "patch embedder, timestep embedder and the final layer (not trained by default)"}
    default_targets = ARCH_DEFAULT_TARGETS["anima"]
    supports_single_files = True  # circlestone-labs/Anima split_files: DiT, Qwen3 0.6B, Qwen-Image VAE
    default_sample_steps, default_sample_cfg = ARCH_FULL_SAMPLE["anima"]
    default_negative = ("worst quality, low quality, score_1, score_2, score_3, artist name, blurry, jpeg artifacts, "
                        "chromatic aberration")  # the model card's recommended negative (Base samples with it; Turbo ignores it)
    latent_tag = "_qwenvae"  # the Qwen-Image VAE exactly as Krea 2 reads it: the latent caches are shared
    size_multiple = 16
    max_side = 4096  # its rope refuses more than 256 x 256 patches (anima/model.py VideoRopePosition3DEmb)
    max_text_tokens = 512  # the DiT's text length

    def __init__(self):
        from .anima import loading

        self._loading = loading

    def thin_text_len(self, embeds, mask) -> int:
        # the text is cross-attended only: it is not in the self-attention sequence
        return 0

    def resolve_for_config(self, cfg):
        return self._loading.resolve_for_config(cfg)

    def _get_transformer(self, cfg, model_dir, device=None):
        return self._loading.get_transformer(cfg, model_dir, device)

    def get_vae(self, cfg, model_dir):
        return self._loading.get_vae(cfg, model_dir)

    def get_text_encoder(self, cfg, model_dir):
        return self._loading.get_text_encoder(cfg, model_dir)

    def load_any_transformer(self, path, device, quant="auto", models_dir="models"):
        return self._loading.load_any_transformer(path, device, quant, models_dir)

    def encode_prompt(self, text_encoder, tokenizer, prompt, max_length):
        return self._loading.encode_prompt(text_encoder, tokenizer, prompt, max_length)

    def pad_embeds(self, rows):
        return self._loading.pad_embeds(rows)

    def encode_images(self, vae, images):
        return self._loading.encode_images(vae, images)

    def decode_latents(self, vae, latents):
        return self._loading.decode_latents(vae, latents)

    def decode_latents_grad(self, vae, latents):
        return self._loading.decode_latents_grad(vae, latents)

    def grad_vae(self, vae):
        return self._loading.grad_vae(vae)

    def sample(self, model, pos_e, pos_m, neg_e, neg_m, **kw):
        from .anima.sampler import sample

        return sample(model, pos_e, pos_m, neg_e, neg_m, **kw)

    def sample_sigmas(self, model, steps, height, width, shift):
        from .anima.sampler import anima_sigmas, model_shift

        return anima_sigmas(steps, model_shift(model))

    def distilled_sample_model(self, path: str) -> bool:
        """Anima Turbo by its name (anima-turbo-v1.2.safetensors, circlestone-labs/Anima-Turbo)."""
        return "turbo" in re.split(r"[\\/]", str(path or "").strip().rstrip("\\/"))[-1].lower()

    def lora_metadata(self):
        # the architecture, and the licence a LoRA made from the model falls under (a derivative of it): the model card
        # dialog (modelcard.default_options) starts from these header keys
        return {"modelspec.architecture": self.modelspec, "license": "CircleStone Labs Non-Commercial License",
                "license_link": "https://huggingface.co/circlestone-labs/Anima/blob/main/LICENSE.md",
                "license_notice": "A LoRA trained on Anima is a derivative of the model: its use and sharing follow the "
                                  "CircleStone Labs Non-Commercial License (with NVIDIA's Open Model License beneath it). "
                                  "Images made with it may be used commercially."}

    def param_group_of(self, name):
        parts = name.split(".")
        if {"x_embedder", "t_embedder", "final_layer"} & set(parts) or parts[-1].startswith("adaln_modulation"):
            return "other"
        if {"self_attn", "cross_attn"} & set(parts):
            return "attn"
        if "mlp" in parts:
            return "mlp"
        return "other"

    def lora_module_names(self, model, targets, blocks, include_text_embedder=False):
        from .lora import _is_linear_like

        targets = set(targets)
        block_set = None if blocks is None else {int(b) for b in blocks}
        in_block = [s for t in targets for s in self.GROUPS.get(t, ())]
        names = []
        for name, module in model.named_modules():
            if not _is_linear_like(module):
                continue
            head = name.split(".")[0]
            if head == "blocks":  # (never llm_adapter.blocks: its head is llm_adapter, which no target reaches)
                if block_set is not None and int(name.split(".")[1]) not in block_set:
                    continue
                if _match_suffix(name, in_block):
                    names.append(name)
            elif "embed" in targets and head in self.EMBED:
                names.append(name)
        return names

    def compile_blocks(self, model):
        return list(model.blocks)

    def reference_sigmas(self, n, gen, tokens):
        # Anima's training noise levels: logit-normal, unshifted (diffusion-pipe and sd-scripts: t = sigmoid(randn);
        # Fizgig's Anima driver). The sampler's shift 3 is for sampling only
        return torch.sigmoid(torch.randn(n, generator=gen)).clamp(0.0, 1.0)

    # ---- the text cache of the sampling model
    def sampling_text_cfg(self, cfg):
        """A copy of cfg whose transformer file is the sampling model's (sample_model_path) when that is an Anima model:
        the cache holds the LLM adapter's output, so the prompts of samples and probes are read from (and encoded into) the
        cache of the adapter that renders them. Anima Turbo's adapter is not Base's. cfg itself without a sample model."""
        if not cfg.sample_model_path:
            return cfg
        import copy

        out = copy.copy(cfg)
        if cfg.model_source != "files":  # the text encoder and VAE stay the repo copy's, as for training (a file name
            out.text_encoder_file = ""   # left over from an earlier files-mode setup is not read there either)
            out.vae_file = ""
        out.model_source = "files"
        out.transformer_file = str(self._loading.sampling_transformer_file(cfg.sample_model_path, cfg.models_dir)
                                   or cfg.sample_model_path)
        return out

    def fetch_for_text_cache(self, cfg):
        """Download the DiT files whose LLM adapter tags the text cache when they are not here yet (the model's, and a
        named sampling model's such as circlestone-labs/Anima-Turbo): before they are, the tag is a stand-in that changes
        once the renderer has loaded them."""
        if self._loading.local_transformer_path(cfg) is None and cfg.model_path:
            self._loading.resolve_for_config(cfg)
        if cfg.sample_model_path and self._loading.sampling_transformer_file(cfg.sample_model_path, cfg.models_dir) is None:
            named = self._loading.named_file(cfg.sample_model_path)
            if named is not None:
                self._loading._download(named[0], named[1], "the Anima sampling model")

    # ---- LoRA files
    def check_lora_file(self, path, model=None, cfg=None):
        """Refuse a LoRA that reaches the LLM adapter, or that has blocks the model does not (trained on Anima 2.9B's 40
        blocks: load it on 2.9B)."""
        from safetensors import safe_open

        try:
            with safe_open(str(path), "pt") as f:
                keys = list(f.keys())
        except Exception:  # noqa: BLE001 - not a readable safetensors file: the loader says so
            return
        if model is not None and hasattr(model, "blocks"):
            n = len(model.blocks)
        else:
            n = self._loading.block_count_of_config(cfg) if cfg is not None else self.n_blocks
        problem = self._loading.lora_keys_problem(keys, n)
        if problem:
            raise ValueError(f"{Path(str(path)).name}: {problem}")


_ARCHS["anima"] = AnimaArch


class MgitArch(Arch):
    """Ostris MGIT (Ostris, Apache-2.0; a preview whose weights will change): a masked generative transformer, 36 Qwen3
    blocks that write a picture as a grid of codes (rulztrainer.mgit). No noise, no timestep, no velocity. The trainer's
    words mean other things here, and these hooks are the whole difference:

        latents   the picture's codes, [B, 8, H/16, W/16], whole numbers in fp32 (bf16 would round them to other codes)
        sigma     the share of the codes that is hidden (1.0: all of them, the sampler's first step)
        noise     the order the codes are hidden in, a permutation per picture from a Halton sequence (draw_noise)
        loss      the cross-entropy on the hidden codes (loss_map), and beside it how far the decoded guess is from the
                  real picture in SigLIP 2's features (mgit_feature_weight; ai-toolkit's code_siglip loss)

    How it trains is ai-toolkit's ostris_mgit.get_llm_loss (Copyright Ostris, MIT)."""

    name = "ostris_mgit"
    label = "Ostris MGIT"
    modelspec = "ostris-mgit"
    lora_format = "comfy_ab"  # lora_A / lora_B at scale 1, as ai-toolkit writes them, under FILE_PREFIX's names
    FILE_PREFIX = "language_model."  # diffusion_model.language_model.layers.N...: ai-toolkit's names, ComfyUI's too
    n_blocks = 36
    GROUPS = {
        "q": ("self_attn.q_proj",), "k": ("self_attn.k_proj",), "v": ("self_attn.v_proj",), "o": ("self_attn.o_proj",),
        "ffn_up_gate": ("mlp.gate_proj", "mlp.up_proj"), "ffn_down": ("mlp.down_proj",),
    }
    target_groups = {"q": "attention query", "k": "attention key", "v": "attention value", "o": "attention out",
                     "ffn_up_gate": "feed-forward gate and up", "ffn_down": "feed-forward down"}
    default_targets = ARCH_DEFAULT_TARGETS["ostris_mgit"]
    supports_single_files = True  # the repo is one file: the transformer, the word table and the image tokenizer
    default_sample_steps, default_sample_cfg = ARCH_FULL_SAMPLE["ostris_mgit"]
    latent_tag = "_di16"
    size_multiple = 32  # an image token is 2 x 2 code positions
    reference_sigmas_exact = True  # the shares as drawn: no 1000-step rounding, no sigma range
    reference_exact_curriculum = True  # ... through the run's logit shift, timestep_shift and timestep_buckets
    velocity_target = False

    def __init__(self):
        from .mgit import loading

        self._loading = loading

    # ---- loading / encoding (rulztrainer.mgit.loading)
    def resolve_for_config(self, cfg):
        return self._loading.resolve_for_config(cfg)

    def _get_transformer(self, cfg, model_dir, device=None):
        return self._loading.get_transformer(cfg, model_dir, device)

    def get_vae(self, cfg, model_dir):
        # building a network draws random weights from torch's global stream before the file fills them, and the LoRA's
        # starting weights come from that stream: without the fork they depended on whether the caches were there
        with torch.random.fork_rng(devices=[]):
            return self._loading.get_vae(cfg, model_dir)

    def get_text_encoder(self, cfg, model_dir):
        return self._loading.get_text_encoder(cfg, model_dir)

    def load_any_transformer(self, path, device, quant="auto", models_dir="models"):
        return self._loading.load_any_transformer(path, device, quant, models_dir)

    def encode_prompt(self, text_encoder, tokenizer, prompt, max_length):
        return self._loading.encode_prompt(text_encoder, tokenizer, prompt, max_length)

    def pad_embeds(self, rows):
        return self._loading.pad_embeds(rows)

    def encode_images(self, vae, images):
        return self._loading.encode_images(vae, images)

    def decode_latents(self, vae, latents):
        return self._loading.decode_latents(vae, latents)

    def decode_latents_grad(self, vae, latents):
        refuse_without_velocity(self, "Decoding a predicted clean picture")  # (the feature loss decodes in loss_map)

    def grad_vae(self, vae):
        refuse_without_velocity(self, "Decoding a predicted clean picture")

    def model_kwargs(self, ref_latents):
        return {}  # what rides in `refs` here is the real pictures' features: the loss reads them, never the model

    def sample(self, model, pos_e, pos_m, neg_e, neg_m, **kw):
        from .mgit.sampler import sample

        return sample(model, pos_e, pos_m, neg_e, neg_m, **kw)

    def sample_options(self, cfg):
        return {"temperature": float(cfg.mgit_temperature), "temperature_end": float(cfg.mgit_temperature_end)}

    # ---- caches
    def wants_features(self, cfg):
        return float(cfg.mgit_feature_weight) > 0.0

    def feature_path(self, latent_path):
        return self._loading.features_path(latent_path)

    def feature_extractor(self, cfg, device):
        from .mgit.losses import FeatureLoss

        with torch.random.fork_rng(devices=[]):  # (see get_vae)
            return FeatureLoss(device).features

    def fetch_for_text_cache(self, cfg):
        """The checkpoint, whose word table tags the text cache, when it is not here yet."""
        if self._loading.local_weights_path(cfg) is None and cfg.model_path:
            self._loading.resolve_for_config(cfg)

    def check_sample_model(self, cfg, path):
        self._loading.check_sample_model(cfg, path)

    def latent_fingerprint(self, cfg, model_dir):
        return self._loading.tokenizer_fingerprint(self._loading.weights_path(cfg, model_dir))

    # ---- LoRA
    def lora_module_names(self, model, targets, blocks, include_text_embedder=False):
        from .lora import _is_linear_like

        block_set = None if blocks is None else {int(b) for b in blocks}
        in_block = [s for t in set(targets) for s in self.GROUPS.get(t, ())]
        return [name for name, module in model.named_modules()
                if name.startswith("layers.") and _is_linear_like(module) and _match_suffix(name, in_block)
                and (block_set is None or int(name.split(".")[1]) in block_set)]

    def lora_file_view(self, injected):
        return {self.FILE_PREFIX + name: module for name, module in injected.items()}

    @staticmethod
    def lora_module_name(name: str) -> str:
        """A LoRA file's module name (ComfyUI's and ai-toolkit's language_model.layers.N..., the checkpoint's own
        model.language_model.layers.N...) -> the model's layers.N...."""
        for prefix in ("base_model.model.", "diffusion_model.", "transformer.", "model.", MgitArch.FILE_PREFIX):
            name = name.removeprefix(prefix)
        return name

    def param_group_of(self, name):
        return "attn" if ".self_attn." in name else "mlp" if ".mlp." in name else "other"

    # ---- the hidden share and the loss
    def reference_sigmas(self, n, gen, tokens, logit_shift: float = 0.0, u=None, timestep_shift: float = 1.0, cfg=None):
        """ai-toolkit's recipe (ostris_mgit._train_code_mask): a uniform share of the codes is hidden, through
        timestep_shift, then each picture hides all of them with chance mgit_first_step_chance, the sampler's first
        step. That chance comes last, so neither a shift nor the curriculum changes how many pictures train it. The
        run's logit shift (likeness_curriculum, clean_share) acts on the uniform draw; `u`: timestep_buckets' draw
        instead of a fresh one."""
        from .trainer import _shift_logit

        s = _shift_logit(torch.rand(n, generator=gen) if u is None else u.float(), logit_shift)
        if timestep_shift != 1.0:
            s = timestep_shift * s / (1 + (timestep_shift - 1) * s)
        chance = float((cfg if cfg is not None else TrainConfig).mgit_first_step_chance)
        if chance > 0:
            s = torch.where(torch.rand(n, generator=gen) < chance, torch.ones_like(s), s)
        return s

    def reference_exact_note(self, cfg):
        chance = 100 * float(cfg.mgit_first_step_chance)
        if cfg.timestep_sampling != "reference":
            return [("info", f"timestep_sampling: {cfg.timestep_sampling} on {self.label} draws the share of a "
                             "picture's codes that is hidden. mgit_first_step_chance is not read: only reference, "
                             f"ai-toolkit's recipe, hides every code of {chance:g}% of the pictures")]
        out = []
        if cfg.sigma_min > 0.0 or cfg.sigma_max < 1.0:
            out.append(("warning", f"timestep_sampling: reference trains {self.label} on every share of hidden codes: "
                                   "sigma_min / sigma_max do not narrow it (use timestep_shift or the curriculum)"))
        out.append(("info", f"timestep_sampling: reference on {self.label}: a uniform share of each picture's codes is "
                            "hidden, through timestep_shift and the logit curriculum (likeness_curriculum, "
                            f"clean_share); then {chance:g}% of the pictures hide all of them "
                            "(mgit_first_step_chance)"))
        return out

    def resolution_mu(self, tokens):
        return 0.0  # a share of codes is the same at any picture size

    def loss_weight(self, cfg, sigma):
        return torch.ones_like(sigma)  # the map is already the mean over each picture's hidden codes

    def draw_noise(self, latents, gen):
        from .mgit.codes import draw_order

        return draw_order(latents.shape, gen)

    def noised(self, latents, noise, sigma):
        refuse_without_velocity(self, "Mixing noise into a picture")

    def corrupt(self, latents, noise, sigma):
        """(the codes with -1 on the hidden ones, fp32; no target: loss_map reads the codes themselves)."""
        from .mgit.codes import corrupt

        return corrupt(latents, noise, sigma), None

    def loss_tools(self, cfg, model_dir, device):
        """The frozen image tokenizer and SigLIP 2 for the feature loss; None when its weight is 0."""
        if not self.wants_features(cfg):
            return None
        from .mgit.losses import FeatureLoss

        with torch.random.fork_rng(devices=[]):  # (see get_vae)
            return self.get_vae(cfg, model_dir).to(device), FeatureLoss(device)

    def loss_map(self, cfg, model, pred, target, model_input, latents, noise, sigma, refs=None, tools=None):
        """(the cross-entropy map of mgit.losses.code_loss_map, mgit_feature_weight x each picture's feature loss or
        None). A picture with too few known codes (mgit_feature_cutoff) has 0 there, so the batch mean is ai-toolkit's
        mse x the share of the pictures that took part. Each picture is decoded on its own, because the trainer weights
        pictures one by one (a regularisation dataset, LoRA Isolation's pairs)."""
        from .mgit.codes import hidden_mask
        from .mgit.losses import code_loss_map, feature_rows, feature_term

        weight = float(cfg.mgit_feature_weight)
        if weight > 0 and (refs is None or tools is None):
            raise RuntimeError("the feature loss has no cached picture features or no frozen models to read them with")
        rows = feature_rows(model_input, float(cfg.mgit_feature_cutoff)).tolist() if weight > 0 else []
        sq, digits = code_loss_map(model, pred, model_input, latents, digits=any(rows))
        if weight <= 0:
            return sq, None
        extra = [sq.new_zeros(())] * len(rows)
        if digits is not None:
            vae, features = tools
            parts = digits.split(hidden_mask(model_input).flatten(1).sum(1).tolist())  # (in the pictures' order)
            for i, takes_part in enumerate(rows):
                if takes_part:
                    one = slice(i, i + 1)
                    term = feature_term(vae, features, model_input[one], latents[one], parts[i], refs[one],
                                        float(cfg.mgit_feature_cutoff)).term
                    extra[i] = weight * term.to(sq.device)
        return sq, torch.stack(extra)

    def reader(self):
        """The sweeps and the maps hide codes as the step does, and read the model's guesses (mgit.readings)."""
        from .mgit.readings import CodeReader

        return CodeReader()

    def calibration_sigma(self, cfg):
        # few enough hidden codes that the feature loss takes part: the decode with a gradient is the step's other peak
        return min(0.5, max(0.001, 0.95 * (1.0 - float(cfg.mgit_feature_cutoff))))

    def calibration_loss(self, cfg, model, pred, model_input, latents, refs=None, tools=None):
        sq, extra = self.loss_map(cfg, model, pred, None, model_input, latents, None, None, refs=refs, tools=tools)
        return sq.mean() if extra is None else sq.mean() + extra.mean()


_ARCHS["ostris_mgit"] = MgitArch
_cache: dict[str, Arch] = {}


def arch_by_name(name: str) -> Arch:
    if name not in _ARCHS:
        raise ValueError(f"Unknown model_arch {name!r}; choose one of {list(_ARCHS)}")
    if name not in _cache:
        _cache[name] = _ARCHS[name]()
    return _cache[name]


_FILE_ARCH_CACHE: dict[tuple, str | None] = {}


def _klein2_family_of_file(f) -> str:
    """A FLUX.2 diffusion file's family by the width of the text features it reads (txt_in, or diffusers'
    context_embedder): 7680 is Klein 4B's, anything else the 9B's (flux2.single_file refuses FLUX.2 dev by name)."""
    for k in f.keys():
        if k.split("diffusion_model.", 1)[-1] in ("txt_in.weight", "context_embedder.weight"):
            shape = tuple(f.get_slice(k).get_shape())
            return "flux2_klein4b" if len(shape) == 2 and shape[1] == 7680 else "flux2_klein"
    return "flux2_klein"


def arch_from_transformer_file(path: str) -> str | None:
    """The family a single diffusion-model file holds, read from its safetensors header (None: unknown, or the file
    cannot be read). Cached per path, size and modification time."""
    p = Path(path).expanduser()
    try:
        st = p.stat()
    except OSError:
        return None
    key = (str(p), st.st_size, st.st_mtime_ns)
    if key not in _FILE_ARCH_CACHE:
        found = None
        try:
            from safetensors import safe_open

            with safe_open(str(p), "pt") as f:
                names = {k.split("diffusion_model.", 1)[-1] for k in f.keys()}
                klein2 = _klein2_family_of_file(f)  # (9B or 4B, used if the keys say FLUX.2 Klein)
                from .anima.single_file import looks_like_anima

                looks_anima = looks_like_anima(f.keys())  # the LLM adapter + AdaLN cross-attention blocks: first
                from .wan22.single_file import looks_like_wan

                # any Wan DiT (2.1, A14B, I2V too) is read as the Wan family, so a path typed in the WebUI does not
                # throw; wan22.loading refuses the variants it cannot train by name (wan_family_problem)
                wan = looks_like_wan(f.keys())
                wan_family = None
                if wan:  # the 5B, or one expert of Wan 2.2 A14B (T2V 16 in-channels, I2V 36), by the header's shapes
                    from .wan22.single_file import wan_family_of_shapes

                    wan_family = wan_family_of_shapes({k: f.get_slice(k).get_shape() for k in f.keys()})
                zkind = None
                if "cap_pad_token" in names:  # Z-Image (Base / Turbo / De-Turbo) or Omni / Edit, by keys and shapes
                    from .zimage.single_file import zimage_kind

                    zkind = zimage_kind({k: f.get_slice(k).get_shape() for k in f.keys()})
            if {"model.code_in.weight", "model.code_proj.weight", "model.code_head.weight"} <= names:
                found = "ostris_mgit"  # (mgit.loading.looks_like_mgit's keys)
            elif looks_anima:
                found = "anima"
            elif wan:
                found = wan_family or "wan22_5b"  # (a variant nobody trains here stays the 5B's: refused by name on load)
            elif zkind == "zimage":
                found = "zimage"
            elif zkind == "zimage_omni":
                found = "zimage_omni"
            elif "txtfusion.projector.weight" in names or "text_fusion.projector.weight" in names:
                found = "krea2"
            elif "txt_in.text_norm.weight" in names and "modulation.1.weight" in names:
                found = "qwen_image21"
            elif "shared_block_modulation.weight" in names:
                found = "moss_image"
            elif "perceiver.latent_queries" in names:
                found = "fibo2"
            elif "early_stream_modulations.image.lin.weight" in names or \
                    "early_stream_modulations.image.linear.weight" in names:
                found = "flux3_klein"
            elif "double_stream_modulation_img.lin.weight" in names or \
                    "double_stream_modulation_img.linear.weight" in names:
                found = klein2
            elif "embed_image_indicator.weight" in names and "llm_cond_proj.weight" in names:
                found = "ideogram46" if "ref_latent_proj.weight" in names else "ideogram4"
            elif "patchify_proj.weight" in names and "audio_patchify_proj.weight" in names:
                found = "ltx2"  # LTX-2 (2.3; ltx2.loading refuses 2.0 and 2.5 by name and keys: ltx_family_problem)
            elif "video_patch_proj.weight" in names and "audio_patch_proj.weight" in names:
                found = "p_h3_image" if _is_ph3_dit(p) else "minimax_h3"
            elif "video_patch_proj.weight" in names and "condition_proj.weight" in names:
                found = "minimax_h3_image"  # H3's layout without the audio stream (ComfyUI's detection rule)
            elif "context_type_embedding" in names and "transformer_blocks.0.attn.add_q_proj.weight" in names:
                found = "pan2"
            elif "label_emb.0.0.weight" in names and any(n.startswith("input_blocks.") for n in names):
                found = "sdxl"  # the all-in-one checkpoint's UNet (ldm names; `model.diffusion_model.` stripped above)
        except Exception:  # noqa: BLE001
            found = None
        _FILE_ARCH_CACHE[key] = found
    if _FILE_ARCH_CACHE[key] == "zimage_omni":  # the Z-Image family, so a path typed in the WebUI does not throw;
        return "zimage"  # loading refuses it by name (zimage.loading.to_model_layout)
    return _FILE_ARCH_CACHE[key]


PH3_ADALN_TABLE = (4097, 16)  # P-H3-Image's pruned AdaLN curve table (Comfy-Org's H3 files: [1025, 8])


def _is_ph3_dit(path: Path) -> bool:
    """An H3-layout diffusion model that is P-H3-Image's: named so, or with its [4097, 16] AdaLN table."""
    from safetensors import safe_open

    from .config import family_named_in

    if family_named_in(path.name) == "p_h3_image":
        return True
    with safe_open(str(path), "pt") as f:
        for k in f.keys():
            if k.split("diffusion_model.", 1)[-1] == "adaln_t_table":
                return tuple(f.get_slice(k).get_shape()) == PH3_ADALN_TABLE
    return False


def guess_arch_name(cfg: TrainConfig) -> str:
    """The architecture a config refers to: model_arch when set, else the transformer file's own family (single
    files), else guessed from the model path or file names."""
    if cfg.model_arch and cfg.model_arch != "auto":
        return cfg.model_arch
    if cfg.model_source == "files" and cfg.transformer_file:
        found = arch_from_transformer_file(cfg.transformer_file)
        if found:
            return found
    return cfg.arch_name()


def get_arch(cfg: TrainConfig) -> Arch:
    return arch_by_name(guess_arch_name(cfg))


def is_ltx25_dir(model_dir: Path) -> bool:
    """A diffusers LTX-2.5 folder, whatever it is called: transformer_full/ with the LTX-2 transformer class and one of
    LTX-2.5's settings (no ff bias, prompt AdaLN, keyframe position embedding, perturbed attention), or a pipeline
    index that names Gemma 4 Unified."""
    try:
        tconf = json.loads((model_dir / "transformer_full" / "config.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return False
    if not isinstance(tconf, dict) or tconf.get("_class_name") != "LTX2VideoTransformer3DModel":
        return False
    if tconf.get("ff_bias") is False or any(tconf.get(k) for k in (
            "use_prompt_adaln_single", "use_keyframes_abs_pos_embedding", "perturbed_attn")):
        return True
    try:
        index = (model_dir / "model_index.json").read_text(encoding="utf-8")
    except OSError:
        return False
    return "Gemma4UnifiedForConditionalGeneration" in index


def _is_mgit_model(model_dir: Path) -> bool:
    """An Ostris MGIT model, whatever it is called: its one checkpoint file, or a folder that holds it at the top. The
    family has no transformer/config.json, so the file's own tensor names tell (its header alone is read)."""
    from .mgit.loading import find_weights, is_mgit_file

    if model_dir.is_file():
        return is_mgit_file(model_dir)
    try:
        return is_mgit_file(find_weights(model_dir))
    except (OSError, ValueError):
        return False


def detect_arch(cfg: TrainConfig, model_dir: Path | None) -> Arch:
    """The Arch for a resolved model directory (its transformer/config.json), falling back to the config's."""
    guessed = guess_arch_name(cfg)
    if model_dir is not None:
        tconf = {}
        try:
            tconf = json.loads((Path(model_dir) / "transformer" / "config.json").read_text(encoding="utf-8"))
            cls = tconf.get("_class_name")
        except (OSError, ValueError):
            cls = None
        if cls is None:  # SDXL's diffusers folder has unet/ where the others have transformer/
            try:
                ucls = json.loads((Path(model_dir) / "unet" / "config.json").read_text(encoding="utf-8")).get(
                    "_class_name")
            except (OSError, ValueError):
                ucls = None
            if ucls == "UNet2DConditionModel":
                cls = ucls
        if cls == "WanTransformer3DModel":
            image = bool(tconf.get("image_dim") or tconf.get("added_kv_proj_dim"))  # I2V / FLF2V: an image stream
            heads, head_dim = tconf.get("num_attention_heads"), tconf.get("attention_head_dim")
            if ((Path(model_dir) / "transformer_2" / "config.json").is_file() and tconf.get("num_layers") == 40
                    and tconf.get("in_channels") in (16, 36) and not image
                    and (not (heads and head_dim) or heads * head_dim == 5120)):
                # Wan 2.2 A14B: transformer/ the high-noise expert, transformer_2/ the low-noise one (a folder
                # without transformer_2/ is Wan 2.1 14B, refused below)
                from .wan22.single_file import wan_name_problem

                problem = wan_name_problem(Path(model_dir).name)  # (before 28.6 GB are read to find out)
                if problem is not None:
                    raise ValueError(problem)
                cls = "Wan22A14B" if tconf.get("in_channels") == 16 else "Wan22A14BI2V"
        if cls == "WanTransformer3DModel":
            if tconf.get("in_channels") != 48 or tconf.get("num_layers") != 30 or image:
                from .wan22.single_file import wan_family_problem
                channels = tconf.get("in_channels", 0)
                layers = tconf.get("num_layers", 0)
                facts = {"patch_embedding.weight": (1, channels)}
                facts.update({f"blocks.{i}.x": (1,) for i in range(layers)})
                if image:
                    facts["img_emb.proj.0.weight"] = (1,)
                raise ValueError(wan_family_problem(facts))
            cls = "Wan22TI2V5B"
        found = {"Wan22TI2V5B": "wan22_5b", "Wan22A14B": "wan22_14b", "Wan22A14BI2V": "wan22_14b_i2v",
                 "BriaFibo2Transformer2DModel": "fibo2", "Krea2Transformer2DModel": "krea2",
                 "MOSImageTransformer": "moss_image", "MOSSImageTransformer": "moss_image",
                 "QwenImage21Transformer2DModel": "qwen_image21",
                 "Flux3Transformer2DModel": "flux3_klein", "Flux2Transformer2DModel": "flux2_klein",
                 "Ideogram4Transformer2DModel": "ideogram4", "Ideogram46Transformer2DModel": "ideogram46",
                 "Ideogram4_6Transformer2DModel": "ideogram46", "Ideogram46Transformer": "ideogram46",
                 "MiniMaxH3Transformer3DModel": "minimax_h3", "MiniMaxH3DiTModel": "minimax_h3",
                 "MiniMaxH3ImageTransformer2DModel": "minimax_h3_image",
                 "PAN2Transformer3DModel": "pan2", "UNet2DConditionModel": "sdxl",
                 "ZImageTransformer2DModel": "zimage"}.get(cls)
        if cls is None and _is_mgit_model(Path(model_dir)):
            found = "ostris_mgit"
        if is_ltx25_dir(Path(model_dir)):
            found = "ltx25"  # transformer/ is the distilled DiT (LTX-2.3's class too): the trainable one is transformer_full/
        if found == "ideogram4":  # (Ideogram 4's class name with 4.6's reference weights in the shard index: 4.6)
            from .ideogram4.loading import dir_family

            found = dir_family(Path(model_dir)) or found
        if found == "flux2_klein" and tconf.get("joint_attention_dim") == 7680:
            found = "flux2_klein4b"  # Klein 4B reads Qwen3-4B's 3 x 2560 features; the 9B's are 12288
        if found in (None, "minimax_h3"):
            from .h3image.loading import is_h3_image_dir

            if is_h3_image_dir(Path(model_dir)):
                # MiniMaxAI's transformer/ is H3's own class (MiniMaxH3DiTModel) with audio_enabled false; a folder
                # with only transformer_diffusers/ has no transformer/config.json at all
                found = "minimax_h3_image"
        if found == "minimax_h3":
            from .ph3.loading import is_ph3_dir

            if is_ph3_dir(Path(model_dir)):
                found = "p_h3_image"  # the same transformer class: the pipeline index tells them apart
        if found and found != guessed:
            if cfg.model_arch not in ("", "auto"):
                raise ValueError(f"model_arch is {cfg.model_arch!r} but {model_dir} holds a {found} transformer")
            log.info("Model architecture detected: %s", found)
            guessed = found
    if cfg.model_source == "files" and cfg.transformer_file:
        found = arch_from_transformer_file(cfg.transformer_file)
        if found and found != guessed:  # guess_arch_name already follows the file unless model_arch is explicit
            raise ValueError(f"model_arch is {cfg.model_arch!r} but {cfg.transformer_file} holds a {found} model")
    return arch_by_name(guessed)
