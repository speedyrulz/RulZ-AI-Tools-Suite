"""The Stable Audio 3 stage: a LoRA or DoRA-rows adapter on the DiT, trained with the official objective.

Everything model-shaped lives here: the cache (SAME latents, the T5Gemma encoding of the prompt, the song's length),
the crops and inpainting masks as the official dataset and `DiffusionCondTrainingWrapper.training_step` make them, the
DiT call, the length-shifted timestep distribution, the two-part loss, sample renders and the exports. The training loop
(rulzmusic.core.loop) owns noise, x_t, the target, the optimizer and the checkpoints.

How one example is made (official code at github.com/Stability-AI/stable-audio-3, commit 4007b6f):

- `seconds_total` is the whole file's length, ceil(samples / 44100), whatever the crop (data/utils.py
  PadCrop_Normalized_T). It feeds the number conditioner (clamped to 0..384) and the timestep shift, whose sequence
  length is ceil(int(seconds_total * 44100) / 4096) (training/diffusion.py).
- A crop is at most `max_seconds` long (scripts/train_lora.py: `--duration`, default 380 s, rounded down to whole
  latent frames). A shorter song is padded to the crop length; the padding is masked except for a random silence
  extension: exponential with a 4 s mean, floored, at most the padding (training/utils.py
  create_augmented_padding_mask). The extension frames are SAME latents of silence, as the official pre-encoded
  dataset pads with `silence.npy`.
- The example here is cut after the extension: the masked tail is left out instead of being carried along. With
  flash-attn's varlen kernel (the official training setup) masked frames are removed from attention, so this is the
  same computation; it is also what the golden check compares (tools/sa3_golden.py).
- Inpainting masks: random segments / full mask / causal at [0.1, 0.8, 0.1] over the valid frames (models/inpainting.py,
  probabilities from train_lora.py). `frame_mask` marks the frames being generated (not context); `context_mask` marks
  the given frames. The official loss is mean(generated) + mean(context) (mask_loss_weight 1.0): `flow_loss`.
- Classifier-free guidance dropout zeroes the whole cross-attention input (prompt tokens and the seconds token); the
  global seconds embedding stays (models/dit.py).
"""
from __future__ import annotations

import contextlib
import gc
import logging
import math
import random
import re
from dataclasses import dataclass, field, replace
from functools import partial
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Callable

import numpy as np
import torch
from torch import nn
from torch.nn.utils import parametrize

from ...core.names import unique_names
from ...core.stage import CacheField, Stage
from ...core.window import Window
from ..acestep15.stage import (AUDIO_RULE, custom_caption, fingerprint, load_audio_stereo, mono_entry_current,
                               resolve_device, torch_dtype, weight_files)
from .vendor.models.conditioners import Conditioner

log = logging.getLogger("rulzmusic")

SAMPLE_RATE = 44100
DOWNSAMPLING = 4096  # audio samples per latent frame (SAME-S and SAME-L)
FRAME_RATE = SAMPLE_RATE / DOWNSAMPLING  # about 10.77 latent frames per second
LATENT_CHANNELS = 256
TEXT_TOKENS = 256
TEXT_DIM = 768
VARIANTS = ("small-music-base", "small-sfx-base", "medium-base")
ADAPTERS = ("lora", "dora-rows")
AUDIO_SOURCES = ("mix", "instrumental")
# model_config.json "sample_size" of each base model: the longest audio it generates (120.7 s and 380.4 s)
VARIANT_SAMPLE_SIZE = {"small-music-base": 5324800, "small-sfx-base": 5324800, "medium-base": 16777216}
SECONDS_MAX = 384  # the seconds_total conditioner's range is 0..384
SILENCE_EXTENSION_SECONDS = 4.0  # train_lora.py silence_extension_scale_seconds
MASK_TYPE_PROBABILITIES = (0.1, 0.8, 0.1)  # random segments, full mask, causal (train_lora.py inpainting_config)
MASK_LOSS_WEIGHT = 1.0  # train_lora.py: the context frames' mean loss is added with this weight
SILENCE_FRAMES = 256  # SAME frames of silence kept in each cache entry for the extension (tiled when longer)
DURATION_PADDING_SECONDS = 6.0  # StableAudioModel.generate duration_padding_sec
PROMPT_FORMAT = 1  # version of the caption -> prompt rule, part of the cache key
EXCLUDE_CONDITIONER = ("seconds_total",)  # the official exclude pattern that keeps the adapter off the conditioner
TEXT_FOLDER = "t5gemma-b-b-ul2"
BPM_MENTION = re.compile(r"\d\s*bpm\b", re.IGNORECASE)


def variant_max_seconds(variant: str) -> float:
    """The longest crop a variant takes: its model's sample_size in seconds (120.7 s Small, 380.4 s Medium)."""
    return VARIANT_SAMPLE_SIZE[variant] / SAMPLE_RATE


def crop_frames(max_seconds: float) -> int:
    """Latent frames of a crop of `max_seconds`, as train_lora.py rounds `--duration` down to whole frames."""
    return max(1, int(max_seconds * SAMPLE_RATE) // DOWNSAMPLING)


def effective_length(seconds_total: float) -> int:
    """The sequence length the timestep shift uses for a song (training_step's effective_seq_len)."""
    return int(math.ceil(int(seconds_total * SAMPLE_RATE) / DOWNSAMPLING))


@dataclass(frozen=True)
class SA3Files:
    """Local files of one base model: the repo folder, model_config.json (as read, and `model_config` with the
    T5Gemma conditioner pointed at the local `t5gemma-b-b-ul2` folder), model.safetensors, the text encoder folder and
    the licence."""

    variant: str
    root: Path
    config_path: Path
    ckpt_path: Path
    text_encoder_dir: Path
    license_path: Path
    model_config: dict = field(default_factory=dict, compare=False, hash=False)


@dataclass
class SA3Settings:
    """Settings of the Stable Audio 3 stage (the training loop's own settings live in LoopConfig)."""

    variant: str = "small-music-base"
    adapter: str = "lora"  # lora, or dora-rows (DoRA with a magnitude per output row, the official default)
    rank: int = 16
    alpha: float = 16.0
    dropout: float = 0.0
    include_conditioner: bool = False  # True: also adapt the seconds_total conditioner (the official default)
    targets: tuple[str, ...] = ()  # () = every Linear and Conv1d of the DiT (official); else official include patterns
    model_dtype: str = "bfloat16"
    device: str = "auto"
    max_seconds: float | None = None  # None = the variant's maximum (the official crop takes whole songs up to 380 s)
    audio_source: str = "mix"  # mix (full songs) or instrumental (.rulz_stems instrumental stem)
    loudness_lufs: float | None = None  # integrated loudness target (LUFS) before SAME; None leaves audio as is
    license_accepted: bool = False  # the Stability AI Community License, confirmed in the WebUI

    def __post_init__(self) -> None:
        if self.variant not in VARIANTS:
            raise ValueError(f"variant must be one of {', '.join(VARIANTS)}, not {self.variant!r}")
        if self.adapter not in ADAPTERS:
            raise ValueError(f"adapter must be lora or dora-rows, not {self.adapter!r}")
        if isinstance(self.rank, bool) or not isinstance(self.rank, int) or self.rank < 1:
            raise ValueError(f"rank must be a whole number of at least 1, not {self.rank!r}")
        if isinstance(self.alpha, bool) or not isinstance(self.alpha, (int, float)) or self.alpha <= 0:
            raise ValueError(f"alpha must be a positive number, not {self.alpha!r}")
        self.alpha = float(self.alpha)
        if not 0.0 <= float(self.dropout) < 1.0:
            raise ValueError(f"dropout must be within [0, 1), not {self.dropout!r}")
        self.include_conditioner = bool(self.include_conditioner)
        if isinstance(self.targets, str):
            self.targets = (self.targets,)
        self.targets = tuple(str(t) for t in self.targets if str(t).strip())
        limit = variant_max_seconds(self.variant)
        if self.max_seconds is None:
            self.max_seconds = limit
        if isinstance(self.max_seconds, bool) or not isinstance(self.max_seconds, (int, float)) \
                or self.max_seconds * SAMPLE_RATE < DOWNSAMPLING:
            raise ValueError(f"max_seconds must be a number of seconds (at least one latent frame), "
                             f"not {self.max_seconds!r}")
        if self.max_seconds > limit:
            log.info("max_seconds %.1f is above %s's maximum: %.1f s is used", self.max_seconds, self.variant, limit)
        self.max_seconds = float(min(self.max_seconds, limit))
        if self.audio_source not in AUDIO_SOURCES:
            raise ValueError(f"audio_source must be mix or instrumental, not {self.audio_source!r}")
        if self.loudness_lufs is not None:
            if isinstance(self.loudness_lufs, bool) or not isinstance(self.loudness_lufs, (int, float)):
                raise ValueError(f"loudness_lufs must be a number in LUFS, not {self.loudness_lufs!r}")
            from ...prep.loudness import LUFS_RANGE

            if not LUFS_RANGE[0] <= float(self.loudness_lufs) <= LUFS_RANGE[1]:
                raise ValueError(f"loudness_lufs must be between {LUFS_RANGE[0]:g} and {LUFS_RANGE[1]:g} LUFS, "
                                 f"not {self.loudness_lufs!r}")
            self.loudness_lufs = float(self.loudness_lufs)
        self.license_accepted = self.license_accepted is True

    def lora_config(self) -> dict[str, Any]:
        """The official `lora_config` (scripts/train_lora.py) of these settings, as the official loader reads it."""
        return {"rank": self.rank, "alpha": self.alpha, "adapter_type": self.adapter, "dropout": float(self.dropout),
                "include": list(self.targets) or None,
                "exclude": None if self.include_conditioner else list(EXCLUDE_CONDITIONER)}


def prompt_text(item: dict) -> str:
    """The prompt the text encoder reads for an item: the caption (with the dataset's custom tag), plus ", <bpm> BPM"
    when the item has a BPM the caption does not already state."""
    caption = custom_caption(str(item.get("caption") or ""), str(item.get("custom_tag") or ""),
                             str(item.get("tag_position") or "prepend")).strip()
    bpm = item.get("bpm")
    try:
        bpm_value = float(bpm) if bpm not in (None, "") else None
    except (TypeError, ValueError):
        bpm_value = None
    if bpm_value and bpm_value > 0 and not BPM_MENTION.search(caption):
        shown = f"{bpm_value:g}" if bpm_value != int(bpm_value) else str(int(bpm_value))
        caption = f"{caption}, {shown} BPM" if caption else f"{shown} BPM"
    return caption


class CachedPromptConditioner(Conditioner):
    """The `prompt` conditioner with the T5Gemma output read from the cache: the official T5GemmaConditioner after its
    encoder call (proj_out, then the learned padding embedding at padded tokens), with the same parameter names, so
    model.safetensors loads into it. `inputs` is a list of (hidden [256, 768], mask [256]) pairs."""

    def __init__(self, output_dim: int, max_length: int = TEXT_TOKENS, padding_mode: str = "zero",
                 project_out: bool = False, model_name: str = "google/t5gemma-b-b-ul2", **_ignored: Any) -> None:
        super().__init__(TEXT_DIM, output_dim, project_out=project_out, padding_mode=padding_mode)
        self.max_length = max_length

    def forward(self, inputs: list, device: Any) -> tuple[torch.Tensor, torch.Tensor]:
        hidden = torch.stack([h for h, _ in inputs]).to(device)
        mask = torch.stack([m for _, m in inputs]).to(device).to(torch.bool)
        if not isinstance(self.proj_out, nn.Identity):
            hidden = hidden.to(next(self.proj_out.parameters()).dtype)
        hidden = self.proj_out(hidden)
        return self.apply_padding(hidden, mask), mask


def build_model(model_config: dict) -> nn.Module:
    """The official ConditionedDiffusionModelWrapper of a model config (vendored factory) without the pretransform
    (SAME is the codec's) and with the prompt conditioner taking cached T5Gemma output."""
    from .vendor.factory import create_diffusion_cond_from_config

    return create_diffusion_cond_from_config(model_config, with_pretransform=False,
                                             conditioner_types={"t5gemma": CachedPromptConditioner})


def load_model(model_config: dict, ckpt_path: str | Path, dtype: torch.dtype) -> nn.Module:
    """The wrapper with the weights of model.safetensors (the pretransform tensors are not read), in `dtype`, frozen.
    Built in float32 and cast, as the official load_model does. A weight the checkpoint lacks is an error."""
    from safetensors import safe_open

    from .vendor.loading_utils import remap_state_dict_keys

    model = build_model(model_config)
    with safe_open(str(ckpt_path), framework="pt", device="cpu") as f:
        state = {k: f.get_tensor(k) for k in f.keys() if not k.startswith("pretransform.")}
    target = model.state_dict()
    state = remap_state_dict_keys(state, target)
    missing = sorted(set(target) - set(state))
    if missing:
        raise RuntimeError(f"{ckpt_path} lacks {len(missing)} weights of the model, for example {missing[:3]}")
    unexpected = sorted(set(state) - set(target))
    if unexpected:
        log.warning("%s: %d weights not used by the model, for example %s", ckpt_path, len(unexpected), unexpected[:3])
    model.load_state_dict({k: v for k, v in state.items() if k in target}, strict=True)
    return model.to(dtype).eval().requires_grad_(False)


MERGE_CACHE_MARGIN = 2 * 1024 ** 3  # bytes of VRAM that must stay free for the sampler beside the merged weights


def merged_weights_cache(net: nn.Module, device: torch.device):
    """A context in which every adapted weight of `net` is merged (W + B x A, DoRA's norms) once instead of at every
    sampler step; the adapters must not change inside it. It holds one merged copy of those weights (about 2.7 GB for
    Medium in bf16), so on CUDA it is used only when that fits with room to spare: a render on a tight card, beside the
    optimizer, must not run out of memory for it. torch's cache is global to the process."""
    lists = [plist for m in net.modules() if parametrize.is_parametrized(m) for plist in m.parametrizations.values()]
    if not lists:
        return contextlib.nullcontext()
    if device.type == "cuda":
        need = sum(p.numel() * p.element_size() for plist in lists for p in plist.parameters(recurse=False))
        free = (torch.cuda.mem_get_info(device)[0] + torch.cuda.memory_reserved(device)
                - torch.cuda.memory_allocated(device))
        if free < need + MERGE_CACHE_MARGIN:
            return contextlib.nullcontext()
    return parametrize.cached()


def inject_adapters(model: nn.Module, settings: SA3Settings) -> list[tuple[str, nn.Module]]:
    """Add the official LoRA / DoRA-rows parametrizations (vendored models/lora) to every Linear and Conv1d of the DiT
    (`model.model`), and to the conditioner when `include_conditioner` (its seconds_total Linear is the only such
    layer); `targets` are the official include patterns. Returns the (name, parametrization) pairs, the DiT's named
    as in the official file (`model.<path>`), the conditioner's as `conditioners.<path>`."""
    from .vendor.models.lora import LoRAParametrization, add_lora, get_lora_layers

    config = settings.lora_config()
    make = {"rank": settings.rank, "lora_alpha": settings.alpha, "adapter_type": settings.adapter,
            "lora_dropout_p": float(settings.dropout)}
    lora_config = {nn.Linear: {"weight": partial(LoRAParametrization.from_linear, **make)},
                   nn.Conv1d: {"weight": partial(LoRAParametrization.from_conv1d, **make)}}
    add_lora(model.model, lora_config, include=config["include"], exclude=config["exclude"])
    layers = list(get_lora_layers(model.model))
    if settings.include_conditioner:
        add_lora(model.conditioner, lora_config, include=config["include"], exclude=None)
        layers += [(name, p) for name, p in get_lora_layers(model.conditioner)]
    return layers


class StableAudio3Stage(Stage):
    """The DiT with an adapter; the T5Gemma encoder and SAME are only used to build the cache and for renders.

    The collaborators (`codec`, `text_encoder`, `tokenizer`, `model_factory`) are loaded from `files` on first use;
    passing them in replaces loading (tests, tools). `license_path` stands in for `files.license_path`."""

    objective = "flow"
    frame_rate = FRAME_RATE
    crop_multiple = 1
    supports_lyrics = False
    batch_size = 1  # train.check_loop_for_family refuses more; collate too

    def __init__(self, settings: SA3Settings | None = None, files: SA3Files | None = None, *, codec: Any = None,
                 text_encoder: Any = None, tokenizer: Any = None,
                 model_factory: Callable[[], nn.Module] | None = None, model_config: dict | None = None,
                 license_path: str | Path | None = None) -> None:
        self.settings = settings or SA3Settings()
        self.files = files
        self.codec = codec
        self._text_encoder = text_encoder
        self._tokenizer = tokenizer
        self._model_factory = model_factory
        self._model_config = model_config
        self.license_path = Path(license_path) if license_path is not None else None
        self.license_text: str | None = None  # from a delta file, when there are no model files
        self._silence: torch.Tensor | None = None
        # render captions already encoded: caption -> (hidden, mask) on the CPU, so the text encoder loads only for a
        # caption it has not seen (probe and sample captions repeat at every seed and every render step)
        self._render_prompts: dict[str, tuple[torch.Tensor, torch.Tensor]] = {}
        self.model: nn.Module | None = None
        self.lora_layers: list[tuple[str, nn.Module]] = []
        self.trained_settings: SA3Settings | None = None

    # ---- shape
    @property
    def max_seconds(self) -> float:  # type: ignore[override]
        return float(self.settings.max_seconds)

    @property
    def max_frames(self) -> int:
        return crop_frames(self.max_seconds)

    def model_config(self) -> dict:
        if self._model_config is not None:
            return self._model_config
        if self.files is not None:
            return self.files.model_config
        raise RuntimeError("no model config: pass `files` (Family.resolve) or a `model_config`")

    # ---- cache
    def fingerprints(self) -> dict[str, str]:
        """Producer fingerprints: SAME (inside model.safetensors) and the T5Gemma text encoder."""
        if self.files is None:
            return {"same": "unresolved", "text": "unresolved"}
        f, variant = self.files, self.files.variant
        text = f.text_encoder_dir
        return {
            "same": fingerprint([f.ckpt_path], variant, [f.config_path]),
            "text": fingerprint(weight_files(text), variant,
                                [text / n for n in ("config.json", "tokenizer.json", "tokenizer_config.json",
                                                    "tokenizer.model", "special_tokens_map.json")]),
        }

    def cache_settings(self) -> dict[str, Any]:
        """Stage settings that change what an encoded item holds; the CLI folds them into each entry's item key."""
        s = self.settings
        return {"prompt_format": PROMPT_FORMAT, "loudness_lufs": s.loudness_lufs, "audio_source": s.audio_source,
                "silence_frames": SILENCE_FRAMES, "codec_dtype": "float32", "codec_chunked": self.codec_chunked()}

    def codec_chunked(self) -> bool:
        """Whether SAME encodes in chunks: the model config's pretransform "chunked" (the codec's own flag when one
        was passed in)."""
        flag = getattr(self.codec, "chunked", None)
        if flag is not None:
            return bool(flag)
        try:
            return bool(self.model_config()["model"]["pretransform"].get("chunked", False))
        except RuntimeError:
            return False

    def cache_fields(self) -> list[CacheField]:
        fp = self.fingerprints()
        return [
            CacheField("latents", True, fp["same"]),
            CacheField("silence_latents", False, fp["same"]),
            CacheField("prompt_hidden", False, fp["text"]),
            CacheField("prompt_mask", False, fp["text"]),
        ]

    def entry_current(self, entry: dict, item: dict) -> bool:
        """Whether build_cache would still give this cached entry (with a loudness target a mono file's level was
        set anyway)."""
        return self.settings.loudness_lufs is not None or mono_entry_current(entry, item)

    def text_prompt(self, item: dict) -> str:
        return prompt_text(item)

    def sample_caption(self, item: dict) -> str:
        """The prompt a sample render uses for a dataset item: as training sees it."""
        return prompt_text(item)

    def build_cache(self, item: dict) -> dict[str, Any]:
        """Encode one item: {"audio_path" or "waveform" [C, S] at 44.1 kHz, "caption", "bpm", "custom_tag"}. Returns
        "latents" [T, 256], "silence_latents" [256, 256], "prompt_hidden" [256, 768], "prompt_mask" [256] (bool),
        "song_length" (frames), "song_samples" and "seconds_total" (ceil of the song's seconds)."""
        s = self.settings
        wave = item.get("waveform")
        if wave is None:
            wave = load_audio_stereo(item["audio_path"], SAMPLE_RATE)
        wave = torch.as_tensor(wave).float()
        if wave.ndim == 1:
            wave = wave.unsqueeze(0)
        if wave.shape[0] == 1:
            wave = wave.expand(2, -1)
        wave = wave[:2]
        if s.loudness_lufs is not None:
            from ...prep.loudness import match_loudness

            matched, _ = match_loudness(np.ascontiguousarray(wave.detach().cpu().numpy(), dtype=np.float32),
                                        SAMPLE_RATE, s.loudness_lufs)
            wave = torch.from_numpy(np.ascontiguousarray(matched, dtype=np.float32))
        samples = int(wave.shape[-1])
        if samples < 1:
            raise ValueError(f"no audio in {item.get('audio_path', 'the item')}")
        with torch.no_grad():
            latents = self.get_codec().encode(wave)[0]  # [T, 256]
            hidden, mask = self.encode_prompts([self.text_prompt(item)])
        return {
            "latents": latents.float().cpu().contiguous(),
            "silence_latents": self.silence_latents(),
            "prompt_hidden": hidden[0].float().cpu().contiguous(),
            "prompt_mask": mask[0].bool().cpu(),
            "song_length": int(latents.shape[0]),
            "song_samples": samples,
            "seconds_total": int(math.ceil(samples / SAMPLE_RATE)),
            "audio_rule": AUDIO_RULE,
        }

    def get_codec(self):
        if self.codec is None:
            if self.files is None:
                raise RuntimeError("no files: pass `files` (Family.resolve) or a `codec`")
            from .family import StableAudio3Codec

            self.codec = StableAudio3Codec(self.files.config_path, self.files.ckpt_path, device=self.settings.device)
        return self.codec

    def silence_latents(self) -> torch.Tensor:
        """SAME latents of digital silence, [SILENCE_FRAMES, 256] float32 on the CPU (computed once)."""
        if self._silence is None:
            zeros = torch.zeros(2, SILENCE_FRAMES * DOWNSAMPLING)
            with torch.no_grad():
                self._silence = self.get_codec().encode(zeros)[0].float().cpu().contiguous()
        return self._silence

    def _tokenizer_and_text_encoder(self, device: torch.device):
        if self._tokenizer is None or self._text_encoder is None:
            if self.files is None:
                raise RuntimeError("no files: pass `files` (Family.resolve) or a tokenizer and text_encoder")
            from transformers import AutoConfig, AutoTokenizer, T5GemmaEncoderModel
            from transformers.utils import logging as hf_logging

            folder = str(self.files.text_encoder_dir)
            log.info("loading the T5Gemma text encoder from %s", folder)
            self._tokenizer = AutoTokenizer.from_pretrained(folder)
            config = AutoConfig.from_pretrained(folder)
            config.is_encoder_decoder = False  # as the official T5GemmaConditioner loads it
            # the folder holds the whole encoder-decoder: the decoder weights are expected to be left out, so the
            # load report listing them is silenced, as the official conditioner silences it
            previous = hf_logging.get_verbosity()
            hf_logging.set_verbosity_error()
            try:
                model = T5GemmaEncoderModel.from_pretrained(folder, config=config)
            finally:
                hf_logging.set_verbosity(previous)
            self._text_encoder = model.eval().requires_grad_(False)
        self._text_encoder.to(device)
        return self._tokenizer, self._text_encoder

    def encode_prompts(self, prompts: list[str], device: torch.device | None = None
                       ) -> tuple[torch.Tensor, torch.Tensor]:
        """T5Gemma's last hidden state [B, 256, 768] and attention mask [B, 256] (bool) of each prompt, tokenized as
        the official conditioner does (truncated and padded to 256 tokens)."""
        device = device or resolve_device(self.settings.device)
        tokenizer, encoder = self._tokenizer_and_text_encoder(device)
        encoded = tokenizer(prompts, truncation=True, max_length=TEXT_TOKENS, padding="max_length",
                            return_tensors="pt")
        ids = encoded["input_ids"].to(device)
        mask = encoded["attention_mask"].to(device).to(torch.bool)
        with torch.no_grad():
            hidden = encoder(input_ids=ids, attention_mask=mask)["last_hidden_state"]
        return hidden, mask

    def render_prompt(self, caption: str, device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
        """`encode_prompts([caption])` for a render, kept on the CPU per caption: a caption seen before is not encoded
        again (T5Gemma in eval mode gives the same output for the same text), so the text encoder is loaded only for a
        new caption."""
        cached = self._render_prompts.get(caption)
        if cached is None:
            hidden, mask = self.encode_prompts([caption], device)
            cached = (hidden.detach().cpu(), mask.detach().cpu())
            self._render_prompts[caption] = cached
        return cached[0].to(device), cached[1].to(device)

    def release_encoders(self, keep_codec: bool = False) -> None:
        """Drop the text encoder and SAME after caching (the trainable model, if loaded, stays). `keep_codec` (after a
        render set) moves SAME to system RAM instead of dropping it, so the next set does not read it from disk again."""
        if self.files is not None:
            self._text_encoder = self._tokenizer = None
        if self.codec is not None:
            if keep_codec and hasattr(self.codec, "offload"):
                self.codec.offload()
            elif hasattr(self.codec, "release"):
                self.codec.release()
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    # ---- model
    def _build_model(self, settings: SA3Settings) -> nn.Module:
        if self._model_factory is not None:
            return self._model_factory()
        if self.files is None:
            raise RuntimeError("no files: pass `files` (Family.resolve) or a `model_factory`")
        return load_model(self.model_config(), self.files.ckpt_path, torch_dtype(settings.model_dtype))

    def load_trainable(self, cfg: Any = None) -> dict[str, nn.Module]:
        """The DiT wrapper with every base weight frozen and the official adapter added. `cfg` may carry rank / alpha /
        dropout / adapter / include_conditioner / targets to override the stage's settings. The adapter is built
        on the training device from the frozen weights (DoRA's magnitude is their row norm) and stays float32."""
        s = self.settings
        keys = ("rank", "alpha", "dropout", "adapter", "include_conditioner", "targets")
        overrides = {k: (cfg.get(k) if isinstance(cfg, dict) else getattr(cfg, k, None)) for k in keys}
        if isinstance(overrides.get("targets"), list):
            overrides["targets"] = tuple(overrides["targets"])
        s = replace(s, **{k: v for k, v in overrides.items() if v is not None})
        model = self._build_model(s)
        model.requires_grad_(False)
        model.eval()
        model.to(resolve_device(s.device))
        from . import finetune as ft

        if ft.finetune_enabled(cfg):  # full fine-tune: the bare frozen model, no parametrizations
            self.lora_layers = []
            self._finetune_mode = True
            self.model = model
            self.trained_settings = s
            log.info("fine-tune: %s loaded frozen in %s, no adapter added", s.variant, s.model_dtype)
            return {"dit": model}
        self._finetune_mode = False
        self.lora_layers = inject_adapters(model, s)
        if not self.lora_layers:
            raise ValueError(f"no layer matches the adapter targets {tuple(s.targets)}")
        log.info("adapter: %s rank %d alpha %g on %d layers", s.adapter, s.rank, s.alpha, len(self.lora_layers))
        self.model = model
        self.trained_settings = s
        return {"dit": model}

    # ---- examples
    def make_example(self, cached: dict, window: Window, rng: np.random.Generator, drop_cond: bool) -> dict:
        """Crop to the window, add the silence extension, and draw the official inpainting mask (see the module
        docstring). With `drop_cond` the example uses the official null conditioning (zeroed cross-attention)."""
        from .vendor.models.inpainting import random_inpaint_mask

        latents = cached["latents"][window.start:window.end].float()
        room = max(0, self.max_frames - latents.shape[0])  # the padding a crop of max_frames would carry
        scale = SILENCE_EXTENSION_SECONDS * SAMPLE_RATE / DOWNSAMPLING
        extension = min(int(rng.exponential(scale)), room)
        if extension:
            silence = cached["silence_latents"].float()
            silence = silence.repeat(-(-extension // silence.shape[0]), 1)[:extension]
            latents = torch.cat([latents, silence], dim=0)
        length = latents.shape[0]
        draws = random.Random(int(rng.integers(0, 2 ** 63 - 1)))
        _, inpaint = random_inpaint_mask(latents.T.unsqueeze(0), padding_masks=torch.ones(1, length),
                                         mask_type_probabilities=list(MASK_TYPE_PROBABILITIES), mask_padding=True,
                                         rng=draws)
        inpaint = inpaint[0, 0]  # [T]: 1 where the frame is given as context, 0 where it is generated
        return {"latents": latents, "inpaint_mask": inpaint, "frame_mask": inpaint == 0, "context_mask": inpaint != 0,
                "prompt_hidden": cached["prompt_hidden"], "prompt_mask": cached["prompt_mask"].bool(),
                "seconds_total": float(cached["seconds_total"]), "drop_cond": bool(drop_cond)}

    def collate(self, examples: list[dict]) -> dict[str, Any]:
        """One example per batch, as upstream trains LoRAs (batch 1). `frame_mask` marks the generated frames that
        count in the loss, `context_mask` the given ones (see `flow_loss`)."""
        if len(examples) != 1:
            raise ValueError("stableaudio3 trains with batch_size 1 (each example has its own length); raise "
                             "grad_accum instead")
        e = examples[0]
        return {
            "latents": e["latents"].unsqueeze(0),
            "frame_mask": e["frame_mask"].unsqueeze(0),
            "context_mask": e["context_mask"].unsqueeze(0),
            "inpaint_mask": e["inpaint_mask"].unsqueeze(0),
            "prompt_hidden": e["prompt_hidden"].unsqueeze(0),
            "prompt_mask": e["prompt_mask"].unsqueeze(0),
            "seconds_total": torch.tensor([e["seconds_total"]], dtype=torch.float32),
            "drop_cond": torch.tensor([e["drop_cond"]]),
        }

    # ---- flow
    def conditioning(self, model: nn.Module, prompt_hidden: torch.Tensor, prompt_mask: torch.Tensor,
                     seconds: list[float], device: torch.device) -> dict[str, Any]:
        """The conditioner outputs the official MultiConditioner gives for these prompts and lengths."""
        conditioners = model.conditioner.conditioners
        return {"prompt": conditioners["prompt"](list(zip(prompt_hidden, prompt_mask)), device),
                "seconds_total": conditioners["seconds_total"]([float(x) for x in seconds], device)}

    def _finetune_amp(self, device: torch.device):
        """A fine-tune leaves the frozen layers (the two Conv1d among them) in the model dtype, while the layers of the
        active window have float32 weights: run the DiT in the model dtype so a float32 input meets bf16."""
        dt = torch_dtype(self.trained_settings.model_dtype) if self.trained_settings is not None else torch.float32
        return (torch.autocast(device_type=device.type, dtype=dt)
                if getattr(self, "_finetune_mode", False) and dt != torch.float32 else contextlib.nullcontext())

    def predict(self, nets: dict[str, nn.Module], batch: dict[str, Any], x_t: torch.Tensor,
                t: torch.Tensor) -> torch.Tensor:
        """The official DiT call of training_step (rectified flow): x_t [B, T, 256] in, the predicted velocity
        [B, T, 256] float32 out. The inpainting mask and the masked clean latents are the local conditioning."""
        model = nets["dit"]
        device = x_t.device
        cond = self.conditioning(model, batch["prompt_hidden"], batch["prompt_mask"],
                                 batch["seconds_total"].tolist(), device)
        mask = batch["inpaint_mask"].to(device).float().unsqueeze(1)  # [B, 1, T]
        clean = batch["latents"].to(device).float().transpose(1, 2)
        cond["inpaint_mask"] = [mask]
        cond["inpaint_masked_input"] = [clean * mask]
        inputs = model.get_conditioning_inputs(cond)
        drop = batch.get("drop_cond")
        if drop is not None and bool(drop.any()):
            keep = ~drop.to(device).bool().view(-1, 1, 1)
            inputs["cross_attn_cond"] = torch.where(keep, inputs["cross_attn_cond"],
                                                    torch.zeros_like(inputs["cross_attn_cond"]))
        with self._finetune_amp(device):
            out = model.model(x_t.transpose(1, 2), t, **inputs, cfg_dropout_prob=0.0, padding_mask=None)
        return out.float().transpose(1, 2)

    @staticmethod
    def make_optimizer(params: list[torch.nn.Parameter], lr: float) -> torch.optim.Optimizer:
        """The official LoRA optimizer: AdamW with betas (0.9, 0.95) and weight decay 0.01."""
        return torch.optim.AdamW(params, lr=lr, betas=(0.9, 0.95), weight_decay=0.01)

    def flow_loss(self, pred: torch.Tensor, target: torch.Tensor, batch: dict[str, Any]) -> torch.Tensor:
        """The official training loss: the mean over the generated frames plus MASK_LOSS_WEIGHT times the mean over
        the context frames (training_step with mask_padding_attention and mask_loss_weight 1.0). The loop's
        masked_mse over `frame_mask` is the first part alone; the two agree when the example has no context."""
        from .vendor.training_utils import compute_masked_loss

        mse = ((pred.float() - target.float()) ** 2).transpose(1, 2)  # [B, C, T]
        signal = batch["frame_mask"].to(mse.device).bool()
        loss, _, _ = compute_masked_loss(mse, signal, True, MASK_LOSS_WEIGHT)
        context = batch["context_mask"].to(mse.device).bool()
        counts = context.sum(dim=1) * mse.shape[1]
        if MASK_LOSS_WEIGHT > 0 and counts.sum() > 0:
            values = torch.where(context.unsqueeze(1), mse, 0.0)
            loss = loss + (values.sum(dim=(1, 2)) / (counts + 1e-8)).mean() * MASK_LOSS_WEIGHT
        return loss

    def _dist_shift(self):
        from .vendor.models.diffusion import ConditionedDiffusionModelWrapper

        if self.model is not None and getattr(self.model, "dist_shift", None) is not None:
            return self.model.dist_shift
        try:
            options = self.model_config()["model"]["diffusion"].get("distribution_shift_options")
        except RuntimeError:
            options = None
        return ConditionedDiffusionModelWrapper._create_dist_shift(
            options or {"type": "full", "min_length": 256, "max_length": 4096})

    def reference_timesteps(self, n: int, gen: torch.Generator, batch: dict[str, Any] | None = None
                            ) -> torch.Tensor:
        """The official training timesteps: trunc_logit_normal, flipped (t = 1 - s), then shifted by each song's
        length, ceil(int(seconds_total * 44100) / 4096) frames (DistributionShift, 256..4096). Without a batch the
        length of a full crop (`max_seconds`) is used. Every draw comes from `gen`."""
        from .vendor.inference.sampling import truncated_logistic_normal_rescaled

        t = 1 - truncated_logistic_normal_rescaled(n, generator=gen)
        if batch is not None and batch.get("seconds_total") is not None:
            seconds = [float(x) for x in torch.as_tensor(batch["seconds_total"]).flatten().tolist()]
        else:
            seconds = [self.max_seconds]
        if len(seconds) == 1 and n != 1:
            seconds = seconds * n
        if len(seconds) != n:
            raise ValueError(f"{n} timesteps for {len(seconds)} songs")
        lengths = torch.tensor([effective_length(s) for s in seconds])
        return self._dist_shift().shift(t, lengths).float()

    # ---- sample renders
    def _reloadable(self) -> bool:
        return self.files is not None

    def render(self, nets: dict[str, nn.Module], prompts: list[dict], seconds: float, seed: int, steps: int,
               guidance: float, out_dir: str | Path, step: int):
        """Render each prompt, one at a time: a generator of {"step", "name", "path", "seconds"}, one per prompt as
        its file is written (closing the generator runs the clean-up). See `_render`."""
        return self._render(nets, prompts, seconds, seed, steps, guidance, out_dir, step)

    def set_strength(self, value: float) -> None:
        """The adapter's strength for renders (the official parametrizations' lora_strength: W + s x delta, and for
        DoRA the same blend inside the norm; 0 is the base model). 1.0 is how it trains."""
        for _, layer in self.lora_layers:
            layer.lora_strength.fill_(float(value))

    def render_all(self, *args, **kwargs) -> list[dict]:
        return list(self._render(*args, **kwargs))

    def adapted_wave(self, model: nn.Module, caption: str, seconds: float, seed: int, steps: int,
                     guidance: float, device: torch.device) -> torch.Tensor:
        """One render with the base model's sampler, as StableAudioModel.generate's prompt path: the adapted sample
        size (seconds + 6 s, aligned), seeded noise, the euler sampler over the sampling schedule, APG guidance with
        rescale, no inpainting. Returns 44.1 kHz stereo [2, S] float32 on the CPU, cut to `seconds`."""
        from .vendor.inference.sampling import sample_diffusion

        config = self.model_config()
        dtype = next(model.model.parameters()).dtype
        sample_size = int(config.get("sample_size", VARIANT_SAMPLE_SIZE[self.settings.variant]))
        target = int((float(seconds) + DURATION_PADDING_SECONDS) * SAMPLE_RATE)
        target = -(-target // DOWNSAMPLING) * DOWNSAMPLING
        encoder = config["model"]["pretransform"]["config"]["encoder"]["config"]
        align = DOWNSAMPLING * (encoder.get("chunk_size", 32) // encoder["strides"][0])
        target = min(-(-target // align) * align, sample_size)
        length = target // DOWNSAMPLING
        torch.manual_seed(int(seed))
        noise = torch.randn([1, model.io_channels, length], device=device)
        hidden, mask = self.render_prompt(caption, device)
        conditioning = [{"prompt": caption, "seconds_total": float(seconds)}]
        tensors = self.conditioning(model, hidden.float(), mask, [float(seconds)], device)
        tensors["inpaint_mask"] = [torch.zeros(1, 1, length, device=device)]
        tensors["inpaint_masked_input"] = [torch.zeros(1, model.io_channels, length, device=device)]
        inputs = {k: v.type(dtype) if v is not None else v for k, v in model.get_conditioning_inputs(tensors).items()}
        # (only the sampling: the merged weights are gone before SAME decodes)
        with self._finetune_amp(device), merged_weights_cache(model.model, device):
            latents = sample_diffusion(
                model=model.model, noise=noise.type(dtype), cond_inputs=inputs, diffusion_objective="rectified_flow",
                steps=int(steps), cfg_scale=float(guidance), conditioning=conditioning, sample_rate=SAMPLE_RATE,
                pretransform=SimpleNamespace(downsampling_ratio=DOWNSAMPLING), mask_padding_attention=True,
                use_effective_length_for_schedule=True, headroom_seconds=DURATION_PADDING_SECONDS,
                dist_shift=model.sampling_dist_shift, batch_cfg=True, rescale_cfg=True, apg_scale=1.0,
                disable_tqdm=True, decode=False)
        wave = self.get_codec().decode(latents.float().transpose(1, 2))[0]
        return wave[:, : int(float(seconds) * SAMPLE_RATE)]

    def _render(self, nets: dict[str, nn.Module], prompts: list[dict], seconds: float, seed: int, steps: int,
                guidance: float, out_dir: str | Path, step: int):
        """Render each prompt with the adapter as it is now (nothing merged) and write 44.1 kHz stereo WAVs to
        `out_dir/step-NNNNNN/<name>.wav`. `prompts` are dicts with `name` and `caption` (lyrics are not used).
        Captions are encoded once per stage (`render_prompt`): the text encoder loads only when the set has a caption
        not seen before and is freed before rendering; SAME is moved to system RAM after the set (its VRAM freed, the
        next set moves it back without reading the model file). Both only when they can be loaded again. The caller
        puts the nets in
        eval mode (rulzmusic.core.loop.eval_mode, which also restores the random number generators)."""
        import soundfile as sf

        model = nets["dit"]
        device = next(p for p in model.model.parameters()).device
        folder = Path(out_dir) / f"step-{step:06d}"
        folder.mkdir(parents=True, exist_ok=True)
        try:
            with torch.no_grad():
                new = [c for c in dict.fromkeys(str(p.get("caption") or "") for p in prompts)
                       if c not in self._render_prompts]
                for caption in new:  # every new caption of the set while the text encoder is loaded
                    self.render_prompt(caption, device)
                if new and self._reloadable():  # not needed again until a caption it has not seen
                    self._text_encoder = self._tokenizer = None
                    gc.collect()
                    if torch.cuda.is_available():
                        torch.cuda.empty_cache()
                for prompt, name in zip(prompts, unique_names([p.get("name") for p in prompts])):
                    wave = self.adapted_wave(model, str(prompt.get("caption") or ""), seconds, seed, steps,
                                             guidance, device)
                    path = folder / f"{name}.wav"
                    sf.write(str(path), wave.T.numpy(), SAMPLE_RATE)
                    yield {"step": int(step), "name": name, "path": str(path),
                           "seconds": round(wave.shape[-1] / SAMPLE_RATE, 2)}
        finally:
            if self._reloadable():
                self.release_encoders(keep_codec=True)

    # ---- export
    def export_run(self, out_dir: Path, name: str, meta: dict) -> dict[str, Path]:
        """Write the run's adapter: `<name>.safetensors` (ComfyUI), `<name>_sa3.safetensors` (official, with
        `lora_config`), `<name>.NOTICE.txt` and `<name>.LICENSE.md`. Returns {"lora", "sa3_lora", "notice",
        "license"}."""
        from . import export

        if self.model is None or not self.lora_layers:
            raise ValueError("nothing to export: no adapter has been added (load_trainable first)")
        settings = self.trained_settings or self.settings
        tensors = export.live_state_dict(self.model, settings)
        baked = export.live_baked_norms(self.model, settings)
        shapes = export.live_weight_ndims(self.model)
        norms = export.live_row_norms(self.model) if settings.adapter == "dora-rows" else None
        return export.write_exports(Path(out_dir), name, tensors, baked, shapes, settings, meta,
                                    self.license_file(), norms)

    # ---- full fine-tune (M10)
    def finetune_supported(self) -> bool:
        return True

    def finetune_targets(self, nets: dict) -> tuple[dict[str, nn.Module], list[tuple[str, str]], Any]:
        """Roots {"model": model.model, "conditioner": model.conditioner (only with include_conditioner)}, the
        ordered slots of the bare Linear layers the official LoRA selection (settings.targets) picks, and the
        identity (family, variant, checkpoint header hash + variant + precision). Conv1d layers are skipped and
        counted in the log. Call it after load_trainable in fine-tune mode."""
        from . import finetune as ft

        model = nets["dit"]
        settings = self.trained_settings or self.settings
        roots, slots, skipped = ft.discover(model, settings)
        if not slots:
            raise ft.FineTuneError(f"no Linear layer matches the fine-tune targets {tuple(settings.targets)}")
        weights = sum(roots[r].get_submodule(n).weight.numel() for r, n in slots)
        log.info("fine-tune targets: %d Linear layers (%.1fM weights) in %s; %d Conv1d layer(s) skipped",
                 len(slots), weights / 1e6, "+".join(roots), skipped)
        ckpt = self.files.ckpt_path if self.files is not None else None
        return roots, slots, ft.identity(settings, ckpt)

    def finetune_reserve_bytes(self, cfg: Any = None) -> int:
        """An ESTIMATE (see finetune.reserve_bytes): activations of the longest crop, the encoders a render keeps
        resident, a margin."""
        from . import finetune as ft

        try:
            config = self.model_config()
        except RuntimeError:
            config = None
        return ft.reserve_bytes(self.trained_settings or self.settings, config, self.max_frames)

    def finetune_export(self, factors: dict, out_dir: Path, name: str, *, step: int, final: bool, partial: bool,
                        meta: dict) -> list[Path]:
        """One plain LoRA per rank (ComfyUI file, official `_sa3` file, notice, licence), named
        `<name>-ft-r<rank>` or `<name>-ft-step<NNNNNN>-r<rank>`; works without a loaded model."""
        from . import finetune as ft

        return ft.export_factors(factors, Path(out_dir), name, step=step, final=final, partial=partial, meta=meta,
                                 settings=self.trained_settings or self.settings, license_path=self._license_or_none(),
                                 license_text=self.license_text)

    def _license_or_none(self) -> Path | None:
        path = self.license_path if self.license_path is not None else (
            self.files.license_path if self.files is not None else None)
        return Path(path) if path is not None and Path(path).is_file() else None

    def finetune_license_text(self) -> str | None:
        """The licence text, for the delta file (so a later extraction needs no model files); None when unknown."""
        path = self._license_or_none()
        return path.read_text(encoding="utf-8") if path is not None else self.license_text

    def use_delta_metadata(self, meta: dict) -> None:
        """Offline extraction: take what the delta file stored (the licence text)."""
        if meta.get("license_text"):
            self.license_text = meta["license_text"]

    def license_file(self) -> Path:
        path = self.license_path if self.license_path is not None else (
            self.files.license_path if self.files is not None else None)
        if path is None or not Path(path).is_file():
            raise FileNotFoundError(f"the Stability AI Community License file is missing ({path}); it is copied "
                                    "beside every export")
        return Path(path)


def tiny_model_config(medium_like: bool = False, latent_dim: int = 16, text_tokens: int = 8) -> dict:
    """A model_config.json of the official structure with tiny widths, for tests and tools (no weights exist for it).
    `medium_like` copies the Medium differences: differential attention in the DiT, SAME-L's sliding windows and
    default chunking, and the [0.1, 0.8, 0.1] mask probabilities."""
    same = {"in_channels": 512, "channels": 8, "c_mults": [2], "strides": [16], "latent_dim": latent_dim,
            "transformer_depths": [1], "differential": True, "dim_heads": 16, "variable_stride": True,
            "use_flash": True, "mask_noise": 0.0, "checkpointing": False}
    if medium_like:
        encoder = {**same, "use_snake": False, "use_dilated_conv": False, "conformer": False, "layer_scale": False,
                   "conv_bias": False, "enable_inner_layer_dropout": False, "sliding_window": [1, 1]}
        encoder["mask_noise"] = 0.001  # as SAME-L: the encoder and decoder add noise to their new tokens
        decoder = {**encoder, "in_channels": None, "out_channels": 512, "sinusoidal_blocks": [1], "mask_noise": 0.1}
    else:
        encoder = {**same, "mapping_style": "none", "dyt": True, "chunk_size": 32, "chunk_midpoint_shift": True,
                   "conv_mapping": False}
        decoder = {**encoder, "in_channels": None, "out_channels": 512, "sinusoidal_blocks": [0],
                   "conv_mapping": True, "freeze_backbone": False, "mask_noise": 0.01}  # SAME-S: decoder only
    decoder.pop("in_channels")
    return {
        "model_type": "diffusion_cond_inpaint",
        "sample_size": 5324800,
        "sample_rate": SAMPLE_RATE,
        "audio_channels": 2,
        "model": {
            "pretransform": {"type": "autoencoder", "iterate_batch": False, "chunked": True, "config": {
                "pretransform": {"type": "patched", "config": {"patch_size": 256, "channels": 2}},
                "encoder": {"type": "taae_v2", "config": encoder},
                "decoder": {"type": "taae_v2", "config": decoder},
                "bottleneck": {"type": "softnorm", "config": {"dim": latent_dim, "noise_augment_dim": 0,
                                                              "noise_regularize": True, "auto_scale": True,
                                                              "freeze": True}},
                "latent_dim": latent_dim, "downsampling_ratio": DOWNSAMPLING, "io_channels": 2}},
            "conditioning": {"configs": [
                {"id": "prompt", "type": "t5gemma", "config": {"max_length": text_tokens, "padding_mode": "learned",
                                                               "repo_id": "stabilityai/stable-audio-3-small-music",
                                                               "subfolder": TEXT_FOLDER}},
                {"id": "seconds_total", "type": "number", "config": {"min_val": 0, "max_val": SECONDS_MAX,
                                                                     "fourier_features_type": "expo"}}],
                "cond_dim": TEXT_DIM},  # as in the real configs: the prompt conditioner's proj_out is Identity
            "diffusion": {
                "cross_attention_cond_ids": ["prompt", "seconds_total"], "global_cond_ids": ["seconds_total"],
                "local_add_cond_ids": ["inpaint_mask", "inpaint_masked_input"], "type": "dit",
                "diffusion_objective": "rectified_flow", "use_effective_length_for_schedule": True,
                "mask_padding_attention": True,
                "distribution_shift_options": {"type": "full", "min_length": 256, "max_length": 4096},
                "config": {"io_channels": latent_dim, "embed_dim": 128, "depth": 2, "num_heads": 2,
                           "cond_token_dim": TEXT_DIM, "global_cond_dim": TEXT_DIM, "local_add_cond_dim": latent_dim + 1,
                           "global_cond_type": "adaLN", "timestep_features_type": "expo",
                           "timestep_features_logsnr": False,
                           "attn_kwargs": {"qk_norm": "rms", "differential": bool(medium_like)},
                           "norm_type": "rms_norm", "norm_kwargs": {"force_fp32": True}, "ff_kwargs": {"mult": 4.0},
                           "num_memory_tokens": 4}},
            "io_channels": latent_dim,
        },
    }
