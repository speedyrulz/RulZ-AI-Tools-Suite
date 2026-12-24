"""Settings and constants, without torch: the WebUI, race_plan and --check read them."""
from __future__ import annotations

import logging
import math
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from ..acestep15.settings import custom_caption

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
    except (TypeError, ValueError, OverflowError):
        bpm_value = None
    if bpm_value and 0 < bpm_value < float("inf") and not BPM_MENTION.search(caption):
        shown = f"{bpm_value:g}" if bpm_value != int(bpm_value) else str(int(bpm_value))
        caption = f"{caption}, {shown} BPM" if caption else f"{shown} BPM"
    return caption


REPOS = {v: f"stabilityai/stable-audio-3-{v}" for v in VARIANTS}
LABELS = {"small-music-base": "Small (music)", "small-sfx-base": "Small (sound effects)", "medium-base": "Medium"}
# Everything a base repo holds except svd_bases.pt (only the lora-xs adapters need it)
ALLOW_PATTERNS = ("model.safetensors", "model_config.json", "LICENSE.md", "LICENSE_GEMMA.md", "NOTICE", "README.md",
                  f"{TEXT_FOLDER}/*")

LICENSE_NAME = "Stability AI Community License"
LICENSE_URL = "https://stability.ai/license"
REGISTER_URL = "https://stability.ai/community-license"
GEMMA_URL = "https://ai.google.dev/gemma/terms"
POWERED_BY = "Powered by Stability AI"
# The attribution sentence of LICENSE.md section IV.a, character for character (the file has two spaces after ©)
LICENSE_NOTICE = ("This Stability AI Model is licensed under the Stability AI Community License, Copyright ©  "
                  "Stability AI Ltd. All Rights Reserved")
GEMMA_NOTICE = "Gemma is provided under and subject to the Gemma Terms of Use found at ai.google.dev/gemma/terms"
NOTICE_TEXT = f"{LICENSE_NOTICE}\n\n{POWERED_BY}\n\n{GEMMA_NOTICE}\n"
CHANGED_TEXT = ("Changed: a LoRA (adapter) trained with RulZ Music Trainer on the user's own audio; the base model files "
                "are unchanged.")
