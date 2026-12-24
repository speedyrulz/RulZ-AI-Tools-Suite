"""Settings and constants, without torch: the WebUI, race_plan and --check read them."""
from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any


DEFAULT_TARGETS = ("q_proj", "k_proj", "v_proj", "o_proj")
AUDIO_SOURCES = ("mix", "instrumental")
VARIANTS = ("base", "sft", "turbo", "xl-base", "xl-sft", "xl-turbo")
TRAIN_VARIANTS = ("base", "sft", "xl-base", "xl-sft")  # the turbo models are for fast sampling, not for training
ADAPTERS = ("lora", "lokr")
BASE_PRECISIONS = ("bf16", "int8")
SAMPLE_RATE = 48000
AUDIO_RULE = 1  # how load_audio_stereo makes stereo, kept in cached entries: see mono_entry_current
LATENT_RATE = 25.0  # latent frames per second: 48000 / 1920
LATENT_CHANNELS = 64
TEXT_TOKENS = 256
LYRIC_TOKENS = 512
WEIGHT_SUFFIXES = (".safetensors", ".bin", ".pt", ".pth")
MAIN_REPO = "ACE-Step/Ace-Step1.5"  # holds the VAE, the text encoder and the 2B turbo model
TEXT_FOLDER = "Qwen3-Embedding-0.6B"  # the text encoder's folder in MAIN_REPO

# Prompt template and instruction of ACE-Step's preprocessing (acestep/constants.py, MIT; github.com/ace-step/ACE-Step-1.5).
DEFAULT_DIT_INSTRUCTION = "Fill the audio semantic mask based on the given conditions:"
SFT_GEN_PROMPT = "# Instruction\n{}\n\n# Caption\n{}\n\n# Metas\n{}<|endoftext|>\n"


@dataclass(frozen=True)
class AceStepFiles:
    """Local files of one variant: the DiT folder (model weights, config.json), the VAE folder, the text encoder
    folder and the silence latent."""

    variant: str
    dit_dir: Path
    vae_dir: Path
    text_encoder_dir: Path
    silence_latent: Path


def check_numbers(settings: object) -> None:
    """Refuses an alpha, dropout, max_seconds or cache_max_seconds that is no usable number. The values stay as
    written: 240 and 240.0 give the cached songs different keys."""
    for k in ("alpha", "max_seconds", "cache_max_seconds"):
        v = getattr(settings, k)
        if isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v) or v <= 0:
            raise ValueError(f"{k} must be a number above 0, not {v!r}")
    v = settings.dropout
    if isinstance(v, bool) or not isinstance(v, (int, float)) or not 0.0 <= v < 1.0:
        raise ValueError(f"dropout must be within [0, 1), not {v!r}")


@dataclass
class AceStepSettings:
    """Settings of the acoustic stage (the training loop's own settings live in LoopConfig)."""

    variant: str = "base"
    rank: int = 8
    alpha: float = 16.0
    dropout: float = 0.0
    targets: tuple[str, ...] = DEFAULT_TARGETS
    gradient_checkpointing: bool = False
    model_dtype: str = "bfloat16"
    vae_dtype: str = "bfloat16"
    attn_implementation: str = "sdpa"
    device: str = "auto"
    max_seconds: float = 30.0  # longest crop of a song used for one training example
    cache_max_seconds: float = 240.0  # longest audio encoded into the cache
    tag_position: str = "prepend"  # where a custom tag goes in the caption: prepend, append or replace
    timestep_mu: float = -0.4  # used until a model is loaded; its config then replaces both
    timestep_sigma: float = 1.0
    loudness_lufs: float | None = None  # integrated loudness target (LUFS) before the VAE; None leaves audio as is
    audio_source: str = "mix"  # mix (full songs) or instrumental (.rulz_stems instrumental stem)
    adapter: str = "lora"  # lora (rank / alpha) or lokr (LyCORIS Kronecker factors, lokr_factor)
    dora: bool = False  # DoRA's magnitude on top of the LoRA or LoKr
    lokr_factor: int = 8  # LoKr: w1 is [a, b] with a, b the largest divisors of out / in up to this
    base_precision: str = "bf16"  # bf16, or int8: the decoder's frozen Linear weights stored as int8 (about half)
    section_crops: bool = False  # with lyric timings: crops start at sections and see only the lines sung in them

    def __post_init__(self) -> None:
        if self.variant not in VARIANTS:
            raise ValueError(f"variant must be one of {', '.join(VARIANTS)}, not {self.variant!r}")
        if self.adapter not in ADAPTERS:
            raise ValueError(f"adapter must be lora or lokr, not {self.adapter!r}")
        if isinstance(self.lokr_factor, bool) or not isinstance(self.lokr_factor, int) or self.lokr_factor < 1:
            raise ValueError(f"lokr_factor must be a whole number of at least 1, not {self.lokr_factor!r}")
        if self.base_precision not in BASE_PRECISIONS:
            raise ValueError(f"base_precision must be bf16 or int8, not {self.base_precision!r}")
        self.dora = bool(self.dora)
        self.section_crops = bool(self.section_crops)
        if isinstance(self.rank, bool) or not isinstance(self.rank, int) or self.rank < 1:
            raise ValueError(f"rank must be a whole number of at least 1, not {self.rank!r}")
        check_numbers(self)
        if self.audio_source not in AUDIO_SOURCES:
            raise ValueError(f"audio_source must be mix or instrumental, not {self.audio_source!r}")
        if self.loudness_lufs is not None:
            if isinstance(self.loudness_lufs, bool) or not isinstance(self.loudness_lufs, (int, float)):
                raise ValueError(f"loudness_lufs must be a number in LUFS, not {self.loudness_lufs!r}")
            val = float(self.loudness_lufs)
            try:
                from ...prep.loudness import LUFS_RANGE
            except ImportError:
                LUFS_RANGE = (-40.0, -5.0)
            lo, hi = float(LUFS_RANGE[0]), float(LUFS_RANGE[1])
            if not (lo <= val <= hi):
                raise ValueError(f"loudness_lufs must be between {lo:g} and {hi:g} LUFS, not {self.loudness_lufs!r}")
            self.loudness_lufs = val


def custom_caption(caption: str, custom_tag: str = "", tag_position: str = "prepend") -> str:
    """The caption with the dataset's custom tag applied (ACE-Step's AudioSample.get_full_caption, MIT)."""
    if not custom_tag:
        return caption
    if tag_position == "prepend":
        return f"{custom_tag}, {caption}" if caption else custom_tag
    if tag_position == "append":
        return f"{caption}, {custom_tag}" if caption else custom_tag
    if tag_position == "replace":
        return custom_tag
    return caption


def build_metas_str(bpm: Any, timesignature: Any, keyscale: Any, duration: Any) -> str:
    """The metadata block of the prompt (ACE-Step's preprocess_utils.build_metas_str, MIT)."""
    return (
        f"- bpm: {bpm if bpm else 'N/A'}\n"
        f"- timesignature: {timesignature if timesignature else 'N/A'}\n"
        f"- keyscale: {keyscale if keyscale else 'N/A'}\n"
        f"- duration: {duration} seconds\n"
    )


def build_text_prompt(caption: str, bpm: Any = None, timesignature: Any = "", keyscale: Any = "",
                      duration: Any = 0, custom_tag: str = "", tag_position: str = "prepend") -> str:
    """The text the text encoder reads (ACE-Step's preprocess_text.build_text_prompt, MIT)."""
    metas = build_metas_str(bpm, timesignature, keyscale, duration)
    return SFT_GEN_PROMPT.format(DEFAULT_DIT_INSTRUCTION, custom_caption(caption, custom_tag, tag_position), metas)
