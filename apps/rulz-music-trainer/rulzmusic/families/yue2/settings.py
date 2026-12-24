"""Settings and constants, without torch: the WebUI, race_plan and --check read them."""
from __future__ import annotations

import math
import re
from dataclasses import dataclass


SAMPLE_RATE = 48000
FRAME_RATE = 25.0
LATENT_CHANNELS = 64
TARGETS = ("qkv_proj", "o_proj", "gate_up_proj", "down_proj")
EXPERTS = ("both", "nar", "ar")
AUDIO_SOURCES = ("mix", "instrumental")
TOKENIZER_BLOCK = 30  # seconds: the semantic tokenizer reads such blocks and drops a last one under a second
PROMPT_FORMAT = 1  # version of the caption/lyrics -> prompt rule, part of the cache key
TOKENIZER_JSON_KEY = "text_encoders.yue2_tokenizer_json"
NAR_PREFIX, AR_PREFIX = "nar.", "ar."
COMFY_NAR, COMFY_AR = "diffusion_model.", "text_encoders."
INSTRUMENTAL = "[Instrumental]"
_SECTION = re.compile(r"^\s*\[[^\]]+\]\s*$")


@dataclass
class YuE2Settings:
    rank: int = 16
    alpha: float = 16.0
    dropout: float = 0.0
    targets: tuple[str, ...] = TARGETS
    experts: str = "both"  # both, nar (rendering only) or ar (composition only)
    ar_loss_weight: float = 1.0  # 0: the AR side learns nothing (the flow loss never trains it)
    ar_max_tokens: int = 0  # AR loss on at most this many tokens from the song start; 0 = the whole cached song
    gradient_checkpointing: bool = True
    model_dtype: str = "bfloat16"
    device: str = "auto"
    max_seconds: float = 60.0
    cache_max_seconds: float = 300.0
    tag_position: str = "prepend"
    audio_source: str = "mix"
    tokenizer_head: str = "tokenizer_head_joint_v4.safetensors"
    license_accepted: bool = False

    def __post_init__(self) -> None:
        if isinstance(self.targets, list):
            self.targets = tuple(self.targets)
        if self.experts not in EXPERTS:
            raise ValueError(f"experts must be one of {', '.join(EXPERTS)}, not {self.experts!r}")
        if self.audio_source not in AUDIO_SOURCES:
            raise ValueError(f"audio_source must be mix or instrumental, not {self.audio_source!r}")
        if isinstance(self.rank, bool) or not isinstance(self.rank, int) or self.rank < 1:
            raise ValueError(f"rank must be a whole number of at least 1, not {self.rank!r}")
        if float(self.alpha) <= 0 or float(self.max_seconds) <= 0 or float(self.cache_max_seconds) <= 0:
            raise ValueError("alpha, max_seconds and cache_max_seconds must be above 0")
        if not all(math.isfinite(float(v)) for v in (self.alpha, self.max_seconds, self.cache_max_seconds)):
            raise ValueError("alpha, max_seconds and cache_max_seconds must be ordinary numbers")
        if not 0.0 <= float(self.dropout) < 1.0:
            raise ValueError(f"dropout must be within [0, 1), not {self.dropout!r}")
        if float(self.ar_loss_weight) < 0 or int(self.ar_max_tokens) < 0:
            raise ValueError("ar_loss_weight and ar_max_tokens must not be negative")
        if self.experts == "ar" and float(self.ar_loss_weight) == 0:
            raise ValueError("experts: ar needs an ar_loss_weight above 0 (no other loss trains that expert)")
        unknown = sorted(set(self.targets) - set(TARGETS))
        if not self.targets or unknown:
            raise ValueError(f"targets must be some of {', '.join(TARGETS)}")
        if not re.fullmatch(r"[\w.-]+\.(safetensors|pt)", self.tokenizer_head):
            raise ValueError("tokenizer_head must be a file name of the community tokenizer repository")


