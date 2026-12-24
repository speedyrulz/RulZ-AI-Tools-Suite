"""Settings and constants, without torch: the WebUI, race_plan and --check read them."""
from __future__ import annotations

import math
from dataclasses import dataclass


SAMPLE_RATE = 48000
CODEC_RATE = 24000  # HeartCodec's encoder reads 24 kHz stereo
FRAME_RATE = 12.5
TARGETS = ("q_proj", "k_proj", "v_proj", "output_proj", "w1", "w2", "w3")
PARTS = ("both", "backbone", "decoder")
AUDIO_SOURCES = ("mix", "instrumental")
PROMPT_FORMAT = 1  # version of the caption/lyrics -> prompt rule, part of the cache key
MUQ_SLOT = -1  # the MuQ row in the cached prompt ids


@dataclass
class HeartMuLaSettings:
    rank: int = 16
    alpha: float = 16.0
    dropout: float = 0.0
    targets: tuple[str, ...] = TARGETS
    parts: str = "both"  # both, backbone (codebook 0 and the song's structure) or decoder (codebooks 1-7)
    decoder_frames: float = 1.0  # share of frames that train the decoder (Sesame CSM trains 1/16 to save memory)
    gradient_checkpointing: bool = True
    model_dtype: str = "bfloat16"
    device: str = "auto"
    max_seconds: float = 120.0
    cache_max_seconds: float = 360.0
    tag_position: str = "prepend"
    audio_source: str = "mix"
    cfg_scale: float = 1.5  # sample renders: heartlib's default guidance
    topk: int = 50
    temperature: float = 1.0
    codec_steps: int = 10

    def __post_init__(self) -> None:
        if isinstance(self.targets, list):
            self.targets = tuple(self.targets)
        if self.parts not in PARTS:
            raise ValueError(f"parts must be one of {', '.join(PARTS)}, not {self.parts!r}")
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
        if float(self.max_seconds) > 600:
            raise ValueError("max_seconds must be at most 600 (the backbone holds 8192 positions)")
        # a crop needs that much of the song in the cache; a shorter cut would also pass for the song's end
        # (a setting that is long enough stays as written: 240 and 240.0 give the cached songs different keys)
        if isinstance(self.cache_max_seconds, str) or float(self.cache_max_seconds) < float(self.max_seconds):
            self.cache_max_seconds = max(float(self.cache_max_seconds), float(self.max_seconds))
        if not 0 < float(self.decoder_frames) <= 1:
            raise ValueError("decoder_frames must be above 0 and at most 1")
        unknown = sorted(set(self.targets) - set(TARGETS))
        if not self.targets or unknown:
            raise ValueError(f"targets must be some of {', '.join(TARGETS)}")
        if float(self.cfg_scale) < 1 or int(self.topk) < 1 or float(self.temperature) <= 0 or int(self.codec_steps) < 1:
            raise ValueError("cfg_scale must be at least 1, topk and codec_steps at least 1, temperature above 0")


