"""The acoustic stage of ACE-Step 1.5: a LoRA on the DiT decoder, trained with the flow-matching loss.

Everything model-shaped lives here: building the cache (VAE latents, prompt and lyric encodings, the DiT's own
condition encoder), cropping and batching cached items, the decoder call, the model's own timestep distribution and
the export. The training loop (rulzmusic.core.loop) owns noise, x_t, the target, the masked loss and the optimizer.
"""
from __future__ import annotations

import gc
import hashlib
import inspect
import logging
from collections import OrderedDict
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any, Callable, Iterable

import numpy as np
import torch

from ...common.finetune import DeltaIdentity, FineTuneError, LoraFactors
from ...common.lora import LoRALinear, adapter_label, inject_lora
from ...core.stage import CacheField, Stage
from ...core.window import Window
from . import finetune as ace_finetune

log = logging.getLogger("rulzmusic")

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
CONTEXT_CHANNELS = 2 * LATENT_CHANNELS
TEXT_TOKENS = 256
LYRIC_TOKENS = 512
WEIGHT_SUFFIXES = (".safetensors", ".bin", ".pt", ".pth")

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
        if self.rank < 1 or self.max_seconds <= 0:
            raise ValueError("rank must be >= 1 and max_seconds > 0")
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


def _cfg_value(cfg: Any, name: str, default: Any = None) -> Any:
    value = cfg.get(name) if isinstance(cfg, dict) else getattr(cfg, name, None)
    return default if value is None else value


def torch_dtype(name: str) -> torch.dtype:
    dtype = getattr(torch, name, None)
    if not isinstance(dtype, torch.dtype):
        raise ValueError(f"unknown torch dtype {name!r}")
    return dtype


def resolve_device(name: str) -> torch.device:
    if name == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(name)


def weight_files(folder: str | Path) -> list[Path]:
    """The weight files directly inside `folder`, sorted by name."""
    return sorted(p for p in Path(folder).iterdir() if p.is_file() and p.suffix in WEIGHT_SUFFIXES)


def fingerprint(files: Iterable[str | Path], variant: str, hashed: Iterable[str | Path] = ()) -> str:
    """A short hash of the variant, each of `files` (name, size, modification time; ordered by file name, not by
    folder) and the content of each of `hashed` (config files; a missing one counts as missing): what a cache field
    records as its producer."""
    digest = hashlib.sha256(variant.encode("utf-8"))
    for path in sorted((Path(f) for f in files), key=lambda p: p.name):
        stat = path.stat()
        digest.update(f"{path.name}:{stat.st_size}:{stat.st_mtime_ns};".encode("utf-8"))
    for path in sorted((Path(f) for f in hashed), key=lambda p: p.name):
        content = hashlib.sha256(path.read_bytes()).hexdigest() if path.is_file() else "missing"
        digest.update(f"{path.name}={content};".encode("utf-8"))
    return digest.hexdigest()[:12]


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


def build_context_latents(silence_latent: torch.Tensor, length: int, dtype: torch.dtype) -> torch.Tensor:
    """Context for text-to-music, [length, 128]: the silence latent [1, T, 64] cut (or, past its end, extended with its
    own start as in ACE-Step's preprocess_context.build_context_latents, MIT; repeated as often as `length` needs) to
    `length`, then a mask of ones on the same device."""
    silence = silence_latent
    if silence.shape[1] < length:
        silence = silence.repeat(1, -(-length // silence.shape[1]), 1)
    src = silence[:, :length, :].to(dtype)
    mask = torch.ones(1, length, LATENT_CHANNELS, dtype=dtype, device=src.device)
    return torch.cat([src, mask], dim=-1).squeeze(0)


def load_audio_stereo(path: str | Path, sample_rate: int = SAMPLE_RATE, max_seconds: float | None = None
                      ) -> torch.Tensor:
    """Decode an audio file with PyAV to float32 stereo [2, samples] at `sample_rate`, stopping at `max_seconds`. A
    mono file is copied to both channels at full level (FFmpeg's own mono to stereo mix is 3 dB quieter)."""
    import av

    limit = None if max_seconds is None else int(max_seconds * sample_rate)
    resampler = None
    chunks: list[np.ndarray] = []
    total = 0
    try:
        with av.open(str(path)) as container:
            if not container.streams.audio:
                raise ValueError("it has no audio stream")
            stream = container.streams.audio[0]
            for frame in container.decode(stream):
                if resampler is None:
                    layout = "mono" if frame.layout.nb_channels == 1 else "stereo"
                    resampler = av.AudioResampler(format="fltp", layout=layout, rate=sample_rate)
                for out in resampler.resample(frame):
                    chunks.append(out.to_ndarray())
                    total += chunks[-1].shape[1]
                if limit is not None and total >= limit:
                    break
            else:
                for out in resampler.resample(None) if resampler is not None else ():
                    chunks.append(out.to_ndarray())
                    total += chunks[-1].shape[1]
    except (OSError, ValueError, av.error.FFmpegError) as exc:
        raise ValueError(f"Could not read {path} as audio ({exc}): replace or remove the file.") from exc
    if not chunks:
        raise ValueError(f"no audio decoded from {path}")
    wave = torch.from_numpy(np.concatenate(chunks, axis=1)).float()
    if wave.shape[0] == 1:
        wave = wave.repeat(2, 1)
    return wave if limit is None else wave[:, :limit]


def mono_entry_current(entry: dict, item: dict) -> bool:
    """False for a cached entry of a mono file from before load_audio_stereo kept mono at full level (entries hold
    "audio_rule" since then)."""
    import av

    if "audio_rule" in entry or not item.get("audio_path"):
        return True
    try:
        with av.open(str(item["audio_path"])) as container:
            return container.streams.audio[0].codec_context.layout.nb_channels != 1
    except (OSError, IndexError, av.error.FFmpegError):
        return True


def model_class(variant: str):
    """The official model class of a variant (the vendored Hugging Face code). 2B base and sft share one file, turbo
    has its own; each XL variant imports `vendor.modeling_acestep_v15_xl_<base|sft|turbo>`."""
    import importlib

    if variant not in VARIANTS:
        raise ValueError(f"variant must be one of {', '.join(VARIANTS)}, not {variant!r}")
    if variant.startswith("xl-"):
        module = f"modeling_acestep_v15_xl_{variant[3:]}"
    else:
        module = "modeling_acestep_v15_turbo" if variant == "turbo" else "modeling_acestep_v15_base"
    return importlib.import_module(f".vendor.{module}", __package__).AceStepConditionGenerationModel


def load_official_model(variant: str, folder: str | Path, dtype: torch.dtype, attn_implementation: str = "sdpa"):
    """The official model class built from `folder` (config.json plus model.safetensors or its shards).

    `from_pretrained` cannot be used: transformers 5 builds the model on the meta device, and the official
    ResidualFSQ layer asserts on a tensor value while it is built. So the model is built on the CPU in `dtype`
    (without random weight init, which the checkpoint overwrites) and the weights are copied in; any weight the
    checkpoint lacks is an error, and so is any checkpoint weight the model does not have. The shards are loaded one
    at a time (an XL checkpoint is about 20 GB: all of it in one state dict would double the memory).
    """
    import json
    from contextlib import nullcontext

    from safetensors.torch import load_file

    folder = Path(folder)
    cls = model_class(variant)
    config = cls.config_class.from_pretrained(str(folder))
    config._attn_implementation = attn_implementation
    index = folder / "model.safetensors.index.json"
    if index.exists():
        names = sorted(set(json.loads(index.read_text(encoding="utf-8"))["weight_map"].values()))
    else:
        names = ["model.safetensors"]
    try:
        from transformers.initialization import no_init_weights
    except ImportError:  # older transformers: random init runs, then the weights overwrite it
        no_init_weights = nullcontext
    previous = torch.get_default_dtype()
    torch.set_default_dtype(dtype)
    try:
        with no_init_weights():
            model = cls(config)
    finally:
        torch.set_default_dtype(previous)
    seen: set[str] = set()
    unexpected: list[str] = []
    for name in names:
        shard = load_file(str(folder / name))
        twice = sorted(seen.intersection(shard))
        if twice:  # a later shard would silently replace the earlier copy
            raise RuntimeError(f"{folder}: {len(twice)} weights are in more than one shard, for example {twice[:3]}")
        _, extra = model.load_state_dict(shard, strict=False)  # copies the matching tensors, cast to `dtype`
        seen.update(shard)
        unexpected.extend(extra)
        del shard
    missing = sorted(set(model.state_dict()) - seen)
    if missing:
        raise RuntimeError(f"{folder} lacks {len(missing)} weights of the model, for example {missing[:3]}")
    if unexpected:
        raise RuntimeError(f"{folder} has {len(unexpected)} weights the model does not have, for example "
                           f"{sorted(unexpected)[:3]}")
    # The official from_pretrained computes the rotary inverse frequencies in float32; keep them there through the cast.
    freqs = {n: b.detach().clone() for n, b in model.named_buffers() if n.rsplit(".", 1)[-1].endswith("inv_freq")}
    model = model.to(dtype).eval()
    for name, value in freqs.items():
        owner, _, leaf = name.rpartition(".")
        model.get_submodule(owner)._buffers[leaf] = value
    return model


def _pad_rows(rows: list[torch.Tensor]) -> tuple[torch.Tensor, torch.Tensor]:
    """Stack [n_i, ...] tensors into [B, max n, ...] with zero padding, plus a bool mask [B, max n]."""
    length = max(r.shape[0] for r in rows)
    out = rows[0].new_zeros((len(rows), length, *rows[0].shape[1:]))
    mask = torch.zeros(len(rows), length, dtype=torch.bool)
    for i, row in enumerate(rows):
        out[i, : row.shape[0]] = row
        mask[i, : row.shape[0]] = True
    return out, mask


class AceStepAcousticStage(Stage):
    """LoRA on `model.decoder`; text, lyrics and the condition encoder are cached and not trained.

    The collaborators (`codec`, `text_encoder`, `tokenizer`, `condition_model`, `silence_latent`, `model_factory`)
    are loaded from `files` on first use; passing them in replaces loading (tests, other front ends).
    """

    objective = "flow"
    frame_rate = LATENT_RATE
    crop_multiple = 1  # the DiT pads an odd length to its patch size of 2 itself
    adapter_roots = {
        "dit": {"module": "decoder", "export_prefix": "base_model.model.", "targets": DEFAULT_TARGETS,
                "defaults": {"rank": 8, "alpha": 16.0}},
    }

    def __init__(self, settings: AceStepSettings | None = None, files: AceStepFiles | None = None, *,
                 codec: Any = None, text_encoder: Any = None, tokenizer: Any = None,
                 condition_model: torch.nn.Module | None = None, silence_latent: torch.Tensor | None = None,
                 model_factory: Callable[[], torch.nn.Module] | None = None) -> None:
        self.settings = settings or AceStepSettings()
        self.files = files
        self.max_seconds = self.settings.max_seconds
        self.timestep_mu = self.settings.timestep_mu
        self.timestep_sigma = self.settings.timestep_sigma
        self.codec = codec
        self._text_encoder = text_encoder
        self._tokenizer = tokenizer
        self._prompt_encodings: OrderedDict[tuple, tuple[torch.Tensor, ...]] = OrderedDict()  # see _render
        self._condition_model = condition_model
        self._silence = silence_latent
        self._model_factory = model_factory
        self.model: torch.nn.Module | None = None
        self.injected: dict[str, LoRALinear] = {}
        self._loaded_settings: AceStepSettings | None = None  # the settings the model was loaded with (cfg overrides)
        self.null_condition: torch.Tensor | None = None  # [1, 1, hidden], float32 on the CPU

    # ---- cache
    def fingerprints(self) -> dict[str, str]:
        """Producer fingerprints: the VAE, the silence latent, and the text encoder with the DiT condition encoder."""
        if self.files is None:
            return {"vae": "unresolved", "silence": "unresolved", "condition": "unresolved"}
        f, variant = self.files, self.files.variant
        tokenizer_files = [f.text_encoder_dir / n for n in ("tokenizer.json", "tokenizer_config.json")]
        return {
            "vae": fingerprint(weight_files(f.vae_dir), variant, [f.vae_dir / "config.json"]),
            "silence": fingerprint([f.silence_latent], variant),
            "condition": fingerprint(weight_files(f.text_encoder_dir) + weight_files(f.dit_dir), variant,
                                     [f.text_encoder_dir / "config.json", f.dit_dir / "config.json"]
                                     + tokenizer_files),
        }

    def cache_settings(self) -> dict[str, Any]:
        """Stage settings that change what an encoded item holds; the CLI folds them into each entry's item key."""
        s = self.settings
        out = {"tag_position": s.tag_position, "cache_max_seconds": s.cache_max_seconds,
               "model_dtype": s.model_dtype, "vae_dtype": s.vae_dtype,
               "loudness_lufs": s.loudness_lufs, "audio_source": s.audio_source}
        if s.section_crops:  # only when on, so the caches of runs without it stay valid
            out.update(section_crops=True, max_seconds=s.max_seconds)
        return out

    def cache_fields(self) -> list[CacheField]:
        fp = self.fingerprints()
        return [
            CacheField("target_latents", True, fp["vae"]),
            CacheField("context_latents", True, fp["silence"]),
            CacheField("encoder_hidden_states", False, fp["condition"]),
            CacheField("encoder_attention_mask", False, fp["condition"]),
        ]

    def entry_current(self, entry: dict, item: dict) -> bool:
        """Whether build_cache would still give this cached entry (with a loudness target a mono file's level was
        set anyway; with section crops the windows must be the ones the timings give now)."""
        if self.settings.section_crops and item.get("timing"):
            windows = [text for _, text in self.section_windows(item, int(entry["song_length"]))]
            if windows != list(entry.get("segment_lyrics") or []):
                return False
        return self.settings.loudness_lufs is not None or mono_entry_current(entry, item)

    def text_prompt(self, item: dict, duration: Any = None) -> str:
        """The prompt the text encoder reads for an item: caption (with the custom tag) plus metadata."""
        return build_text_prompt(
            item.get("caption", ""), item.get("bpm"), item.get("timesignature", ""), item.get("keyscale", ""),
            item.get("duration", 0) if duration is None else duration,
            item.get("custom_tag", ""), item.get("tag_position", self.settings.tag_position))

    def sample_caption(self, item: dict) -> str:
        """The caption a sample render uses for a dataset item: as training sees it, with the custom tag applied."""
        return custom_caption(item.get("caption", ""), item.get("custom_tag", ""),
                              item.get("tag_position", self.settings.tag_position))

    def build_cache(self, item: dict) -> dict[str, Any]:
        """Encode one item: {"audio_path" or "waveform" [C, S] at 48 kHz, "caption", "lyrics", "bpm", "keyscale",
        "timesignature", "duration", "custom_tag", optional "timing"}. Returns the cached tensors and "song_length" in
        frames. With section crops and the item's lyric "timing", also one condition per section window
        ("segment_starts" in frames, "segment_states", "segment_masks", "segment_lyrics"; see make_example)."""
        s = self.settings
        device = resolve_device(s.device)
        dtype = torch_dtype(s.model_dtype)
        wave = item.get("waveform")
        if wave is None:
            wave = load_audio_stereo(item["audio_path"], SAMPLE_RATE, s.cache_max_seconds)
        wave = wave.float()
        if wave.ndim == 1:
            wave = wave.unsqueeze(0)
        if wave.shape[0] == 1:
            wave = wave.expand(2, -1)
        wave = wave[:, : int(s.cache_max_seconds * SAMPLE_RATE)]
        if s.loudness_lufs is not None:
            from ...prep.loudness import match_loudness

            matched, _ = match_loudness(np.ascontiguousarray(wave.detach().cpu().numpy(), dtype=np.float32),
                                        SAMPLE_RATE, s.loudness_lufs)
            wave = torch.from_numpy(np.ascontiguousarray(matched, dtype=np.float32))
        try:  # whole seconds, as the renders' prompts have (Prepare stores 183.42)
            duration = int(float(item.get("duration") or 0))
        except (TypeError, ValueError, OverflowError):
            duration = 0
        duration = duration or int(wave.shape[-1] / SAMPLE_RATE)

        with torch.no_grad():
            latents = self.get_codec().encode(wave.unsqueeze(0))  # [1, T, 64]
            length = latents.shape[1]
            tokenizer, text_encoder = self._tokenizer_and_text_encoder(device, dtype)
            text_hidden, text_mask = self._encode_text(tokenizer, text_encoder, self.text_prompt(item, duration),
                                                       device, dtype)
            cond = self._condition(device, dtype)

            def encode(lyrics: str) -> tuple[torch.Tensor, torch.Tensor]:
                lyric_hidden, lyric_mask = self._encode_lyrics(tokenizer, text_encoder, lyrics, device, dtype)
                refer = torch.zeros(1, 1, LATENT_CHANNELS, device=device, dtype=dtype)
                return cond.encoder(
                    text_hidden_states=text_hidden, text_attention_mask=text_mask,
                    lyric_hidden_states=lyric_hidden, lyric_attention_mask=lyric_mask,
                    refer_audio_acoustic_hidden_states_packed=refer,
                    refer_audio_order_mask=torch.zeros(1, device=device, dtype=torch.long))

            enc_states, enc_mask = encode(item.get("lyrics") or "[Instrumental]")
            sections = self.section_windows(item, length)
            segment_states = [encode(text) for _, text in sections]
            context = build_context_latents(self.silence_latent(), length, dtype)
        out = {
            "target_latents": latents.squeeze(0).float().cpu(),
            "context_latents": context.cpu(),
            "encoder_hidden_states": enc_states.squeeze(0).cpu(),
            "encoder_attention_mask": enc_mask.squeeze(0).cpu(),
            "song_length": int(length),
            "audio_rule": AUDIO_RULE,
        }
        if sections:
            out.update(segment_starts=torch.tensor([start for start, _ in sections], dtype=torch.long),
                       segment_states=torch.stack([st.squeeze(0) for st, _ in segment_states]).cpu(),
                       segment_masks=torch.stack([m.squeeze(0) for _, m in segment_states]).cpu(),
                       segment_lyrics=[text for _, text in sections])
        return out

    def section_windows(self, item: dict, length: int) -> list[tuple[int, str]]:
        """With section crops on and lyric timings in the item: [(start frame, lyrics sung in that window)], else []
        (a song no longer than one crop, or an instrumental, also gets [])."""
        s = self.settings
        if not s.section_crops or not item.get("timing"):
            return []
        from ...prep.timing import segments

        windows = segments(item.get("lyrics") or "", item["timing"], length / self.frame_rate, s.max_seconds)
        latest = max(0, length - self.max_frames)
        out: list[tuple[int, str]] = []
        for start, text in windows:
            frame = min(latest, int(round(start * self.frame_rate)))
            if not out or out[-1][0] != frame:
                out.append((frame, text))
        return out

    def get_codec(self):
        if self.codec is None:
            if self.files is None:
                raise RuntimeError("no files: pass `files` (Family.resolve) or a `codec`")
            from .family import AceStepCodec

            self.codec = AceStepCodec(self.files.vae_dir, dtype=self.settings.vae_dtype,
                                      device=self.settings.device)
        return self.codec

    def silence_latent(self) -> torch.Tensor:
        """The silence latent as [1, T, 64] (the file may hold [1, 64, T])."""
        if self._silence is None:
            if self.files is None:
                raise RuntimeError("no files: pass `files` (Family.resolve) or a `silence_latent`")
            self._silence = torch.load(self.files.silence_latent, map_location="cpu", weights_only=True)
        silence = self._silence
        if silence.ndim == 2:
            silence = silence.unsqueeze(0)
        if silence.shape[-1] != LATENT_CHANNELS and silence.shape[1] == LATENT_CHANNELS:
            silence = silence.transpose(1, 2)
        self._silence = silence.float().contiguous()
        return self._silence

    def _tokenizer_and_text_encoder(self, device: torch.device, dtype: torch.dtype):
        if self._tokenizer is None or self._text_encoder is None:
            if self.files is None:
                raise RuntimeError("no files: pass `files` (Family.resolve) or a tokenizer and text_encoder")
            from transformers import AutoModel, AutoTokenizer

            folder = str(self.files.text_encoder_dir)
            self._tokenizer = AutoTokenizer.from_pretrained(folder)
            self._text_encoder = AutoModel.from_pretrained(folder, dtype=dtype).to(device).eval()
        return self._tokenizer, self._text_encoder

    @staticmethod
    def _encode_text(tokenizer, text_encoder, prompt: str, device, dtype):
        """Prompt -> [1, 256, text_dim] hidden states and mask, as ACE-Step's preprocess_text.encode_text (MIT)."""
        inputs = tokenizer(prompt, padding="max_length", max_length=TEXT_TOKENS, truncation=True,
                           return_tensors="pt")
        ids = inputs.input_ids.to(device)
        mask = inputs.attention_mask.to(device).to(dtype)
        return text_encoder(ids).last_hidden_state.to(dtype), mask

    @staticmethod
    def _encode_lyrics(tokenizer, text_encoder, lyrics: str, device, dtype):
        """Lyrics -> [1, 512, text_dim] token embeddings and mask, as preprocess_lyrics.encode_lyrics (MIT)."""
        inputs = tokenizer(lyrics, padding="max_length", max_length=LYRIC_TOKENS, truncation=True,
                           return_tensors="pt")
        ids = inputs.input_ids.to(device)
        mask = inputs.attention_mask.to(device).to(dtype)
        return text_encoder.embed_tokens(ids).to(dtype), mask

    def _condition(self, device: torch.device, dtype: torch.dtype):
        """The DiT checkpoint whose frozen `encoder` combines text, lyrics and reference audio."""
        if self._condition_model is None:
            self._condition_model = self.model if self.model is not None else self._build_model()
        self._condition_model.encoder.to(device)  # only the condition encoder runs; the decoder is not needed here
        if self.null_condition is None:
            self.null_condition = self._condition_model.null_condition_emb.detach().float().cpu().clone()
        return self._condition_model

    def release_encoders(self) -> None:
        """Drop the VAE, text encoder and condition model after caching (the trainable model, if loaded, stays)."""
        self._text_encoder = self._tokenizer = None
        if self._condition_model is not None and self._condition_model is self.model:
            self.model.encoder.to("cpu")  # the trainable model keeps its condition encoder off the GPU
        self._condition_model = None
        if self.codec is not None and hasattr(self.codec, "release"):
            self.codec.release()
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    # ---- model
    def _build_model(self) -> torch.nn.Module:
        s = self.settings
        if self._model_factory is not None:
            return self._model_factory()
        if self.files is None:
            raise RuntimeError("no files: pass `files` (Family.resolve) or a `model_factory`")
        return load_official_model(s.variant, self.files.dit_dir, torch_dtype(s.model_dtype), s.attn_implementation)

    def load_trainable(self, cfg: Any = None) -> dict[str, torch.nn.Module]:
        """The DiT with every weight frozen and an adapter (LoRA or LoKr, with or without DoRA) on the decoder's
        attention projections. `cfg` may carry rank / alpha / dropout / gradient_checkpointing / adapter / dora /
        lokr_factor / base_precision to override the stage's settings. With base_precision "int8" the decoder's frozen
        Linear weights are quantized first (on the CPU copy, with the quantizing itself on the training device), so the
        bf16 decoder never reaches the GPU."""
        s = self.settings
        overrides = {k: (cfg.get(k) if isinstance(cfg, dict) else getattr(cfg, k, None))
                     for k in ("rank", "alpha", "dropout", "gradient_checkpointing", "adapter", "dora", "lokr_factor",
                               "base_precision")}
        s = replace(s, **{k: v for k, v in overrides.items() if v is not None})  # __post_init__ validates them
        ft_mode = ace_finetune.is_enabled(cfg)
        model = self._build_model()
        model.requires_grad_(False)
        model.config.use_cache = False
        # Training runs the decoder alone: only it and null_condition_emb go to the device. The condition encoder,
        # audio tokenizer and detokenizer stay on the CPU, so they take no GPU memory.
        null_condition = model.null_condition_emb.detach().float().cpu().clone()
        device = resolve_device(s.device)
        if s.base_precision == "int8":
            from .quantize import quantize_decoder

            count = quantize_decoder(model.decoder, work_device=device)
            log.info("int8 base weights: %d decoder Linear layers quantized", count)
        model.decoder.to(device)
        model.null_condition_emb = torch.nn.Parameter(model.null_condition_emb.detach().to(device),
                                                      requires_grad=False)
        self._loaded_settings = s
        if ft_mode:  # a full fine-tune trains the bare layers (finetune_targets): no adapter goes in
            self.injected = {}
            log.info("full fine-tune: the decoder is loaded frozen, no adapter (targets %s)", tuple(s.targets))
        else:
            self.injected = inject_lora(model.decoder, s.rank, s.alpha, s.targets, dropout=s.dropout,
                                        kind=s.adapter, factor=s.lokr_factor, dora=s.dora)
            if not self.injected:
                raise ValueError(f"no decoder module matches the adapter targets {tuple(s.targets)}")
            log.info("adapter: %s on %d modules",
                     adapter_label(s.adapter, s.rank, s.alpha, s.lokr_factor, dora=s.dora), len(self.injected))
        if s.gradient_checkpointing:
            model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        self.model = model
        self.null_condition = null_condition
        self.timestep_mu = float(model.config.timestep_mu)
        self.timestep_sigma = float(model.config.timestep_sigma)
        return {"dit": model}

    # ---- full fine-tune (M10): the shared family interface, see rulzmusic/common/finetune.py
    def finetune_supported(self) -> bool:
        return True

    def finetune_targets(self, nets: dict[str, torch.nn.Module]
                         ) -> tuple[dict[str, torch.nn.Module], list[tuple[str, str]], DeltaIdentity]:
        """The root `{"decoder": model.decoder}`, the ordered slots `("decoder", "layers.<i>....<target>")` of the bare
        Linear / QuantLinear layers `inject_lora` would wrap for the configured targets (default q/k/v/o; after int8
        quantization when the run uses int8, so a quantized layer stays a QuantLinear), and the identity: family
        "acestep15", the variant, and `<precision>/<model dtype>:<hash>` where the hash covers the exact DiT weight
        files (name, size, safetensors header, sampled content; without files, the selected layers' stored bytes).
        Call after `load_trainable` in fine-tune mode; refuses a model that has adapters injected."""
        model = nets["dit"]
        if self.injected:
            raise FineTuneError("the model has adapters injected: load it in fine-tune mode (finetune.enabled)")
        s = self._loaded_settings or self.settings
        slots = ace_finetune.find_slots(model.decoder, s.targets)
        if self.files is not None:
            weights = ace_finetune.weights_fingerprint(weight_files(self.files.dit_dir))
        else:
            weights = ace_finetune.model_fingerprint(model.decoder, slots)
        ident = ace_finetune.identity_for(s.variant, s.base_precision, s.model_dtype, weights)
        return {ace_finetune.ROOT: model.decoder}, slots, ident

    def finetune_reserve_bytes(self, cfg: Any = None) -> int:
        """An ESTIMATE (not a measurement) of the GPU bytes needed besides the trained window and the resident trunk:
        the decoder's activations for the longest training clip (`max_seconds` of audio, `cfg.batch_size`, the model's
        dtype, gradient checkpointing as set), the sample renders (a fixed 4 GiB) and a margin; always > 0. See
        finetune.reserve_bytes for the arithmetic."""
        s = self._loaded_settings or self.settings
        batch = _cfg_value(cfg, "batch_size", 1)
        checkpointing = bool(_cfg_value(cfg, "gradient_checkpointing", s.gradient_checkpointing))
        dims = ace_finetune.model_dims(s.variant, self.model, None if self.files is None else self.files.dit_dir)
        dtype_bytes = torch.empty(0, dtype=torch_dtype(s.model_dtype)).element_size()
        return ace_finetune.reserve_bytes(frames=self.max_frames, batch_size=int(batch), dims=dims,
                                          dtype_bytes=dtype_bytes, checkpointing=checkpointing)

    def finetune_export(self, factors: dict[int, dict[tuple[str, str], LoraFactors]], out_dir: Path, name: str, *,
                        step: int, final: bool, partial: bool, meta: dict) -> list[Path]:
        """One LoRA per rank through the normal ACE export: `<name>-ft-r<rank>.safetensors` and the PEFT folder
        `<name>-ft-r<rank>_peft` (`<name>-ft-step<step:06d>-r<rank>` when not final); both are returned. Keys are
        `base_model.model.<decoder module>.lora_A/.lora_B` with alpha = rank folded (scale 1); a layer smaller than the
        rank carries its own capped rank (PEFT rank_pattern). Works without a loaded model."""
        from . import export as ace_export

        return ace_export.finetune_export(factors, out_dir, name, variant=self.settings.variant, step=step,
                                          final=final, partial=partial, meta=meta)

    # ---- examples
    def make_example(self, cached: dict, window: Window, rng: np.random.Generator, drop_cond: bool) -> dict:
        """Crop latents, context and frame mask to the window; the encoder states stay whole. With `drop_cond` the
        encoder states become the model's null condition embedding (same shape, same encoder mask).

        A song cached with section crops moves the window to the section start nearest the loop's random start and
        uses that section's condition (its own lyrics) instead of the whole song's; no extra random draw is made."""
        enc, enc_mask = cached["encoder_hidden_states"], cached["encoder_attention_mask"]
        starts = cached.get("segment_starts")
        if starts is not None and len(starts) and window.length < window.song_length:
            fits = [k for k, st in enumerate(starts.tolist()) if st + window.length <= window.song_length]
            if fits:
                k = min(fits, key=lambda k: (abs(int(starts[k]) - window.start), k))
                window = Window(int(starts[k]), window.length, window.song_length)
                enc, enc_mask = cached["segment_states"][k], cached["segment_masks"][k]
        sl = slice(window.start, window.end)
        latents = cached["target_latents"][sl]
        context = cached["context_latents"][sl]
        frames = cached.get("attention_mask")
        frames = torch.ones(latents.shape[0], dtype=torch.bool) if frames is None else frames[sl].bool()
        if drop_cond:
            if self.null_condition is None:
                raise RuntimeError("null condition unknown: call load_trainable (or build_cache) first")
            enc = self.null_condition.to(enc.dtype).expand(1, enc.shape[0], -1).squeeze(0).clone()
        return {"latents": latents, "context_latents": context, "frame_valid": frames,
                "encoder_hidden_states": enc, "encoder_attention_mask": enc_mask}

    def collate(self, examples: list[dict]) -> dict[str, torch.Tensor]:
        """Stack examples of equal length. `frame_mask` marks real frames that count in the loss; `attention_mask` is
        what the decoder is given (the same mask as floats). The decoder ignores its attention masks, so examples that
        would need padding are refused: train with batch_size 1 and raise grad_accum."""
        if len({(e["latents"].shape[0], e["encoder_hidden_states"].shape[0]) for e in examples}) > 1:
            raise ValueError("acestep15 trains with batch_size 1: examples of different lengths would be padded "
                             "together, and its decoder ignores attention masks; raise grad_accum instead")
        latents, present = _pad_rows([e["latents"].float() for e in examples])
        context, _ = _pad_rows([e["context_latents"].float() for e in examples])
        valid, _ = _pad_rows([e["frame_valid"] for e in examples])
        frame_mask = present & valid
        enc, _ = _pad_rows([e["encoder_hidden_states"] for e in examples])
        enc_mask, _ = _pad_rows([e["encoder_attention_mask"].to(torch.float32) for e in examples])
        return {"latents": latents, "context_latents": context, "frame_mask": frame_mask,
                "attention_mask": frame_mask.float(), "encoder_hidden_states": enc,
                "encoder_attention_mask": enc_mask}

    # ---- flow
    def predict(self, nets: dict[str, torch.nn.Module], batch: dict[str, Any], x_t: torch.Tensor,
                t: torch.Tensor) -> torch.Tensor:
        """The decoder call of the model's own training forward (timestep_r = timestep), in float32 out."""
        model = nets["dit"]
        dtype = model.null_condition_emb.dtype
        t = t.to(dtype)
        out = model.decoder(
            hidden_states=x_t.to(dtype), timestep=t, timestep_r=t,
            attention_mask=batch["attention_mask"].to(dtype),
            encoder_hidden_states=batch["encoder_hidden_states"].to(dtype),
            encoder_attention_mask=batch["encoder_attention_mask"].to(dtype),
            context_latents=batch["context_latents"].to(dtype))
        return out[0].float()

    def reference_timesteps(self, n: int, gen: torch.Generator) -> torch.Tensor:
        """The model's `sample_t_r` with use_meanflow=False: two sigmoid-normal draws, t is the larger (r = t)."""
        mu, sigma = self.timestep_mu, self.timestep_sigma
        t = torch.sigmoid(torch.randn(n, generator=gen, dtype=torch.float32) * sigma + mu)
        r = torch.sigmoid(torch.randn(n, generator=gen, dtype=torch.float32) * sigma + mu)
        return torch.maximum(t, r)

    # ---- export
    def export_run(self, out_dir: Path, name: str, meta: dict) -> dict[str, Path]:
        """Write the run's ComfyUI file and, for plain LoRA, its PEFT folder."""
        single = out_dir / f"{name}.safetensors"
        self.export(fmt="ace_peft", path=single, **meta)
        paths = {"lora": single}
        if self.supports_peft_folder():
            folder = out_dir / f"{name}_peft"
            self.export(fmt="peft_folder", path=folder, **meta)
            paths["peft_folder"] = folder
        else:
            log.info("no PEFT folder: only plain LoRA can be one (LoKr and DoRA are in %s)", single.name)
        return paths

    def supports_peft_folder(self, adapters: dict[str, LoRALinear] | None = None) -> bool:
        """True when the adapter can be written as a PEFT folder: plain LoRA only (PEFT has no LoKr, and cannot read
        DoRA's input axis). The single file loads in ComfyUI for every combination."""
        from . import export as ace_export

        return ace_export.is_plain_lora(self.injected if adapters is None else adapters)

    def export(self, adapters: dict[str, LoRALinear] | None = None, fmt: str = "ace_peft",
               path: str | Path | None = None, **metadata: Any):
        """"ace_peft": the single-file state dict (written to `path` when given) for LoRA, LoRA + DoRA, LoKr and
        LoKr + DoRA. "peft_folder": a PEFT adapter folder at `path`, for plain LoRA only (see `supports_peft_folder`).
        `adapters` defaults to the adapter this stage injected."""
        from . import export as ace_export

        injected = self.injected if adapters is None else adapters
        if not injected:
            raise ValueError("nothing to export: no adapter has been injected")
        meta = dict(variant=self.settings.variant, **metadata)
        if fmt == "ace_peft":
            if path is not None:
                ace_export.save_ace_peft(injected, path, **meta)
            return ace_export.ace_peft_state_dict(injected)
        if fmt == "peft_folder":
            if path is None:
                raise ValueError("fmt 'peft_folder' needs a path")
            return ace_export.save_peft_folder(injected, path, **meta)
        raise ValueError(f"unknown export format {fmt!r}; use 'ace_peft' or 'peft_folder'")

    # ---- sample renders
    PROMPT_CACHE_SIZE = 64  # sample prompts whose text encodings are kept between renders
    RENDER_MODULES = ("encoder", "tokenizer", "detokenizer")  # what generate_audio touches besides the decoder

    def _reloadable(self) -> bool:
        """True when the encoders can be loaded again from `files` (so a render may free them)."""
        return self.files is not None

    def render(self, nets: dict[str, torch.nn.Module], prompts: list[dict], seconds: float, seed: int, steps: int,
               guidance: float, out_dir: str | Path, step: int):
        """Render each prompt, one at a time: a generator of {"step", "name", "path", "seconds"}, one per prompt as its
        file is written, so a caller can stop between prompts (closing the generator runs the clean-up below). Use
        `render_all` for the whole list. See `_render` for the rest."""
        return self._render(nets, prompts, seconds, seed, steps, guidance, out_dir, step)

    def set_strength(self, value: float) -> None:
        """The adapter's strength for renders (ComfyUI's LoRA strength: W + s x delta; 0 is the base model). Every
        injected module's multiplier; 1.0 is how it trains."""
        from ...common.lora import set_multiplier

        set_multiplier(self.injected, float(value))

    def render_all(self, *args, **kwargs) -> list[dict]:
        """Every prompt of `render`, as a list."""
        return list(self._render(*args, **kwargs))

    def _render(self, nets: dict[str, torch.nn.Module], prompts: list[dict], seconds: float, seed: int, steps: int,
                guidance: float, out_dir: str | Path, step: int):
        """Render each prompt with the LoRA as it is now (injected modules stay active, nothing is merged), with the
        official `generate_audio`, and write 48 kHz stereo WAVs to `out_dir/step-NNNNNN/<name>.wav`.

        `prompts` are dicts with `name`, `caption` and `lyrics`. `steps` and `guidance` apply to base and sft; turbo
        uses its own sampler settings. During training only the decoder and `null_condition_emb` are on the device:
        the condition encoder and the audio tokenizer / detokenizer that `generate_audio` also runs are moved there for
        the render and back after, and the text encoder and VAE are freed after each render set. The caller puts the
        nets in eval mode (`rulzmusic.core.loop.eval_mode`). Returns [{"step", "name", "path", "seconds"}].
        """
        import re

        import soundfile as sf

        model = nets["dit"]
        s = self.settings
        dtype = model.null_condition_emb.dtype
        device = model.null_condition_emb.device
        length = max(1, int(round(float(seconds) * LATENT_RATE)))
        folder = Path(out_dir) / f"step-{step:06d}"
        folder.mkdir(parents=True, exist_ok=True)
        moved: dict[str, torch.device] = {}
        try:
            with torch.no_grad():
                # The text encoder runs only for a prompt it has not encoded yet: the encodings (on the CPU, as the
                # encoder made them) stay in the stage, so a probe set rendered once per seed loads it once.
                scope = str(self.files.text_encoder_dir) if self.files is not None else None
                keys = [(scope, str(dtype), self.text_prompt({"caption": prompt.get("caption", "")}, int(seconds)),
                         prompt.get("lyrics") or "[Instrumental]") for prompt in prompts]
                found = {k: self._prompt_encodings[k] for k in keys if k in self._prompt_encodings}
                missing = [k for k in dict.fromkeys(keys) if k not in found]
                if missing:
                    tokenizer, text_encoder = self._tokenizer_and_text_encoder(device, dtype)
                    for key in missing:
                        th, tm = self._encode_text(tokenizer, text_encoder, key[2], device, dtype)
                        lh, lm = self._encode_lyrics(tokenizer, text_encoder, key[3], device, dtype)
                        found[key] = tuple(t.detach().cpu() for t in (th, tm, lh, lm))
                        self._prompt_encodings[key] = found[key]
                    del tokenizer, text_encoder
                for key in keys:
                    if key in self._prompt_encodings:
                        self._prompt_encodings.move_to_end(key)
                while len(self._prompt_encodings) > self.PROMPT_CACHE_SIZE:
                    self._prompt_encodings.popitem(last=False)
                encoded = [tuple(t.to(device) for t in found[key]) for key in keys]
                if self._reloadable():
                    self.release_encoders()  # the text encoder is not needed again until the next render set
                for name in self.RENDER_MODULES:
                    module = getattr(model, name, None)
                    if module is None:
                        continue
                    params = next(module.parameters(), None)
                    moved[name] = params.device if params is not None else torch.device("cpu")
                    module.to(device)
                silence = self.silence_latent().to(device, dtype)
                if silence.shape[1] < length:
                    silence = silence.repeat(1, -(-length // silence.shape[1]), 1)
                extra: dict[str, Any] = {}
                if not s.variant.endswith("turbo"):  # turbo and xl-turbo use their own few-step sampler settings
                    # the XL base / sft generate_audio renamed the misspelt `diffusion_guidance_sale` (the old name
                    # still works there, with a warning): pass the name this model's generate_audio takes
                    takes = inspect.signature(model.generate_audio).parameters
                    guidance_name = "diffusion_guidance_scale" if "diffusion_guidance_scale" in takes                         else "diffusion_guidance_sale"
                    extra = {"infer_steps": int(steps), guidance_name: float(guidance), "shift": 1.0,
                             "use_progress_bar": False}
                used: set[str] = set()
                for prompt, (th, tm, lh, lm) in zip(prompts, encoded):
                    out = model.generate_audio(
                        text_hidden_states=th, text_attention_mask=tm, lyric_hidden_states=lh,
                        lyric_attention_mask=lm,
                        refer_audio_acoustic_hidden_states_packed=torch.zeros(1, 1, LATENT_CHANNELS, device=device,
                                                                              dtype=dtype),
                        refer_audio_order_mask=torch.zeros(1, device=device, dtype=torch.long),
                        src_latents=silence[:, :length],
                        chunk_masks=torch.ones(1, length, LATENT_CHANNELS, device=device, dtype=dtype),
                        is_covers=torch.zeros(1, device=device, dtype=dtype), silence_latent=silence, seed=int(seed),
                        **extra)
                    latents = out["target_latents"].float()
                    wave = self.get_codec().decode(latents)[0]
                    base = re.sub(r"[^A-Za-z0-9._-]+", "_", str(prompt.get("name") or "")).strip("._") or "prompt"
                    name, n = base, 2
                    while name.lower() in used:  # two prompts never share a file, also on Windows
                        name, n = f"{base}_{n}", n + 1
                    used.add(name.lower())
                    path = folder / f"{name}.wav"
                    sf.write(str(path), wave.T.numpy(), SAMPLE_RATE)
                    seconds_out = round(wave.shape[-1] / SAMPLE_RATE, 2)
                    del out, latents, wave
                    yield {"step": int(step), "name": name, "path": str(path), "seconds": seconds_out}
        finally:
            for name, original in moved.items():
                getattr(model, name).to(original)
            if self._reloadable():
                self.release_encoders()  # the text encoder and VAE are freed after each render set
