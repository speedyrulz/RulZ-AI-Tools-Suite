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
import sys
from collections import OrderedDict
from contextlib import contextmanager, nullcontext
from dataclasses import replace
from pathlib import Path
from typing import Any, Callable, Iterable

import numpy as np
import torch

from ...common.finetune import DeltaIdentity, FineTuneError, LoraFactors
from ...common.lora import LoRALinear, adapter_label, inject_lora, set_extras_enabled, set_multiplier
from ...core.config import setting
from ...core.names import unique_names
from ...core.stage import CacheField, Stage
from ...core.window import Window
from ...lorafile import LoraFile, check_fit
from ...prep.textlength import warn_if_cut
from ...runsettings import MIN_KEPT_SECONDS
from . import finetune as ace_finetune
from .settings import (  # noqa: F401 - also read from here
    custom_caption, DEFAULT_TARGETS, AUDIO_SOURCES, VARIANTS, TRAIN_VARIANTS, ADAPTERS, BASE_PRECISIONS, SAMPLE_RATE,
    AUDIO_RULE, LATENT_RATE, LATENT_CHANNELS, TEXT_TOKENS, LYRIC_TOKENS, WEIGHT_SUFFIXES, DEFAULT_DIT_INSTRUCTION,
    SFT_GEN_PROMPT, AceStepFiles, AceStepSettings, build_metas_str, build_text_prompt)

log = logging.getLogger("rulzmusic")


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


def load_item_audio(item: dict, sample_rate: int, max_seconds: float | None = None) -> torch.Tensor:
    """A dataset item's audio (load_audio_stereo of its "audio_path"), cut to its "trim" ([start, end or None] in
    seconds) when it has one: `max_seconds` then counts from the start of the trimmed part. A ValueError naming the
    song when the trim leaves too little of the file (it may have been replaced by a shorter one)."""
    if not item.get("trim"):
        return load_audio_stereo(item["audio_path"], sample_rate, max_seconds)
    start, end = item["trim"]
    stops = [t for t in (end, None if max_seconds is None else start + max_seconds) if t is not None]
    wave = load_audio_stereo(item["audio_path"], sample_rate, min(stops) if stops else None)
    wave = wave[:, round(start * sample_rate):]
    least = MIN_KEPT_SECONDS if max_seconds is None else min(MIN_KEPT_SECONDS, max_seconds)
    if wave.shape[1] < (least - 0.05) * sample_rate:
        song = item.get("song_name") or Path(str(item["audio_path"])).name
        raise ValueError(f"The trim of {song} leaves only {wave.shape[1] / sample_rate:.1f} s of audio (at least "
                         f"{MIN_KEPT_SECONDS:g} s is needed): change it on the Dataset page.")
    return wave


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


def _on_device_while_running(module: torch.nn.Module, device: torch.device):
    """Keep `module` where it is and have it on `device` only during its forward. Returns a function that ends this
    (and moves the module back if a forward failed half way)."""
    home = next((p.device for p in module.parameters()), torch.device("cpu"))
    hooks = [module.register_forward_pre_hook(lambda m, args: (m.to(device), None)[1]),
             module.register_forward_hook(lambda m, args, out: (m.to(home), None)[1])]

    def restore() -> None:
        for hook in hooks:
            hook.remove()
        module.to(home)

    return restore


@contextmanager
def unfilled_weights():
    """Modules built inside keep their weights unfilled (random starting values cost seconds per billion parameters)
    and the CPU random number generator is left as it was. Only for a model whose every weight is then loaded: load
    with strict=True."""
    try:
        from transformers.initialization import no_init_weights
    except ImportError:  # older transformers: random init runs, then the weights overwrite it
        no_init_weights = nullcontext
    with torch.random.fork_rng(devices=[]), no_init_weights():
        yield


def load_official_model(variant: str, folder: str | Path, dtype: torch.dtype, attn_implementation: str = "sdpa"):
    """The official model class built from `folder` (config.json plus model.safetensors or its shards).

    `from_pretrained` cannot be used: transformers 5 builds the model on the meta device, and the official
    ResidualFSQ layer asserts on a tensor value while it is built. So the model is built on the CPU in `dtype`
    (without random weight init, which the checkpoint overwrites) and the weights are copied in; any weight the
    checkpoint lacks is an error, and so is any checkpoint weight the model does not have. The shards are loaded one
    at a time (an XL checkpoint is about 20 GB: all of it in one state dict would double the memory).
    """
    from safetensors.torch import load_file

    folder = Path(folder)
    cls = model_class(variant)
    config = cls.config_class.from_pretrained(str(folder))
    config._attn_implementation = attn_implementation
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
    _copy_weights(model, folder, lambda path: load_file(str(path)))
    return _cast(model, dtype).eval()


class ConditionModel(torch.nn.Module):
    """The part of the official model that encodes a song's text and lyrics, under the names it has there."""

    def __init__(self, encoder: torch.nn.Module, hidden_size: int) -> None:
        super().__init__()
        self.encoder = encoder
        self.null_condition_emb = torch.nn.Parameter(torch.empty(1, 1, hidden_size))


def load_condition_model(variant: str, folder: str | Path, dtype: torch.dtype, attn_implementation: str = "sdpa"
                         ) -> ConditionModel:
    """The condition encoder and `null_condition_emb` of the model in `folder`, exactly as load_official_model gives
    them, without building and reading the rest (the decoder is most of the checkpoint, and encoding songs does not
    run it). The CPU random number generator is left as it was."""
    from safetensors import safe_open

    folder = Path(folder)
    cls = model_class(variant)
    config = cls.config_class.from_pretrained(str(folder))
    config._attn_implementation = attn_implementation
    if variant.startswith("xl-"):  # its encoder has sizes of its own, as in the official model's __init__
        config.hidden_size = config.encoder_hidden_size
        config.intermediate_size = config.encoder_intermediate_size
        config.num_attention_heads = config.encoder_num_attention_heads
        config.num_key_value_heads = config.encoder_num_key_value_heads

    def read(path: Path) -> dict[str, torch.Tensor]:
        with safe_open(str(path), framework="pt") as shard:  # opened also without a wanted weight: a cut file shows
            return {k: shard.get_tensor(k) for k in shard.keys()
                    if k.startswith("encoder.") or k == "null_condition_emb"}

    previous = torch.get_default_dtype()
    torch.set_default_dtype(dtype)
    try:
        with unfilled_weights():
            model = ConditionModel(sys.modules[cls.__module__].AceStepConditionEncoder(config), config.hidden_size)
    finally:
        torch.set_default_dtype(previous)
    _copy_weights(model, folder, read)
    return _cast(model, dtype).eval()


def _copy_weights(model: torch.nn.Module, folder: Path, read: Callable[[Path], dict[str, torch.Tensor]]) -> None:
    """Copy the checkpoint in `folder` into `model`, one shard at a time; `read(path)` gives the tensors of a shard that
    the model wants. A weight that is in two shards, that the model lacks or that the shards lack is an error."""
    import json

    index = folder / "model.safetensors.index.json"
    if index.exists():
        names = sorted(set(json.loads(index.read_text(encoding="utf-8"))["weight_map"].values()))
    else:
        names = ["model.safetensors"]
    seen: set[str] = set()
    unexpected: list[str] = []
    for name in names:
        shard = read(folder / name)
        twice = sorted(seen.intersection(shard))
        if twice:  # a later shard would silently replace the earlier copy
            raise RuntimeError(f"{folder}: {len(twice)} weights are in more than one shard, for example {twice[:3]}")
        _, extra = model.load_state_dict(shard, strict=False)  # copies the matching tensors, cast to the model's dtype
        seen.update(shard)
        unexpected.extend(extra)
        del shard
    missing = sorted(set(model.state_dict()) - seen)
    if missing:
        raise RuntimeError(f"{folder} lacks {len(missing)} weights of the model, for example {missing[:3]}")
    if unexpected:
        raise RuntimeError(f"{folder} has {len(unexpected)} weights the model does not have, for example "
                           f"{sorted(unexpected)[:3]}")


def _cast(model: torch.nn.Module, dtype: torch.dtype) -> torch.nn.Module:
    """The model in `dtype`, but its rotary inverse frequencies in float32, where the official from_pretrained computes
    them."""
    freqs = {n: b.detach().clone() for n, b in model.named_buffers() if n.rsplit(".", 1)[-1].endswith("inv_freq")}
    model = model.to(dtype)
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
        self._file_loras: list[list[tuple]] = []  # per LoRA file: (module, kind, first factor, second factor)
        self._second_strength = 1.0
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
        "timesignature", "duration", "custom_tag", optional "timing" and "trim"}. Returns the cached tensors and "song_length" in
        frames. With section crops and the item's lyric "timing", also one condition per section window
        ("segment_starts" in frames, "segment_states", "segment_masks", "segment_lyrics"; see make_example)."""
        s = self.settings
        device = resolve_device(s.device)
        dtype = torch_dtype(s.model_dtype)
        wave = item.get("waveform")
        if wave is None:
            wave = load_item_audio(item, SAMPLE_RATE, s.cache_max_seconds)
        wave = wave.float()
        if wave.ndim == 1:
            wave = wave.unsqueeze(0)
        if wave.shape[0] == 1:
            wave = wave.expand(2, -1)
        wave = wave[:, : int(s.cache_max_seconds * SAMPLE_RATE)]
        if wave.shape[-1] < SAMPLE_RATE // int(LATENT_RATE):  # the VAE cannot encode less than one frame
            raise ValueError(f"{item.get('audio_path') or 'the song'} is too short to train on (under 0.04 seconds): "
                             "remove it from the dataset")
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
            song = item.get("song_name") or Path(str(item.get("audio_path") or "a song")).name
            text_hidden, text_mask = self._encode_text(tokenizer, text_encoder, self.text_prompt(item, duration),
                                                       device, dtype, what=f"the caption prompt of {song}")
            cond = self._condition(device, dtype)

            def encode(lyrics: str, what: str = "") -> tuple[torch.Tensor, torch.Tensor]:
                lyric_hidden, lyric_mask = self._encode_lyrics(tokenizer, text_encoder, lyrics, device, dtype,
                                                               what=what)
                refer = torch.zeros(1, 1, LATENT_CHANNELS, device=device, dtype=dtype)
                return cond.encoder(
                    text_hidden_states=text_hidden, text_attention_mask=text_mask,
                    lyric_hidden_states=lyric_hidden, lyric_attention_mask=lyric_mask,
                    refer_audio_acoustic_hidden_states_packed=refer,
                    refer_audio_order_mask=torch.zeros(1, device=device, dtype=torch.long))

            sections = self.section_windows(item, length)
            # with section crops the crops use their own lines, so a cut in the whole lyrics is not one that matters
            enc_states, enc_mask = encode(item.get("lyrics") or "[Instrumental]",
                                          "" if sections else f"the lyrics of {song}")
            segment_states = [encode(text, f"the lyrics of {song} (section crop at frame {start})")
                              for start, text in sections]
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
    def _encode_text(tokenizer, text_encoder, prompt: str, device, dtype, what: str = ""):
        """Prompt -> [1, 256, text_dim] hidden states and mask, as ACE-Step's preprocess_text.encode_text (MIT)."""
        inputs = tokenizer(prompt, padding="max_length", max_length=TEXT_TOKENS, truncation=True,
                           return_tensors="pt")
        warn_if_cut(log, tokenizer, prompt, inputs.attention_mask, TEXT_TOKENS, what)
        ids = inputs.input_ids.to(device)
        mask = inputs.attention_mask.to(device).to(dtype)
        return text_encoder(ids).last_hidden_state.to(dtype), mask

    @staticmethod
    def _encode_lyrics(tokenizer, text_encoder, lyrics: str, device, dtype, what: str = ""):
        """Lyrics -> [1, 512, text_dim] token embeddings and mask, as preprocess_lyrics.encode_lyrics (MIT)."""
        inputs = tokenizer(lyrics, padding="max_length", max_length=LYRIC_TOKENS, truncation=True,
                           return_tensors="pt")
        warn_if_cut(log, tokenizer, lyrics, inputs.attention_mask, LYRIC_TOKENS, what)
        ids = inputs.input_ids.to(device)
        mask = inputs.attention_mask.to(device).to(dtype)
        return text_encoder.embed_tokens(ids).to(dtype), mask

    def _condition(self, device: torch.device, dtype: torch.dtype):
        """The model whose frozen `encoder` combines text, lyrics and reference audio: the one that trains when it is
        loaded, else only that part of the DiT checkpoint."""
        if self._condition_model is None:
            s = self.settings
            if self.model is not None:
                self._condition_model = self.model
            elif self._model_factory is not None or self.files is None:
                self._condition_model = self._build_model()
            else:
                self._condition_model = load_condition_model(s.variant, self.files.dit_dir, torch_dtype(s.model_dtype),
                                                             s.attn_implementation)
        self._condition_model.encoder.to(device)  # only the condition encoder runs; the decoder is not needed here
        if self.null_condition is None:
            self.null_condition = self._condition_model.null_condition_emb.detach().float().cpu().clone()
        return self._condition_model

    def release_encoders(self, keep_codec: bool = False) -> None:
        """Drop the VAE, text encoder and condition model after caching (the trainable model, if loaded, stays).
        `keep_codec` (after a render set) moves the VAE to system RAM instead of dropping it, so the next set does not
        read it from disk again."""
        self._text_encoder = self._tokenizer = None
        if self._condition_model is not None and self._condition_model is self.model:
            self.model.encoder.to("cpu")  # the trainable model keeps its condition encoder off the GPU
        self._condition_model = None
        if keep_codec and hasattr(self.codec, "offload"):
            self.codec.offload()
        elif hasattr(self.codec, "release"):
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
        model = self._load_frozen(s)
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
        return {"dit": model}

    def _load_frozen(self, s: AceStepSettings) -> torch.nn.Module:
        """The DiT with every weight frozen, quantized when `s` says so, its decoder on the device; no adapter yet."""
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
        self._file_loras = []
        self.model = model
        self.null_condition = null_condition
        self.timestep_mu = float(model.config.timestep_mu)
        self.timestep_sigma = float(model.config.timestep_sigma)
        return model

    def load_lora_files(self, files: list[LoraFile], second: float = 1.0) -> dict[str, torch.nn.Module]:
        """The frozen DiT with one or two LoRA files (rulzmusic.lorafile) on it, for renders. `set_strength` sets the
        first one's strength; the second stays at `second`. Each file's layers must all be in the decoder."""
        tensors = [file.tensors() for file in files]  # first: a damaged file is refused before the model loads
        model = self._load_frozen(self.settings)
        layers = {n: m for n, m in model.decoder.named_modules() if hasattr(m, "in_features")}
        names = {k: n for n in layers for k in (n, n.replace(".", "_"))}  # LoKr files write "_" for "."
        sizes = {k: (layers[n].out_features, layers[n].in_features) for k, n in names.items()}
        for file in files:
            check_fit(file, sizes)
        for file, weights in zip(files, tensors):
            kind, a, b = ("lokr", "lokr_w1", "lokr_w2") if file.adapter == "lokr" else ("lora", "lora_A", "lora_B")
            self._file_loras.append([(names[m], kind, t[a], t[b]) for m, t in weights.items()])
        # wrappers whose own adapter stays off (multiplier 0): the files are their extras
        self.injected = inject_lora(model.decoder, 1, 1.0, (), names={n for e in self._file_loras for n, *_ in e})
        set_multiplier(self.injected, 0.0)
        model.requires_grad_(False)
        self._second_strength = float(second)
        self.set_strength(1.0)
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
        batch = setting(cfg, "batch_size", 1)
        checkpointing = bool(setting(cfg, "gradient_checkpointing", s.gradient_checkpointing))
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
            context_latents=batch["context_latents"].to(dtype),
            use_cache=False)  # as in training; in eval mode it would keep every layer's keys and values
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
        injected module's multiplier; 1.0 is how it trains. With LoRA files (load_lora_files) it is the first file's
        strength, and 0 leaves the second one out too."""
        if not self._file_loras:
            set_multiplier(self.injected, float(value))
            return
        for m in self.injected.values():
            m.extras = []
        if value:
            for entries, strength in zip(self._file_loras, (float(value), self._second_strength)):
                for name, *entry in entries:
                    self.injected[name].extras.append((*entry, strength))
        set_extras_enabled(self.model.decoder, bool(value))

    def render_all(self, *args, **kwargs) -> list[dict]:
        """Every prompt of `render`, as a list."""
        return list(self._render(*args, **kwargs))

    def _render(self, nets: dict[str, torch.nn.Module], prompts: list[dict], seconds: float, seed: int, steps: int,
                guidance: float, out_dir: str | Path, step: int):
        """Render each prompt with the LoRA as it is now (injected modules stay active, nothing is merged), with the
        official `generate_audio`, and write 48 kHz stereo WAVs to `out_dir/step-NNNNNN/<name>.wav`.

        `prompts` are dicts with `name`, `caption` and `lyrics`. `steps` and `guidance` apply to base and sft; turbo
        uses its own sampler settings. During training only the decoder and `null_condition_emb` are on the device:
        the condition encoder is there only while it runs (once per prompt), and the audio tokenizer / detokenizer, whose
        output only covers use, do not run. After each render set the text encoder is dropped and the VAE moved to
        system RAM. The caller puts the nets in eval mode (`rulzmusic.core.loop.eval_mode`). Returns [{"step", "name",
        "path", "seconds"}].
        """

        import soundfile as sf

        model = nets["dit"]
        s = self.settings
        dtype = model.null_condition_emb.dtype
        device = model.null_condition_emb.device
        length = max(1, int(round(float(seconds) * LATENT_RATE)))
        folder = Path(out_dir) / f"step-{step:06d}"
        folder.mkdir(parents=True, exist_ok=True)
        restore = None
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
                    names = {key: prompt.get("name") or "a prompt" for key, prompt in zip(keys, prompts)}
                    for key in missing:
                        th, tm = self._encode_text(tokenizer, text_encoder, key[2], device, dtype,
                                                   what=f"the caption of prompt {names[key]}")
                        lh, lm = self._encode_lyrics(tokenizer, text_encoder, key[3], device, dtype,
                                                     what=f"the lyrics of prompt {names[key]}")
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
                    self.release_encoders(keep_codec=True)  # the text encoder is not needed again until the next set
                restore = _on_device_while_running(model.encoder, device)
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
                names = unique_names([p.get("name") for p in prompts])
                for prompt, name, (th, tm, lh, lm) in zip(prompts, names, encoded):
                    out = model.generate_audio(
                        text_hidden_states=th, text_attention_mask=tm, lyric_hidden_states=lh,
                        lyric_attention_mask=lm,
                        refer_audio_acoustic_hidden_states_packed=torch.zeros(1, 1, LATENT_CHANNELS, device=device,
                                                                              dtype=dtype),
                        refer_audio_order_mask=torch.zeros(1, device=device, dtype=torch.long),
                        src_latents=silence[:, :length],
                        chunk_masks=torch.ones(1, length, LATENT_CHANNELS, device=device, dtype=dtype),
                        is_covers=torch.zeros(1, device=device, dtype=dtype), silence_latent=silence, seed=int(seed),
                        # hints for covers (is_covers is 0): given, so the model does not compute and drop them
                        precomputed_lm_hints_25Hz=torch.zeros_like(silence[:, :length]), **extra)
                    latents = out["target_latents"].float()
                    wave = self.get_codec().decode(latents)[0]
                    path = folder / f"{name}.wav"
                    sf.write(str(path), wave.T.numpy(), SAMPLE_RATE)
                    seconds_out = round(wave.shape[-1] / SAMPLE_RATE, 2)
                    del out, latents, wave
                    yield {"step": int(step), "name": name, "path": str(path), "seconds": seconds_out}
        finally:
            if restore is not None:
                restore()
            if self._reloadable():
                self.release_encoders(keep_codec=True)  # the VAE waits in system RAM for the next render set
