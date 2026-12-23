"""The HeartMuLa stage: a LoRA on HeartMuLa-oss-3B (a Llama-3.2 backbone and a small Llama decoder over HeartCodec's
8 codebooks at 12.5 frames a second), trained with next-token cross entropy. HeartMuLa published no training code;
this follows the layout heartlib's generation pipeline reads (src/heartlib/pipelines/music_generation.py):

- The prompt rows: `<tag>caption</tag>` token ids (lower case, BOS/EOS around them), one row for the MuQ-MuLan
  reference embedding (zeros: no reference audio, as heartlib generates), then the lyrics' token ids (lower case,
  BOS/EOS). Each prompt row holds its id in the text column (the 9th); the 8 audio columns are empty.
- Then the song's frames, each row holding the frame's 8 codes (HeartCodec-oss-encoder tokens) with the text column
  masked out.
- The backbone's state before each frame predicts that frame's codebook 0; the decoder reads that state and the
  frame's codebooks 0..k-1 to predict codebook k (k = 1..7). After the last frame of a whole song, codebook 0 learns
  the end-of-audio id (8193): heartlib stops when it samples it. That rule is a guess (no training code to copy).
- Every crop starts at the song start (window policy "head"), because generation always does: the backbone holds
  8192 positions, about 10 minutes of frames.
- Caption dropout swaps every text and MuQ row for the unconditional embedding, which is what heartlib's
  classifier-free guidance (cfg_scale 1.5) reads for its second branch.
"""
from __future__ import annotations

import gc
import hashlib
import json
import logging
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import nn

from ...core.names import unique_names
from ...core.stage import CacheField, Stage
from ...core.window import Window
from ..acestep15.stage import (AUDIO_RULE, custom_caption, load_audio_stereo, mono_entry_current, resolve_device,
                               torch_dtype)

log = logging.getLogger("rulzmusic")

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


@dataclass
class HeartMuLaFiles:
    model: Path  # HeartMuLa-oss-3B-happy-new-year folder (config.json, model-*.safetensors)
    codec: Path  # HeartCodec-oss-20260123 folder (the decoder and the shared quantizer)
    encoder: Path  # HeartCodec-oss-encoder folder
    tokenizer: Path  # HeartMuLaGen tokenizer.json


# ---- the prompt
def tags_text(caption: str) -> str:
    """heartlib: lower case, wrapped in <tag> ... </tag>."""
    tags = caption.strip().lower()
    if not tags.startswith("<tag>"):
        tags = f"<tag>{tags}"
    if not tags.endswith("</tag>"):
        tags = f"{tags}</tag>"
    return tags


def _wrap(ids: list[int]) -> list[int]:
    from .vendor.model import TEXT_BOS, TEXT_EOS

    if not ids or ids[0] != TEXT_BOS:
        ids = [TEXT_BOS] + ids
    if ids[-1] != TEXT_EOS:
        ids = ids + [TEXT_EOS]
    return ids


def prompt_ids(tokenizer: Any, caption: str, lyrics: str) -> list[int]:
    """Tag ids, the MuQ slot (MUQ_SLOT), lyric ids: heartlib's preprocess."""
    from ...prep.timing import normalise_lyrics

    tags = _wrap(list(tokenizer.encode(tags_text(caption)).ids))
    words = _wrap(list(tokenizer.encode(normalise_lyrics(lyrics or "").lower()).ids))
    return tags + [MUQ_SLOT] + words


def prompt_rows(ids: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, int]:
    """Cached prompt ids -> tokens [P, 9], mask [P, 9] (the text column) and the MuQ row index."""
    from .vendor.model import PARALLEL

    ids = ids.long()
    slot = (ids == MUQ_SLOT).nonzero()
    if slot.numel() != 1:
        raise ValueError("the cached prompt has no MuQ slot")
    muq = int(slot[0, 0])
    tokens = torch.zeros(ids.shape[0], PARALLEL, dtype=torch.long)
    tokens[:, -1] = ids.clamp(min=0)
    mask = torch.zeros_like(tokens, dtype=torch.bool)
    mask[:, -1] = True
    return tokens, mask, muq


def frame_rows(codes: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """codes [8, N] -> rows [N, 9] (text column empty) and their mask (the 8 audio columns)."""
    from .vendor.model import EMPTY_ID, PARALLEL

    n = codes.shape[1]
    rows = torch.full((n, PARALLEL), EMPTY_ID, dtype=torch.long)
    rows[:, :-1] = codes.T.long()
    mask = torch.ones_like(rows, dtype=torch.bool)
    mask[:, -1] = False
    return rows, mask


def lora_module_names(model: nn.Module, targets: tuple[str, ...], parts: str) -> list[str]:
    roots = {"both": ("backbone.layers.", "decoder.layers."), "backbone": ("backbone.layers.",),
             "decoder": ("decoder.layers.",)}[parts]
    return [name for name, m in model.named_modules()
            if isinstance(m, nn.Linear) and name.startswith(roots) and name.rsplit(".", 1)[-1] in targets]


def fingerprint_folder(path: str | Path) -> str:
    """Names, sizes and mtimes of a model folder's weight files (hashing gigabytes is too slow for a cache key)."""
    p = Path(path)
    parts = []
    for f in sorted(p.glob("*.safetensors")) + sorted(p.glob("*.json")):
        st = f.stat()
        parts.append(f"{f.name}:{st.st_size}:{st.st_mtime_ns}")
    if p.is_file():
        st = p.stat()
        parts.append(f"{p.name}:{st.st_size}:{st.st_mtime_ns}")
    return hashlib.sha256("|".join(parts).encode()).hexdigest()[:16]


def load_folder_state(folder: Path, dtype: torch.dtype, strip: str = "", only: str = "") -> dict[str, torch.Tensor]:
    """All tensors of a folder's safetensors files (with `only`, those whose name, after `strip`, starts with it),
    converted to `dtype` one at a time (the release is float32)."""
    from safetensors import safe_open

    out: dict[str, torch.Tensor] = {}
    files = sorted(Path(folder).glob("*.safetensors"))
    if not files:
        raise FileNotFoundError(f"no .safetensors files in {folder}")
    for f in files:
        with safe_open(str(f), framework="pt", device="cpu") as handle:
            for key in handle.keys():
                name = key[len(strip):] if strip and key.startswith(strip) else key
                if not name.startswith(only):
                    continue
                t = handle.get_tensor(key)
                out[name] = t.to(dtype) if t.is_floating_point() else t
    return out


class HeartMuLaCodec:
    """HeartCodec (vendored from heartlib): the encoder makes training tokens, the decoder renders samples."""

    def __init__(self, files: HeartMuLaFiles, device: torch.device) -> None:
        self.files = files
        self.device = device
        self._decoder = None
        self._encoder = None
        self._quantizer = None

    def _config(self):
        from .vendor.heartcodec.configuration_heartcodec import HeartCodecConfig

        data = json.loads((self.files.codec / "config.json").read_text(encoding="utf-8"))
        data.pop("encoder_config", None)
        return HeartCodecConfig(**data)

    def decoder(self):
        if self._decoder is None:
            from .vendor.heartcodec.models.decoder import HeartCodecDecoder

            config = self._config()
            sd = load_folder_state(self.files.codec, torch.float32, strip="decoder.")
            dec = HeartCodecDecoder(config)
            dec.load_state_dict(sd, strict=True)
            self._decoder = dec.eval().requires_grad_(False)
        return self._decoder.to(self.device)

    def quantizer(self):
        """The decoder's RVQ, all the encoder needs of it: read alone (about 16 MB) unless the decoder is loaded."""
        if self._decoder is not None:
            return self._decoder.quantizer.to(self.device)
        if self._quantizer is None:
            from .vendor.heartcodec.models.flow_matching import build_quantizer

            prefix = "flow_matching.vq_embed."
            sd = load_folder_state(self.files.codec, torch.float32, strip="decoder.", only=prefix)
            quantizer = build_quantizer(self._config())
            quantizer.load_state_dict({k[len(prefix):]: v for k, v in sd.items()}, strict=True)
            self._quantizer = quantizer.eval().requires_grad_(False)
        return self._quantizer.to(self.device)

    def tokenize(self, wave: torch.Tensor, sample_rate: int) -> torch.Tensor:
        if self._encoder is None:
            from .vendor.heartcodec.models.encoder import HeartCodecEncoder

            folder = self.files.encoder
            cfg_path = folder / "config.json" if (folder / "config.json").is_file() else folder / "encoder_config.json"
            enc = HeartCodecEncoder(json.loads(cfg_path.read_text(encoding="utf-8")))
            sd = load_folder_state(folder, torch.float32, strip="encoder.")
            enc.load_state_dict(sd, strict=True)
            self._encoder = enc.eval()
        self._encoder.to(self.device)
        return self._encoder.tokenize(wave, sample_rate, self.quantizer())

    def detokenize(self, codes: torch.Tensor, steps: int) -> torch.Tensor:
        return self.decoder().detokenize(codes, num_steps=steps, disable_progress=True)

    def release(self) -> None:
        self._decoder = None
        self._encoder = None
        self._quantizer = None

    def offload(self) -> None:
        """Move the decoder to system RAM, freeing its VRAM (about 6 GB in float32), without dropping it: the next
        detokenize moves it back instead of reading it again (render sets during training). The encoder is dropped."""
        if self._decoder is not None:
            self._decoder.to("cpu")
        self._encoder = None
        self._quantizer = None


class HeartMuLaStage(Stage):
    objective = "tokens"
    frame_rate = FRAME_RATE
    crop_multiple = 1
    family_name = "heartmula"
    supports_lyrics = True

    def __init__(self, settings: HeartMuLaSettings | None = None, files: HeartMuLaFiles | None = None, *,
                 model: nn.Module | None = None, codec: Any = None, tokenizer: Any = None) -> None:
        self.settings = settings or HeartMuLaSettings()
        self.files = files
        self.max_seconds = float(self.settings.max_seconds)
        self._model = model  # injected in tests; else loaded from files.model
        self._codec = codec
        self._tokenizer = tokenizer
        self.model: nn.Module | None = None
        self.injected: dict = {}
        self.trained_settings: HeartMuLaSettings | None = None

    def window_policy(self) -> str:
        return "head"

    # ---- parts
    def tokenizer(self):
        if self._tokenizer is None:
            from tokenizers import Tokenizer

            self._tokenizer = Tokenizer.from_file(str(self.files.tokenizer))
        return self._tokenizer

    def codec(self):
        if self._codec is None:
            if self.files is None:
                raise RuntimeError("HeartMuLa has no model files (resolve them first)")
            self._codec = HeartMuLaCodec(self.files, resolve_device(self.settings.device))
        return self._codec

    def release_encoders(self) -> None:
        if self.files is not None and self._codec is not None and hasattr(self._codec, "release"):
            self._codec.release()
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    # ---- cache
    def fingerprints(self) -> dict[str, str]:
        if self.files is None:
            return {"codes": "test", "prompt": "test"}
        codec = hashlib.sha256(f"{fingerprint_folder(self.files.codec)}:{fingerprint_folder(self.files.encoder)}"
                               .encode()).hexdigest()[:16]
        return {"codes": codec, "prompt": f"{fingerprint_folder(self.files.tokenizer)}:{PROMPT_FORMAT}"}

    def cache_settings(self) -> dict[str, Any]:
        s = self.settings
        return {"tag_position": s.tag_position, "cache_max_seconds": s.cache_max_seconds,
                "audio_source": s.audio_source, "prompt_format": PROMPT_FORMAT}

    def cache_fields(self) -> list[CacheField]:
        fp = self.fingerprints()
        return [CacheField("codes", True, fp["codes"]), CacheField("prompt_ids", False, fp["prompt"])]

    def entry_current(self, entry: dict, item: dict) -> bool:
        """Whether build_cache would still give this cached entry."""
        return mono_entry_current(entry, item)

    def sample_caption(self, item: dict) -> str:
        return custom_caption(item.get("caption", ""), item.get("custom_tag", ""),
                              item.get("tag_position", self.settings.tag_position))

    def build_cache(self, item: dict) -> dict[str, Any]:
        """One song -> its HeartCodec codes [8, N] at 12.5 per second and the prompt's ids."""
        s = self.settings
        wave = item.get("waveform")
        rate = int(item.get("sample_rate") or SAMPLE_RATE)
        if wave is None:
            wave, rate = load_audio_stereo(item["audio_path"], CODEC_RATE, s.cache_max_seconds), CODEC_RATE
        wave = wave.float()
        if wave.ndim == 1:
            wave = wave.unsqueeze(0)
        wave = wave[:, : int(s.cache_max_seconds * rate)]
        with torch.no_grad():
            codes = self.codec().tokenize(wave, rate).long().cpu()
        if codes.ndim != 2 or codes.shape[0] != 8 or codes.shape[1] < 1:
            raise ValueError(f"{item.get('audio_path', 'the song')} gave no HeartCodec frames")
        ids = prompt_ids(self.tokenizer(), self.sample_caption(item), item.get("lyrics") or "")
        return {"codes": codes.to(torch.int32), "prompt_ids": torch.tensor(ids, dtype=torch.int32),
                "song_length": int(codes.shape[1]), "audio_rule": AUDIO_RULE}

    # ---- the model
    def _build_model(self) -> nn.Module:
        if self._model is not None:
            return self._model
        from .vendor.model import HeartMuLa, HeartMuLaConfig

        folder = self.files.model
        config = HeartMuLaConfig.from_json(json.loads((folder / "config.json").read_text(encoding="utf-8")))
        dtype = torch_dtype(self.settings.model_dtype)
        sd = load_folder_state(folder, dtype)
        model = HeartMuLa.load_from_state_dict(config, sd, dtype=dtype)
        del sd
        gc.collect()
        return model

    def load_trainable(self, cfg: Any = None) -> dict[str, nn.Module]:
        from ...common.lora import inject_lora

        s = self.settings
        keys = ("rank", "alpha", "dropout")
        overrides = {k: (cfg.get(k) if isinstance(cfg, dict) else getattr(cfg, k, None)) for k in keys}
        s = replace(s, **{k: v for k, v in overrides.items() if v is not None})
        model = self._build_model()
        model.requires_grad_(False)
        model.eval()
        if s.gradient_checkpointing:
            model.enable_gradient_checkpointing()
        model.to(resolve_device(s.device))
        names = lora_module_names(model, s.targets, s.parts)
        self.injected = inject_lora(model, s.rank, s.alpha, (), dropout=s.dropout, names=names)
        if not self.injected:
            raise ValueError(f"no layer matches the LoRA targets {s.targets}")
        for m in self.injected.values():
            m.to(resolve_device(s.device))
        log.info("HeartMuLa LoRA rank %d alpha %g on %d layers (%s)", s.rank, s.alpha, len(self.injected), s.parts)
        self.model = model
        self.trained_settings = s
        return {"heartmula": model}

    def set_strength(self, value: float) -> None:
        from ...common.lora import set_multiplier

        set_multiplier(self.injected, value)

    # ---- examples
    def make_example(self, cached: dict, window: Window, rng: np.random.Generator, drop_cond: bool) -> dict:
        if window.start != 0:
            raise ValueError("HeartMuLa crops start at the song start")
        codes = cached["codes"][:, : window.end].long()
        n = codes.shape[1]
        share = float(self.settings.decoder_frames)
        if share >= 1:
            rows = torch.arange(n)
        else:
            k = max(1, int(round(n * share)))
            rows = torch.from_numpy(np.sort(rng.choice(n, size=k, replace=False))).long()
        return {"codes": codes, "prompt_ids": cached["prompt_ids"].long(), "decoder_rows": rows,
                "whole": window.end >= int(cached["song_length"]), "uncond": bool(drop_cond)}

    def collate(self, examples: list[dict]) -> dict[str, Any]:
        if len(examples) != 1:
            raise ValueError("heartmula trains with batch_size 1; raise grad_accum instead")
        e = examples[0]
        ptoks, pmask, muq = prompt_rows(e["prompt_ids"])
        ftoks, fmask = frame_rows(e["codes"])
        return {"tokens": torch.cat([ptoks, ftoks])[None], "tokens_mask": torch.cat([pmask, fmask])[None],
                "prompt_len": int(ptoks.shape[0]), "muq_index": muq, "codes": e["codes"][None],
                "decoder_rows": e["decoder_rows"], "whole": e["whole"],
                "uncond": torch.tensor([e["uncond"]])}

    def logits_and_targets(self, nets: dict[str, nn.Module], batch: dict[str, Any]
                           ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Codebook 0 of every frame (and end-of-audio after a whole song), then codebooks 1-7 of the decoder rows,
        as one flat sequence [1, M, V] for masked_ce. With parts "decoder" codebook 0 is left out (the backbone has
        no LoRA), with parts "backbone" the decoder's."""
        from .vendor.model import AUDIO_EOS

        model = nets["heartmula"]
        parts = (self.trained_settings or self.settings).parts
        codes = batch["codes"][0]  # [8, N]
        n = codes.shape[1]
        rows = batch["decoder_rows"].to(codes.device) if parts != "backbone" else None
        uncond = batch["uncond"].to(codes.device) if bool(batch["uncond"].any()) else None
        c0, dec = model.train_logits(batch["tokens"], batch["tokens_mask"], int(batch["muq_index"]),
                                     int(batch["prompt_len"]), uncond, rows)
        logits, targets, masks = [], [], []
        if parts != "decoder":
            t0 = torch.cat([codes[0], codes.new_full((1,), AUDIO_EOS)])
            m0 = torch.ones(n + 1, dtype=torch.bool, device=codes.device)
            m0[-1] = bool(batch["whole"])
            logits.append(c0)
            targets.append(t0)
            masks.append(m0)
        if dec is not None:
            logits.append(dec.reshape(-1, dec.shape[-1]))
            targets.append(codes[1:, rows].T.reshape(-1))
            masks.append(torch.ones(dec.shape[0] * dec.shape[1], dtype=torch.bool, device=codes.device))
        return torch.cat(logits)[None], torch.cat(targets)[None], torch.cat(masks)[None]

    # ---- renders
    def render(self, nets: dict[str, nn.Module], prompts: list[dict], seconds: float, seed: int, steps: int,
               guidance: float, out_dir: str | Path, step: int):
        return self._render(nets, prompts, seconds, seed, steps, guidance, out_dir, step)

    def render_all(self, *args, **kwargs) -> list[dict]:
        return list(self._render(*args, **kwargs))

    def _render(self, nets, prompts, seconds, seed, steps, guidance, out_dir, step):
        """Each prompt: the model writes frames (top-k 50, temperature 1, classifier-free guidance `cfg_scale`, as
        heartlib) until it ends the song or reaches `seconds`; HeartCodec renders them with `codec_steps` flow steps.
        `steps` and `guidance` of the sample settings are not used. 48 kHz stereo WAVs in
        `out_dir/step-NNNNNN/<name>.wav`."""
        import soundfile as sf

        s = self.settings
        model = nets["heartmula"]
        device = model.device
        folder = Path(out_dir) / f"step-{step:06d}"
        folder.mkdir(parents=True, exist_ok=True)
        try:
            for prompt, name in zip(prompts, unique_names([p.get("name") for p in prompts])):
                ids = prompt_ids(self.tokenizer(), str(prompt.get("caption") or ""), str(prompt.get("lyrics") or ""))
                toks, mask, muq = prompt_rows(torch.tensor(ids))
                gen = torch.Generator(device=device).manual_seed(int(seed))
                torch.manual_seed(int(seed))  # HeartCodec's flow noise
                with torch.no_grad():
                    codes = model.generate(toks[None].to(device), mask[None].to(device), muq,
                                           max(1, int(round(float(seconds) * FRAME_RATE))), temperature=s.temperature,
                                           topk=s.topk, cfg_scale=s.cfg_scale, generator=gen)
                    if codes.shape[1] == 0:
                        codes = torch.zeros(8, 1, dtype=torch.long)
                    wave = self.codec().detokenize(codes, int(s.codec_steps)).float().cpu()
                wave = wave[..., : int(codes.shape[1] / FRAME_RATE * SAMPLE_RATE)]
                if wave.ndim == 1:
                    wave = wave[None]
                path = folder / f"{name}.wav"
                sf.write(str(path), wave.T.numpy(), SAMPLE_RATE)
                yield {"step": int(step), "name": name, "path": str(path),
                       "seconds": round(wave.shape[-1] / SAMPLE_RATE, 2)}
        finally:  # also when the generator is closed early: the codec (about 6 GB) takes no part in training
            if self.files is not None and self._codec is not None and hasattr(self._codec, "offload"):
                self._codec.offload()
                gc.collect()
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()

    # ---- export
    def lora_pairs(self) -> dict[str, tuple[torch.Tensor, torch.Tensor]]:
        return {name: (m.lora_down.weight, m.lora_up.weight) for name, m in self.injected.items()}

    def export_run(self, out_dir: Path, name: str, meta: dict) -> dict[str, Path]:
        from .export import write_lora

        if not self.injected:
            raise ValueError("nothing to export: no LoRA has been added (load_trainable first)")
        s = self.trained_settings or self.settings
        return write_lora(Path(out_dir), name, self.lora_pairs(), s, meta)
