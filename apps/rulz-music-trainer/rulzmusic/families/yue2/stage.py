"""The YuE2 stage: one LoRA over both experts of YuE2-3B (the AR expert that writes codec tokens and the NAR expert that
renders them into VAE latents), trained the way ai-toolkit's YuE2 trainer does (MIT, vendored in `vendor/`).

What one example is (ai-toolkit extensions_built_in/audio_models/yue2/yue2_model.py, "cot off": no ABC sheet):

- The cache holds the song's VAE latents [T, 64] at 25 frames a second, the community tokenizer head's codec tokens
  [T] for the same frames (MERT-v2-FullSong features through Mothersuperior's head; the official audio tokenizer is
  unreleased) and the prompt's token ids: `<EOD> instruction [Tags] caption [Lyrics] lyrics <ABC_START> <ABC_END>
  <MUSIC_START>`.
- A crop of `max_seconds` (60 s by default, ai-toolkit's 1500 frames) is taken from the latents and the tokens. The
  AR expert reads `prompt + tokens[crop] + MUSIC_END` without gradients; its key/value cache (detached) is what the
  NAR expert attends to while it predicts the flow velocity (noise - latents) of the crop. The flow loss trains the
  NAR side of the LoRA only.
- With `ar_loss_weight` > 0 the AR side learns too: next-token cross entropy over `tokens + MUSIC_END` from the song
  start (never from a crop, so lyrics and music stay in order), on at most `ar_max_tokens` tokens (0: the whole
  cached song), added to the flow loss with that weight.
- No caption dropout: YuE2 has no unconditional prompt (the loop's dropout is ignored, with a note in the log).
"""
from __future__ import annotations

import gc
import hashlib
import logging
import re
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
        if float(self.ar_loss_weight) < 0 or int(self.ar_max_tokens) < 0:
            raise ValueError("ar_loss_weight and ar_max_tokens must not be negative")
        if self.experts == "ar" and float(self.ar_loss_weight) == 0:
            raise ValueError("experts: ar needs an ar_loss_weight above 0 (no other loss trains that expert)")
        unknown = sorted(set(self.targets) - set(TARGETS))
        if not self.targets or unknown:
            raise ValueError(f"targets must be some of {', '.join(TARGETS)}")
        if not re.fullmatch(r"[\w.-]+\.(safetensors|pt)", self.tokenizer_head):
            raise ValueError("tokenizer_head must be a file name of the community tokenizer repository")


@dataclass
class YuE2Files:
    checkpoint: Path  # Comfy-Org/YuE2 checkpoints/yue2_3b_bf16.safetensors (AR, NAR, VAE and the tokenizer json)
    head: Path  # the community tokenizer head
    mert: str = "m-a-p/MERT-v2-FullSong"  # repo id or local folder


# ---- the prompt
def normalise_lyrics(lyrics: str) -> str:
    """Section lines in YuE2's Title case ([VERSE 1] -> [Verse 1], [pre-chorus] -> [Pre-Chorus]), as ai-toolkit's
    parse_caption does; an empty text is the instrumental marker."""
    from ...prep.timing import normalise_lyrics as tidy

    out = []
    for line in tidy(lyrics).split("\n"):
        if _SECTION.match(line):
            lead, body, trail = line[: line.index("[") + 1], line[line.index("[") + 1: line.rindex("]")], \
                line[line.rindex("]"):]
            body = " ".join(w.capitalize() if w.isupper() and len(w) > 1 else w for w in body.split(" "))
            body = body[:1].upper() + body[1:]
            body = re.sub(r"-([a-z])", lambda m: "-" + m.group(1).upper(), body)
            line = lead + body + trail
        out.append(line)
    return "\n".join(out).strip() or INSTRUMENTAL


def prompt_ids(tokenizer: Any, style: str, lyrics: str) -> list[int]:
    """Everything the AR expert reads before the first codec token, "cot off" (no ABC sheet)."""
    return tokenizer.prefix_head_ids(style, normalise_lyrics(lyrics), "off") + tokenizer.abc_tail_ids([])


def lora_module_names(model: nn.Module, targets: tuple[str, ...], experts: str) -> list[str]:
    """The Linear layers the LoRA wraps: the target projections of every layer of the chosen experts."""
    roots = {"both": ("ar.model.layers.", "nar.model.layers."), "nar": ("nar.model.layers.",),
             "ar": ("ar.model.layers.",)}[experts]
    return [name for name, m in model.named_modules()
            if isinstance(m, nn.Linear) and name.startswith(roots) and name.rsplit(".", 1)[-1] in targets]


def comfy_key(module: str) -> str:
    """ai-toolkit's ComfyUI layout: `nar.<path>` -> `diffusion_model.<path>`, `ar.<path>` -> `text_encoders.<path>`."""
    if module.startswith(NAR_PREFIX):
        return COMFY_NAR + module[len(NAR_PREFIX):]
    if module.startswith(AR_PREFIX):
        return COMFY_AR + module[len(AR_PREFIX):]
    raise ValueError(f"not a YuE2 expert module: {module}")


def comfy_state_dict(pairs: dict[str, tuple[torch.Tensor, torch.Tensor]], scale: float,
                     dtype: torch.dtype = torch.bfloat16) -> dict[str, torch.Tensor]:
    """{module: (lora_down [r, in], lora_up [out, r])} -> ComfyUI keys `<key>.lora_A.weight` / `.lora_B.weight`, with
    alpha / rank folded into lora_B (no alpha key: ComfyUI then applies scale 1)."""
    out = {}
    for module, (down, up) in sorted(pairs.items()):
        key = comfy_key(module)
        out[f"{key}.lora_A.weight"] = down.detach().to("cpu", dtype).contiguous()
        out[f"{key}.lora_B.weight"] = (up.detach().to("cpu", torch.float32) * scale).to(dtype).contiguous()
    return out


def fingerprint_file(path: str | Path) -> str:
    """Size and mtime of a weight file (hashing 8 GB is too slow for a cache key)."""
    p = Path(path)
    st = p.stat()
    return hashlib.sha256(f"{p.name}:{st.st_size}:{st.st_mtime_ns}".encode()).hexdigest()[:16]


class YuE2Stage(Stage):
    objective = "flow"
    frame_rate = FRAME_RATE
    crop_multiple = 1
    family_name = "yue2"
    supports_lyrics = True

    def __init__(self, settings: YuE2Settings | None = None, files: YuE2Files | None = None, *,
                 model: nn.Module | None = None, vae: nn.Module | None = None, tokenizer: Any = None,
                 semantic: Any = None) -> None:
        self.settings = settings or YuE2Settings()
        self.files = files
        self.max_seconds = float(self.settings.max_seconds)
        self._model = model  # injected in tests; else loaded from files.checkpoint
        self._vae = vae
        self._tokenizer = tokenizer
        self._semantic = semantic
        self.model: nn.Module | None = None
        self.injected: dict = {}
        self.trained_settings: YuE2Settings | None = None
        self._dropout_noted = False

    # ---- files and parts
    def _state_dict(self) -> dict:
        from safetensors.torch import load_file

        if self.files is None:
            raise RuntimeError("YuE2 has no model files (resolve them first)")
        return load_file(str(self.files.checkpoint), device="cpu")

    def tokenizer(self):
        if self._tokenizer is None:
            from safetensors import safe_open

            from .vendor.tokenizer import YuE2TextTokenizer

            with safe_open(str(self.files.checkpoint), framework="pt", device="cpu") as f:
                raw = f.get_tensor(TOKENIZER_JSON_KEY)
            self._tokenizer = YuE2TextTokenizer(raw.numpy().tobytes())
        return self._tokenizer

    def get_vae(self) -> nn.Module:
        if self._vae is None:
            from safetensors import safe_open

            from .vendor.vae import YuE2VAE

            with safe_open(str(self.files.checkpoint), framework="pt", device="cpu") as f:
                sd = {k[len("vae."):]: f.get_tensor(k) for k in f.keys() if k.startswith("vae.")}
            self._vae = YuE2VAE.load_from_state_dict(sd, dtype=torch.float32).eval().requires_grad_(False)
        return self._vae.to(resolve_device(self.settings.device))

    def semantic(self):
        if self._semantic is None:
            from .vendor.tokenizer import SemanticTokenizer

            self._semantic = SemanticTokenizer(str(self.files.head), mert_repo=self.files.mert)
        return self._semantic.to(resolve_device(self.settings.device))

    def release_encoders(self) -> None:
        if self.files is not None:
            self._semantic = None
            self._vae = None
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    # ---- cache
    def fingerprints(self) -> dict[str, str]:
        if self.files is None:
            return {"vae": "test", "tokens": "test", "prompt": "test"}
        ckpt = fingerprint_file(self.files.checkpoint)
        return {"vae": ckpt, "tokens": hashlib.sha256(f"{fingerprint_file(self.files.head)}:{self.files.mert}"
                                                      .encode()).hexdigest()[:16],
                "prompt": f"{ckpt}:{PROMPT_FORMAT}"}

    def cache_settings(self) -> dict[str, Any]:
        s = self.settings
        return {"tag_position": s.tag_position, "cache_max_seconds": s.cache_max_seconds,
                "audio_source": s.audio_source, "tokenizer_head": s.tokenizer_head, "prompt_format": PROMPT_FORMAT}

    def cache_fields(self) -> list[CacheField]:
        fp = self.fingerprints()
        return [CacheField("target_latents", True, fp["vae"]), CacheField("tokens", True, fp["tokens"]),
                CacheField("prompt_ids", False, fp["prompt"])]

    def entry_current(self, entry: dict, item: dict) -> bool:
        """Whether build_cache would still give this cached entry: entries without "audio_rule" have shifted tokens
        when the song's last tokenizer block is under a second long."""
        rest = int(entry["song_length"]) % int(TOKENIZER_BLOCK * FRAME_RATE)
        if "audio_rule" not in entry and 0 < rest < FRAME_RATE:
            return False
        return mono_entry_current(entry, item)

    def sample_caption(self, item: dict) -> str:
        return custom_caption(item.get("caption", ""), item.get("custom_tag", ""),
                              item.get("tag_position", self.settings.tag_position))

    def build_cache(self, item: dict) -> dict[str, Any]:
        """One song: {"audio_path" or "waveform" [C, S] at 48 kHz, "caption", "lyrics", "custom_tag"} -> latents
        [T, 64], codec tokens [T] and the prompt's ids, T the shorter of the two at 25 per second."""
        s = self.settings
        wave = item.get("waveform")
        if wave is None:
            wave = load_audio_stereo(item["audio_path"], SAMPLE_RATE, s.cache_max_seconds)
        wave = wave.float()
        if wave.ndim == 1:
            wave = wave.unsqueeze(0)
        if wave.shape[0] == 1:
            wave = wave.expand(2, -1)
        wave = wave[:, : int(s.cache_max_seconds * SAMPLE_RATE)]
        # The tokenizer drops a last block under a second and stretches the other tokens over it: pad that block with
        # silence to a second (the extra tokens are cut below).
        rest = wave.shape[1] % (TOKENIZER_BLOCK * SAMPLE_RATE)
        pad = SAMPLE_RATE - rest if 0 < rest < SAMPLE_RATE else 0
        with torch.no_grad():
            vae = self.get_vae()
            param = next(vae.parameters())
            latents = vae.encode(wave[None].to(param.device, param.dtype))[0].transpose(0, 1).float().cpu()
            tokens = self.semantic().tokenize(nn.functional.pad(wave, (0, pad)), SAMPLE_RATE).long().cpu()
        n = min(latents.shape[0], tokens.shape[0])
        if n < 1:
            raise ValueError(f"{item.get('audio_path', 'the song')} is too short for YuE2 (under one 40 ms frame)")
        ids = prompt_ids(self.tokenizer(), self.sample_caption(item), item.get("lyrics") or "")
        return {"target_latents": latents[:n], "tokens": tokens[:n].to(torch.int32),
                "prompt_ids": torch.tensor(ids, dtype=torch.int32), "song_length": int(n),
                "audio_rule": AUDIO_RULE}

    # ---- the model
    def _build_model(self) -> nn.Module:
        if self._model is not None:
            return self._model
        from .vendor.model import YuE2Model

        sd = self._state_dict()
        model = YuE2Model.load_from_state_dict(sd, dtype=torch_dtype(self.settings.model_dtype))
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
        names = lora_module_names(model, s.targets, s.experts)
        self.injected = inject_lora(model, s.rank, s.alpha, (), dropout=s.dropout, names=names)
        if not self.injected:
            raise ValueError(f"no layer matches the LoRA targets {s.targets}")
        for m in self.injected.values():
            m.to(resolve_device(s.device))
        log.info("YuE2 LoRA rank %d alpha %g on %d layers (%s)", s.rank, s.alpha, len(self.injected), s.experts)
        self.model = model
        self.trained_settings = s
        return {"yue2": model}

    def set_strength(self, value: float) -> None:
        from ...common.lora import set_multiplier

        set_multiplier(self.injected, value)

    # ---- examples
    def make_example(self, cached: dict, window: Window, rng: np.random.Generator, drop_cond: bool) -> dict:
        if drop_cond and not self._dropout_noted:
            log.info("YuE2 has no unconditional prompt: caption dropout is ignored")
            self._dropout_noted = True
        sl = slice(window.start, window.end)
        latents = cached["target_latents"][sl].float()
        return {"latents": latents, "tokens": cached["tokens"][sl].long(),
                "song_tokens": cached["tokens"].long(), "prompt_ids": cached["prompt_ids"].long(),
                # False for a song cut at cache_max_seconds: its last frame is not the song's end
                "complete": int(cached["song_length"]) < int(self.settings.cache_max_seconds * FRAME_RATE)}

    def collate(self, examples: list[dict]) -> dict[str, Any]:
        if len(examples) != 1:
            raise ValueError("yue2 trains with batch_size 1; raise grad_accum instead")
        e = examples[0]
        return {"latents": e["latents"][None], "frame_mask": torch.ones(1, e["latents"].shape[0], dtype=torch.bool),
                "tokens": e["tokens"][None], "song_tokens": e["song_tokens"][None],
                "prompt_ids": e["prompt_ids"][None], "complete": e["complete"]}

    # ---- flow
    def _inputs(self, model: nn.Module, prompt: torch.Tensor, tokens: torch.Tensor, end: bool = True
                ) -> tuple[torch.Tensor, torch.Tensor]:
        """Embeddings of `prompt + tokens (+ MUSIC_END)` [1, L, H] and the ids after the prompt (the AR targets)."""
        from .vendor.model import CODEC_OFFSET, MUSIC_END

        device = next(model.nar.parameters()).device
        parts = [tokens.to(device) + CODEC_OFFSET]
        if end:
            parts.append(torch.tensor([MUSIC_END], device=device))
        after = torch.cat(parts)
        ids = torch.cat([prompt.to(device), after])
        return model.ar.embed(ids)[None].to(model.ar.dtype), after

    def ar_loss(self, model: nn.Module, prompt: torch.Tensor, song: torch.Tensor, complete: bool = True
                ) -> torch.Tensor:
        """Next-token cross entropy of the AR expert over `song + MUSIC_END` (or its first ar_max_tokens tokens, or
        the song alone when it is not `complete`)."""
        limit = self.settings.ar_max_tokens or song.shape[0]
        limit = min(limit, song.shape[0])
        embeds, targets = self._inputs(model, prompt, song[:limit], end=complete and limit == song.shape[0])
        _, hidden = model.ar.prefill(embeds, return_hidden=True)
        n = targets.shape[0]
        hidden = hidden[0, -n - 1: -1]
        total = hidden.new_zeros((), dtype=torch.float32)
        for s0 in range(0, n, 512):  # vocab-sized logits for at most 512 positions at a time
            logits = model.ar.model.lm_head(hidden[s0: s0 + 512]).float()
            total = total + torch.nn.functional.cross_entropy(logits, targets[s0: s0 + 512], reduction="sum")
        return total / n

    def predict(self, nets: dict[str, nn.Module], batch: dict[str, Any], x_t: torch.Tensor,
                t: torch.Tensor) -> torch.Tensor:
        model = nets["yue2"]
        prompt = batch["prompt_ids"][0]
        embeds, _ = self._inputs(model, prompt, batch["tokens"][0])
        train_ar = (torch.is_grad_enabled() and self.settings.ar_loss_weight > 0
                    and self.trained_settings is not None and self.trained_settings.experts != "nar")
        batch["ar_ce"] = (self.ar_loss(model, prompt, batch["song_tokens"][0], batch.get("complete", True))
                          if train_ar else None)
        with torch.no_grad():  # the flow loss must not train the AR through its cache
            cache, _ = model.ar.prefill(embeds)
        cache = [(k.detach(), v.detach()) for k, v in cache]
        dtype = model.nar.dtype
        pred = model.nar(x_t.to(dtype), t.to(dtype), cache, embeds.shape[1])
        return pred.float()

    def flow_loss(self, pred: torch.Tensor, target: torch.Tensor, batch: dict[str, Any]) -> torch.Tensor:
        from ...core.losses import masked_mse

        loss = masked_mse(pred, target, batch["frame_mask"])
        if batch.get("ar_ce") is not None:
            loss = loss + self.settings.ar_loss_weight * batch["ar_ce"]
        return loss

    # ---- renders
    def render(self, nets: dict[str, nn.Module], prompts: list[dict], seconds: float, seed: int, steps: int,
               guidance: float, out_dir: str | Path, step: int):
        return self._render(nets, prompts, seconds, seed, steps, guidance, out_dir, step)

    def render_all(self, *args, **kwargs) -> list[dict]:
        return list(self._render(*args, **kwargs))

    def _render(self, nets, prompts, seconds, seed, steps, guidance, out_dir, step):
        """Each prompt: the AR writes codec tokens (temperature 1, top-p 0.95, top-k 100, repetition penalty 1.1 as
        ai-toolkit samples), the NAR renders them with `steps` midpoint steps, the VAE decodes. YuE2 has no
        guidance scale (`guidance` is not used). 48 kHz stereo WAVs in `out_dir/step-NNNNNN/<name>.wav`."""
        import soundfile as sf

        from .vendor.model import CONTEXT
        from .vendor.pipeline import YuE2Pipeline

        model = nets["yue2"]
        device = next(model.nar.parameters()).device
        folder = Path(out_dir) / f"step-{step:06d}"
        folder.mkdir(parents=True, exist_ok=True)
        try:
            pipe = YuE2Pipeline(model, self.get_vae())
            for prompt, name in zip(prompts, unique_names([p.get("name") for p in prompts])):
                ids = prompt_ids(self.tokenizer(), str(prompt.get("caption") or ""), str(prompt.get("lyrics") or ""))
                with torch.no_grad():
                    head = model.ar.embed(torch.tensor(ids, device=device))[None].to(model.ar.dtype)
                    budget = min(max(1, int(round(float(seconds) * FRAME_RATE))), CONTEXT - head.shape[1] - 5)
                    codec = pipe.generate_codec_tokens(head, max_tokens=budget, seed=int(seed), repetition_penalty=1.1,
                                                       min_tokens=min(200, budget), legacy_off=True) or [0]
                    latents = pipe.synthesize(head, codec, seed=int(seed), steps=int(steps))
                    wave = pipe.decode(latents)[0].cpu()
                path = folder / f"{name}.wav"
                sf.write(str(path), wave.T.numpy(), SAMPLE_RATE)
                yield {"step": int(step), "name": name, "path": str(path),
                       "seconds": round(wave.shape[-1] / SAMPLE_RATE, 2)}
        finally:  # also when the generator is closed early: the VAE takes no part in training
            if self.files is not None and self._vae is not None:
                self._vae.to("cpu")  # kept in system RAM: get_vae() moves it back, no disk read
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
        path = write_lora(Path(out_dir) / f"{name}.safetensors", self.lora_pairs(), s, meta)
        return {"lora": path}
