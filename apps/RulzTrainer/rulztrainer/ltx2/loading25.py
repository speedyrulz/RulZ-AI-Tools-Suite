"""Locate and load LTX-2.5 (Lightricks) from its diffusers repo and encode.

Files (Lightricks/LTX-2.5-Diffusers, gated: accept the licence on Hugging Face and `hf auth login`):
    transformer_full/   the full (SFT) trainable DiT, 4 shards, about 38 GB in bf16: diffusers' LTX2VideoTransformer3DModel
                        with ff_bias false, use_keyframes_abs_pos_embedding, perturbed_attn and use_prompt_adaln_single
    transformer/        the DISTILLED DiT (few-step schedule baked in): never trained, refused with a message
    connectors/         LTX2TextConnectors (per-modality projections, 8 layers each, text_proj_in_factor 49)
    vae/                the convolutional video VAE (32x spatial, 8x temporal, 128 channels), used to encode and to decode
    audio_vae/, vocoder/  the audio VAE and the vocoder with its 48 kHz bandwidth extension
    text_encoder/       Gemma4UnifiedForConditionalGeneration (48 layers, hidden 3840, 5 shards, about 24 GB): only its text
                        layers are read (a Gemma4UnifiedTextModel); tokenizer/ is its GemmaTokenizer
    ltx-2.5-22b-distilled-lora-450-bf16.safetensors (repo root): the distilled LoRA for few-step samples on the full model
    never downloaded: diffusion_decoder/, latent_upsampler/, temporal_latent_upsampler/, duration_head/, prompt_enhancer/,
    processor/ and the distilled transformer/

The model call, the cached text features ([1024, 4096 + 2048]: the video connector's output, then the audio one's) and the
latents are LTX-2.3's (rulztrainer.ltx2.loading): the video and audio encode / decode functions and the prompt encoding
are shared; what differs is where the parts come from (a folder read with diffusers' from_pretrained and the repo's
sharded-folder reader) and the text model (Gemma 4 Unified, whose hidden states are stacked as Gemma 3's: 48 layers + the
embeddings = text_proj_in_factor 49).

LTX-2.5's real tensor names could not be read when this was written (the repo is gated): the transformer's are taken to
be diffusers' own (converted to the port's original names by single_file.orig_name, as LTX-2.3's are), the rest are
loaded by diffusers itself.
"""
from __future__ import annotations

import json
import logging
from pathlib import Path

import torch
from safetensors import safe_open

from ..config import TrainConfig
from ..downloads import component_ready
from ..moss import loading as moss_loading
from ..moss import single_file as sf
from . import loading as L
from . import single_file as lsf
from .model import LtxTransformer

log = logging.getLogger("rulztrainer")

REPO = lsf.LTX25_REPO
TRAIN_DIR, DISTILLED_DIR = "transformer_full", "transformer"
DISTILLED_LORA = "ltx-2.5-22b-distilled-lora-450-bf16.safetensors"
# the folders a run reads (a download fetches these and nothing else: never transformer/, the diffusion decoder, the
# upsamplers, the duration head, the prompt enhancer or the processor)
TRAIN_PARTS = (TRAIN_DIR, "connectors", "vae", "audio_vae", "vocoder", "text_encoder")
HF_PATTERNS = ["model_index.json", f"{TRAIN_DIR}/*", "connectors/*", "vae/*", "audio_vae/*", "vocoder/*",
               "text_encoder/*", "tokenizer/*", "scheduler/*"]
SAMPLE_PATTERNS = ["model_index.json", f"{TRAIN_DIR}/*"]  # a sampling model needs its transformer alone
# diffusers' from_pretrained for a downloaded folder: safetensors only (a repo shipping a pickled .bin is refused, never
# torch.load-ed) and no network
SAFE_LOAD = dict(use_safetensors=True, local_files_only=True)
MIN_TRANSFORMERS = "5.14.1"  # the first version that writes (and reads) Gemma4Unified: the repo's text_encoder/

DISTILLED_MESSAGE = ("The distilled LTX-2.5 transformer (transformer/) is not trainable (its few-step schedule is "
                     f"baked in): train on transformer_full/ (set model_path to {REPO}) and sample with the "
                     "distilled LoRA (turbo_lora auto)")

# the licence every saved LTX-2.5 LoRA names (LTX-2.x Community License Agreement, section 3.5: a transfer of a
# fine-tuned derivative must come with written notice that it is subject to the agreement, and a company with $10M or
# more in yearly revenue needs a paid licence from Lightricks first). The files carry no licence text: none is made up
LICENSE_NAME = "LTX-2.x Community License Agreement"
LICENSE_LINK = "https://github.com/Lightricks/LTX-2/blob/main/LICENSE-2_x"
LICENSE_NOTICE = ("This LoRA is a derivative of LTX-2.5 and is subject to the LTX-2.x Community License Agreement "
                  f"({LICENSE_LINK}): anyone it is given to must be told in writing that it is subject to that "
                  "agreement, and a company with US$10 million or more in yearly revenue needs a paid licence from "
                  "Lightricks before using it.")


def license_metadata() -> dict[str, str]:
    return {"license": LICENSE_NAME, "license_link": LICENSE_LINK, "license_notice": LICENSE_NOTICE}


# the parts of the 2.3 loader that LTX-2.5 shares: the video and audio latents, the text cache's layout
pad_embeds = L.pad_embeds
prompt_tokens = L.prompt_tokens
encode_images = L.encode_images
decode_latents = L.decode_latents
decode_latents_grad = L.decode_latents_grad
grad_vae = L.grad_vae
encode_video = L.encode_video
decode_video = L.decode_video
encode_audio = L.encode_audio
decode_audio = L.decode_audio
LtxVae = L.LtxVae
LtxTextEncoder = L.LtxTextEncoder


# ---------------------------------------------------------------- locating


def _gated(repo: str, err: Exception) -> Exception | None:
    from ..flux3.loading import gated_error, is_gated_error

    return gated_error(repo, err) if is_gated_error(err) else None


def check_model_setting(cfg: TrainConfig) -> None:
    """Refuse what LTX-2.5 cannot read: single files, the split pack, a model_source of files."""
    problem = lsf.ltx25_single_file_problem(cfg.model_source, cfg.model_path)
    if problem is not None:
        raise ValueError(problem)


def check_folder(folder: Path) -> None:
    """Refuse a folder that is the distilled transformer/ itself, or a repo folder that holds only that."""
    folder = Path(folder)
    name = folder.resolve().name  # ("." inside transformer/ is that folder too)
    if name == DISTILLED_DIR or "distilled" in name.lower() and (folder / "config.json").is_file():
        raise ValueError(DISTILLED_MESSAGE)
    if (folder / DISTILLED_DIR).is_dir() and not (folder / TRAIN_DIR).is_dir():
        raise ValueError(f"{folder} holds the distilled transformer/ only, with no {TRAIN_DIR}/: " + DISTILLED_MESSAGE)


def resolve_model_dir(model_path: str, models_dir: str = "models", patterns: list[str] | None = None) -> Path:
    """A local diffusers folder for a repo id or a path, downloading the folders the trainer reads (HF_PATTERNS, about
    62 GB; patterns: fewer, a sampling model's transformer_full/ alone, about 38 GB)."""
    p = Path(model_path).expanduser()
    if p.is_dir():
        check_folder(p)
        return p.resolve()
    local = Path(models_dir) / model_path.replace("/", "__")
    parts = (TRAIN_DIR,) if patterns else TRAIN_PARTS
    tokenizer_ready = patterns is not None or all((local / "tokenizer" / f).is_file()
                                                  for f in ("tokenizer.json", "tokenizer_config.json"))
    if all(component_ready(local / d) for d in parts) and tokenizer_ready:
        return local.resolve()  # (an interrupted download is fetched again below: the hub skips what is complete)
    from huggingface_hub import snapshot_download

    log.info("Downloading %s to %s (%s)...", model_path, local, "the transformer, about 38 GB" if patterns else
             "transformer_full, connectors, VAEs, vocoder, Gemma 4 and its tokenizer, about 62 GB")
    try:
        snapshot_download(model_path, local_dir=str(local), allow_patterns=patterns or HF_PATTERNS)
    except Exception as e:  # noqa: BLE001
        gated = _gated(model_path, e)
        if gated is not None:
            raise gated from e
        raise
    return local.resolve()


def missing_parts(folder: Path) -> list[str]:
    """What a run reads that this folder does not wholly hold: the TRAIN_PARTS components and the tokenizer files."""
    folder = Path(folder)
    missing = []
    for d in TRAIN_PARTS:
        stem = "model" if d == "text_encoder" else "diffusion_pytorch_model"  # the names diffusers saves them under
        sharded = any((folder / d).glob("*.safetensors.index.json"))
        if not component_ready(folder / d) or not sharded and not (folder / d / f"{stem}.safetensors").is_file():
            missing.append(d)
    missing += [f"tokenizer/{f}" for f in ("tokenizer.json", "tokenizer_config.json")
                if not (folder / "tokenizer" / f).is_file()]
    return missing


def repo_of(cfg: TrainConfig) -> str:
    """The model to read: model_path when it is a local folder or names LTX-2.5, else the repo (TrainConfig's default
    model_path is another family's repo id, which a run of this one must not download)."""
    from ..config import family_named_in

    path = (cfg.model_path or "").strip()
    if path and (Path(path).expanduser().is_dir() or family_named_in(path) == "ltx25"):
        return path
    if path:
        log.info("LTX-2.5: model_path %r names no LTX-2.5 repo or folder: reading %s", path, REPO)
    return REPO


def resolve_for_config(cfg: TrainConfig) -> Path:
    check_model_setting(cfg)
    return resolve_model_dir(repo_of(cfg), cfg.models_dir)


def _need_dir(cfg: TrainConfig, model_dir: Path | None) -> Path:
    check_model_setting(cfg)
    if model_dir is None:
        model_dir = resolve_model_dir(repo_of(cfg), cfg.models_dir)
    return Path(model_dir)


# ---------------------------------------------------------------- transformer


def check_linears(model: torch.nn.Module, state: dict, name: str) -> None:
    """Every Linear of the meta-built `model` must find its weight in `state` with the shape the config asks for, and
    a bias exactly when the layer has one. sf.install_state builds each Linear from the file's own shape and bias, so
    a folder whose names were mis-guessed (the real 2.5 files have not been seen here) would otherwise load a
    bias-free or wrongly shaped layer without a word; this raises before anything is installed."""
    problems = []
    for mod_name, mod in model.named_modules():
        if not isinstance(mod, torch.nn.Linear):
            continue
        w = state.get(f"{mod_name}.weight")
        if w is None:
            problems.append(f"{mod_name}.weight missing")
            continue
        shape = tuple(getattr(w, "shape", ()))
        if isinstance(w, torch.Tensor) and shape != tuple(mod.weight.shape):
            problems.append(f"{mod_name}.weight is {shape}, the config needs {tuple(mod.weight.shape)}")
        has_bias = f"{mod_name}.bias" in state
        if has_bias != (mod.bias is not None):
            problems.append(f"{mod_name}.bias {'unexpected' if has_bias else 'missing'}")
    if problems:
        raise ValueError(f"{name}: {len(problems)} linear layers do not match the config: {problems[:5]}")


def build_transformer(state: dict, config: dict, device, quant: str = "auto", dtype=torch.bfloat16, quant_devices=None,
                      name: str = "state"):
    """A frozen LtxTransformer from diffusers-named tensors (consumed) and the folder's config.json."""
    with torch.device("meta"):
        model = LtxTransformer.from_diffusers_config(config)
    state = {lsf.orig_name(k): v for k, v in state.items()}
    check_linears(model, state, name)
    if quant == "auto" and not any(isinstance(v, L.Q.QuantWeight) for v in state.values()):
        quant = L.resolve_quant("auto", quant_devices or device)
    sf.install_state(model, state, quant, dtype, quant_filter=L.QUANT_FILTER, **sf.quant_target(device, quant_devices))
    left = [k for k, t in (*model.named_parameters(), *model.named_buffers()) if t.device.type == "meta"]
    if left:
        raise ValueError(f"{name}: LTX-2.5 transformer tensors not in the folder: {left[:5]}")
    model = model.to(device).eval().requires_grad_(False)
    log.info("Loaded LTX-2.5 transformer from %s: %d blocks, dim %d, quant=%s", name, len(model.transformer_blocks),
             model.hidden_size, quant)
    return model


def load_transformer_dir(tdir: Path, device, quant: str = "auto", dtype=torch.bfloat16, quant_devices=None):
    """A diffusers transformer folder (config.json and the sharded diffusion_pytorch_model*.safetensors)."""
    tdir = Path(tdir)
    if tdir.name == DISTILLED_DIR or "distilled" in tdir.name.lower():
        raise ValueError(DISTILLED_MESSAGE)
    config = json.loads((tdir / "config.json").read_text(encoding="utf-8"))
    state = moss_loading._read_sharded(tdir, "diffusion_pytorch_model")
    state = {k: v.to(dtype) if v.is_floating_point() else v for k, v in state.items()}
    return build_transformer(state, config, device, quant, dtype, quant_devices, name=str(tdir))


def load_transformer(model_dir: Path, device, quant: str = "auto", dtype=torch.bfloat16, quant_devices=None):
    check_folder(Path(model_dir))
    return load_transformer_dir(Path(model_dir) / TRAIN_DIR, device, quant, dtype, quant_devices)


def get_transformer(cfg: TrainConfig, model_dir: Path | None, device: str | None = None):
    model_dir = _need_dir(cfg, model_dir)
    if cfg.multi_gpu == "model_split" and device is None:
        from ..multigpu import parse_devices

        return load_transformer(model_dir, "cpu", cfg.transformer_quant,
                                quant_devices=parse_devices(cfg.devices, cfg.device))
    with sf.quantize_staged_on(sf.staging_gpu(cfg, device)):
        return load_transformer(model_dir, device or cfg.device, cfg.transformer_quant)


def load_any_transformer(path: str, device, quant: str = "auto", models_dir: str = "models"):
    """A sampling model: a diffusers repo folder (its transformer_full/), a transformer_full folder, or a repo id."""
    problem = lsf.ltx25_single_file_problem("hf", path)
    if problem is not None:
        raise ValueError(problem)
    p = Path(path).expanduser()
    if p.is_dir() and not (p / TRAIN_DIR).is_dir() and (p / "config.json").is_file():
        return load_transformer_dir(p, device, quant)
    if p.is_dir():
        return load_transformer(p, device, quant)
    return load_transformer(resolve_model_dir(path, models_dir, SAMPLE_PATTERNS), device, quant)


# ---------------------------------------------------------------- VAEs, vocoder and connectors


def load_vae_dir(model_dir: Path, device="cpu") -> LtxVae:
    """The video VAE (vae/), the audio VAE (audio_vae/) and the vocoder (vocoder/) with diffusers' own loaders."""
    from diffusers.models.autoencoders.autoencoder_kl_ltx2 import AutoencoderKLLTX2Video
    from diffusers.models.autoencoders.autoencoder_kl_ltx2_audio import AutoencoderKLLTX2Audio
    from diffusers.pipelines.ltx2.vocoder import LTX2VocoderWithBWE

    model_dir = Path(model_dir)
    for d in ("vae", "audio_vae", "vocoder"):
        if not (model_dir / d / "config.json").is_file():
            raise FileNotFoundError(f"LTX-2.5: no {d}/ in {model_dir}")
    kw = SAFE_LOAD | dict(torch_dtype=torch.float32)
    video = AutoencoderKLLTX2Video.from_pretrained(str(model_dir / "vae"), **kw)
    audio = AutoencoderKLLTX2Audio.from_pretrained(str(model_dir / "audio_vae"), **kw)
    vocoder = LTX2VocoderWithBWE.from_pretrained(str(model_dir / "vocoder"), **kw)
    vae = LtxVae(video, audio, vocoder).to(device, torch.float32).eval().requires_grad_(False)
    log.info("Loaded the LTX-2.5 video VAE, audio VAE and vocoder from %s", model_dir)
    return vae


def get_vae(cfg: TrainConfig, model_dir: Path | None) -> LtxVae:
    return load_vae_dir(_need_dir(cfg, model_dir), cfg.device)


def load_connectors_dir(model_dir: Path):
    from diffusers.pipelines.ltx2.connectors import LTX2TextConnectors

    folder = Path(model_dir) / "connectors"
    if not (folder / "config.json").is_file():
        raise FileNotFoundError(f"LTX-2.5: no connectors/ in {model_dir}")
    return LTX2TextConnectors.from_pretrained(str(folder), torch_dtype=torch.float32, **SAFE_LOAD).eval().requires_grad_(False)


# ---------------------------------------------------------------- text: Gemma 4 Unified and its tokenizer

GEMMA4_PREFIXES = ("model.language_model.", "language_model.model.", "language_model.")


def _need_gemma4():
    try:
        from transformers import Gemma4UnifiedConfig, Gemma4UnifiedTextModel
    except ImportError as e:
        import transformers

        raise ImportError(f"LTX-2.5's text encoder is Gemma 4 Unified, which needs transformers {MIN_TRANSFORMERS} or "
                          f"later (installed: {transformers.__version__}): pip install -U transformers") from e
    return Gemma4UnifiedConfig, Gemma4UnifiedTextModel


def gemma4_text_config(folder: Path):
    """The text model's config from text_encoder/config.json (the Gemma 4 Unified wrapper's `text_config`)."""
    config_cls, _ = _need_gemma4()
    return config_cls.from_pretrained(str(folder)).get_text_config()


def read_text_state(folder: Path, dtype=torch.bfloat16) -> dict[str, torch.Tensor]:
    """The language model's tensors of a sharded text_encoder/ (prefix stripped, `dtype`, on the CPU), one shard at a
    time: the vision and audio embedders and anything else stay on disk."""
    folder = Path(folder)
    index = folder / "model.safetensors.index.json"
    if index.is_file():
        files = sorted(set(json.loads(index.read_text(encoding="utf-8"))["weight_map"].values()))
    else:
        files = ["model.safetensors"]
    state: dict[str, torch.Tensor] = {}
    for name in files:
        with safe_open(str(moss_loading.shard_path(folder, name)), "pt") as f:
            for k in f.keys():
                for prefix in GEMMA4_PREFIXES:
                    if k.startswith(prefix):
                        t = f.get_tensor(k)
                        state[k[len(prefix):]] = t.to(dtype) if t.is_floating_point() else t
                        break
    if not state:
        raise ValueError(f"{folder}: no Gemma 4 language model tensors (model.language_model.*)")
    return state


def build_gemma4(state: dict, config, quant: str = "none", work_device=None):
    """A frozen text-only Gemma4UnifiedTextModel from its tensors (prefix stripped; consumed)."""
    _, text_model = _need_gemma4()
    emb = state.get("embed_tokens.weight")
    if emb is not None and tuple(emb.shape) != (config.vocab_size, config.hidden_size):
        raise ValueError(f"Not this Gemma 4: its token table is {tuple(emb.shape)}, the config's "
                         f"{(config.vocab_size, config.hidden_size)}")
    with torch.device("meta"):
        model = text_model(config)
    check_linears(model, state, "Gemma 4 text encoder")
    sf.install_state(model, state, quant, torch.bfloat16, ignore_missing=("inv_freq", "original_inv_freq"),
                     work_device=work_device)
    # what the model computes for itself, built on the meta device: the rotary tables and the token scale (a
    # non-persistent buffer no file holds) are made again for real
    with torch.device("cpu"):  # (its constructor takes no `device` in a newer transformers)
        model.rotary_emb = type(model.rotary_emb)(config=config)
    scale = getattr(model.embed_tokens, "embed_scale", None)
    if isinstance(scale, torch.Tensor) and scale.device.type == "meta":
        model.embed_tokens.embed_scale = torch.tensor(float(getattr(model.embed_tokens, "scalar_embed_scale",
                                                                    config.hidden_size ** 0.5)))
    left = [k for k, t in (*model.named_parameters(), *model.named_buffers()) if t.device.type == "meta"]
    if left:
        raise ValueError(f"Gemma 4 tensors not loaded: {left[:5]}")
    return sf.weight_only(model).eval().requires_grad_(False)


def load_tokenizer(cfg: TrainConfig, model_dir: Path | None):
    """tokenizer_path when set (a tokenizer folder, or a folder holding tokenizer/), else the repo's tokenizer/."""
    from transformers import AutoTokenizer

    if cfg.tokenizer_path:
        p = Path(cfg.tokenizer_path).expanduser()
        folder = p / "tokenizer" if (p / "tokenizer").is_dir() else p
    else:
        if model_dir is None:
            raise FileNotFoundError("LTX-2.5: no model folder to read the tokenizer from; set tokenizer_path")
        folder = Path(model_dir) / "tokenizer"
    if not folder.is_dir():
        raise FileNotFoundError(f"LTX-2.5: no tokenizer folder at {folder}")
    tok = AutoTokenizer.from_pretrained(str(folder), local_files_only=True)
    tok.padding_side = "left"
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    return tok


def get_tokenizer(cfg: TrainConfig, model_dir: Path | None):
    return load_tokenizer(cfg, None if cfg.tokenizer_path else _need_dir(cfg, model_dir))


def get_text_encoder(cfg: TrainConfig, model_dir: Path | None):
    """(LtxTextEncoder, tokenizer): Gemma 4 Unified's text layers and the repo's connectors."""
    model_dir = _need_dir(cfg, model_dir)
    folder = model_dir / "text_encoder"
    config = gemma4_text_config(folder)
    tok = load_tokenizer(cfg, model_dir)
    connectors = load_connectors_dir(model_dir)
    factor = int(connectors.config.text_proj_in_factor)
    if factor != config.num_hidden_layers + 1:
        raise ValueError(f"The connectors read {factor} stacked hidden states, but this Gemma 4 gives "
                         f"{config.num_hidden_layers} layers + the embeddings = {config.num_hidden_layers + 1}")
    state = read_text_state(folder)
    fmt = cfg.text_encoder_quant
    if fmt == "auto":
        fmt = L.resolve_text_quant("auto")
    gemma = build_gemma4(state, config, fmt, sf.quant_target(cfg.text_encoder_device).get("work_device"))
    del state
    gemma = L.place(gemma, cfg.text_encoder_device, no_split=("Gemma4UnifiedTextDecoderLayer",))
    first = next(gemma.parameters()).device
    log.info("Loaded Gemma 4 Unified (text layers) and the LTX-2.5 text connectors from %s", model_dir)
    return LtxTextEncoder(gemma, connectors.to(first)), tok


def encode_prompts(text_encoder, tokenizer, prompts: list[str], max_length: int = L.MAX_TEXT_TOKENS):
    """diffusers' LTX2Pipeline._get_gemma_prompt_embeds + LTX2TextConnectors, for Gemma 4 Unified as for Gemma 3 (the
    pipeline treats both the same way): left padding to 1024 tokens, every hidden state stacked (the embeddings + 48
    layers = text_proj_in_factor 49), then the connectors. Returns per prompt [1024, 4096 + 2048] bf16 on the CPU."""
    return L.encode_prompts(text_encoder, tokenizer, prompts, max_length)


def encode_prompt(text_encoder, tokenizer, prompt: str, max_length: int = L.MAX_TEXT_TOKENS):
    return encode_prompts(text_encoder, tokenizer, [prompt], max_length)[0]
