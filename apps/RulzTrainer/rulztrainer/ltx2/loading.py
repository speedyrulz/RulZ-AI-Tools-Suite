"""Locate and load LTX-2.3's parts (Lightricks' all-in-one single file and Comfy-Org's Gemma 3 12B files) and encode.

Files (single files only: there is no diffusers folder of 2.3):
    Lightricks/LTX-2.3      ltx-2.3-22b-dev.safetensors (bf16, 46.1 GB): the transformer and the two text embeddings
                            connectors (`model.diffusion_model.`), the connectors' text projections
                            (`text_embedding_projection.`), the video VAE (`vae.`), the audio VAE (`audio_vae.`) and the
                            vocoder with its 48 kHz bandwidth extension (`vocoder.`); metadata `config`, `license`,
                            `model_version`
    Lightricks/LTX-2.3-fp8  ltx-2.3-22b-dev-fp8.safetensors: the same with the block linears in scaled fp8
                            (`weight_scale` beside each weight, `_quantization_metadata` in the header). Read here as
                            any scaled-fp8 file is (weight x scale, rulztrainer.moss.single_file.read_state), then
                            quantized again on load as transformer_quant says
    Lightricks/LTX-2.3-nvfp4  refused: its `_quantization_metadata` nvfp4 layout is not one this repository reads (only
                            ComfyUI's `comfy_quant` tensors are)
    Comfy-Org/ltx-2         split_files/text_encoders/gemma_3_12B_it{,_fp8_scaled,_fp4_mixed}.safetensors: Gemma 3 12B
                            with `model.` names, its sentencepiece model as a uint8 tensor (`spiece_model`) and an unused
                            vision tower. Scaled fp8 and ComfyUI's mixed fp4 (`comfy_quant`) are read by read_state

Model call (rulztrainer.ltx2.model.LtxTransformer): the cached text features are the video connector's output and the
audio connector's, concatenated: [S, 4096 + 2048] with S = 1024 (the connectors replace padding by their learnable
registers, so every one of the 1024 positions is a real token and the processed mask is all ones). The model splits
them back. The connectors and their projections run only while captions are cached.

Latents:
    video  [B, 128, T, H/32, W/32], normalized with the VAE's per-channel statistics (diffusers' LTX2Pipeline
           _normalize_latents; scaling factor 1); a still is a one-frame clip, [B, 128, H/32, W/32]
    audio  [t, 128]: log-mel (rulztrainer.ltx2.audio.log_mel) -> audio VAE (mode of its posterior) [8, t, 16] ->
           packed [t, 8 * 16] (pipeline_ltx2._pack_audio_latents) -> normalized by its statistics
           (_normalize_audio_latents), cut or zero-padded to audio_latent_frames(duration)
"""
from __future__ import annotations

import hashlib
import logging
import re
from pathlib import Path

import torch
from safetensors import safe_open
from torch import nn

from .. import quant as Q
from ..config import TrainConfig
from ..moss import single_file as sf
from . import audio as A
from . import single_file as lsf
from .model import LtxTransformer
from .sampler import audio_latent_frames

log = logging.getLogger("rulztrainer")

REPO = "Lightricks/LTX-2.3"
DEV_FILE = "ltx-2.3-22b-dev.safetensors"
FP8_REPO, FP8_FILE = "Lightricks/LTX-2.3-fp8", "ltx-2.3-22b-dev-fp8.safetensors"
DISTILLED_LORA = "ltx-2.3-22b-distilled-lora-384.safetensors"
GEMMA_REPO = "Comfy-Org/ltx-2"
GEMMA_FILES = {"bf16": "split_files/text_encoders/gemma_3_12B_it.safetensors",
               "fp8_scaled": "split_files/text_encoders/gemma_3_12B_it_fp8_scaled.safetensors",
               "fp4_mixed": "split_files/text_encoders/gemma_3_12B_it_fp4_mixed.safetensors"}
MAX_TEXT_TOKENS = 1024
ENCODE_CHUNK = 2  # prompts per Gemma forward in encode_prompts
VIDEO_TEXT_DIM, AUDIO_TEXT_DIM = 4096, 2048
AUDIO_CHANNELS = 128  # the packed audio latent: 8 channels x 16 latent mel bins
AUDIO_OUT_RATE = 48000  # the vocoder's bandwidth extension
# Quantize the 48 blocks' linears only; the AdaLNs, patchify / proj_out stay in the compute dtype
QUANT_FILTER = lambda name: name.startswith("transformer_blocks.")  # noqa: E731
# Estimates (not measured): 22B transformer bf16 about 42 GB, int8 about 22 GB, nvfp4 about 12 GB
AUTO_BF16_FROM_GB, AUTO_INT8_FROM_GB = 64, 32
AUTO_TEXT_FULL_FROM_GB = 32  # Gemma 3 12B in bf16: about 24 GB

# Gemma 3 12B's text configuration (google/gemma-3-12b-it config.json, text_config). The shapes are checked against the
# file on load (hidden 3840, 48 layers, 16 query and 8 key / value heads of 256, feed-forward 15360, 262,208 tokens);
# sliding_window and the rope values are Google's published config, which the file cannot show. A prompt here is at
# most 1024 tokens, so the 1024-token sliding window never cuts anything
GEMMA3_12B_TEXT = dict(vocab_size=262208, hidden_size=3840, intermediate_size=15360, num_hidden_layers=48,
                       num_attention_heads=16, num_key_value_heads=8, head_dim=256, query_pre_attn_scalar=256,
                       rms_norm_eps=1e-6, sliding_window=1024, max_position_embeddings=131072,
                       rope_parameters={"full_attention": {"rope_type": "linear", "factor": 8.0,
                                                           "rope_theta": 1_000_000.0},
                                        "sliding_attention": {"rope_type": "default", "rope_theta": 10_000.0}})
# what build_gemma leaves out: the vision tower and its projector (Comfy-Org's top-level names, and Hugging Face's
# Gemma3ForConditionalGeneration under `model.`), the output head, the tokenizer and ComfyUI's old scaled-fp8 marker
GEMMA_DROP = ("vision_model.", "vision_tower.", "multi_modal_projector.", "lm_head.", "spiece_model", "scaled_fp8",
              "model.vision_model.", "model.vision_tower.", "model.multi_modal_projector.", "model.lm_head.")
# activation scales of fp8 / fp4 layers (a weight-only text encoder has no use for them)
GEMMA_DROP_SUFFIXES = (".input_scale", ".scale_input")
GEMMA_PREFIXES = ("model.language_model.", "language_model.model.", "language_model.", "model.")
SPIECE_MAX_BYTES = 64 * 2 ** 20  # a sentencepiece model is a few MB (Gemma 3's: 4.7 MB)

# diffusers' constructor arguments for the 2.3 parts (checked on the real header with meta tensors: every key and shape)
VIDEO_VAE_KWARGS = dict(block_out_channels=(256, 512, 1024, 1024), layers_per_block=(4, 6, 4, 2, 2),
                        decoder_block_out_channels=(256, 512, 512, 1024), decoder_layers_per_block=(4, 6, 4, 2, 2),
                        decoder_spatio_temporal_scaling=(True, True, True, True), decoder_inject_noise=False,
                        upsample_type=("spatiotemporal", "spatiotemporal", "temporal", "spatial"),
                        upsample_residual=False, upsample_factor=(2, 2, 1, 2), decoder_causal=False,
                        decoder_spatial_padding_mode="zeros")
CONNECTOR_KWARGS = dict(rope_type="split", video_connector_num_attention_heads=32, video_connector_num_layers=8,
                        video_gated_attn=True, audio_connector_num_attention_heads=32,
                        audio_connector_attention_head_dim=64, audio_connector_num_layers=8, audio_gated_attn=True,
                        per_modality_projections=True, proj_bias=True)

# the base file's licence text and version, copied into every saved LoRA's metadata (LtxArch.lora_metadata)
BASE_META: dict[str, str] = {}


# ---------------------------------------------------------------- quantization selection


def _gpu_total(devices) -> tuple[float, str]:
    from ..flux3.loading import _gpu_gb

    devices = [devices] if isinstance(devices, (str, torch.device)) else list(devices)
    gpus = [d for d in devices if torch.device(d).type == "cuda"]
    if gpus:
        return sum(_gpu_gb(d) for d in gpus), "+".join(str(d) for d in gpus)
    return min(_gpu_gb(f"cuda:{i}") for i in range(torch.cuda.device_count())), "the smallest GPU"


def resolve_quant(quant: str, devices) -> str:
    """`auto`: bf16 from 64 GB, int8_convrot from 32 GB, else nvfp4 (estimates for the 22B), all split GPUs counted."""
    if quant != "auto" or not torch.cuda.is_available():
        return "none" if quant == "auto" else quant
    total, where = _gpu_total(devices)
    fmt = "none" if total >= AUTO_BF16_FROM_GB else "int8_convrot" if total >= AUTO_INT8_FROM_GB else "nvfp4"
    if fmt != "none":
        log.info("LTX-2 transformer: auto quantization -> %s for %.0f GB (%s)", fmt, total, where)
    return fmt


def resolve_text_quant(quant: str) -> str:
    if quant != "auto":
        return quant
    if not torch.cuda.is_available():
        return "none"
    from ..flux3.loading import _gpu_gb

    largest = max(_gpu_gb(f"cuda:{i}") for i in range(torch.cuda.device_count()))
    return "none" if largest >= AUTO_TEXT_FULL_FROM_GB else "int8_convrot"


# ---------------------------------------------------------------- the all-in-one file


def file_problem(path: str | Path, all_in_one: bool = True) -> str | None:
    """Why this file cannot be trained as LTX-2.3 (single_file.ltx_family_problem, plus the storage this loader reads),
    or None."""
    header = lsf.read_header(path)
    meta = lsf.metadata(header)
    problem = lsf.ltx_family_problem(Path(path).name, header, meta, all_in_one=all_in_one)
    if problem is not None:
        return problem
    problem = _comfy_quant_problem(path, [k for k in header if k != "__metadata__"])
    if problem is not None:
        return problem
    qmeta = meta.get("_quantization_metadata")
    if qmeta:
        formats = set(re.findall(r'"format"\s*:\s*"([^"]+)"', str(qmeta)))  # (read as text: one per layer)
        if any(not f.startswith("float8") for f in formats):
            return (f"{Path(path).name} stores its layers as {', '.join(sorted(formats))}, which RulZ AI Trainer "
                    "cannot read: use the bf16 dev file (ltx-2.3-22b-dev.safetensors) or the fp8 one "
                    "(ltx-2.3-22b-dev-fp8.safetensors); transformer_quant nvfp4 quantizes it on load")
    return None


def check_file(path: str | Path, all_in_one: bool = True) -> dict:
    """The file's metadata, after refusing anything file_problem names."""
    problem = file_problem(path, all_in_one)
    if problem is not None:
        raise ValueError(problem)
    return lsf.metadata(lsf.read_header(path))


def _comfy_quant_problem(path: str | Path, keys) -> str | None:
    """Why a file's ComfyUI-quantized layers (`.comfy_quant` beside a weight) cannot be read here, or None. Only scaled
    fp8 (format float8_*) is read as weight x scale; ComfyUI's int8 (ConvRot's Hadamard-rotated int8_tensorwise) and
    nvfp4 layers would load as garbage."""
    names = [k for k in keys if k.endswith(".comfy_quant")]
    if not names:
        return None
    formats = set()
    with safe_open(str(path), "pt") as f:
        for k in names:
            meta = Q.parse_comfy_quant(f.get_tensor(k))
            fmt = str(meta.get("format", "?"))
            formats.add(fmt + (" (ConvRot)" if meta.get("convrot") else ""))
    bad = sorted(f for f in formats if not f.startswith("float8"))
    if not bad:
        return None
    return (f"{Path(path).name} holds ComfyUI-quantized layers ({', '.join(bad)}), which the LTX-2.3 loader cannot "
            "read: use Lightricks' bf16 dev file (ltx-2.3-22b-dev.safetensors) or the fp8 one "
            "(ltx-2.3-22b-dev-fp8.safetensors); transformer_quant quantizes it on load")


def _times_scale(name: str, t: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
    """A scaled-fp8 weight dequantized: weight x its scale, per tensor (one value) or per output row ([out] or
    [out, 1]: each row by its own; a bare [out] would otherwise broadcast over the columns, which a square matrix
    takes silently). Any other scale layout is refused."""
    t, s = t.to(torch.float32), scale.to(torch.float32)
    if s.numel() == 1:
        return t * s.reshape(())
    if t.ndim >= 1 and s.numel() == t.shape[0] and s.shape[0] == t.shape[0]:
        return t * s.reshape(-1, *([1] * (t.ndim - 1)))
    raise ValueError(f"{name}: its weight_scale {tuple(scale.shape)} is neither per tensor nor per row of the weight "
                     f"{tuple(t.shape)}; this layout is not read")


def read_prefixed(path: str | Path, prefixes: tuple[str, ...], dtype=torch.bfloat16) -> dict[str, torch.Tensor]:
    """The file's tensors whose names start with one of `prefixes`, as `dtype` on the CPU. Scaled fp8 (a `weight_scale`
    beside an fp8 weight, Lightricks' fp8 file) is read as weight x scale (_times_scale); its scales and
    `input_scale`s are left out. ComfyUI's int8 / nvfp4 layers and two-level scales (`weight_scale_2`, nvfp4) are
    refused, not dropped."""
    out = {}
    with safe_open(str(path), "pt") as f:
        keys = set(f.keys())
        mine = [k for k in keys if k.startswith(prefixes)]
        problem = _comfy_quant_problem(path, mine)
        if problem is not None:
            raise ValueError(problem)
        two_level = sorted(k for k in mine if k.endswith(".weight_scale_2"))
        if two_level:
            raise ValueError(f"{Path(path).name} stores {two_level[0][: -len('.weight_scale_2')]} (and "
                             f"{len(two_level) - 1} more) with two-level scales (nvfp4), which the LTX-2.3 loader "
                             "cannot read: use the bf16 dev file or the fp8 one")
        for k in sorted(mine):
            if k.endswith((".weight_scale", ".input_scale", ".comfy_quant")):
                continue
            t = f.get_tensor(k)
            base = k[: -len(".weight")] if k.endswith(".weight") else None
            if base is not None and f"{base}.weight_scale" in keys:
                t = _times_scale(k, t, f.get_tensor(f"{base}.weight_scale"))
            if t.dtype in sf.FLOAT8:
                t = t.to(torch.float32)
            if t.is_floating_point():
                t = t.to(dtype)
            out[k] = t
    return out


def _remember_meta(meta: dict) -> None:
    BASE_META.clear()
    for key in ("license", "model_version"):
        if meta.get(key):
            BASE_META[key] = str(meta[key])


# ---------------------------------------------------------------- transformer


def build_transformer(state: dict, device, quant: str = "auto", dtype=torch.bfloat16, quant_devices=None,
                      config: dict | None = None, name: str = "state"):
    """A frozen LtxTransformer from its state dict (LtxTransformer's names: the file's without
    `model.diffusion_model.`, connectors left out; consumed). config: the metadata's transformer section (None: the
    2.3 defaults)."""
    with torch.device("meta"):
        model = LtxTransformer.from_config(config) if config else LtxTransformer()
    if quant == "auto" and not any(isinstance(v, Q.QuantWeight) for v in state.values()):
        quant = resolve_quant("auto", quant_devices or device)
    sf.install_state(model, state, quant, dtype, quant_filter=QUANT_FILTER, **sf.quant_target(device, quant_devices))
    left = [k for k, t in (*model.named_parameters(), *model.named_buffers()) if t.device.type == "meta"]
    if left:
        raise ValueError(f"{name}: LTX-2.3 transformer tensors not in the file: {left[:5]}")
    model = model.to(device).eval().requires_grad_(False)
    log.info("Loaded LTX-2.3 transformer from %s: %d blocks, dim %d, quant=%s", name, len(model.transformer_blocks),
             model.hidden_size, quant)
    return model


def load_transformer_file(path: str | Path, device, quant: str = "auto", dtype=torch.bfloat16, quant_devices=None,
                          remember: bool = True):
    """The transformer of Lightricks' all-in-one LTX-2.3 file (or a transformer-only file of the same names).
    remember: its licence and version are the ones saved LoRAs carry (the trained model; not a sampling model)."""
    meta = check_file(path, all_in_one=False)
    if remember:
        _remember_meta(meta)
    state = read_prefixed(path, (lsf.PREFIX,), dtype)
    state = lsf.split_all_in_one(state)["transformer"]
    config = lsf.config_from_metadata(meta) if meta.get("config") else None
    return build_transformer(state, device, quant, dtype, quant_devices, config=config, name=Path(path).name)


def _all_in_one(cfg: TrainConfig, model_dir: Path | None, field: str = "transformer_file") -> Path:
    """The all-in-one file a part comes from: the config's file (vae_file, else transformer_file), else the dev file
    of the resolved model folder."""
    for f in (field, "transformer_file"):
        value = getattr(cfg, f, "")
        if cfg.model_source == "files" and value:
            if not Path(value).is_file():
                raise FileNotFoundError(f"{f} does not exist: {value!r}")
            return Path(value)
    own = Path(cfg.model_path or "").expanduser()
    if own.is_file():  # model_path names the file itself: not another LTX-2.3 file beside it
        return own
    if model_dir is None:
        raise FileNotFoundError("LTX-2.3: no transformer_file is set and no model folder was resolved")
    return _in_dir(Path(model_dir))


def _in_dir(p: Path) -> Path:
    """The LTX-2.3 file of a folder: the dev file, else the fp8 one, else any ltx-2.3 file."""
    for name in (DEV_FILE, FP8_FILE):
        if (p / name).is_file():
            return p / name
    found = sorted(p.glob("ltx-2.3*.safetensors"))
    if not found:
        raise FileNotFoundError(f"LTX-2.3: no {DEV_FILE} in {p}")
    return found[0]


def resolve_for_config(cfg: TrainConfig) -> Path | None:
    """The folder holding the dev file when no transformer_file is set (downloaded once to the Hugging Face cache),
    None when the files are set."""
    if cfg.model_source == "files" and cfg.transformer_file:
        return None
    p = Path(cfg.model_path or REPO).expanduser()
    if p.is_file():
        return p.parent
    if p.is_dir():
        return p
    from ..downloads import ensure_hf_file

    return ensure_hf_file(REPO, DEV_FILE, DEV_FILE).parent


def get_transformer(cfg: TrainConfig, model_dir: Path | None, device: str | None = None):
    path = _all_in_one(cfg, model_dir)
    if cfg.multi_gpu == "model_split" and device is None:
        from ..multigpu import parse_devices

        return load_transformer_file(path, "cpu", cfg.transformer_quant,
                                     quant_devices=parse_devices(cfg.devices, cfg.device))
    with sf.quantize_staged_on(sf.staging_gpu(cfg, device)):
        return load_transformer_file(path, device or cfg.device, cfg.transformer_quant)


def load_any_transformer(path: str, device, quant: str = "auto", models_dir: str = "models"):
    """A sampling model: an LTX-2.3 single file, or a folder holding the dev file."""
    p = Path(path).expanduser()
    if p.is_dir():
        p = _in_dir(p)
    if not p.is_file():
        from ..downloads import ensure_hf_file

        p = ensure_hf_file(REPO, DEV_FILE, DEV_FILE)
    return load_transformer_file(p, device, quant, remember=False)


# ---------------------------------------------------------------- VAEs and vocoder


def _video_vae_state(state: dict) -> dict:
    from diffusers.loaders.single_file_utils import convert_ltx2_vae_to_diffusers

    out = convert_ltx2_vae_to_diffusers(state)
    return {k.replace("decoder.up_blocks.7.", "decoder.up_blocks.3.upsamplers.0.")
            .replace("decoder.up_blocks.8.", "decoder.up_blocks.3."): v for k, v in out.items()}


def _vocoder_state(state: dict) -> dict:
    return {k[len("vocoder."):].replace("conv_pre", "conv_in").replace("conv_post", "conv_out")
            .replace("resblocks", "resnets").replace("ups.", "upsamplers.").replace("act_post", "act_out")
            .replace("downsample.lowpass.filter", "downsample.filter"): v for k, v in state.items()}


class LtxVae(nn.Module):
    """The video VAE, the audio VAE and the vocoder as one module (the trainer moves, copies and parks its VAE as one
    module). `video` decodes and encodes clips and stills, `audio` / `vocoder` the sound."""

    def __init__(self, video: nn.Module, audio: nn.Module | None = None, vocoder: nn.Module | None = None):
        super().__init__()
        self.video, self.audio, self.vocoder = video, audio, vocoder

    @property
    def device(self) -> torch.device:
        return next(self.video.parameters()).device

    @property
    def dtype(self) -> torch.dtype:
        return next(self.video.parameters()).dtype


def _own_buffers(module: nn.Module) -> list[str]:
    """The buffers a module computes for itself and never saves (registered persistent=False), by full name."""
    return [f"{m}.{b}" if m else b for m, mod in module.named_modules()
            for b in sorted(getattr(mod, "_non_persistent_buffers_set", ()))]


def _assign_on_meta(make, state: dict, name: str) -> nn.Module:
    """sf.assign_on_meta, except that the buffers a module computes itself and no file holds (persistent=False: the
    vocoder's resampler filter) are not asked of the file: they come from a copy built on the CPU (the vocoder: about
    a second), the rest from `state`."""
    with torch.device("meta"):
        module = make()
    own = _own_buffers(module)
    if not own:
        return sf.assign_on_meta(make, state, name)
    for k in module.state_dict():
        if k.endswith("num_batches_tracked") and k not in state:
            state[k] = torch.zeros((), dtype=torch.long)
    missing, unexpected = module.load_state_dict(state, strict=False, assign=True)
    if missing or unexpected:
        raise ValueError(f"{name}: VAE state mismatch. missing={missing[:5]} unexpected={unexpected[:5]}")
    with torch.device("cpu"):
        made = dict(make().named_buffers())
    for full in own:
        owner, _, buf = full.rpartition(".")
        (module.get_submodule(owner) if owner else module).register_buffer(buf, made[full], persistent=False)
    left = [k for k, t in (*module.named_parameters(), *module.named_buffers()) if t.device.type == "meta"]
    if left:
        raise ValueError(f"{name}: VAE tensors not in the file: {left[:5]}")
    return module


def build_vae(states: dict, device="cpu", video_kwargs: dict | None = None, audio_kwargs: dict | None = None,
              vocoder_kwargs: dict | None = None, name: str = "state") -> LtxVae:
    """LtxVae from the file's `vae.*`, `audio_vae.*` and `vocoder.*` tensors (each dict with its prefix; consumed)."""
    from diffusers.loaders.single_file_utils import convert_ltx2_audio_vae_to_diffusers
    from diffusers.models.autoencoders.autoencoder_kl_ltx2 import AutoencoderKLLTX2Video
    from diffusers.models.autoencoders.autoencoder_kl_ltx2_audio import AutoencoderKLLTX2Audio
    from diffusers.pipelines.ltx2.vocoder import LTX2VocoderWithBWE

    vkw = VIDEO_VAE_KWARGS if video_kwargs is None else video_kwargs
    video = _assign_on_meta(lambda: AutoencoderKLLTX2Video(**vkw), _video_vae_state(states["vae"]), name)
    audio = vocoder = None
    if states.get("audio_vae"):
        audio = _assign_on_meta(lambda: AutoencoderKLLTX2Audio(**(audio_kwargs or {})),
                                convert_ltx2_audio_vae_to_diffusers(states["audio_vae"]), name)
    if states.get("vocoder"):
        vocoder = _assign_on_meta(lambda: LTX2VocoderWithBWE(**(vocoder_kwargs or {})),
                                  _vocoder_state(states["vocoder"]), name)
    vae = LtxVae(video, audio, vocoder)
    return vae.to(device, torch.float32).eval().requires_grad_(False)


def load_vae_file(path: str | Path, device="cpu") -> LtxVae:
    check_file(path)
    raw = read_prefixed(path, ("vae.", "audio_vae.", "vocoder."), torch.float32)
    states = {p: {k: v for k, v in raw.items() if k.startswith(p + ".")} for p in ("vae", "audio_vae", "vocoder")}
    del raw
    vae = build_vae(states, device, name=Path(path).name)
    log.info("Loaded the LTX-2.3 video VAE, audio VAE and vocoder from %s", Path(path).name)
    return vae


def get_vae(cfg: TrainConfig, model_dir: Path | None) -> LtxVae:
    return load_vae_file(_all_in_one(cfg, model_dir, "vae_file"), cfg.device)


def _stats(module, n, device):
    mean = getattr(module, "latents_mean", None)
    std = getattr(module, "latents_std", None)
    mean = torch.zeros(n) if mean is None else mean
    std = torch.ones(n) if std is None else std
    return mean.to(device, torch.float32), std.to(device, torch.float32)


def _video_module(vae):
    return vae.video if isinstance(vae, LtxVae) else vae


@torch.no_grad()
def encode_video(vae, frames: torch.Tensor) -> torch.Tensor:
    """frames [B, 3, F, H, W] in [-1, 1] (F = 8k + 1) -> normalized latents [B, 128, k + 1, H/32, W/32] (fp32)."""
    v = _video_module(vae)
    dev = next(v.parameters()).device
    dtype = next(v.parameters()).dtype
    lat = v.encode(frames.to(dev, dtype)).latent_dist.mode().float()
    mean, std = _stats(v, lat.shape[1], dev)
    scale = float(getattr(getattr(v, "config", None), "scaling_factor", 1.0) or 1.0)
    return (lat - mean.view(1, -1, 1, 1, 1)) * scale / std.view(1, -1, 1, 1, 1)


def _denormalize(v, latents):
    mean, std = _stats(v, latents.shape[1], latents.device)
    scale = float(getattr(getattr(v, "config", None), "scaling_factor", 1.0) or 1.0)
    return latents.float() * std.view(1, -1, 1, 1, 1) / scale + mean.view(1, -1, 1, 1, 1)


@torch.no_grad()
def decode_video(vae, latents: torch.Tensor) -> torch.Tensor:
    """A clip's latents [1, 128, T, h, w] -> its frames [F, 3, H, W] in [-1, 1] (F = 8 (T - 1) + 1)."""
    v = _video_module(vae)
    dev = next(v.parameters()).device
    dtype = next(v.parameters()).dtype
    lat = latents if latents.ndim == 5 else latents.unsqueeze(2)
    lat = _denormalize(v, lat.to(dev))
    out = v.decode(lat.to(dtype), None, return_dict=False)[0]  # [1, 3, F, H, W]
    return out[0].transpose(0, 1).float().clamp(-1, 1)


@torch.no_grad()
def encode_images(vae, images: torch.Tensor) -> torch.Tensor:
    """Stills [B, 3, H, W] in [-1, 1] -> latents [B, 128, H/32, W/32] (each a one-frame clip)."""
    return encode_video(vae, images.unsqueeze(2)).squeeze(2)


@torch.no_grad()
def decode_latents(vae, latents: torch.Tensor) -> torch.Tensor:
    """Stills' latents [B, 128, h, w] -> pictures [B, 3, H, W] in [-1, 1]."""
    return torch.stack([decode_video(vae, latents[i:i + 1].unsqueeze(2))[0] for i in range(latents.shape[0])])


def decode_latents_grad(vae, latents):
    raise NotImplementedError("LTX-2.3 has no differentiable decode here (the identity loss is off for it)")


def grad_vae(vae):
    raise NotImplementedError("LTX-2.3 has no differentiable decode here (the identity loss is off for it)")


@torch.no_grad()
def encode_audio(vae, wave: torch.Tensor, frames: int | None = None) -> torch.Tensor:
    """A clip's sound [2, n] at 16 kHz -> its normalized audio latents [frames, 128] (fp32, on the CPU). frames: the
    latent length (audio_latent_frames of the clip's duration; None: of n / 16000 s)."""
    if isinstance(vae, LtxVae):
        a = vae.audio
    else:
        a = vae
    if a is None:
        raise ValueError("this LTX-2.3 VAE has no audio VAE")
    dev = next(a.parameters()).device
    dtype = next(a.parameters()).dtype
    mel = A.log_mel(wave.float().unsqueeze(0) if wave.ndim == 2 else wave.float())  # [1, 2, time, 64]
    lat = a.encode(mel.to(dev, dtype)).latent_dist.mode().float()  # [1, 8, t, 16]
    packed = lat.transpose(1, 2).flatten(2, 3)  # [1, t, 128]
    mean, std = _stats(a, packed.shape[-1], dev)
    packed = (packed - mean) / std
    want = audio_latent_frames(wave.shape[-1] / A.SAMPLE_RATE) if frames is None else int(frames)
    packed = packed[0, :want]
    if packed.shape[0] < want:
        packed = torch.cat((packed, packed.new_zeros(want - packed.shape[0], packed.shape[1])))
    return packed.cpu()


@torch.no_grad()
def decode_audio(vae: LtxVae, latents: torch.Tensor) -> torch.Tensor:
    """Normalized audio latents [t, 128] (or [1, t, 128]) -> the waveform [2, n] at 48 kHz (fp32, CPU)."""
    a, voc = vae.audio, vae.vocoder
    if a is None or voc is None:
        raise ValueError("this LTX-2.3 VAE has no audio VAE or vocoder")
    dev = next(a.parameters()).device
    lat = (latents if latents.ndim == 3 else latents.unsqueeze(0)).to(dev, torch.float32)
    mean, std = _stats(a, lat.shape[-1], dev)
    lat = lat * std + mean
    lat = lat.unflatten(2, (-1, A.N_MELS // 4)).transpose(1, 2)  # [1, 8, t, 16]
    mel = a.decode(lat.to(next(a.parameters()).dtype), return_dict=False)[0]
    wave = voc(mel.to(next(voc.parameters()).dtype))
    return wave[0].float().clamp(-1, 1).cpu()


# ---------------------------------------------------------------- text: tokenizer from the Gemma file


def _spiece_bytes(path: str | Path) -> bytes:
    with safe_open(str(path), "pt") as f:
        if "spiece_model" not in set(f.keys()):
            raise ValueError(f"{Path(path).name} holds no tokenizer (spiece_model): set tokenizer_path to a Gemma 3 "
                             "tokenizer folder")
        shape = f.get_slice("spiece_model").get_shape()
        size = 1
        for n in shape:
            size *= int(n)
        if size > SPIECE_MAX_BYTES:
            raise ValueError(f"{Path(path).name}: its spiece_model is {size / 2 ** 20:.0f} MB, not a sentencepiece "
                             f"model (at most {SPIECE_MAX_BYTES // 2 ** 20} MB): set tokenizer_path to a Gemma 3 "
                             "tokenizer folder")
        return bytes(f.get_tensor("spiece_model").to(torch.uint8).numpy().tobytes())


def tokenizer_from_spiece(blob: bytes):
    """GemmaTokenizer (byte-fallback BPE) from a sentencepiece model's bytes, as transformers converts one
    (GemmaConverter: vocabulary in piece order, merges ranked by the pieces' scores, the byte piece <0x09> renamed
    "\\t" when the model has no tab piece, so every id keeps one token; control pieces special, user-defined ones
    plain added tokens), BOS added, padding on the left (Gemma's)."""
    from google.protobuf.message import DecodeError
    from tokenizers import AddedToken
    from transformers import GemmaTokenizer
    from transformers.convert_slow_tokenizer import import_protobuf
    from transformers.tokenization_utils_base import generate_merges

    if len(blob) > SPIECE_MAX_BYTES:
        raise ValueError(f"The sentencepiece model is {len(blob) / 2 ** 20:.0f} MB, more than a tokenizer holds "
                         f"(at most {SPIECE_MAX_BYTES // 2 ** 20} MB): set tokenizer_path to a Gemma 3 tokenizer "
                         "folder")
    proto = import_protobuf().ModelProto()
    try:
        proto.ParseFromString(blob)
    except DecodeError as e:
        raise ValueError(f"The Gemma file's sentencepiece model (spiece_model) cannot be read ({e}): set "
                         "tokenizer_path to a Gemma 3 tokenizer folder") from e
    pieces = [p.piece for p in proto.pieces]
    if "\t" not in pieces and "<0x09>" in pieces:  # (older Gemma tokenizers lack the tab: GemmaConverter.vocab)
        pieces[pieces.index("<0x09>")] = "\t"
    vocab = {piece: i for i, piece in enumerate(pieces)}
    scores = {piece: p.score for piece, p in zip(pieces, proto.pieces)}
    merges = generate_merges(vocab, scores)
    tok = GemmaTokenizer(vocab=vocab, merges=merges, add_bos_token=True, add_eos_token=False)
    added = [AddedToken(p.piece, normalized=False, special=p.type == 3) for p in proto.pieces if p.type in (3, 4)]
    if added:
        tok.add_tokens(added)
    tok.padding_side = "left"
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    return tok


def load_tokenizer(cfg: TrainConfig, gemma_file: str | Path | None):
    """tokenizer_path when set (any folder transformers reads), else the one inside the Gemma file, converted once
    and kept under models_dir (tokenizer__gemma3_<hash of the sentencepiece model>)."""
    from transformers import AutoTokenizer

    if cfg.tokenizer_path:
        p = Path(cfg.tokenizer_path).expanduser()
        tok = AutoTokenizer.from_pretrained(str(p / "tokenizer" if (p / "tokenizer").is_dir() else p),
                                            local_files_only=True)
    else:
        if gemma_file is None:
            raise FileNotFoundError("LTX-2.3: no Gemma 3 file to read the tokenizer from; set tokenizer_path")
        blob = _spiece_bytes(gemma_file)
        cache = Path(cfg.models_dir) / f"tokenizer__gemma3_{hashlib.sha1(blob).hexdigest()[:12]}"
        if (cache / "tokenizer.json").is_file():
            tok = AutoTokenizer.from_pretrained(str(cache), local_files_only=True)
        else:
            log.info("Building the Gemma 3 tokenizer from %s (once; kept in %s)", Path(gemma_file).name, cache)
            tok = tokenizer_from_spiece(blob)
            try:
                tok.save_pretrained(str(cache))
            except OSError as e:  # a read-only models_dir: built again next time
                log.warning("Could not keep the Gemma 3 tokenizer in %s: %s", cache, e)
    tok.padding_side = "left"
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    return tok


# ---------------------------------------------------------------- text: Gemma 3 12B and the connectors


class LtxTextEncoder(nn.Module):
    """Gemma 3 12B's text model and LTX-2.3's two embeddings connectors (with their text projections)."""

    def __init__(self, gemma: nn.Module, connectors: nn.Module):
        super().__init__()
        self.gemma, self.connectors = gemma, connectors

    @property
    def device(self) -> torch.device:
        return next(self.connectors.parameters()).device


def gemma_config(overrides: dict | None = None):
    from transformers import Gemma3TextConfig

    return Gemma3TextConfig(**{**GEMMA3_12B_TEXT, **(overrides or {})})


def _old_scaled_fp8(state: dict) -> None:
    """ComfyUI's older scaled fp8 (a `scale_weight` beside each fp8 weight, a `scaled_fp8` marker, which read_state
    does not know): each weight times its scale, in place, and the scales taken out."""
    for k in [k for k in state if k.endswith(".scale_weight")]:
        scale = state.pop(k)
        wk = k[: -len(".scale_weight")] + ".weight"
        w = state.get(wk)
        if w is None:
            continue
        if isinstance(w, Q.QuantWeight):
            raise ValueError(f"{wk}: a quantized weight with a scale_weight beside it is not a layout this reads")
        state[wk] = _times_scale(wk, w, scale).to(w.dtype)


def build_gemma(state: dict, quant: str = "none", work_device=None, config=None):
    """A frozen text-only Gemma3TextModel from a Comfy-Org / HF Gemma 3 state dict (consumed)."""
    from transformers import Gemma3TextModel

    config = config or gemma_config()
    state = sf.take_state(state, GEMMA_DROP)
    _old_scaled_fp8(state)
    state = sf.strip_prefix({k: v for k, v in state.items() if not k.endswith(GEMMA_DROP_SUFFIXES)}, GEMMA_PREFIXES)
    state = {k: v for k, v in state.items() if not k.startswith(GEMMA_DROP)}
    emb = state.get("embed_tokens.weight")
    if emb is not None and tuple(emb.shape) != (config.vocab_size, config.hidden_size):
        raise ValueError(f"Not Gemma 3 12B: its token table is {tuple(emb.shape)}, Gemma 3 12B's "
                         f"{(config.vocab_size, config.hidden_size)}")
    with torch.device("meta"):
        model = Gemma3TextModel(config)
    sf.install_state(model, state, quant, torch.bfloat16, ignore_missing=("inv_freq", "original_inv_freq"),
                     work_device=work_device)
    for name, mod in list(model.named_modules()):  # rotary tables made on the meta device: rebuilt for real
        if "rotary" in type(mod).__name__.lower() and any(b.device.type == "meta" for b in mod.buffers()):
            parent, _, child = name.rpartition(".")
            owner = model.get_submodule(parent) if parent else model
            import inspect

            cls = type(mod)
            params = inspect.signature(cls.__init__).parameters
            kwargs = {"device": "cpu"} if "device" in params else {}
            if "layer_type" in params:
                kwargs["layer_type"] = getattr(mod, "layer_type", None)
            setattr(owner, child, cls(config=config, **kwargs))
    for mod in model.modules():  # the token table's scale (sqrt(hidden), a buffer the file does not hold)
        scale = getattr(mod, "embed_scale", None)
        if isinstance(scale, torch.Tensor) and scale.device.type == "meta":
            mod.embed_scale = torch.tensor(float(getattr(mod, "scalar_embed_scale", config.hidden_size ** 0.5)))
    left = [k for k, t in (*model.named_parameters(), *model.named_buffers()) if t.device.type == "meta"]
    if left:
        raise ValueError(f"Gemma 3 tensors not loaded: {left[:5]}")
    return sf.weight_only(model).eval().requires_grad_(False)


def _connector_state(state: dict) -> dict:
    """The file's connector and text projection tensors under LTX2TextConnectors' names."""
    out = {}
    for k, v in state.items():
        n = (k.replace(lsf.PREFIX + "video_embeddings_connector.", "video_connector.")
             .replace(lsf.PREFIX + "audio_embeddings_connector.", "audio_connector.")
             .replace("video_embeddings_connector.", "video_connector.")
             .replace("audio_embeddings_connector.", "audio_connector.")
             .replace("text_embedding_projection.video_aggregate_embed.", "video_text_proj_in.")
             .replace("text_embedding_projection.audio_aggregate_embed.", "audio_text_proj_in."))
        if n == k:
            continue
        out[n.replace("transformer_1d_blocks", "transformer_blocks").replace(".q_norm.", ".norm_q.")
             .replace(".k_norm.", ".norm_k.")] = v
    return out


def build_connectors(state: dict, kwargs: dict | None = None, name: str = "state") -> nn.Module:
    """diffusers' LTX2TextConnectors from the file's `model.diffusion_model.{video,audio}_embeddings_connector.*` and
    `text_embedding_projection.*` tensors (fp32, frozen)."""
    from diffusers.pipelines.ltx2.connectors import LTX2TextConnectors

    kw = CONNECTOR_KWARGS if kwargs is None else kwargs
    module = sf.assign_on_meta(lambda: LTX2TextConnectors(**kw), _connector_state(state), name)
    return module.to(torch.float32).eval().requires_grad_(False)


def load_connectors_file(path: str | Path) -> nn.Module:
    state = read_prefixed(path, tuple(lsf.PREFIX + c for c in lsf.CONNECTORS) + ("text_embedding_projection.",),
                          torch.float32)
    return build_connectors(state, name=Path(path).name)


def _gemma_file(cfg: TrainConfig) -> Path:
    if cfg.model_source == "files" and cfg.text_encoder_file:
        p = Path(cfg.text_encoder_file)
        if not p.is_file():
            raise FileNotFoundError(f"text_encoder_file does not exist: {cfg.text_encoder_file!r}")
        return p
    from ..downloads import ensure_hf_file

    quant = cfg.text_encoder_file_quant if cfg.text_encoder_file_quant in GEMMA_FILES else "fp8_scaled"
    file = GEMMA_FILES[quant]
    return ensure_hf_file(GEMMA_REPO, file, file.rsplit("/", 1)[-1])


def module_bytes(model: nn.Module) -> int:
    """What a module's weights take: its parameters and its buffers (a QuantLinear keeps its quantized weight and
    scales as buffers, so the parameters alone are mostly the token table)."""
    return sum(t.numel() * t.element_size() for t in (*model.parameters(), *model.buffers()))


def place(model: nn.Module, device: str, no_split=("Gemma3DecoderLayer",)) -> nn.Module:
    """The text encoder on `device`; auto: the GPU with the most free memory when the whole model fits there (with
    10% and 2 GB to spare), else spread over the GPUs (accelerate; `no_split`: the decoder layer classes that stay
    whole), else the CPU."""
    if device != "auto":
        return model.to(device)
    size = module_bytes(model)
    if torch.cuda.is_available():
        best = None
        for i in range(torch.cuda.device_count()):
            free, _ = torch.cuda.mem_get_info(i)
            if free > size * 1.1 + 2 * 2 ** 30 and (best is None or free > best[0]):
                best = (free, i)
        if best is not None:
            return model.to(f"cuda:{best[1]}")
        from accelerate import dispatch_model, infer_auto_device_map

        dmap = infer_auto_device_map(model, dtype=torch.bfloat16, no_split_module_classes=list(no_split))
        log.info("Gemma device map: %s", sorted({str(v) for v in dmap.values()}))
        return dispatch_model(model, device_map=dmap)
    return model.to("cpu")


def get_tokenizer(cfg: TrainConfig, model_dir: Path | None):
    return load_tokenizer(cfg, None if cfg.tokenizer_path else _gemma_file(cfg))


def get_text_encoder(cfg: TrainConfig, model_dir: Path | None):
    gemma_path = _gemma_file(cfg)
    tok = load_tokenizer(cfg, gemma_path)
    state = sf.read_state(gemma_path, torch.bfloat16)
    fmt = cfg.text_encoder_quant
    if fmt == "auto" and not any(isinstance(v, Q.QuantWeight) for v in state.values()):
        fmt = resolve_text_quant("auto")
    gemma = build_gemma(state, fmt, sf.quant_target(cfg.text_encoder_device).get("work_device"))
    del state
    gemma = place(gemma, cfg.text_encoder_device)
    connectors = load_connectors_file(_all_in_one(cfg, model_dir))
    first = next(gemma.parameters()).device
    log.info("Loaded Gemma 3 12B from %s and the LTX-2.3 text connectors", gemma_path.name)
    return LtxTextEncoder(gemma, connectors.to(first)), tok


# ---------------------------------------------------------------- prompt encoding


def _gemma_input_device(gemma: nn.Module) -> torch.device:
    emb = gemma.get_input_embeddings() if hasattr(gemma, "get_input_embeddings") else None
    if emb is not None and getattr(emb, "weight", None) is not None and emb.weight.device.type != "meta":
        return emb.weight.device
    return next(gemma.parameters()).device


@torch.no_grad()
def encode_prompts(text_encoder: LtxTextEncoder, tokenizer, prompts: list[str],
                   max_length: int = MAX_TEXT_TOKENS) -> list[torch.Tensor]:
    """diffusers' LTX2Pipeline._get_gemma_prompt_embeds + LTX2TextConnectors: each prompt stripped, left-padded to
    1024 tokens, every hidden state of Gemma stacked (49: the embeddings and the 48 layers), then the connectors.
    Returns per prompt [1024, 4096 + 2048] bf16 on the CPU: the video connector's output, then the audio one's."""
    length = MAX_TEXT_TOKENS  # the connectors' registers need the full 1024 (a multiple of their 128)
    tokenizer.padding_side = "left"
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    enc = tokenizer([(p or "").strip() for p in prompts], padding="max_length", max_length=length, truncation=True,
                    add_special_tokens=True, return_tensors="pt")
    ids, mask = enc.input_ids, enc.attention_mask
    gemma, connectors = text_encoder.gemma, text_encoder.connectors
    dev = _gemma_input_device(gemma)
    cdev = next(connectors.parameters()).device
    cdtype = next(connectors.parameters()).dtype
    rows = []
    for i in range(0, ids.shape[0], ENCODE_CHUNK):  # the stacked states are ~0.77 GB per prompt in fp32
        cid, cm = ids[i:i + ENCODE_CHUNK], mask[i:i + ENCODE_CHUNK]
        out = gemma(input_ids=cid.to(dev), attention_mask=cm.to(dev), output_hidden_states=True)
        # (a Gemma split over GPUs leaves its states on several devices: each comes to the connectors' first)
        hidden = torch.stack([h.to(cdev, torch.float32) for h in out.hidden_states], dim=-1)  # [b, S, 3840, 49]
        del out
        video, audio, cmask = connectors(hidden.flatten(2, 3).to(cdtype), cm.to(cdev))
        del hidden
        if not bool(cmask.bool().all()):  # (the registers fill every padded place: the mask they leave is all ones)
            log.warning("LTX-2 text connectors left padded places (mask not all ones); the trainer reads them as "
                        "tokens")
        both = torch.cat((video, audio), dim=-1).to(torch.bfloat16).cpu()
        rows += [both[j].clone() for j in range(both.shape[0])]
    return rows


def encode_prompt(text_encoder, tokenizer, prompt: str, max_length: int = MAX_TEXT_TOKENS) -> torch.Tensor:
    return encode_prompts(text_encoder, tokenizer, [prompt], max_length)[0]


def pad_embeds(rows: list[torch.Tensor]) -> tuple[torch.Tensor, torch.Tensor]:
    """The cached [S, 6144] rows stacked (all 1024 long; a shorter one zero-padded) with their mask (True where a row
    has a feature)."""
    length = max(r.shape[0] for r in rows)
    embeds = rows[0].new_zeros(len(rows), length, rows[0].shape[-1])
    mask = torch.zeros(len(rows), length, dtype=torch.bool)
    for i, r in enumerate(rows):
        embeds[i, : r.shape[0]] = r
        mask[i, : r.shape[0]] = True
    return embeds, mask


def prompt_tokens(tokenizer, prompt: str, max_length: int = MAX_TEXT_TOKENS) -> tuple[str, list, int, int]:
    """The stripped prompt with its token offsets as encode_prompts cuts it. The connectors move a prompt's tokens to
    the front, so its tokens' positions in the cache are their positions here."""
    text = (prompt or "").strip()
    out = tokenizer(text, add_special_tokens=True, truncation=True, max_length=MAX_TEXT_TOKENS,
                    return_offsets_mapping=True)
    offsets = [tuple(o) for o in out["offset_mapping"]]
    return text, offsets, 0, len(offsets)


def split_embeds(embeds: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """The cached concatenation [..., 6144] -> (video [..., 4096], audio [..., 2048])."""
    return embeds.split([VIDEO_TEXT_DIM, AUDIO_TEXT_DIM], dim=-1)


def gemma_gb(quant: str) -> float:
    """About how much Gemma 3 12B's weights take (estimates)."""
    return {"none": 24.0, "bf16": 24.0, "fp8_scaled": 13.2, "int8": 12.5, "int8_convrot": 12.5,
            "fp4_mixed": 9.4, "nvfp4": 7.5}.get(quant, 24.0)

