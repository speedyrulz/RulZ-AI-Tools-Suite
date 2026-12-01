"""Locate and load Wan 2.2 TI2V-5B components (Wan-AI/Wan2.2-TI2V-5B-Diffusers or Comfy-Org single files) and encode.

HF / diffusers folder layout (Wan-AI/Wan2.2-TI2V-5B-Diffusers):
    transformer/   config.json (WanTransformer3DModel) + sharded diffusion_pytorch_model*.safetensors (diffusers names)
    text_encoder/  UMT5-XXL (UMT5EncoderModel), sharded model*.safetensors
    tokenizer/     T5TokenizerFast (google/umt5-xxl, 256,384 tokens)
    vae/           AutoencoderKLWan (Wan 2.2, 48 channels, 16x spatial, 4x temporal; identical to PAN 2's VAE)

Comfy-Org single files (Comfy-Org/Wan_2.2_ComfyUI_Repackaged split_files/, model_source "files"):
    diffusion_models/wan2.2_ti2v_5B_fp16.safetensors       ComfyUI original Wan key names
    text_encoders/umt5_xxl_{fp16,fp8_e4m3fn_scaled,int8_convrot}.safetensors  transformers UMT5EncoderModel key layout
    vae/wan2.2_vae.safetensors                             original Wan 2.2 VAE key layout (converted on load)

Prompt encoding follows diffusers' WanPipeline._get_t5_prompt_embeds: prompt_clean (ftfy + html.unescape + whitespace
collapse), tokenize to max_length 512 with padding/truncation/attention mask, run UMT5EncoderModel in bf16 (UMT5LayerNorm
accumulates variance in fp32 internally), keep each prompt's real tokens ([S_real, 4096] bf16 CPU), and zero-pad to 512
(or the longest row if longer) in pad_embeds.
"""
from __future__ import annotations

import html
import json
import logging
import re
from pathlib import Path

import torch
from safetensors import safe_open
from torch import nn

from .. import quant as Q
from ..config import TrainConfig
from ..downloads import component_ready
from ..moss import loading as moss_loading
from ..moss import single_file as sf
from ..pan2 import loading as pan2_loading
from ..pan2 import single_file as pan2_sf
from . import model as M
from . import single_file as wsf

WanTransformer = getattr(M, "Wan22Transformer", getattr(M, "WanTransformer", None))

log = logging.getLogger("rulztrainer")

REPO = "Wan-AI/Wan2.2-TI2V-5B-Diffusers"
TOKENIZER_FALLBACK_REPO = "google/umt5-xxl"
TRANSFORMER_CLASSES = ("WanTransformer3DModel",)
# Quantize the 30 transformer blocks' projections; keep patch/text/time embedders, time_projection and head in bf16.
QUANT_FILTER = lambda name: name.startswith("blocks.")  # noqa: E731
# Estimates (not yet measured on hardware): Wan 2.2 TI2V-5B DiT is ~10 GB in bf16, ~5 GB in int8_convrot, ~3 GB in nvfp4.
AUTO_BF16_FROM_GB, AUTO_INT8_FROM_GB = 20, 10
# Estimate: UMT5-XXL encoder is ~11.4 GB in bf16 (~2.1 GB embedding + ~9.3 GB 24 blocks), ~5.7 GB in int8_convrot,
# ~6.7 GB in fp8_scaled (config.WAN22_5B_MEMORY_GB).
AUTO_TEXT_FULL_FROM_GB = 20
MAX_TEXT_TOKENS = 512
UMT5_MIN_VOCAB = 250_000  # UMT5-XXL has 256,384 tokens (T5 has 32k; Qwen3 has 152k / 248k)

DIT_PREFIXES = ("model.diffusion_model.", "diffusion_model.")
TE_PREFIXES = ("umt5xxl.transformer.", "text_encoders.umt5xxl.transformer.", "text_encoder.")
HF_PATTERNS = ["*.json", "transformer/*", "text_encoder/*", "tokenizer/*", "vae/*", "LICENSE*"]
SAMPLE_PATTERNS = ["*.json", "transformer/*"]

# Verified against ComfyUI comfy/text_encoders/umt5_config_xxl.json and google/umt5-xxl (UMT5EncoderModel).
UMT5_XXL_CONFIG: dict = dict(
    vocab_size=256384,
    d_model=4096,
    d_kv=64,
    d_ff=10240,
    num_layers=24,
    num_decoder_layers=24,
    num_heads=64,
    relative_attention_num_buckets=32,
    relative_attention_max_distance=128,
    dropout_rate=0.0,
    layer_norm_epsilon=1e-6,
    initializer_factor=1.0,
    feed_forward_proj="gated-gelu",
    dense_act_fn="gelu_new",
    is_gated_act=True,
    is_encoder_decoder=True,
    tie_word_embeddings=True,
    pad_token_id=0,
    eos_token_id=1,
    decoder_start_token_id=0,
)

# Re-export Wan 2.2 VAE helpers from pan2 (identical 48-channel 16x/4x Wan 2.2 VAE and normalization stats).
load_vae = pan2_loading.load_vae
encode_images = pan2_loading.encode_images
encode_video = pan2_loading.encode_video
decode_latents = pan2_loading.decode_latents
decode_video = pan2_loading.decode_video
decode_latents_grad = pan2_loading.decode_latents_grad
grad_vae = pan2_loading.grad_vae


# ---------------------------------------------------------------- quantization selection


def resolve_quant(quant: str, devices) -> str:
    """`auto`: bf16 from 20 GB+, int8_convrot from 10 GB, else nvfp4 (estimates), counting all split GPUs."""
    if quant != "auto" or not torch.cuda.is_available():
        return "none" if quant == "auto" else quant
    from ..flux3.loading import _gpu_gb

    devices = [devices] if isinstance(devices, (str, torch.device)) else list(devices)
    gpus = [d for d in devices if torch.device(d).type == "cuda"]
    if gpus:
        total, where = sum(_gpu_gb(d) for d in gpus), "+".join(str(d) for d in gpus)
    else:
        total = min(_gpu_gb(f"cuda:{i}") for i in range(torch.cuda.device_count()))
        where = "the smallest GPU"
    fmt = "none" if total >= AUTO_BF16_FROM_GB else "int8_convrot" if total >= AUTO_INT8_FROM_GB else "nvfp4"
    if fmt != "none":
        log.info("Wan 2.2 transformer: auto quantization -> %s for %.0f GB (%s)", fmt, total, where)
    return fmt


def resolve_text_quant(quant: str) -> str:
    """`auto`: bf16 on a GPU with 20 GB+ (estimate), else int8_convrot."""
    if quant != "auto":
        return quant
    if not torch.cuda.is_available():
        return "none"
    from ..flux3.loading import _gpu_gb

    largest = max(_gpu_gb(f"cuda:{i}") for i in range(torch.cuda.device_count()))
    return "none" if largest >= AUTO_TEXT_FULL_FROM_GB else "int8_convrot"


# ---------------------------------------------------------------- safetensors helper (scaled fp8 + comfy_quant)


def _read_scaled_state(path: str | Path, dtype=torch.bfloat16) -> dict:
    """Read a ComfyUI single file via moss.single_file.read_state (bf16/fp16/fp32, weight_scale fp8, int8_convrot,
    nvfp4), and also dequantize legacy ComfyUI `scaled_fp8` files whose per-layer scales are named `*.scale_weight`."""
    state = sf.read_state(path, dtype)
    scale_keys = [k for k in state if k.endswith(".scale_weight")]
    if scale_keys:
        with safe_open(str(path), "pt") as f:
            for sk in scale_keys:
                state.pop(sk, None)
                wkey = sk[: -len(".scale_weight")] + ".weight"
                if wkey in state and isinstance(state[wkey], torch.Tensor):
                    scale = f.get_tensor(sk).to(torch.float32)
                    state[wkey] = (state[wkey].to(torch.float32) * scale).to(dtype)
    for k in list(state):
        if k == "scaled_fp8" or k.endswith((".scale_input", ".input_scale", ".comfy_attention.config")):
            state.pop(k, None)
    return state


def _read_dit_state(path: str | Path, dtype=torch.bfloat16) -> dict:
    """_read_scaled_state, with the transformer's fp32 islands (wan22.single_file.is_fp32_key) read back from the
    file unrounded, in fp32, where it stores them as plain fp32 / fp16 / bf16 (as pan2.single_file.read_state does)."""
    state = _read_scaled_state(path, dtype)
    with safe_open(str(path), "pt") as f:
        for k in list(state):
            name = wsf._convert(k.split("diffusion_model.", 1)[-1])
            if (isinstance(state[k], torch.Tensor) and wsf.is_fp32_key(name)
                    and f.get_slice(k).get_dtype() in ("F32", "F16", "BF16")):
                state[k] = f.get_tensor(k).to(torch.float32)
    return state


# ---------------------------------------------------------------- locating


def resolve_model_dir(model_path: str, models_dir: str = "models", patterns: list[str] | None = None) -> Path:
    """Return a local folder for a HF repo id or local path, downloading the needed Wan 2.2 components if absent."""
    p = Path(model_path).expanduser()
    if p.is_dir():
        return p.resolve()
    local = Path(models_dir) / model_path.replace("/", "__")
    if component_ready(local / "transformer") and (
        patterns is not None or (component_ready(local / "text_encoder") and component_ready(local / "vae"))
    ):
        return local.resolve()
    from huggingface_hub import snapshot_download

    log.info("Downloading %s to %s (%s)...", model_path, local,
             "transformer" if patterns else "transformer, text encoder and VAE")
    snapshot_download(model_path, local_dir=str(local), allow_patterns=patterns or HF_PATTERNS)
    return local.resolve()


def resolve_for_config(cfg: TrainConfig) -> Path | None:
    """The diffusers folder, when any component comes from it (None when all three single files are set)."""
    if cfg.model_source == "files" and all(getattr(cfg, f) for f in ("transformer_file", "text_encoder_file", "vae_file")):
        return None
    return resolve_model_dir(cfg.model_path or REPO, cfg.models_dir)


def _need_dir(model_dir: Path | None, what: str) -> Path:
    if model_dir is None:
        raise FileNotFoundError(f"Wan 2.2: no {what} file is set and no model folder was resolved")
    return Path(model_dir)


# ---------------------------------------------------------------- transformer


def _default_transformer_config() -> dict:
    p = Path(__file__).with_name("transformer_config.json")
    return json.loads(p.read_text(encoding="utf-8")) if p.is_file() else {}


def _is_diffusers_dit(state: dict) -> bool:
    return "condition_embedder.time_embedder.linear_1.weight" in state or "blocks.0.attn1.to_q.weight" in state


def _check_wan_family(state: dict, source: str) -> None:
    problem = wsf.wan_family_problem(state)
    if problem is not None:
        raise ValueError(f"{source}: {problem}")


def build_transformer(state: dict, device, quant: str = "auto", dtype=torch.bfloat16, quant_devices=None,
                      config: dict | None = None, name: str = ""):
    """Build a frozen Wan22Transformer from a ComfyUI- or diffusers-named state dict (consumed)."""
    if WanTransformer is None:
        raise ImportError("rulztrainer.wan22.model does not define Wan22Transformer / WanTransformer")
    source = name or "state"
    _check_wan_family(state, source)
    if _is_diffusers_dit(state):
        state = wsf.diffusers_to_comfy(state)
    defaults, config = _default_transformer_config(), config or {}
    cfg_dict = {**defaults, **config, **wsf.config_from_state(state)}
    # the head split is not in the weights (config_from_state guesses 128-wide heads): a config.json's wins (the
    # other half from the width when it gives one only), else the 5B's own (transformer_config.json) where it makes
    # the width, else the guess
    dim = wsf._shape(state["patch_embedding.weight"])[0]
    if config.get("attention_head_dim") or config.get("num_attention_heads"):
        head_dim = int(config.get("attention_head_dim") or dim // int(config["num_attention_heads"]))
        heads = int(config.get("num_attention_heads") or dim // head_dim)
    elif defaults.get("num_attention_heads", 0) * defaults.get("attention_head_dim", 0) == dim:
        heads, head_dim = int(defaults["num_attention_heads"]), int(defaults["attention_head_dim"])
    else:
        heads, head_dim = cfg_dict["num_attention_heads"], cfg_dict["attention_head_dim"]
    if heads * head_dim != dim:
        raise ValueError(f"{source}: {heads} heads of {head_dim} (config.json) do not make the weights' width {dim}")
    cfg_dict.update(num_attention_heads=heads, attention_head_dim=head_dim)
    with torch.device("meta"):
        model = WanTransformer.from_config(cfg_dict)
    if quant == "auto" and not any(isinstance(v, Q.QuantWeight) for v in state.values()):
        quant = resolve_quant("auto", quant_devices or device)
    # the fp32 islands (time embedding and projection, modulation tables, norm3) stay fp32, as diffusers keeps them
    # and the port computes them; install_state would rebuild their Linears in `dtype`. A file holding one quantized
    # keeps it so, run in the compute dtype (as PAN 2). QUANT_FILTER never quantizes them (blocks.* Linears only: the
    # modulation tables and norm3 are no Linears)
    islands = {k: state.pop(k).to(torch.float32) for k in list(state)
               if wsf.is_fp32_key(k) and isinstance(state[k], torch.Tensor) and state[k].is_floating_point()}
    sf.install_state(model, state, quant, dtype, quant_filter=QUANT_FILTER, ignore_missing=tuple(islands),
                     **sf.quant_target(device, quant_devices))
    _, unexpected = model.load_state_dict(islands, strict=False, assign=True)
    if unexpected:
        raise ValueError(f"{source}: unexpected {unexpected[:5]}")
    model = model.to(device).eval().requires_grad_(False)
    log.info("Loaded Wan 2.2 transformer from %s: %d blocks, dim %d, quant=%s", source,
             len(model.blocks), model.hidden_size, quant)
    return model


def load_transformer_file(path: str | Path, device, quant: str = "auto", dtype=torch.bfloat16, quant_devices=None):
    """Comfy-Org's wan2.2_ti2v_5B_fp16.safetensors (or fp8_scaled / int8_convrot / nvfp4 / diffusers-named file)."""
    name = Path(path).name
    state = sf.strip_prefix(_read_dit_state(path, dtype), DIT_PREFIXES)
    return build_transformer(state, device, quant, dtype, quant_devices, name=name)


def load_transformer_dir(tdir: Path, device, quant: str = "auto", dtype=torch.bfloat16, quant_devices=None):
    """Diffusers transformer/ directory (sharded diffusion_pytorch_model*.safetensors, diffusers key names)."""
    tdir = Path(tdir)
    config = json.loads((tdir / "config.json").read_text(encoding="utf-8"))
    if config.get("_class_name") not in (*TRANSFORMER_CLASSES, None):
        raise ValueError(f"Not a Wan transformer: {config.get('_class_name')!r}")
    state = moss_loading._read_sharded(tdir, "diffusion_pytorch_model")
    state = {k: (v.to(torch.float32 if wsf.is_fp32_key(wsf._convert(k)) else dtype) if v.is_floating_point() else v)
             for k, v in state.items()}  # (the fp32 islands unrounded)
    return build_transformer(state, device, quant, dtype, quant_devices, config=config, name=str(tdir))


def load_transformer(model_dir: Path, device, quant: str = "auto", dtype=torch.bfloat16, quant_devices=None):
    return load_transformer_dir(Path(model_dir) / "transformer", device, quant, dtype, quant_devices)


def get_transformer(cfg: TrainConfig, model_dir: Path | None, device: str | None = None):
    use_file = moss_loading._use_file(cfg, "transformer_file")
    if use_file:
        moss_loading._check_files(cfg, "transformer_file")
    else:
        model_dir = _need_dir(model_dir, "diffusion model")
    if cfg.multi_gpu == "model_split" and device is None:
        from ..multigpu import parse_devices

        gpus = parse_devices(cfg.devices, cfg.device)
        if use_file:
            return load_transformer_file(cfg.transformer_file, "cpu", cfg.transformer_quant, quant_devices=gpus)
        return load_transformer(model_dir, "cpu", cfg.transformer_quant, quant_devices=gpus)
    with sf.quantize_staged_on(sf.staging_gpu(cfg, device)):
        if use_file:
            return load_transformer_file(cfg.transformer_file, device or cfg.device, cfg.transformer_quant)
        return load_transformer(model_dir, device or cfg.device, cfg.transformer_quant)


def load_any_transformer(path: str, device, quant: str = "auto", models_dir: str = "models"):
    """Load a Wan 2.2 TI2V-5B transformer from a single .safetensors file, a transformer/ or diffusers dir, or HF repo."""
    p = Path(path).expanduser()
    if p.is_file():
        return load_transformer_file(p, device, quant)
    if p.is_dir() and (p / "config.json").is_file() and not (p / "transformer").is_dir():
        return load_transformer_dir(p, device, quant)
    if p.is_dir():
        return load_transformer(p, device, quant)
    return load_transformer(resolve_model_dir(path, models_dir, SAMPLE_PATTERNS), device, quant)


# ---------------------------------------------------------------- VAE (Wan 2.2; thin wrapper over pan2)

_VAE_RESNET = {"residual.0": "norm1", "residual.2": "conv1", "residual.3": "norm2", "residual.6": "conv2",
               "shortcut": "conv_shortcut"}


def wan22_vae_original_to_diffusers(state: dict) -> dict:
    """Convert Comfy-Org's original Wan 2.2 VAE (`wan2.2_vae.safetensors`) key layout to diffusers AutoencoderKLWan
    (inverse of ComfyUI comfy/ldm/wan/vae2_2.py:convert_wan_diffusers_vae)."""
    out = {}
    for k, v in state.items():
        p = k.split(".")
        if p[0] == "conv1":
            nk = ".".join(["quant_conv", *p[1:]])
        elif p[0] == "conv2":
            nk = ".".join(["post_quant_conv", *p[1:]])
        elif len(p) >= 2 and p[1] == "conv1":
            nk = ".".join([p[0], "conv_in", *p[2:]])
        elif len(p) >= 3 and p[1] == "head" and p[2] == "0":
            nk = ".".join([p[0], "norm_out", *p[3:]])
        elif len(p) >= 3 and p[1] == "head" and p[2] == "2":
            nk = ".".join([p[0], "conv_out", *p[3:]])
        elif len(p) >= 4 and p[1] == "middle":
            if p[2] == "1":
                nk = ".".join([p[0], "mid_block", "attentions", "0", *p[3:]])
            else:
                ridx = str(int(p[2]) // 2)
                if p[3] == "shortcut":
                    nk = ".".join([p[0], "mid_block", "resnets", ridx, "conv_shortcut", *p[4:]])
                else:
                    nk = ".".join([p[0], "mid_block", "resnets", ridx, _VAE_RESNET[f"{p[3]}.{p[4]}"], *p[5:]])
        elif len(p) >= 6 and p[1] in ("downsamples", "upsamples") and p[3] == p[1]:
            block_group, sampler_name = ("down_blocks", "downsampler") if p[1] == "downsamples" else ("up_blocks", "upsampler")
            if p[5] in ("resample", "time_conv"):
                nk = ".".join([p[0], block_group, p[2], sampler_name, *p[5:]])
            elif p[5] == "shortcut":
                nk = ".".join([p[0], block_group, p[2], "resnets", p[4], "conv_shortcut", *p[6:]])
            else:
                nk = ".".join([p[0], block_group, p[2], "resnets", p[4], _VAE_RESNET[f"{p[5]}.{p[6]}"], *p[7:]])
        else:
            nk = k
        out[nk] = v
    return out


def load_vae_file(path: str | Path, device):
    """Thin wrapper over pan2.single_file.load_vae_file / vae_from_state: pan2's loader only reads diffusers-layout
    Wan 2.2 VAE files (encoder.conv_in.weight), while Comfy-Org's split_files/vae/wan2.2_vae.safetensors uses the
    original Wan 2.2 key layout (encoder.conv1.weight, encoder.downsamples.N.downsamples.M.*)."""
    with safe_open(str(path), "pt") as f:
        raw_keys = set(f.keys())
        raw_meta = (f.metadata() or {}).get("config")
        stripped_keys = {k.split("first_stage_model.", 1)[-1].split("vae.", 1)[-1] for k in raw_keys}
        if "encoder.conv_in.weight" in stripped_keys:
            return pan2_sf.load_vae_file(path, device)
        state = {k: f.get_tensor(k) for k in f.keys()}
    state = sf.strip_prefix(state, ("vae.", "first_stage_model."))
    dec_in = state.get("decoder.conv1.weight")
    if "encoder.conv1.weight" not in state or dec_in is None or dec_in.shape[1] != 48 \
            or "encoder.downsamples.0.downsamples.0.residual.0.gamma" not in state:
        raise ValueError(f"{Path(path).name} is not a Wan 2.2 VAE (expected 48 latent channels and Wan 2.2 layout)")
    state = wan22_vae_original_to_diffusers(state)
    config = json.loads(raw_meta) if raw_meta else json.loads(
        (Path(pan2_sf.__file__).resolve().parent / "wan22_vae_config.json").read_text(encoding="utf-8")
    )
    return pan2_sf.vae_from_state(state, config, device, Path(path).name)


def get_vae(cfg: TrainConfig, model_dir: Path | None):
    if moss_loading._use_file(cfg, "vae_file"):
        moss_loading._check_files(cfg, "vae_file")
        return load_vae_file(cfg.vae_file, cfg.device)
    return pan2_loading.load_vae(_need_dir(model_dir, "VAE"), cfg.device)


# ---------------------------------------------------------------- text encoder (UMT5-XXL) & tokenizer


def place_text_encoder(model: nn.Module, device: str):
    """Place UMT5EncoderModel on one GPU if it fits, else dispatch across devices keeping UMT5Block intact."""
    if device != "auto":
        return model.to(device)
    size = sum(p.numel() * p.element_size() for p in model.parameters()) + sum(
        b.numel() * b.element_size() for b in model.buffers())
    if torch.cuda.is_available():
        best = None
        for i in range(torch.cuda.device_count()):
            free, _ = torch.cuda.mem_get_info(i)
            if free > size * 1.1 + 1.5 * 2**30 and (best is None or free > best[0]):
                best = (free, i)
        if best is not None:
            log.info("Text encoder (%.1f GB) placed on cuda:%d", size / 2**30, best[1])
            return model.to(f"cuda:{best[1]}")
    from accelerate import dispatch_model, infer_auto_device_map

    dmap = infer_auto_device_map(model, dtype=torch.bfloat16, no_split_module_classes=["UMT5Block"])
    log.info("Text encoder device map: %s", sorted({str(v) for v in dmap.values()}))
    return dispatch_model(model, device_map=dmap)


def normalize_umt5_state(state: dict) -> dict:
    """Normalize a ComfyUI or HF UMT5-XXL state dict to transformers' UMT5EncoderModel key layout.

    Verified against ComfyUI comfy/text_encoders/t5.py + wan.py and ai-toolkit toolkit/models/v2/text_encoders/umt5.py:
    ComfyUI's umt5_xxl_*.safetensors already uses transformers' key names (`shared.weight`,
    `encoder.block.{i}.layer.0.SelfAttention.{q,k,v,o,relative_attention_bias}.weight`,
    `encoder.block.{i}.layer.1.DenseReluDense.{wi_0,wi_1,wo}.weight`, `encoder.final_layer_norm.weight`),
    with an optional `spiece_model` blob and without the tied `encoder.embed_tokens.weight` alias."""
    state = sf.strip_prefix(state, TE_PREFIXES)
    out = {}
    for k, v in state.items():
        if k in ("spiece_model", "scaled_fp8") or k.startswith(("decoder.", "lm_head.")) \
                or k.endswith((".scale_input", ".input_scale", ".comfy_attention.config")):
            continue
        out[k] = v
    if "shared.weight" in out and "encoder.embed_tokens.weight" not in out:
        out["encoder.embed_tokens.weight"] = out["shared.weight"]
    elif "encoder.embed_tokens.weight" in out and "shared.weight" not in out:
        out["shared.weight"] = out["encoder.embed_tokens.weight"]
    if "encoder.block.0.layer.0.SelfAttention.q.weight" not in out:
        raise ValueError("Not a UMT5 text encoder (missing encoder.block.0.layer.0.SelfAttention.q.weight)")
    return out


def build_text_encoder(state: dict, quant: str = "none", work_device=None, config: dict | None = None):
    """Build a frozen UMT5EncoderModel in bf16 from a normalized or ComfyUI state dict (consumed)."""
    from transformers import UMT5Config, UMT5EncoderModel

    cfg_dict = dict(UMT5_XXL_CONFIG if config is None else config)
    if cfg_dict.get("dense_act_fn") == "gelu_pytorch_tanh":
        cfg_dict["dense_act_fn"] = "gelu_new"
        cfg_dict.setdefault("feed_forward_proj", "gated-gelu")
    cfg = UMT5Config(**cfg_dict)
    state = normalize_umt5_state(state)
    with torch.device("meta"):
        model = UMT5EncoderModel(cfg)
    sf.install_state(model, state, quant, torch.bfloat16, work_device=work_device)
    # Keep shared and encoder.embed_tokens tied so the 2.1 GB embedding table is not duplicated in memory.
    model.encoder.embed_tokens.weight = model.shared.weight
    for name, p in model.named_parameters():
        if p.device.type == "meta":
            raise ValueError(f"UMT5 text encoder parameter {name} was not loaded")
    return sf.weight_only(model).eval().requires_grad_(False)


def load_text_encoder_file(path: str | Path, device: str = "auto", quant: str = "auto"):
    """Load Comfy-Org's umt5_xxl_{fp16,fp8_e4m3fn_scaled,int8_convrot}.safetensors in bf16 (weight-only if quantized)."""
    state = _read_scaled_state(path, torch.bfloat16)
    fmt = quant
    if fmt == "auto" and not any(isinstance(v, Q.QuantWeight) for v in state.values()):
        fmt = resolve_text_quant("auto")
    model = build_text_encoder(state, fmt, sf.quant_target(device).get("work_device"))
    del state
    n_q = sum(1 for m in model.modules() if isinstance(m, Q.QuantLinear))
    log.info("Loaded UMT5-XXL text encoder from %s (%d blocks%s)", Path(path).name, model.config.num_layers,
             f", {n_q} quantized Linear layers" if n_q else "")
    return place_text_encoder(model, device)


def load_text_encoder(model_dir: Path, device: str = "auto", quant: str = "auto"):
    """Load UMT5EncoderModel + tokenizer from a diffusers folder (text_encoder/ and tokenizer/)."""
    from transformers import AutoTokenizer

    model_dir = Path(model_dir)
    tokenizer = AutoTokenizer.from_pretrained(str(model_dir / "tokenizer"), local_files_only=True)
    te_dir = model_dir / "text_encoder"
    config = json.loads((te_dir / "config.json").read_text(encoding="utf-8"))
    fmt = resolve_text_quant(quant)
    state = moss_loading._read_sharded(te_dir, "model")
    model = build_text_encoder(state, fmt, sf.quant_target(device).get("work_device"), config=config)
    del state
    if fmt != "none":
        n_q = sum(1 for m in model.modules() if isinstance(m, Q.QuantLinear))
        log.info("UMT5-XXL text encoder: %d Linear layers quantized to %s", n_q, fmt)
    return place_text_encoder(model, device), tokenizer


def check_tokenizer(tokenizer) -> None:
    if len(tokenizer) < UMT5_MIN_VOCAB:
        raise ValueError(f"The tokenizer has {len(tokenizer)} tokens: it is not UMT5-XXL's tokenizer (256,384). "
                         "Point tokenizer_path at Wan 2.2's tokenizer/ folder or a local google/umt5-xxl folder")


def _has_tokenizer_files(path: Path) -> bool:
    return (path / "tokenizer_config.json").is_file() or (path / "spiece.model").is_file()


def resolve_tokenizer(tokenizer_path: str, models_dir: str = "models") -> Path:
    """The UMT5-XXL tokenizer folder: explicit tokenizer_path, a Wan 2.2 / 2.1 or umt5-xxl folder under models_dir, the
    local Hugging Face hub cache (Wan-AI/Wan2.2-TI2V-5B-Diffusers/tokenizer then google/umt5-xxl), else Wan-AI's
    tokenizer/ folder downloaded once to models_dir/tokenizer__Wan2.2-TI2V-5B."""
    if tokenizer_path:
        p = Path(tokenizer_path).expanduser()
        for cand in (p, p / "tokenizer"):
            if _has_tokenizer_files(cand):
                return cand
        raise FileNotFoundError(f"No UMT5 tokenizer files (tokenizer_config.json / spiece.model) under {p}")
    for pattern in (
        "Wan-AI__Wan2.2*/tokenizer/tokenizer_config.json",
        "Wan-AI__Wan2.1*/tokenizer/tokenizer_config.json",
        "tokenizer__Wan2.2*/tokenizer/tokenizer_config.json",
        "tokenizer__umt5-xxl/tokenizer_config.json",
        "google__umt5-xxl/tokenizer_config.json",
    ):
        for cand in sorted(Path(models_dir).glob(pattern)):
            return cand.parent
    try:
        from huggingface_hub import snapshot_download

        for repo_id, sub, patterns in (
            (REPO, "tokenizer", ["tokenizer/*"]),
            (TOKENIZER_FALLBACK_REPO, "", ["tokenizer_config.json", "spiece.model", "tokenizer.json",
                                           "special_tokens_map.json"]),
        ):
            try:
                snap = Path(snapshot_download(repo_id, allow_patterns=patterns, local_files_only=True))
                cand = snap / sub if sub else snap
                if _has_tokenizer_files(cand):
                    return cand
            except Exception:  # noqa: BLE001
                continue
    except ImportError:
        pass
    # none here yet: download the tokenizer alone (a few MB) once, as the other families' single-file modes do
    local = Path(models_dir) / "tokenizer__Wan2.2-TI2V-5B"
    try:
        from huggingface_hub import snapshot_download

        log.info("Downloading the UMT5-XXL tokenizer of %s to %s", REPO, local)
        snapshot_download(REPO, local_dir=str(local), allow_patterns=["tokenizer/*"])
    except Exception as e:  # noqa: BLE001
        raise FileNotFoundError(
            f"No UMT5-XXL tokenizer here and it could not be downloaded ({e}). Set tokenizer_path to a local "
            f"{REPO}/tokenizer or {TOKENIZER_FALLBACK_REPO} folder") from e
    if _has_tokenizer_files(local / "tokenizer"):
        return local / "tokenizer"
    raise FileNotFoundError(f"The UMT5-XXL tokenizer download to {local} has no tokenizer files")


def get_tokenizer(cfg: TrainConfig, model_dir: Path | None):
    from transformers import AutoTokenizer

    if moss_loading._use_file(cfg, "text_encoder_file") or model_dir is None \
            or not (Path(model_dir) / "tokenizer").is_dir():
        tok_dir = resolve_tokenizer(cfg.tokenizer_path, cfg.models_dir)
    else:
        tok_dir = Path(model_dir) / "tokenizer"
    tokenizer = AutoTokenizer.from_pretrained(str(tok_dir), local_files_only=True)
    check_tokenizer(tokenizer)
    return tokenizer


def get_text_encoder(cfg: TrainConfig, model_dir: Path | None):
    if moss_loading._use_file(cfg, "text_encoder_file"):
        moss_loading._check_files(cfg, "text_encoder_file")
        tokenizer = get_tokenizer(cfg, model_dir)
        return load_text_encoder_file(cfg.text_encoder_file, cfg.text_encoder_device, cfg.text_encoder_quant), tokenizer
    return load_text_encoder(_need_dir(model_dir, "text encoder"), cfg.text_encoder_device, cfg.text_encoder_quant)


# ---------------------------------------------------------------- prompt encoding


def basic_clean(text: str) -> str:
    try:
        import ftfy

        text = ftfy.fix_text(text)
    except ImportError:
        pass
    text = html.unescape(html.unescape(text))
    return text.strip()


def whitespace_clean(text: str) -> str:
    return re.sub(r"\s+", " ", text).strip()


def prompt_clean(text: str) -> str:
    """Exact prompt cleaning from diffusers.pipelines.wan.pipeline_wan.prompt_clean."""
    return whitespace_clean(basic_clean(text))


def _te_input_device(text_encoder: nn.Module) -> torch.device:
    emb = text_encoder.get_input_embeddings() if hasattr(text_encoder, "get_input_embeddings") else None
    if emb is not None and hasattr(emb, "weight") and emb.weight.device.type != "meta":
        return emb.weight.device
    return next(text_encoder.parameters()).device


@torch.no_grad()
def encode_prompts(text_encoder, tokenizer, prompts: list[str], max_length: int = MAX_TEXT_TOKENS) -> list[torch.Tensor]:
    """Encode prompts with UMT5-XXL, matching diffusers' WanPipeline._get_t5_prompt_embeds.

    Returns a list of [S_real, hidden] bf16 CPU tensors (each prompt's non-pad tokens only)."""
    length = max(1, min(int(max_length), MAX_TEXT_TOKENS))
    cleaned = [prompt_clean(p or "") for p in prompts]
    text_inputs = tokenizer(
        cleaned,
        padding="max_length",
        max_length=length,
        truncation=True,
        add_special_tokens=True,
        return_attention_mask=True,
        return_tensors="pt",
    )
    ids, mask = text_inputs.input_ids, text_inputs.attention_mask
    seq_lens = mask.gt(0).sum(dim=1).long()
    device = _te_input_device(text_encoder)
    hidden = text_encoder(input_ids=ids.to(device), attention_mask=mask.to(device)).last_hidden_state
    hidden = hidden.to(dtype=torch.bfloat16, device="cpu")
    return [hidden[i, : int(v)].clone() for i, v in enumerate(seq_lens)]


def encode_prompt(text_encoder, tokenizer, prompt: str, max_length: int = MAX_TEXT_TOKENS) -> torch.Tensor:
    return encode_prompts(text_encoder, tokenizer, [prompt], max_length)[0]


def pad_embeds(rows: list[torch.Tensor], min_length: int = MAX_TEXT_TOKENS) -> tuple[torch.Tensor, torch.Tensor]:
    """Zero-pad per-prompt [S_i, D] tensors to max(512, max(S_i)) as WanPipeline._get_t5_prompt_embeds does.
    Returns (embeds [B, L, D], mask [B, L] bool). Wan22Transformer ignores the mask."""
    length = max(int(min_length), max(r.shape[0] for r in rows))
    embeds = rows[0].new_zeros(len(rows), length, rows[0].shape[-1])
    mask = torch.zeros(len(rows), length, dtype=torch.bool)
    for i, r in enumerate(rows):
        embeds[i, : r.shape[0]] = r
        mask[i, : r.shape[0]] = True
    return embeds, mask


def prompt_tokens(tokenizer, prompt: str, max_length: int = MAX_TEXT_TOKENS) -> tuple[str, list, int, int]:
    """encode_prompt's cleaned text with its token offsets, cut where encode_prompt cuts (at most 512)."""
    text = prompt_clean(prompt or "")
    length = max(1, min(int(max_length), MAX_TEXT_TOKENS))
    out = tokenizer(text, add_special_tokens=True, truncation=True, max_length=length, return_offsets_mapping=True)
    offsets = [tuple(o) for o in out["offset_mapping"]]
    return text, offsets, 0, len(offsets)
