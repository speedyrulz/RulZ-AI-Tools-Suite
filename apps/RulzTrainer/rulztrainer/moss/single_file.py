"""Load MOSS-Image components from single ComfyUI-style safetensors files, with optional quantization.

Weight formats accepted: bf16 / fp16 / fp32, fp8 (upcast), ComfyUI int8_tensorwise (with or without
ConvRot), ComfyUI nvfp4, and ComfyUI's asym_w4a8_int8 / w6a8_int8 (decoded to int8 ConvRot on read). A requested quant format ("auto" keeps what the file has, "none" dequantizes,
or int8 / int8_convrot / nvfp4) is applied when the model is built.
"""
from __future__ import annotations

import contextlib
import functools
import json
import logging
import os
import threading
from pathlib import Path

import torch
from safetensors import safe_open
from torch import nn

from .. import quant as Q
from .model import MOSSImageTransformer

log = logging.getLogger("rulztrainer")
HERE = Path(__file__).resolve().parent
FLOAT8 = {getattr(torch, n) for n in ("float8_e4m3fn", "float8_e5m2") if hasattr(torch, n)}


class LazyWeight:
    """A float weight still in its file: `read()` makes the plain CPU tensor of `shape` and `dtype` it stands for.
    install_state resolves each one as it installs its Linear, so an fp8 / fp16 / fp32 checkpoint never stands in RAM
    whole in `dtype` beside the quantized layers. Only for loaders that ask for it (read_state's `lazy`)."""

    def __init__(self, shape, dtype, read):
        self.shape, self.dtype, self._read = torch.Size(shape), dtype, read

    @property
    def ndim(self) -> int:
        return len(self.shape)

    def is_floating_point(self) -> bool:
        return self.dtype.is_floating_point

    def resolve(self) -> torch.Tensor:
        return self._read()


def _plain_tensor(t: torch.Tensor, scale: torch.Tensor | None, dtype) -> torch.Tensor:
    if scale is not None:  # scaled fp8: per-tensor or per-row scale
        if scale.ndim == 1 and scale.numel() == t.shape[0]:  # a bare [out] would broadcast over the columns
            scale = scale.reshape(-1, *([1] * (t.ndim - 1)))
        t = t.to(torch.float32) * scale.to(torch.float32)
    if t.dtype in FLOAT8:
        t = t.to(torch.float32)
    return t.to(dtype) if t.is_floating_point() else t


def read_state(path: str | Path, dtype=torch.bfloat16, lazy=None) -> dict[str, torch.Tensor | Q.QuantWeight]:
    """Read a safetensors file. Quantized ComfyUI layers come back as QuantWeight; floats as `dtype` on CPU.

    ComfyUI's scaled fp8 (a `weight_scale` next to an fp8 `weight`, with or without a `comfy_quant` of format
    float8_*) is dequantized here: weight x scale, as a plain tensor.

    lazy: a test on the key; a 2-D float `weight` it accepts that has to be converted comes back as a LazyWeight, which
    holds the file's memory-mapped tensor (no copy) until install_state resolves it. None: every tensor is read."""
    state: dict = {}
    quant_meta: dict[str, dict] = {}
    with safe_open(str(path), "pt") as f:
        keys = set(f.keys())
        for k in keys:
            if k.endswith(".comfy_quant"):
                quant_meta[k[: -len(".comfy_quant")]] = Q.parse_comfy_quant(f.get_tensor(k))
        for k in sorted(keys):
            if k.endswith((".comfy_quant", ".weight_scale", ".weight_scale_2", *Q.GROUPED_PARTS)):
                continue
            t = f.get_tensor(k)
            base = k[: -len(".weight")] if k.endswith(".weight") else None
            fmt = quant_meta[base].get("format", "") if base is not None and base in quant_meta else None
            if fmt in Q.GROUPED_INT_FORMATS:  # w4a8 / w6a8: decoded to the int8 ConvRot weight they stand for
                state[k] = Q.read_grouped_weight(f.get_tensor, keys, base, t, quant_meta[base], Path(path).name)
                continue
            if fmt is not None and not str(fmt).startswith("float8"):
                s2 = f.get_tensor(f"{base}.weight_scale_2") if f"{base}.weight_scale_2" in keys else None
                state[k] = Q.quant_weight_from_comfy(quant_meta[base], t, f.get_tensor(f"{base}.weight_scale"), s2)
                continue
            scaled = base is not None and f"{base}.weight_scale" in keys
            scale = f.get_tensor(f"{base}.weight_scale") if scaled else None
            if (lazy is not None and base is not None and t.ndim == 2 and t.is_floating_point()
                    and (scaled or t.dtype != dtype) and lazy(k)):
                state[k] = LazyWeight(t.shape, dtype, functools.partial(_plain_tensor, t, scale, dtype))
                continue
            state[k] = _plain_tensor(t, scale, dtype)
    return state


def strip_prefix(state: dict, prefixes: tuple[str, ...]) -> dict:
    for p in prefixes:
        if any(k.startswith(p) for k in state):
            return {k[len(p):] if k.startswith(p) else k: v for k, v in state.items()}
    return state


def _qw_to(w: Q.QuantWeight, device) -> Q.QuantWeight:
    return w.to(device)  # (every tensor, an nvfp4 stabilizer's factors included)


_STAGING = threading.local()  # .gpu: where a model staged in RAM quantizes (quantize_staged_on), per thread


def quant_target(device, quant_devices=None) -> dict:
    """install_state's work_device / keep_on_work_device for a model loaded onto `device`: a CUDA device quantizes
    there and keeps the result; a model staged on the CPU for a split (quant_devices: its GPUs) quantizes on the
    first of them and comes back to the CPU; "auto" (a text encoder placed later) on the current GPU, back to the CPU;
    a model staged on the CPU for block swap (inside quantize_staged_on) on the training GPU, back to the CPU.
    Anything else (no GPU, a CPU model) quantizes on the CPU, as before."""
    if not torch.cuda.is_available():
        return {}
    if device == "auto":
        return {"work_device": torch.device("cuda", torch.cuda.current_device())}
    if device is not None and torch.device(device).type == "cuda":
        return {"work_device": torch.device(device), "keep_on_work_device": True}
    gpus = [d for d in ([quant_devices] if isinstance(quant_devices, (str, torch.device)) else quant_devices or [])
            if torch.device(d).type == "cuda"]
    if gpus:
        return {"work_device": torch.device(gpus[0])}
    staged = getattr(_STAGING, "gpu", None)
    if staged is not None and device is not None and torch.device(device).type == "cpu":
        return {"work_device": torch.device(staged)}
    return {}


@contextlib.contextmanager
def quantize_staged_on(gpu):
    """While the block runs, a model loaded onto the CPU with no GPUs of its own (quant_target) quantizes on `gpu`
    and its weights still come back to the CPU. Block swap loads the transformer into RAM, and quantizing a bf16
    source there runs on the CPU: PAN 2's 29B weights were not in NVFP4 after 4.7 minutes on 24 cores (measured).
    Only where the work runs changes: quant "auto" still picks the format for a model on the CPU (the smallest GPU),
    as before, which passing the GPU as quant_devices would have changed. None changes nothing. Per thread, so a
    model another thread loads meanwhile is not affected."""
    prev = getattr(_STAGING, "gpu", None)
    _STAGING.gpu = gpu
    try:
        yield
    finally:
        _STAGING.gpu = prev


def staging_gpu(cfg, device) -> str | None:
    """The training GPU when a transformer is loaded into RAM for a run on a GPU (block swap passes device "cpu"),
    for quantize_staged_on; None otherwise."""
    if device is None or torch.device(device).type != "cpu" or torch.device(cfg.device).type != "cuda":
        return None
    return cfg.device


def install_state(model: nn.Module, state: dict, quant: str, dtype=torch.bfloat16, min_dim: int = 1024,
                  ignore_missing: tuple[str, ...] = (), quant_filter=None, work_device=None,
                  keep_on_work_device: bool = False) -> None:
    """Load `state` into a meta-device model, replacing Linear layers with QuantLinear where appropriate.

    quant: "auto" keeps file formats (bf16 stays bf16), "none" dequantizes everything,
    int8 / int8_convrot / nvfp4 converts every eligible Linear (passing quant_filter) to that format.

    `state` is consumed: each Linear's weights are popped from it as they are installed, so the caller's dict does not
    keep the unquantized weights alive next to the quantized ones (a shallow copy here kept a bf16 Krea 2 whole beside
    its int8 layers, about 39 GB of RAM). work_device: a CUDA device quantizes (and dequantizes) each layer there, one
    layer at a time, seconds where the CPU's Hadamard matmuls took minutes; the result comes back to the CPU unless
    keep_on_work_device (the model will live on that GPU). None: on the CPU, as before. A LazyWeight is read from its
    file when its layer's turn comes.
    """
    work = torch.device(work_device) if work_device is not None else None
    if work is not None and work.type != "cuda":
        work = None

    def on_work(w):
        if work is None:
            return w
        return _qw_to(w, work) if isinstance(w, Q.QuantWeight) else w.to(work)

    def from_work(w):
        if work is None or keep_on_work_device:
            return w
        return _qw_to(w, "cpu") if isinstance(w, Q.QuantWeight) else w.to("cpu")

    from .. import lora_merge

    merge = lora_merge.install_plan(model)  # the LoRAs merge_loras merges into this model as it loads (else None)
    n_quant = 0
    handled: set[str] = set()
    for name, module in list(model.named_modules()):
        if not isinstance(module, nn.Linear):
            continue
        wkey, bkey = f"{name}.weight", f"{name}.bias"
        if wkey not in state:
            continue
        w = state.pop(wkey)
        if isinstance(w, LazyWeight):
            w = w.resolve()
        b = state.pop(bkey, None)
        handled.add(name)
        converted = False  # a quantized layer merged: install gave it the format below already (quantized once)
        if merge is not None and merge.wants(name):  # merged in fp32 before the layer is quantized below
            src = w
            w, b = merge.install(name, w, b, quant, dtype, not isinstance(w, Q.QuantWeight) and quant not in (
                "auto", "none") and Q.can_quantize(w, quant, min_dim) and (quant_filter is None or quant_filter(name)),
                on_work, from_work)
            converted = isinstance(src, Q.QuantWeight) and w is not src
        target = None
        if converted:
            pass
        elif isinstance(w, Q.QuantWeight):
            target = w.fmt if quant == "auto" else quant
            if target != w.fmt:
                w = on_work(w)
                w = w.dequantize(torch.float32) if target == "none" else Q.requantize(w, target)
                w = from_work(w.to(dtype) if target == "none" else w)
        elif quant not in ("auto", "none") and Q.can_quantize(w, quant, min_dim)                 and (quant_filter is None or quant_filter(name)):
            w = from_work(Q.quantize_weight(on_work(w), quant))
        parent_name, _, child = name.rpartition(".")
        parent = model.get_submodule(parent_name) if parent_name else model
        if isinstance(w, Q.QuantWeight):
            setattr(parent, child, Q.QuantLinear(w, b, dtype))
            n_quant += 1
        else:
            lin = nn.Linear(w.shape[1], w.shape[0], bias=b is not None, device="meta", dtype=dtype)
            lin.weight = nn.Parameter(w.to(dtype), requires_grad=False)
            if b is not None:
                lin.bias = nn.Parameter(b.to(dtype), requires_grad=False)
            setattr(parent, child, lin)
    # anything quantized that is not a Linear weight (e.g. an int8 embedding table) is dequantized to `dtype`
    for k, v in list(state.items()):
        if isinstance(v, Q.QuantWeight):
            state[k] = v.dequantize(dtype)
        elif isinstance(v, LazyWeight):
            state[k] = v.resolve()
    missing, unexpected = model.load_state_dict(state, strict=False, assign=True)
    missing = [k for k in missing if k.rpartition(".")[0] not in handled and not k.endswith(ignore_missing)]
    if missing or unexpected:
        raise ValueError(f"State mismatch. missing={missing[:5]} unexpected={unexpected[:5]}")
    if n_quant:
        log.info("Installed %d quantized Linear layers (%s)", n_quant, quant)


# ---------------------------------------------------------------- transformer

# Quantize only the main block projections (q/k/v/o/ffn), as ComfyUI's repacked files do; keep the
# embedders, time/modulation MLPs and the two text-projection blocks in bf16.
DIT_QUANT_FILTER = lambda name: name.startswith("layers.")  # noqa: E731


def transformer_config_from_state(state: dict) -> dict:
    def shape(k):
        v = state[k]
        return v.orig_shape if isinstance(v, Q.QuantWeight) else tuple(v.shape)

    dim = shape("shared_block_modulation.weight")[0] // 6
    return dict(
        dim=dim, ffn_dim=shape("layers.0.proj.ffn_up_gate.weight")[0] // 2, num_heads=dim // 128,
        num_layers=max(int(k.split(".")[1]) for k in state if k.startswith("layers.")) + 1,
        text_dim=shape("text_embedder.proj.weight")[1], freq_dim=shape("time_embedding.0.weight")[1],
        latent_channels=shape("final_linear_video.weight")[0], rope_base=10000.0,
    )


def unfuse_qkv(state: dict) -> None:
    for k in [k for k in state if k.endswith(".proj.qkv.weight")]:
        v = state.pop(k)
        stem = k[: -len("qkv.weight")]
        parts = v.split_rows(3) if isinstance(v, Q.QuantWeight) else v.chunk(3, 0)
        for n, p in zip("qkv", parts):
            state[stem + f"{n}.weight"] = p


def load_transformer_file(path: str | Path, device, quant: str = "auto", dtype=torch.bfloat16,
                          quant_devices=None) -> MOSSImageTransformer:
    """quant_devices: the GPUs of a model split, when the model is staged on the CPU (they quantize it)."""
    state = read_state(path, dtype)
    state = strip_prefix(state, ("model.diffusion_model.", "diffusion_model."))
    state = {k: v for k, v in state.items() if not k.endswith("comfy_attention.config")}
    if "shared_block_modulation.weight" not in state or "layers.0.proj.ffn_up_gate.weight" not in state:
        raise ValueError(f"{Path(path).name} does not look like a MOSS-Image diffusion model")
    unfuse_qkv(state)
    state.pop("rope.bands", None)
    config = transformer_config_from_state(state)
    with torch.device("meta"):
        model = MOSSImageTransformer.from_config(config)
    install_state(model, state, quant, dtype, ignore_missing=("rope.bands",), quant_filter=DIT_QUANT_FILTER,
                  **quant_target(device, quant_devices))
    del state
    model.rope.bands = model.rope._default_bands(torch.device("cpu"))
    model = model.to(device).eval().requires_grad_(False)
    log.info("Loaded transformer from %s: %d layers, dim %d, quant=%s", Path(path).name, config["num_layers"],
             config["dim"], quant)
    return model


def transformer_from_hf_state(state: dict[str, torch.Tensor], config: dict, device, quant: str = "none",
                              dtype=torch.bfloat16, quant_devices=None) -> MOSSImageTransformer:
    """Build from diffusers-layout weights (already read; `state` is consumed), optionally quantizing on load."""
    with torch.device("meta"):
        model = MOSSImageTransformer.from_config(config)
    state.pop("rope.bands", None)
    install_state(model, state, "none" if quant == "auto" else quant, dtype, ignore_missing=("rope.bands",),
                  quant_filter=DIT_QUANT_FILTER, **quant_target(device, quant_devices))
    model.rope.bands = model.rope._default_bands(torch.device("cpu"))
    return model.to(device).eval().requires_grad_(False)


# ---------------------------------------------------------------- VAE


def _count_blocks(state: dict, pattern: str) -> int:
    return sum(1 for i in range(16) if pattern.format(i) in state)


def vae_original_to_diffusers(state: dict) -> dict:
    """Rename a VAE state dict from the original (BFL / ComfyUI / LDM) key layout to the diffusers layout.

    `encoder.down.i.block.j` -> `encoder.down_blocks.i.resnets.j`, `decoder.up.i.block.j` -> `decoder.up_blocks.(n-1-i)
    .resnets.j` (up blocks are numbered in reverse), `down.i.downsample` / `up.i.upsample` -> `...samplers.0`,
    `mid.block_k` -> `mid_block.resnets.(k-1)`, `mid.attn_1.{q,k,v,proj_out}` (1x1 convs) -> `mid_block.attentions.0
    .{to_q,to_k,to_v,to_out.0}` (linear), `nin_shortcut` -> `conv_shortcut`, `norm_out` -> `conv_norm_out`. Keys that
    are the same in both layouts (conv_in, conv_out, quant_conv, post_quant_conv, bn.*) pass through.
    """
    n_down = _count_blocks(state, "encoder.down.{}.block.0.conv1.weight")
    n_up = _count_blocks(state, "decoder.up.{}.block.0.conv1.weight")
    renames: list[tuple[str, str]] = [("nin_shortcut", "conv_shortcut"), ("norm_out.", "conv_norm_out."),
                                      ("mid.block_1.", "mid_block.resnets.0."), ("mid.block_2.", "mid_block.resnets.1."),
                                      ("mid.attn_1.", "mid_block.attentions.0.")]
    for i in range(n_down):
        renames += [(f"encoder.down.{i}.block.", f"encoder.down_blocks.{i}.resnets."),
                    (f"encoder.down.{i}.downsample.", f"encoder.down_blocks.{i}.downsamplers.0.")]
    for i in range(n_up):
        renames += [(f"decoder.up.{i}.block.", f"decoder.up_blocks.{n_up - 1 - i}.resnets."),
                    (f"decoder.up.{i}.upsample.", f"decoder.up_blocks.{n_up - 1 - i}.upsamplers.0.")]
    attn = [("norm.", "group_norm."), ("q.", "to_q."), ("k.", "to_k."), ("v.", "to_v."), ("proj_out.", "to_out.0.")]
    out = {}
    for k, v in state.items():
        nk = k
        for old, new in renames:
            nk = nk.replace(old, new)
        if "mid_block.attentions.0." in nk:
            head, tail = nk.split("mid_block.attentions.0.", 1)
            for old, new in attn:
                if tail.startswith(old):
                    tail = new + tail[len(old):]
                    break
            nk = head + "mid_block.attentions.0." + tail
            if nk.endswith(".weight") and isinstance(v, torch.Tensor) and v.ndim == 4 and "group_norm" not in nk:
                v = v.reshape(v.shape[0], v.shape[1])  # 1x1 conv -> linear
        out[nk] = v
    return out


def load_vae_file(path: str | Path, device):
    from diffusers import AutoencoderKLFlux2

    state = read_state(path, torch.float32)
    if any(isinstance(v, Q.QuantWeight) for v in state.values()):
        raise ValueError("Quantized VAE files are not supported; use the fp32/bf16 Flux2 VAE")
    state = strip_prefix(state, ("vae.", "first_stage_model."))
    state = {k.replace("decoder.post_quant_conv.", "post_quant_conv.").replace("encoder.quant_conv.", "quant_conv."): v
             for k, v in state.items()}
    if "encoder.conv_in.weight" not in state or "bn.running_mean" not in state:
        raise ValueError(f"{Path(path).name} is not a Flux2 VAE (needs encoder.conv_in and the bn.* latent batch norm)")
    if "decoder.up.0.block.0.conv1.weight" in state:  # original BFL / ComfyUI key layout (e.g. ae.safetensors)
        state = vae_original_to_diffusers(state)
    if "decoder.up_blocks.0.resnets.0.conv1.weight" not in state:
        raise ValueError(f"{Path(path).name}: unrecognized VAE key layout (neither diffusers nor original)")
    config = json.loads((HERE / "flux2_vae_config.json").read_text())
    enc = [state[f"encoder.down_blocks.{i}.resnets.0.conv1.weight"].shape[0] for i in range(8)
           if f"encoder.down_blocks.{i}.resnets.0.conv1.weight" in state]
    dec = [state[f"decoder.up_blocks.{i}.resnets.0.conv1.weight"].shape[0] for i in range(8)
           if f"decoder.up_blocks.{i}.resnets.0.conv1.weight" in state]
    if enc:
        config["block_out_channels"] = enc
        config["down_block_types"] = ["DownEncoderBlock2D"] * len(enc)
    if dec:
        config["decoder_block_out_channels"] = list(reversed(dec))
        config["up_block_types"] = ["UpDecoderBlock2D"] * len(dec)
    config["latent_channels"] = state["decoder.conv_in.weight"].shape[1]
    config["layers_per_block"] = _count_blocks(state, "encoder.down_blocks.0.resnets.{}.conv1.weight") or 2
    import inspect

    accepted = set(inspect.signature(AutoencoderKLFlux2.__init__).parameters)
    config = {k: v for k, v in config.items() if k in accepted}  # diffusers versions differ in accepted keys
    vae = assign_on_meta(lambda: AutoencoderKLFlux2(**config), state, Path(path).name)
    return vae.to(device, torch.float32).eval().requires_grad_(False)


def assign_on_meta(make, state: dict, name: str) -> nn.Module:
    """make() built on the meta device and given `state`'s tensors (load_state_dict assign=True): no random init of
    weights that are overwritten anyway. A BatchNorm's num_batches_tracked a file leaves out starts at 0."""
    with torch.device("meta"):
        module = make()
    want = module.state_dict()
    for k in want:
        if k.endswith("num_batches_tracked") and k not in state:
            state[k] = torch.zeros((), dtype=torch.long)
    missing, unexpected = module.load_state_dict(state, strict=False, assign=True)
    if missing or unexpected:
        raise ValueError(f"{name}: VAE state mismatch. missing={missing[:5]} unexpected={unexpected[:5]}")
    left = [k for k, t in (*module.named_parameters(), *module.named_buffers()) if t.device.type == "meta"]
    if left:
        raise ValueError(f"{name}: VAE tensors not in the file: {left[:5]}")
    return module


# ---------------------------------------------------------------- text encoder


TE_PREFIXES = ("model.language_model.", "language_model.", "text_encoders.qwen35_9b.transformer.model.", "model.")
TE_DROP = ("lm_head.", "visual.", "model.visual.", "mtp.", "model.mtp.", "language_model.mtp.",
           "model.language_model.mtp.")


def weight_only(model: nn.Module) -> nn.Module:
    """A text encoder's quantized layers multiply with their weight dequantized (weight-only), as ComfyUI runs them:
    no int8 or FP4 activations. The trainer makes W8A8 and native FP4 the default of every quantized layer built
    after it reads the config, which is before the captions are cached, so an encoder would pick them up otherwise.
    int8 activations moved Qwen-Image 2.1's cached features 5-8% (cosine 0.998) against weight-only on the same
    file, at about the same caching time."""
    Q.configure_int8(model, False)
    Q.configure_nvfp4(model, False)
    return model


def take_state(state: dict, drop: tuple[str, ...]) -> dict:
    """The entries of `state` whose key does not start with `drop`, moved out of it (the caller's dict is emptied, so
    it does not keep the unquantized weights alive while install_state replaces them)."""
    out = {}
    for k in list(state):
        v = state.pop(k)
        if not k.startswith(drop):
            out[k] = v
    return out


def build_text_model(state: dict, quant: str = "auto", device="cpu", work_device=None):
    """Text-only Qwen3.5-9B from an HF-style (possibly prefixed, possibly quantized) state dict, which is consumed.
    work_device: where to quantize (quant_target; the model is built on the CPU)."""
    from transformers import Qwen3_5TextConfig, Qwen3_5TextModel

    cfg = Qwen3_5TextConfig(**json.loads((HERE / "qwen35_9b_text_config.json").read_text()))
    state = take_state(state, TE_DROP)
    state = strip_prefix(state, TE_PREFIXES)
    state = {k: v for k, v in state.items() if not k.startswith("mtp.")}
    with torch.device("meta"):
        model = Qwen3_5TextModel(cfg)
    install_state(model, state, quant, torch.bfloat16, ignore_missing=("inv_freq",), work_device=work_device)
    # rotary buffers were created on the meta device; rebuild them for real (constructor signature varies by version)
    import inspect

    rot_cls = type(model.rotary_emb)
    kwargs = {"device": "cpu"} if "device" in inspect.signature(rot_cls.__init__).parameters else {}
    model.rotary_emb = rot_cls(config=cfg, **kwargs)
    for name, p in model.named_parameters():
        if p.device.type == "meta":
            raise ValueError(f"Text encoder parameter {name} was not loaded")
    return weight_only(model).to(device).eval().requires_grad_(False)


def load_text_encoder_file(path: str | Path, device: str = "auto", quant: str = "auto"):
    state = read_state(path, torch.bfloat16)
    model = build_text_model(state, quant, "cpu", work_device=quant_target(device).get("work_device"))
    del state
    return place_text_encoder(model, device)


def place_text_encoder(model, device: str):
    if device == "auto":
        from accelerate import dispatch_model, infer_auto_device_map

        dmap = infer_auto_device_map(model, dtype=torch.bfloat16, no_split_module_classes=["Qwen3_5DecoderLayer"])
        log.info("Text encoder device map: %s", sorted({str(v) for v in dmap.values()}))
        return dispatch_model(model, device_map=dmap)
    return model.to(device)


MOSS_TOKENIZER_MIN_VOCAB = 200_000  # Qwen3.5's tokenizer has 248k tokens; Qwen3-VL's (Krea 2, FIBO 2.0) 152k


def has_tokenizer(folder: Path) -> bool:
    """A tokenizer folder this app downloaded holds its vocabulary too: the small config arrives before the 11 MB
    tokenizer.json, so after an interrupted download it can stand alone."""
    return all((Path(folder) / f).is_file() for f in ("tokenizer.json", "tokenizer_config.json"))


def copy_whole(sources: dict[str, Path], folder: Path) -> None:
    """Copy {name: source file} into `folder` in this order, each under a temporary name and then moved into place: a
    copy cut short (a full disk, the app closed) leaves no file that looks finished."""
    folder.mkdir(parents=True, exist_ok=True)
    for name, src in sources.items():
        tmp = folder / f"{name}.{os.getpid()}.tmp"
        try:
            tmp.write_bytes(Path(src).read_bytes())
            os.replace(tmp, folder / name)
        finally:
            tmp.unlink(missing_ok=True)


def resolve_tokenizer(tokenizer_path: str, models_dir: str = "models") -> Path:
    """Local tokenizer dir; downloads the MOSS-Image tokenizer folder (small) if none is given. Only MOSS-Image's own
    folders count: any other model's tokenizer under models_dir (Krea 2's Qwen3-VL one, 152k tokens and no <think>
    turn in its chat template) fed MOSS's Qwen3.5 text encoder the wrong token ids, so every prompt came out as
    noise in samples and in the cached training captions."""
    if tokenizer_path:
        p = Path(tokenizer_path).expanduser()
        if (p / "tokenizer_config.json").is_file():
            return p
        if (p / "tokenizer" / "tokenizer_config.json").is_file():
            return p / "tokenizer"
        raise FileNotFoundError(f"No tokenizer_config.json under {p}")
    for pattern in ("OpenMOSS-Team__MOSS-Image*/tokenizer/tokenizer_config.json",
                    "tokenizer__MOSS-Image/tokenizer/tokenizer_config.json"):
        for cand in sorted(Path(models_dir).glob(pattern)):
            return cand.parent
    from ..downloads import hf_snapshot

    local = Path(models_dir) / "tokenizer__MOSS-Image"
    log.info("Downloading MOSS-Image tokenizer to %s", local)
    hf_snapshot("OpenMOSS-Team/MOSS-Image-Base", local_dir=str(local), allow_patterns=["tokenizer/*"])
    return local / "tokenizer"
