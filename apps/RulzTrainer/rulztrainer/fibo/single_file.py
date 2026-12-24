"""FIBO 2.0 from ComfyUI's single files (Comfy-Org/Fibo-2.0): the diffusion model in ComfyUI's layout (bf16 or
int8_convrot); the text encoder is the Qwen3-VL-4B file Krea 2 uses too (byte-identical in both repos) and the VAE the
Flux2 file MOSS-Image uses. Edit training loads that text-encoder file with its vision tower
(load_vision_text_encoder_file); the tower stays bf16 and only the language model's Linear layers are quantized.

ComfyUI's layout differs from Bria's diffusers one (rulztrainer.fibo.model) in names and fusion:

    attention.qkv                         -> attention.to_q / to_k / to_v (rows, in that order)
    cross_attention.to_kv, perceiver *.to_kv -> to_k / to_v
    attention.out, *.to_out               -> to_out.0 ; attention.q_norm / k_norm -> norm_q / norm_k
    feed_forward.w13, perceiver ffn.w13   -> w1 / w3, the feed-forward width zero-padded from 9536 to 9728 (w1 is rows
                                             0..9535, w3 rows 9728..19263); w2 carries 192 zero input columns

The padding is cut on load, so the model, and every LoRA trained on it, has Bria's shapes (a LoRA from single files
loads in diffusers and the other way round). An int8 w2 is dequantized, cut and quantized again: its Hadamard rotation
groups of 256 columns do not survive a cut at 9536, so it comes back as plain per-row int8. Checked against Bria's
diffusers weights: every split part matches with cosine 1.00, the padding is exactly zero."""
from __future__ import annotations

import json
import logging
import re
from pathlib import Path

import torch

from .. import quant as Q
from ..moss import single_file as sf
from .model import FiboTransformer

log = logging.getLogger("rulztrainer")
HERE = Path(__file__).parent
CONFIG = HERE / "fibo2_transformer_config.json"


def _shape(w) -> tuple[int, int]:
    return tuple(w.orig_shape) if isinstance(w, Q.QuantWeight) else tuple(w.shape)


def _rows(w, a: int, b: int):
    """Rows a..b of a weight (out_features), quantized or not."""
    if isinstance(w, Q.QuantWeight):
        if w.fmt == "nvfp4":
            return Q.requantize(w, "nvfp4", rows=(a, b))
        return Q.QuantWeight(w.fmt, w.qdata[a:b], w.scale[a:b], None, (b - a, w.orig_shape[1]), w.group)
    return w[a:b]


def _cols(w, n: int):
    """The first n input columns of a weight; a quantized one is dequantized, cut and quantized again."""
    if isinstance(w, Q.QuantWeight):
        return Q.requantize(w, w.fmt, w.group, cols=n)
    return w[:, :n]


def ffn_hidden(config: dict) -> int:
    """The feed-forward width of Bria's model (rulztrainer.fibo.model): (dim * 8 // 3) rounded down to 64."""
    return (int(config["dim"]) * 8 // 3) // 64 * 64


def to_diffusers_layout(state: dict, hidden: int) -> dict:
    """ComfyUI's FIBO 2.0 keys and fused weights to Bria's diffusers layout (see the module docstring)."""
    out = {}
    for k, v in state.items():
        if k.endswith("comfy_attention.config"):
            continue
        if k.endswith(".attention.qkv.weight"):
            stem, n = k[: -len("qkv.weight")], _shape(v)[0] // 3
            for i, name in enumerate(("to_q", "to_k", "to_v")):
                out[f"{stem}{name}.weight"] = _rows(v, i * n, (i + 1) * n)
        elif k.endswith(".to_kv.weight"):
            stem, n = k[: -len("to_kv.weight")], _shape(v)[0] // 2
            out[stem + "to_k.weight"], out[stem + "to_v.weight"] = _rows(v, 0, n), _rows(v, n, 2 * n)
        elif k.endswith(".w13.weight"):
            stem, half = k[: -len("w13.weight")], _shape(v)[0] // 2
            out[stem + "w1.weight"], out[stem + "w3.weight"] = _rows(v, 0, hidden), _rows(v, half, half + hidden)
        elif k.endswith(".w2.weight") and _shape(v)[1] != hidden:
            out[k] = _cols(v, hidden)
        else:
            k2 = re.sub(r"\.attention\.out\.", ".attention.to_out.0.", k)
            k2 = re.sub(r"\.attention\.(q|k)_norm\.", r".attention.norm_\1.", k2)
            k2 = re.sub(r"\.(cross_attention|self_attention)\.to_out\.", r".\1.to_out.0.", k2)
            out[k2] = v
    return out


def is_fibo_file_state(names) -> bool:
    return "perceiver.latent_queries" in names and any(n.endswith("attention.qkv.weight") for n in names)


def load_transformer_file(path: str | Path, device, quant: str = "auto", dtype=torch.bfloat16,
                          quant_devices=None) -> FiboTransformer:
    """The diffusion model from a ComfyUI FIBO 2.0 file. quant "auto" keeps a quantized file's format and quantizes an
    unquantized one for the memory it runs in, as the diffusers path does (quant_devices: the GPUs of a model
    split)."""
    from .loading import QUANT_FILTER, resolve_quant

    state = sf.strip_prefix(sf.read_state(path, dtype), ("model.diffusion_model.", "diffusion_model."))
    if not is_fibo_file_state(state):
        raise ValueError(f"{Path(path).name} does not look like a FIBO 2.0 diffusion model")
    config = json.loads(CONFIG.read_text(encoding="utf-8"))
    state = to_diffusers_layout(state, ffn_hidden(config))
    quantized = any(isinstance(v, Q.QuantWeight) for v in state.values())
    fmt = quant if (quant != "auto" or quantized) else resolve_quant("auto", quant_devices or device)
    with torch.device("meta"):
        model = FiboTransformer.from_config(config)
    sf.install_state(model, state, fmt, dtype, quant_filter=QUANT_FILTER, **sf.quant_target(device, quant_devices))
    del state
    model = model.to(device).eval().requires_grad_(False)
    log.info("Loaded FIBO 2.0 transformer from %s: %d layers (+%d refiner), dim %d, quant=%s", Path(path).name,
             config["n_layers"], config["n_refiner_layers"], config["dim"], fmt)
    return model


_LORA_SUFFIXES = (".lora_down.weight", ".lora_up.weight", ".lora_A.weight", ".lora_B.weight", ".alpha", ".diff_b",
                  ".diff")


def _rename(stem: str) -> str:
    stem = re.sub(r"\.attention\.out$", ".attention.to_out.0", stem)
    stem = re.sub(r"\.attention\.(q|k)_norm$", r".attention.norm_\1", stem)
    return re.sub(r"\.(cross_attention|self_attention)\.to_out$", r".\1.to_out.0", stem)


def lora_to_diffusers_layout(state: dict, hidden: int | None = None) -> dict:
    """A LoRA in ComfyUI's FIBO 2.0 layout (Comfy-Org's Turbo LoRA) in Bria's diffusers layout: fused qkv / to_kv / w13
    entries split per part (the shared lora_down and alpha copied, lora_up rows and diff_b split; w13's zero padding
    left out), w2's lora_down cut to the real feed-forward width, the renamed modules renamed. A diffusers-layout file
    passes through unchanged."""
    hidden = hidden or ffn_hidden(json.loads(CONFIG.read_text(encoding="utf-8")))
    out = {}
    for k, v in state.items():
        suf = next((s for s in _LORA_SUFFIXES if k.endswith(s)), None)
        if suf is None:
            out[k] = v
            continue
        stem = k[: -len(suf)]
        up_like = suf in (".lora_up.weight", ".lora_B.weight", ".diff_b")
        if stem.endswith(".attention.qkv"):
            n = v.shape[0] // 3 if up_like else None
            for i, part in enumerate(("to_q", "to_k", "to_v")):
                out[f"{stem[: -len('qkv')]}{part}{suf}"] = v[i * n:(i + 1) * n] if up_like else v
        elif stem.endswith(".to_kv"):
            n = v.shape[0] // 2 if up_like else None
            for i, part in enumerate(("to_k", "to_v")):
                out[f"{stem[: -len('to_kv')]}{part}{suf}"] = v[i * n:(i + 1) * n] if up_like else v
        elif stem.endswith(".w13"):
            half = v.shape[0] // 2 if up_like else None
            for part, start in (("w1", 0), ("w3", half)):
                out[f"{stem[: -len('w13')]}{part}{suf}"] = v[start:start + hidden] if up_like else v
        elif stem.endswith(".w2") and suf in (".lora_down.weight", ".lora_A.weight") and v.shape[1] != hidden:
            out[k] = v[:, :hidden]
        else:
            out[_rename(stem) + suf] = v
    return out


# ---------------------------------------------------------------- text encoder with the vision tower (edit training)

# The official ComfyUI Qwen3-VL-4B file stores the tower (model.visual.*, bf16). A text-only repack does not.
NO_VISION_TOWER = "this text encoder file has no vision tower; edit training needs the full Qwen3-VL-4B"
# quantize the language model's Linear layers only; the tower is ~1 GB in bf16 and the official files already store it so
LANGUAGE_QUANT_FILTER = lambda name: not name.startswith("visual.")  # noqa: E731
_TEXT_JSON = Path(__file__).resolve().parents[1] / "krea2" / "qwen3vl_4b_text_config.json"
_VISION_FIELDS = ("depth", "hidden_size", "hidden_act", "intermediate_size", "num_heads", "in_channels", "patch_size",
                  "spatial_merge_size", "temporal_patch_size", "out_hidden_size", "num_position_embeddings",
                  "deepstack_visual_indexes", "initializer_range", "rope_parameters")
# ComfyUI's 4B/2B tower and the 8B tower. HF's Qwen3VLVisionConfig defaults are the 8B numbers, so they are not used.
_VISION_INDEXES = {(1024, 24): [5, 11, 17], (1152, 27): [8, 16, 24]}


def _tensor_shape(weight) -> tuple:
    return tuple(weight.orig_shape) if isinstance(weight, Q.QuantWeight) else tuple(weight.shape)


def has_vision_tower(state) -> bool:
    """True when a state dict (ComfyUI's model.visual.* or HF's visual.*) holds the patch embed."""
    return any(str(k).endswith("visual.patch_embed.proj.weight") for k in state)


def _qwen3vl_key(key: str) -> str | None:
    """A file key to a Qwen3VLModel name (visual.* / language_model.*). The LM head is dropped."""
    if key.endswith("comfy_attention.config"):
        return None
    prefix = "text_encoders.qwen3vl_4b.transformer."
    if key.startswith(prefix):
        key = key[len(prefix):]
    if key.startswith(("lm_head.", "model.lm_head.")):
        return None
    if key.startswith("model."):
        key = key[len("model."):]
    if key.startswith("lm_head."):
        return None
    if key.startswith(("visual.", "language_model.")):
        return key
    if key.startswith(("layers.", "embed_tokens.", "norm.")):
        return "language_model." + key
    return key


def to_qwen3vl_state(state: dict) -> dict:
    """ComfyUI / HF keys to Qwen3VLModel names. Vision QuantWeights are dequantized to bf16 (the tower is not
    quantized); every float is bf16. Language QuantWeights are left for install_state."""
    out = {}
    for key, value in state.items():
        mapped = _qwen3vl_key(key)
        if mapped is None:
            continue
        if isinstance(value, Q.QuantWeight) and mapped.startswith("visual."):
            value = value.dequantize(torch.bfloat16)
        elif isinstance(value, torch.Tensor) and value.is_floating_point() and value.dtype != torch.bfloat16:
            value = value.to(torch.bfloat16)
        out[mapped] = value
    return out


def vision_config_from_state(state: dict) -> dict:
    """The vision config from a state dict already in Qwen3VLModel names (visual.*).

    Shapes decide the tower: the 4B file is hidden 1024, depth 24, deepstack layers 5/11/17, patch 16, merger out
    2560. An unrecognized tower raises rather than falling back to HF's 8B defaults."""
    proj = state.get("visual.patch_embed.proj.weight")
    if proj is None:
        raise ValueError(NO_VISION_TOWER)
    shape = _tensor_shape(proj)
    if len(shape) != 5:
        raise ValueError(f"visual.patch_embed.proj.weight has shape {shape}; expected a Conv3d weight")
    hidden, in_ch, temporal, patch, patch_w = shape
    if patch != patch_w:
        raise ValueError(f"visual patch is not square: {shape}")
    pos = _tensor_shape(state["visual.pos_embed.weight"])
    depth = 0
    while f"visual.blocks.{depth}.norm1.weight" in state:
        depth += 1
    fc1 = state.get("visual.blocks.0.mlp.linear_fc1.weight")
    if fc1 is None:
        raise ValueError("visual.blocks.0.mlp.linear_fc1.weight is missing from the text encoder file")
    intermediate = _tensor_shape(fc1)[0]
    out_h = _tensor_shape(state["visual.merger.linear_fc2.weight"])[0]
    n_ds = 0
    while f"visual.deepstack_merger_list.{n_ds}.norm.weight" in state:
        n_ds += 1
    indexes = _VISION_INDEXES.get((int(hidden), int(depth)))
    if indexes is None:
        raise ValueError(f"unrecognized Qwen3-VL vision tower (hidden={hidden}, depth={depth}); {NO_VISION_TOWER}")
    if n_ds != len(indexes):
        raise ValueError(f"vision tower has {n_ds} deepstack mergers, expected {len(indexes)} for hidden {hidden}")
    if int(hidden) % 16 != 0:
        raise ValueError(f"vision hidden {hidden} is not divisible by 16 heads")
    return dict(
        depth=int(depth), hidden_size=int(hidden), hidden_act="gelu_pytorch_tanh",
        intermediate_size=int(intermediate), num_heads=16, in_channels=int(in_ch), patch_size=int(patch),
        spatial_merge_size=2, temporal_patch_size=int(temporal), out_hidden_size=int(out_h),
        num_position_embeddings=int(pos[0]), deepstack_visual_indexes=list(indexes), initializer_range=0.02,
        rope_parameters={"rope_type": "axial", "rope_theta": 10000.0},
    )


def _vision_fields(raw: dict) -> dict:
    """The vision fields Qwen3VLVisionConfig accepts, with the axial rope the tower builds."""
    out = {k: raw[k] for k in _VISION_FIELDS if k in raw and k != "rope_parameters"}
    rope = raw.get("rope_parameters") or raw.get("rope_scaling") or {}
    if not isinstance(rope, dict):
        rope = {}
    out["rope_parameters"] = {"rope_type": rope.get("rope_type", "axial"),
                              "rope_theta": float(rope.get("rope_theta", 10000.0))}
    out.setdefault("hidden_act", "gelu_pytorch_tanh")
    out.setdefault("num_heads", 16)
    out.setdefault("spatial_merge_size", 2)
    out.setdefault("in_channels", 3)
    out.setdefault("initializer_range", 0.02)
    return out


def _rebuild_ropes(model) -> None:
    """Rotary buffers are created on the meta device and are not in the file (persistent=False). Build them again."""
    lang = model.language_model
    lang.rotary_emb = type(lang.rotary_emb)(config=lang.config)
    vis = model.visual
    name = "rotary_emb" if hasattr(vis, "rotary_emb") else "rotary_pos_emb"  # (renamed in a newer transformers)
    setattr(vis, name, type(getattr(vis, name))(config=vis.config))


def build_vision_text_model(state: dict, quant: str, text_config: dict, vision_config: dict, work_device=None):
    """Qwen3VLModel (language + vision, no LM head) from a state dict in its own names. `state` is consumed.

    quant "auto" keeps a quantized file's language-model format; int8 / int8_convrot / nvfp4 quantizes the language
    Linear layers; "none" dequantizes them. A vision QuantWeight is dequantized to bf16 here (install_state would
    otherwise keep a file's format on quant "auto"), and LANGUAGE_QUANT_FILTER keeps a later quant off the tower.
    work_device is where that language quantization runs."""
    from transformers import Qwen3VLConfig, Qwen3VLModel

    for key, value in list(state.items()):
        if key.startswith("visual.") and isinstance(value, Q.QuantWeight):
            state[key] = value.dequantize(torch.bfloat16)
    text_config = dict(text_config)
    vision_config = dict(vision_config)
    text_h = int(text_config.get("hidden_size", 0))
    if text_h and int(vision_config.get("out_hidden_size", text_h)) != text_h:
        raise ValueError(f"vision merger writes {vision_config.get('out_hidden_size')} but the language model is "
                         f"hidden {text_h}; {NO_VISION_TOWER}")
    cfg = Qwen3VLConfig(text_config=text_config, vision_config=vision_config, image_token_id=151655,
                        video_token_id=151656, vision_start_token_id=151652, vision_end_token_id=151653)
    with torch.device("meta"):
        model = Qwen3VLModel(cfg)
    sf.install_state(model, state, quant, torch.bfloat16, ignore_missing=("inv_freq",),
                     quant_filter=LANGUAGE_QUANT_FILTER, work_device=work_device)
    _rebuild_ropes(model)
    left = [name for name, tensor in (*model.named_parameters(), *model.named_buffers()) if tensor.device.type == "meta"]
    if left:
        raise ValueError(f"Qwen3-VL parameter {left[0]} was not loaded")
    return sf.weight_only(model).to("cpu").eval().requires_grad_(False)


def _text_config_for(te_dir: Path | None) -> dict:
    if te_dir is not None and (Path(te_dir) / "config.json").is_file():
        from ..krea2.single_file import hf_text_config

        return hf_text_config(Path(te_dir))
    return json.loads(_TEXT_JSON.read_text(encoding="utf-8"))


def _vision_config_for(te_dir: Path | None, state: dict) -> dict:
    if te_dir is not None and (Path(te_dir) / "config.json").is_file():
        raw = json.loads((Path(te_dir) / "config.json").read_text(encoding="utf-8")).get("vision_config")
        if isinstance(raw, dict) and "hidden_size" in raw and "depth" in raw:
            return _vision_fields(raw)
    return vision_config_from_state(state)


def load_vision_text_encoder_file(path: str | Path, device: str = "auto", quant: str = "auto"):
    """Qwen3-VL-4B language model and vision tower from a ComfyUI single file. The tower stays bf16; quant applies
    to the language model's Linear layers the way the text-only loader does ("auto" keeps the file's format)."""
    from .loading import place_text_encoder

    path = Path(path)
    state = sf.read_state(path, torch.bfloat16)
    if not has_vision_tower(state):
        raise ValueError(f"{path.name}: {NO_VISION_TOWER}")
    state = to_qwen3vl_state(state)
    model = build_vision_text_model(state, quant, _text_config_for(None), vision_config_from_state(state),
                                    work_device=sf.quant_target(device).get("work_device"))
    n_q = sum(1 for m in model.modules() if isinstance(m, Q.QuantLinear))
    log.info("Loaded Qwen3-VL-4B with vision tower from %s (%d language Linear layers quantized, vision bf16)",
             path.name, n_q)
    del state
    return place_text_encoder(model, device)


def load_hf_vision_text_model(te_dir: Path, quant: str = "none", device="auto"):
    """Qwen3-VL-4B language model and vision tower from an HF text_encoder/ folder. The LM head is dropped, the tower
    stays bf16, and `quant` applies to the language Linear layers only. Built on the CPU; `device` is where a
    quantization runs. The caller places the model."""
    from ..moss.loading import _read_sharded

    te_dir = Path(te_dir)
    state = _read_sharded(te_dir, "model")
    if not has_vision_tower(state):
        raise ValueError(f"{te_dir}: {NO_VISION_TOWER}")
    state = to_qwen3vl_state(state)
    return build_vision_text_model(state, quant, _text_config_for(te_dir), _vision_config_for(te_dir, state),
                                   work_device=sf.quant_target(device).get("work_device"))
