"""Load FLUX.2 Klein 9B components from single safetensors files: BFL's flux-2-klein-*.safetensors (bf16, and the fp8
repos, whose fp8 weights carry a weight_scale per Linear, with an input_scale the bf16 forward has no use for), Comfy-Org's
Qwen3-8B text encoder and the Flux2 VAE.

The DiT file carries the module names the port keeps (flux2/model.py). The diffusers layout (the repos' transformer/
folder, Flux2Transformer2DModel) is fused back into them on load: the inverse of diffusers'
convert_flux2_transformer_checkpoint_to_diffusers. Klein's Base and distilled files have the same keys, so the
distilled model is known by its file name alone.

The text encoder is plain Qwen3-8B (Qwen3ForCausalLM's `model.*`): built as a text-only Qwen3Model, the LM head left
out, cut to the first TE_LAYERS of its 36 layers (the deepest hidden state FLUX.2 reads is layer 27's) without the
final norm.
"""
from __future__ import annotations

import inspect
import logging
import re
from pathlib import Path

import torch
from torch import nn

from .. import quant as Q
from ..moss import single_file as sf
from .model import Flux2KleinTransformer

log = logging.getLogger("rulztrainer")

DIT_PREFIXES = ("model.diffusion_model.", "diffusion_model.")
MARKER = "double_stream_modulation_img.lin.weight"  # Flux 1 has no such key; FLUX.2 dev has it too (see check_klein9b)
DIFFUSERS_MARKER = "double_stream_modulation_img.linear.weight"
TEXT_DIM_9B = 12288  # Qwen3-8B's three stacked layers; FLUX.2 dev reads Mistral (15360), Klein 4B Qwen3-4B (7680)
TEXT_DIM_4B = 7680  # Qwen3-4B's three stacked layers (3 x 2560)
SIZES = ("9b", "4b")
# the model entry (arch name) and label of each size: what an error names when a file is the other size
SIZE_ENTRY = {"9b": ("flux2_klein", "FLUX.2 Klein 9B"), "4b": ("flux2_klein4b", "FLUX.2 Klein 4B")}

# Qwen/Qwen3-8B's config.json (the text model's part)
TEXT_CONFIG = dict(vocab_size=151936, hidden_size=4096, intermediate_size=12288, num_hidden_layers=36,
                   num_attention_heads=32, num_key_value_heads=8, head_dim=128, hidden_act="silu",
                   max_position_embeddings=40960, max_window_layers=36, rms_norm_eps=1e-6, attention_bias=False,
                   attention_dropout=0.0, use_sliding_window=False, sliding_window=None, tie_word_embeddings=False,
                   bos_token_id=151643, eos_token_id=151645, rope_parameters={"rope_type": "default",
                                                                              "rope_theta": 1000000.0})
# Qwen/Qwen3-4B's config.json (Klein 4B's text encoder): 2560 wide, 36 layers, tied embeddings (the LM head is not read)
TEXT_CONFIG_4B = dict(TEXT_CONFIG, hidden_size=2560, intermediate_size=9728, tie_word_embeddings=True)
# loading.SELECT_LAYERS reads layers 9, 18 and 27 (diffusers' Flux2KleinPipeline default for both sizes): the last 9 of
# the 36 never reach a feature, so they are not built (about 3.5 GB of bf16 weights for 8B)
TE_LAYERS = 27
TOKENIZER_REPO = "Qwen/Qwen3-8B"
TOKENIZER_REPO_4B = "Qwen/Qwen3-4B"  # the same tokenizer family: the fallback for a 4B single-file run
TOKENIZER_FILES = ["tokenizer.json", "tokenizer_config.json", "vocab.json", "merges.txt"]

_EXACT = {"x_embedder": "img_in", "context_embedder": "txt_in",
          "time_guidance_embed.timestep_embedder.linear_1": "time_in.in_layer",
          "time_guidance_embed.timestep_embedder.linear_2": "time_in.out_layer",
          "double_stream_modulation_img.linear": "double_stream_modulation_img.lin",
          "double_stream_modulation_txt.linear": "double_stream_modulation_txt.lin",
          "single_stream_modulation.linear": "single_stream_modulation.lin", "proj_out": "final_layer.linear",
          "norm_out.linear": "final_layer.adaLN_modulation.1"}
_DOUBLE = {"attn.norm_q": "img_attn.norm.query_norm", "attn.norm_k": "img_attn.norm.key_norm",
           "attn.to_out.0": "img_attn.proj", "ff.linear_in": "img_mlp.0", "ff.linear_out": "img_mlp.2",
           "attn.norm_added_q": "txt_attn.norm.query_norm", "attn.norm_added_k": "txt_attn.norm.key_norm",
           "attn.to_add_out": "txt_attn.proj", "ff_context.linear_in": "txt_mlp.0", "ff_context.linear_out": "txt_mlp.2"}
_SINGLE = {"attn.to_qkv_mlp_proj": "linear1", "attn.to_out": "linear2", "attn.norm_q": "norm.query_norm",
           "attn.norm_k": "norm.key_norm"}
_FUSE = (("attn.to_q", "attn.to_k", "attn.to_v", "img_attn.qkv"),
         ("attn.add_q_proj", "attn.add_k_proj", "attn.add_v_proj", "txt_attn.qkv"))


def diffusers_to_bfl(state: dict) -> dict:
    """A diffusers-layout DiT state dict in BFL's names: q / k / v fused by rows, norm_out's [scale, shift] swapped back."""
    out, pending = {}, {}
    for key, v in state.items():
        stem, _, param = key.rpartition(".")
        if stem in _EXACT:
            if stem == "norm_out.linear":
                a, b = v.chunk(2, dim=0)
                v = torch.cat([b, a], dim=0)
            out[f"{_EXACT[stem]}.{param}"] = v
            continue
        m = re.fullmatch(r"(transformer_blocks|single_transformer_blocks)\.(\d+)\.(.+)", stem)
        if m is None:
            raise ValueError(f"not a FLUX.2 transformer key: {key}")
        kind, n, rest = m.groups()
        if kind == "transformer_blocks" and rest in {x for f in _FUSE for x in f[:3]}:
            pending[(n, rest)] = v
            continue
        table, block = (_DOUBLE, "double_blocks") if kind == "transformer_blocks" else (_SINGLE, "single_blocks")
        if rest not in table:
            raise ValueError(f"not a FLUX.2 transformer key: {key}")
        name = table[rest]
        out[f"{block}.{n}.{name}.{'scale' if name.endswith('_norm') else param}"] = v
    for n in sorted({n for n, _ in pending}, key=int):
        for q, k, v, name in _FUSE:
            out[f"double_blocks.{n}.{name}.weight"] = torch.cat([pending[(n, q)], pending[(n, k)], pending[(n, v)]])
    return out


def to_model_layout(state: dict, size: str | None = "9b") -> dict:
    """A DiT state dict (BFL's or diffusers' layout, prefixes stripped) in the port's names. size: the Klein size the
    caller trains ("9b" or "4b"; None accepts either): a file of the other size is refused, naming its model entry."""
    if DIFFUSERS_MARKER in state:
        state = diffusers_to_bfl(state)
    elif MARKER not in state:
        raise ValueError("not a FLUX.2 Klein diffusion model (no double_stream_modulation_img)")
    state = {k: v for k, v in state.items() if not k.endswith(".input_scale")}  # the fp8 repos' activation scales
    return norm_scales_fp32(check_klein_size(state, size))


def norm_scales_fp32(state: dict) -> dict:
    """The q / k RMSNorm scales in fp32, as flux3/model.py's RMSNorm computes them."""
    return {k: (v.float() if isinstance(v, torch.Tensor) and k.endswith("_norm.scale") else v) for k, v in state.items()}


def _shape(v) -> tuple:
    return tuple(v.orig_shape) if isinstance(v, Q.QuantWeight) else tuple(v.shape)


def klein_size(state: dict) -> str:
    """"9b" or "4b" by the width of the text features the DiT reads (txt_in): 12288 is Qwen3-8B's three stacked
    layers, 7680 Qwen3-4B's. FLUX.2 dev (Mistral, 15360, and a guidance embedding) and anything else raise."""
    text_dim = _shape(state["txt_in.weight"])[1]
    if "guidance_in.in_layer.weight" in state or text_dim not in (TEXT_DIM_9B, TEXT_DIM_4B):
        raise ValueError(f"text features of {text_dim} (Klein 9B has {TEXT_DIM_9B} and Klein 4B {TEXT_DIM_4B}), or a "
                         "guidance embedding: FLUX.2 dev is not supported")
    return "9b" if text_dim == TEXT_DIM_9B else "4b"


def check_klein_size(state: dict, size: str | None = "9b") -> dict:
    """The state dict when it is FLUX.2 Klein of `size`; else a ValueError naming the model entry it belongs to."""
    try:
        found = klein_size(state)
    except ValueError as e:
        if size is None:
            raise
        raise ValueError(f"this is not {SIZE_ENTRY[size][1]}: {e}") from e
    if size is not None and found != size:
        entry, label = SIZE_ENTRY[found]
        raise ValueError(f"this is not {SIZE_ENTRY[size][1]} but {label} (text features of "
                         f"{_shape(state['txt_in.weight'])[1]}): pick the {label} model ({entry})")
    return state


def check_klein9b(state: dict) -> dict:
    """The state dict when it is Klein 9B (kept for callers that name the size)."""
    return check_klein_size(state, "9b")


def _count(state: dict, pattern: str) -> int:
    n = 0
    while pattern.format(n) in state:
        n += 1
    return n


def transformer_config_from_state(state: dict) -> dict:
    """Flux2KleinTransformer config from a port-layout (maybe quantized) state dict."""
    head_dim = _shape(state["single_blocks.0.norm.query_norm.scale"])[0]
    dim, in_channels = _shape(state["img_in.weight"])
    hidden = (_shape(state["single_blocks.0.linear1.weight"])[0] - 3 * dim) // 2
    return dict(in_channels=in_channels, context_in_dim=_shape(state["txt_in.weight"])[1], hidden_size=dim,
                num_heads=dim // head_dim, depth=_count(state, "double_blocks.{}.img_attn.qkv.weight"),
                depth_single_blocks=_count(state, "single_blocks.{}.linear1.weight"), axes_dim=[head_dim // 4] * 4,
                mlp_ratio=hidden / dim, timestep_channels=_shape(state["time_in.in_layer.weight"])[1])


def is_distilled_name(name: str) -> bool:
    """The 4-step distilled Klein by its file or folder name (flux-2-klein-9b*): not flux-2-klein-base-9b*."""
    stem = (name or "").replace("\\", "/").lower().rstrip("/").rsplit("/", 1)[-1]
    return "klein" in stem and "base" not in stem


def is_flux2_state(keys) -> bool:
    keys = set(keys)
    return MARKER in keys or DIFFUSERS_MARKER in keys


def load_transformer_file(path: str | Path, device, quant: str = "auto", dtype=torch.bfloat16,
                          quant_devices=None, size: str | None = "9b") -> Flux2KleinTransformer:
    """quant "auto" keeps a quantized file's format; a float file (bf16, or fp8 read up to bf16) is quantized for the
    memory it will run in (quant_devices: the GPUs of a model split). size: "9b" or "4b" (None: either); a file of the
    other size is refused."""
    from .loading import QUANT_FILTER, resolve_quant

    state = sf.strip_prefix(sf.read_state(path, dtype), DIT_PREFIXES)
    try:
        state = to_model_layout(state, size)
    except ValueError as e:
        raise ValueError(f"{Path(path).name}: {e}") from e
    config = transformer_config_from_state(state)
    if quant == "auto" and not any(isinstance(v, Q.QuantWeight) for v in state.values()):
        quant = resolve_quant("auto", quant_devices or device)
    with torch.device("meta"):
        model = Flux2KleinTransformer.from_config(config)
    sf.install_state(model, state, quant, dtype, quant_filter=QUANT_FILTER, **sf.quant_target(device, quant_devices))
    del state
    model = model.to(device).eval().requires_grad_(False)
    model.is_distilled = is_distilled_name(Path(path).name)
    log.info("Loaded FLUX.2 Klein transformer from %s: %d double and %d single blocks, dim %d, %s, quant=%s",
             Path(path).name, config["depth"], config["depth_single_blocks"], config["hidden_size"],
             "distilled (4 steps)" if model.is_distilled else "base", quant)
    return model


# ---------------------------------------------------------------- text encoder (Qwen3-8B) and tokenizer


def text_config(size: str | None) -> dict:
    """The Qwen3 config of a Klein size's text encoder (None: the 9B's, TEXT_CONFIG)."""
    return TEXT_CONFIG_4B if size == "4b" else TEXT_CONFIG


def build_text_model(state: dict, quant: str = "none", work_device=None, config: dict | None = None,
                     keep: int | None = None):
    """Text-only Qwen3-8B (or the 4B with config=TEXT_CONFIG_4B), its first TE_LAYERS layers without the final norm, from an HF-style state dict, which is
    consumed (the layers past the cut and the norm are dropped unread). work_device: where to quantize. Its quantized
    layers run weight-only (moss.single_file.weight_only).

    The norm becomes an identity because transformers overwrites the last of hidden_states with the normed state:
    with 27 layers built, hidden_states[27] is the last one, and it has to stay layer 27's raw output, as it is in the
    full model (ComfyUI, diffusers and ai-toolkit read it unnormed)."""
    from transformers import Qwen3Config, Qwen3Model

    config = TEXT_CONFIG if config is None else config
    keep = min(TE_LAYERS if keep is None else keep, int(config["num_hidden_layers"]))
    if keep < 1:
        raise ValueError("keep must be at least 1")
    cfg = Qwen3Config(**{**config, "num_hidden_layers": keep})
    state = sf.strip_prefix(sf.take_state(state, ("lm_head.",)), ("model.",))
    for k in list(state):
        if k.startswith("norm.") or (k.startswith("layers.") and int(k.split(".")[1]) >= keep):
            del state[k]
    with torch.device("meta"):
        model = Qwen3Model(cfg)
        model.norm = nn.Identity()
    sf.install_state(model, state, quant, torch.bfloat16, ignore_missing=("inv_freq",), work_device=work_device)
    rot_cls = type(model.rotary_emb)  # its buffers were created on the meta device: build it again for real
    kwargs = {"device": "cpu"} if "device" in inspect.signature(rot_cls.__init__).parameters else {}
    model.rotary_emb = rot_cls(config=cfg, **kwargs)
    for name, p in model.named_parameters():
        if p.device.type == "meta":
            raise ValueError(f"Text encoder parameter {name} was not loaded")
    return sf.weight_only(model).eval().requires_grad_(False)


def load_text_encoder_file(path: str | Path, device: str = "auto", quant: str = "auto", size: str | None = "9b"):
    """Comfy-Org's qwen_3_8b*.safetensors (Klein 9B) or qwen_3_4b.safetensors (Klein 4B; bf16, fp8mixed read up to
    bf16). size: which one the model expects; the other is refused by name."""
    from ..fibo.loading import place_text_encoder
    from .loading import resolve_text_quant

    fmt = resolve_text_quant(quant, size)
    state = sf.read_state(path, torch.bfloat16)
    if not any(k.endswith("layers.0.self_attn.q_proj.weight") for k in state):
        raise ValueError(f"{Path(path).name} is not a Qwen3 text encoder")
    config = text_config(size)
    embed = state.get("model.embed_tokens.weight", state.get("embed_tokens.weight"))
    if embed is not None and size is not None and int(embed.shape[-1]) != int(config["hidden_size"]):
        have = "9b" if int(embed.shape[-1]) == int(TEXT_CONFIG["hidden_size"]) else "4b" if int(
            embed.shape[-1]) == int(TEXT_CONFIG_4B["hidden_size"]) else None
        raise ValueError(f"{Path(path).name} is not the text encoder of {SIZE_ENTRY[size][1]} (Qwen3 of width "
                         f"{int(embed.shape[-1])}, Klein {size.upper()} reads {int(config['hidden_size'])})" + (
                             f": it is {SIZE_ENTRY[have][1]}'s" if have else ""))
    model = build_text_model(state, fmt, sf.quant_target(device).get("work_device"), config)
    del state
    return place_text_encoder(model, device)


def resolve_tokenizer(tokenizer_path: str, models_dir: str = "models", size: str | None = "9b") -> Path:
    """The Qwen3 tokenizer folder: the given one, a downloaded Klein repo's tokenizer/ (the size's own first), else
    Qwen/Qwen3-8B's files (Qwen/Qwen3-4B's for Klein 4B), downloaded once, a few MB; not gated."""
    if tokenizer_path:
        p = Path(tokenizer_path).expanduser()
        for cand in (p, p / "tokenizer"):
            if (cand / "tokenizer_config.json").is_file():
                return cand
        raise FileNotFoundError(f"No tokenizer_config.json under {p}")
    own = "4B" if size == "4b" else "9B"
    for pattern in (f"black-forest-labs__FLUX.2-klein*{own}*/tokenizer/tokenizer_config.json",
                    "black-forest-labs__FLUX.2-klein*/tokenizer/tokenizer_config.json"):
        for cand in sorted(Path(models_dir).glob(pattern)):
            return cand.parent
    repo = TOKENIZER_REPO_4B if size == "4b" else TOKENIZER_REPO
    local = Path(models_dir) / f"tokenizer__{repo.split('/')[-1]}"
    if not (local / "tokenizer_config.json").is_file():
        from huggingface_hub import snapshot_download

        log.info("Downloading the %s tokenizer to %s", repo.split("/")[-1], local)
        snapshot_download(repo, local_dir=str(local), allow_patterns=TOKENIZER_FILES)
    return local
