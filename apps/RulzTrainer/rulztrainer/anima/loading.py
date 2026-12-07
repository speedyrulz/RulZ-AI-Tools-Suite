"""Load Anima (CircleStone Labs) components from single files (the default) or from a copy of the circlestone-labs/Anima
repo's `split_files/` layout, and encode.

    split_files/diffusion_models/anima-base-v1.0.safetensors     the DiT with its LLM adapter (anima.single_file)
    split_files/text_encoders/qwen_3_06b_base.safetensors        Qwen3 0.6B base (the text encoder)
    split_files/vae/qwen_image_vae.safetensors                   the Qwen-Image VAE (the one Krea 2 uses)
    + tokenizers: HELPER_REPO's tokenizer/ (Qwen) and t5_tokenizer/tokenizer.json (T5), from the Hugging Face cache
      first and the Hub only when they are not cached

Text features, where ComfyUI (comfy/text_encoders/anima.py), sd-scripts and Fizgig agree: the raw caption (no chat
template, no BOS / EOS) goes through Qwen3 0.6B, its last hidden state (final norm applied) is kept; the same caption's
T5 token ids (with the </s>) are the adapter's target; the LLM adapter turns the two into the DiT's cross-attention
context, one row per T5 token. The cache holds that context [Lt, 1024], not the Qwen features (see anima.model): the
adapter is never trained, and a cached row is then one cross-attention key of the DiT. Anima Turbo's adapter differs
from Base's, so the cache is tagged by `fingerprint` (anima.single_file.adapter_fingerprint of the DiT file the
adapter was read from).

The text encoder runs in fp32, as ComfyUI does (in bf16 its first token is 16% off and the rest about 1%). The adapter
runs in bf16, where the DiT file keeps it. text_encoder_quant is ignored: a 0.6B model gains nothing from it.

Latents: the Qwen-Image VAE exactly as Krea 2 reads it (krea2.loading: per-channel latents_mean / latents_std, the 2x2
patchify with channel index c * 4 + dy * 2 + dx): [B, 64, H/16, W/16]. ComfyUI's Anima uses the Wan 2.1 latent format,
which is those same statistics.
"""
from __future__ import annotations

import logging
import re
from pathlib import Path

import torch
from torch import nn

from .. import quant as Q
from ..config import TrainConfig
from ..krea2.loading import decode_latents, decode_latents_grad, encode_images, grad_vae  # noqa: F401 (same VAE)
from ..moss import loading as moss_loading
from ..moss import single_file as sf
from ..moss.loading import pad_embeds  # noqa: F401 (rows -> [B, S, D] and a [B, S] bool mask)
from . import model as M
from . import single_file as asf
from .model import AnimaTransformer

log = logging.getLogger("rulztrainer")

MAX_TOKENS = 512  # the DiT's text length; fixed whatever max_length says
HELPER_REPO = "circlestone-labs/Anima-Base-v1.0-Diffusers"  # tokenizer/ and t5_tokenizer/ (the Qwen3 config too)
HELPER_PATTERNS = ["tokenizer/*", "t5_tokenizer/*"]
REPO = "circlestone-labs/Anima"
HF_FILES = {  # cfg field -> the file inside a copy of REPO
    "transformer_file": "split_files/diffusion_models/anima-base-v1.0.safetensors",
    "text_encoder_file": "split_files/text_encoders/qwen_3_06b_base.safetensors",
    "vae_file": "split_files/vae/qwen_image_vae.safetensors",
}
# Named model files a path or repo id can stand for (case-insensitive; the DiT of the release, not a folder): the sampling
# model Anima Turbo, the alternate Turbo v1.2b, Base, and the community 2.9B. load_any_transformer downloads them, and
# comfy_files resolves a sample_model_path of one of these names to the local file before the run starts.
NAMED_FILES = {
    "circlestone-labs/anima": (REPO, "split_files/diffusion_models/anima-base-v1.0.safetensors"),
    "circlestone-labs/anima-turbo": (REPO, "split_files/diffusion_models/anima-turbo-v1.2.safetensors"),
    "circlestone-labs/anima-turbo-v1.2b": (REPO, "split_files/diffusion_models/anima-turbo-v1.2b.safetensors"),
    "gazingstars123/anima-2.9b": ("Gazingstars123/Anima-2.9B", "Anima-2.9B-preview-v1.safetensors"),
}
QWEN_PAD = 151643
T5_EOS = 1

# Qwen3 0.6B as Anima uses it (Anima-Base-v1.0-Diffusers text_encoder/config.json), spelled out: that file stores
# rope_theta under rope_parameters (transformers 5), which older transformers ignore and fall back to 10000 - a
# different text encoding from position 1 on.
QWEN3_06B = dict(vocab_size=151936, hidden_size=1024, intermediate_size=3072, num_hidden_layers=28,
                 num_attention_heads=16, num_key_value_heads=8, head_dim=128, hidden_act="silu",
                 max_position_embeddings=32768, rms_norm_eps=1e-6, rope_theta=1000000.0, attention_bias=False,
                 tie_word_embeddings=False, use_sliding_window=False)

# quantize the blocks' attention and MLP projections only; the AdaLN modulation, embedders, final layer, adapter and
# norms stay in bf16 (anima.model.FULL_PRECISION)
QUANT_FILTER = lambda name: name.startswith("blocks.") and not M.matches(name, M.FULL_PRECISION)  # noqa: E731
# "auto" by the GPU memory the model will live in (all GPUs of a model split). The DiT is 4.2 GB in bf16; Fizgig measured
# a rank-16 run at 1 MP with previews (gradient checkpointing): bf16 5.7 GB, INT8 4.0, NF4 3.5. So bf16 from 12 GB,
# int8 from 8 GB, else nvfp4 (thresholds scaled from those peaks, not measured here)
AUTO_BF16_FROM_GB, AUTO_INT8_FROM_GB = 12, 8


def resolve_quant(quant: str, devices) -> str:
    """`auto`: bf16 with 12 GB+, int8 from 8 GB, else nvfp4, counting the memory of every GPU the model is split over. A
    model loaded on the CPU (a sampling model) is sized for the smallest GPU, where it will run."""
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
    fmt = "none" if total >= AUTO_BF16_FROM_GB else "int8" if total >= AUTO_INT8_FROM_GB else "nvfp4"
    if fmt != "none":
        log.info("Anima transformer: auto quantization -> %s for %.0f GB (%s)", fmt, total, where)
    return fmt


# ---------------------------------------------------------------- transformer


def _shape(v) -> tuple:
    return tuple(v.orig_shape if isinstance(v, Q.QuantWeight) else v.shape)


def config_from_state(state: dict) -> dict:
    """AnimaTransformer options from a facade-named (maybe quantized) state dict: the sizes the weights fix. Everything
    the released models share (rope extrapolation, patch size, ...) stays at ANIMA_CONFIG's values."""
    patch_w = _shape(state["x_embedder.proj.1.weight"])
    dim = patch_w[0]
    head_dim = _shape(state["blocks.0.self_attn.q_norm.weight"])[0]
    cfg = dict(model_channels=dim, num_blocks=M.block_count(state), num_heads=dim // head_dim,
               in_channels=patch_w[1] // (M.PATCH * M.PATCH) - 1,
               mlp_ratio=_shape(state["blocks.0.mlp.layer1.weight"])[0] / dim,
               crossattn_emb_channels=_shape(state["blocks.0.cross_attn.k_proj.weight"])[1],
               adaln_lora_dim=_shape(state["blocks.0.adaln_modulation_self_attn.1.weight"])[0])
    vocab, target = _shape(state["llm_adapter.embed.weight"])
    a_model = _shape(state["llm_adapter.blocks.0.self_attn.q_proj.weight"])[0]
    a_head = _shape(state["llm_adapter.blocks.0.self_attn.q_norm.weight"])[0]
    layers = 0
    while f"llm_adapter.blocks.{layers}.mlp.0.weight" in state:
        layers += 1
    cfg.update(adapter_vocab=vocab, adapter_model_dim=a_model, adapter_heads=a_model // a_head, adapter_layers=layers,
               adapter_source_dim=_shape(state["llm_adapter.blocks.0.cross_attn.k_proj.weight"])[1])
    if target != cfg["crossattn_emb_channels"]:
        raise ValueError(f"the adapter writes {target} features but the blocks read {cfg['crossattn_emb_channels']}")
    return cfg


def build_transformer(state: dict, device, quant: str = "auto", dtype=torch.bfloat16, quant_devices=None,
                      name: str = "", overrides: dict | None = None) -> AnimaTransformer:
    """A frozen AnimaTransformer from a facade-named state dict (consumed). overrides: options for a model that is not
    the released size (tests). The file name says Turbo (distilled: it samples without guidance)."""
    config = {**config_from_state(state), **(overrides or {})}
    with torch.device("meta"):
        model = AnimaTransformer(**config)
    asf.check_keys(state, model.state_dict().keys())  # strict: a ValueError that lists what differs
    if quant == "auto" and not any(isinstance(v, Q.QuantWeight) for v in state.values()):
        quant = resolve_quant("auto", quant_devices or device)
    sf.install_state(model, state, quant, dtype, ignore_missing=("inv_freq",), quant_filter=QUANT_FILTER,
                     **sf.quant_target(device, quant_devices))
    model = model.to(device).eval().requires_grad_(False)
    model.is_distilled = "turbo" in name.lower()
    log.info("Loaded Anima transformer from %s: %d blocks, dim %d, %s, quant=%s", name or "state", config["num_blocks"],
             config["model_channels"], "Turbo (distilled)" if model.is_distilled else "Base", quant)
    return model


def load_transformer_file(path: str | Path, device, quant: str = "auto", dtype=torch.bfloat16, quant_devices=None,
                          overrides: dict | None = None) -> AnimaTransformer:
    """An Anima DiT .safetensors file (either prefix; bf16, the 28-block Base / Turbo or the 40-block 2.9B). fp8 files and
    other formats are refused (anima.single_file.load_state)."""
    state = asf.load_state(path, dtype)
    return build_transformer(state, device, quant, dtype, quant_devices, Path(path).name, overrides)


def _find_dit(folder: Path) -> Path:
    """The DiT file of a folder: a split_files/diffusion_models/ copy of the Anima repo, a diffusion_models/ folder, or a
    folder holding the file."""
    for sub in ("split_files/diffusion_models", "diffusion_models", ""):
        where = folder / sub
        cands = sorted(c for c in where.iterdir() if c.is_file() and c.name.lower().startswith("anima")
                       and c.suffix.lower() == ".safetensors") if where.is_dir() else []
        base = [c for c in cands if "base" in c.name.lower()]
        if base or cands:
            return (base or cands)[0]
    raise FileNotFoundError(f"No anima*.safetensors under {folder}: point at the file itself "
                            "(anima-base-v1.0.safetensors)")


def load_any_transformer(path: str, device, quant: str = "auto", models_dir: str = "models") -> AnimaTransformer:
    """A sampling model from a single .safetensors file, a folder with the Anima files (Base preferred), or the repo id
    circlestone-labs/Anima (its anima-base-v1.0.safetensors, about 4.2 GB, is downloaded)."""
    p = Path(path).expanduser()
    if p.is_file():
        return load_transformer_file(p, device, quant)
    if p.is_dir():
        return load_transformer_file(_find_dit(p), device, quant)
    named = named_file(path)
    if named is not None:
        return load_transformer_file(_download(named[0], named[1], "the Anima DiT"), device, quant)
    return load_transformer_file(_download(path, HF_FILES["transformer_file"], "the Anima DiT"), device, quant)


def named_file(name: str) -> tuple[str, str] | None:
    """(repo, file) of a named release file (NAMED_FILES: Base, Turbo, Turbo v1.2b, 2.9B) that `name` spells, else None. A
    local file or folder of the same name is not one."""
    key = str(name or "").strip().replace("\\", "/").rstrip("/").lower()
    return NAMED_FILES.get(key)


def sampling_transformer_file(sample_model_path: str, models_dir: str = "models") -> Path | None:
    """The DiT file a sampling model (sample_model_path) is: the file itself, the Anima file in a folder, or a named release
    file that is already downloaded (nothing is fetched here). None when it is not on this machine."""
    p = Path(str(sample_model_path)).expanduser()
    try:
        if p.is_file():
            return p
        if p.is_dir():
            return _find_dit(p)
    except (OSError, FileNotFoundError):
        return None
    named = named_file(sample_model_path)
    if named is None:
        return None
    copy = Path(models_dir) / str(sample_model_path).strip().replace("\\", "/").rstrip("/").replace("/", "__")
    try:  # (a copy resolve_model_dir laid out, when the same name was a model_path here)
        if copy.is_dir():
            return _find_dit(copy)
    except (OSError, FileNotFoundError):
        pass
    try:
        from huggingface_hub import try_to_load_from_cache

        found = try_to_load_from_cache(named[0], named[1])
    except Exception:  # noqa: BLE001
        return None
    return Path(found) if isinstance(found, (str, Path)) else None


def block_count_of_config(cfg: TrainConfig) -> int:
    """The training model's block count: its DiT file's header when that file is on this machine, else 28 (40 for a name
    that says 2.9B)."""
    path = local_transformer_path(cfg)
    if path is not None:
        try:
            return asf.block_count_of_file(path)
        except (OSError, ValueError):
            pass
    return 40 if re.search(r"2[._-]?9b", model_name_of_config(cfg).lower()) else M.ANIMA_CONFIG["num_blocks"]


def model_name_of_config(cfg: TrainConfig) -> str:
    """The name of the DiT the config trains: its own file in files mode, else the repo id or folder (a transformer_file
    left over from an earlier files-mode setup is not read in hf mode, so it does not name the model either)."""
    if cfg.model_source == "files" and cfg.transformer_file:
        return str(cfg.transformer_file)
    return str(cfg.model_path or "")


_BLOCK_KEY = re.compile(r"(?:^|[._])blocks[._](\d+)(?=[._])")


def lora_keys_problem(keys, n_blocks: int) -> str | None:
    """Why a LoRA file with these tensor names cannot go on an Anima model of `n_blocks` blocks, or None: any layer of the
    LLM adapter (its output is baked into the cached text, so a LoRA there would do nothing in a render and train against a
    context that is not the one it is used with), or blocks past the model's (a LoRA trained on Anima 2.9B has 40)."""
    keys = list(keys)
    if any("llm_adapter" in k for k in keys):
        return ("it has layers of the LLM adapter (llm_adapter), which an Anima LoRA never touches: the adapter's output "
                "is cached with the text, so a LoRA on it cannot work here")
    top = max((int(m.group(1)) for k in keys for m in [_BLOCK_KEY.search(k)] if m), default=-1)
    if top >= n_blocks:
        made = "Anima 2.9B (40 blocks)" if top >= M.ANIMA_CONFIG["num_blocks"] else f"a model with {top + 1} blocks"
        return (f"it has layers up to block {top}, but this Anima model has {n_blocks} blocks (0-{n_blocks - 1}): "
                f"trained on {made}; load it on that model, not on this one")
    return None


def _download(repo_id: str, filename: str, label: str) -> Path:
    from ..downloads import ensure_hf_file

    return ensure_hf_file(repo_id, filename, label)


# ---------------------------------------------------------------- tokenizers


def resolve_helper_dir(tokenizer_path: str = "", models_dir: str = "models") -> Path:
    """The folder holding tokenizer/ (Qwen) and t5_tokenizer/tokenizer.json: the given one (tokenizer_path, a copy of
    HELPER_REPO or its tokenizer parts), else HELPER_REPO's snapshot from the Hugging Face cache, downloaded (a few MB)
    only when it is not cached."""
    if tokenizer_path:
        p = Path(tokenizer_path).expanduser()
        if (p / "t5_tokenizer" / "tokenizer.json").is_file() and (p / "tokenizer").is_dir():
            return p
        raise FileNotFoundError(f"{p} has no tokenizer/ and t5_tokenizer/tokenizer.json (the helper files of "
                                f"{HELPER_REPO})")
    from ..downloads import ensure_hf_snapshot

    snap = Path(ensure_hf_snapshot(HELPER_REPO, "the Anima tokenizers", allow_patterns=HELPER_PATTERNS))
    if not ((snap / "t5_tokenizer" / "tokenizer.json").is_file() and (snap / "tokenizer").is_dir()):
        # a snapshot cached by another run of this repo (the Qwen tokenizer alone, say): fetch the rest, a few MB
        from huggingface_hub import snapshot_download

        snap = Path(snapshot_download(HELPER_REPO, allow_patterns=HELPER_PATTERNS))
    return snap


def load_t5_tokenizer(helper_dir: Path):
    """The T5 vocabulary straight from its tokenizer.json (its post-processor appends </s>): the repo's
    tokenizer_config.json is written by a newer transformers than some installs and does not load there."""
    from transformers import PreTrainedTokenizerFast

    return PreTrainedTokenizerFast(tokenizer_file=str(Path(helper_dir) / "t5_tokenizer" / "tokenizer.json"),
                                   eos_token="</s>", pad_token="<pad>", unk_token="<unk>")


def load_qwen_tokenizer(helper_dir: Path):
    from transformers import AutoTokenizer

    return AutoTokenizer.from_pretrained(str(Path(helper_dir) / "tokenizer"))


def get_tokenizer(cfg: TrainConfig, model_dir: Path | None = None):
    """The T5 tokenizer: the cached rows are T5 tokens (one per row), which is what prompt_tokens counts."""
    return load_t5_tokenizer(resolve_helper_dir(cfg.tokenizer_path, cfg.models_dir))


def prompt_tokens(tokenizer, prompt: str, max_length: int = MAX_TOKENS) -> tuple[str, list, int, int]:
    """The prompt (raw: no template) with its T5 token offsets, the </s> included (it has no span), cut where
    encode_prompts cuts it (512 whatever `max_length` says); the cache keeps exactly these rows."""
    tok = getattr(tokenizer, "tokenizer", tokenizer)
    offsets = tok(prompt, return_offsets_mapping=True, truncation=True, max_length=MAX_TOKENS)["offset_mapping"]
    offsets = [tuple(o) for o in offsets] or [(0, 0)]
    return prompt, offsets, 0, len(offsets)


# ---------------------------------------------------------------- text encoder (Qwen3 0.6B + the LLM adapter)


class AnimaTextEncoder(nn.Module):
    """Qwen3 0.6B (fp32) and the LLM adapter (bf16, read from a DiT file), with the Qwen and T5 tokenizers. `fingerprint`
    names the adapter's weights (the cache tag). One module, so moving it to a device or to meta moves both."""

    def __init__(self, model: nn.Module, adapter: nn.Module, qwen_tokenizer, t5_tokenizer, fingerprint: str = ""):
        super().__init__()
        self.model = model
        self.adapter = adapter
        self.qwen_tokenizer = qwen_tokenizer
        self.t5_tokenizer = t5_tokenizer
        self.fingerprint = fingerprint

    def get_input_embeddings(self) -> nn.Module:
        return self.model.get_input_embeddings()


def build_qwen3(state: dict, config: dict | None = None, dtype=torch.float32) -> nn.Module:
    """Qwen3Model from `state` (a file's tensors: `model.` stripped, lm_head ignored, consumed), in `dtype`, on the CPU.
    config: Qwen3Config options over QWEN3_06B's (tests)."""
    from transformers import Qwen3Config, Qwen3Model

    cfg = Qwen3Config(**{**QWEN3_06B, **(config or {})})
    sd = {(k[len("model."):] if k.startswith("model.") else k): v for k, v in state.items()
          if not k.startswith("lm_head.")}
    state.clear()
    with torch.device("meta"):
        model = Qwen3Model(cfg)
    sd = {k: (v.to(dtype) if v.is_floating_point() else v) for k, v in sd.items()}
    missing, unexpected = model.load_state_dict(sd, strict=False, assign=True)
    missing = [k for k in missing if not k.endswith("inv_freq")]
    if missing or unexpected:
        raise ValueError(f"the Qwen3 0.6B file does not match: missing {missing[:5]}, unexpected {unexpected[:5]}")
    import inspect

    rot_cls = type(model.rotary_emb)  # its buffers were made on the meta device: build it again for real
    kwargs = {"device": "cpu"} if "device" in inspect.signature(rot_cls.__init__).parameters else {}
    model.rotary_emb = rot_cls(config=cfg, **kwargs)
    for name, p in model.named_parameters():
        if p.device.type == "meta":
            raise ValueError(f"Qwen3 parameter {name} was not loaded")
    return model.eval().requires_grad_(False)


def _read_plain_state(path: str | Path) -> dict:
    from safetensors import safe_open

    out = {}
    with safe_open(str(path), "pt") as f:
        for k in f.keys():
            out[k] = f.get_tensor(k)
    return out


def _place(module: nn.Module, device: str) -> nn.Module:
    """device "auto": the GPU with the most free memory when the encoder fits there with room to spare, else the CPU
    (it is 2.8 GB; the fp32 forward on the CPU takes a few seconds per batch); otherwise that device."""
    if device != "auto":
        return module.to(device)
    size = sum(p.numel() * p.element_size() for p in module.parameters())
    if torch.cuda.is_available():
        best = None
        for i in range(torch.cuda.device_count()):
            free, _ = torch.cuda.mem_get_info(i)
            if free > size * 1.2 + 1.0 * 2**30 and (best is None or free > best[0]):
                best = (free, i)
        if best is not None:
            log.info("Text encoder (%.1f GB) placed on cuda:%d", size / 2**30, best[1])
            return module.to(f"cuda:{best[1]}")
    log.info("Text encoder (%.1f GB) stays on the CPU", size / 2**30)
    return module


def load_text_encoder_file(te_path: str | Path, dit_path: str | Path, device: str = "auto", quant: str = "auto",
                           tokenizer_path: str = "", models_dir: str = "models") -> AnimaTextEncoder:
    """Qwen3 0.6B from qwen_3_06b_base.safetensors (fp32) + the adapter from the DiT file (bf16) + both tokenizers."""
    if quant not in ("auto", "none"):
        log.info("text_encoder_quant %s is ignored: Anima's 0.6B text encoder stays in fp32", quant)
    state = _read_plain_state(te_path)
    if not any(k.endswith("layers.0.self_attn.q_proj.weight") for k in state):
        raise ValueError(f"{Path(te_path).name} is not a Qwen3 text encoder")
    embed = state.get("model.embed_tokens.weight", state.get("embed_tokens.weight"))
    if embed is not None and int(embed.shape[-1]) != QWEN3_06B["hidden_size"]:
        raise ValueError(f"{Path(te_path).name} is not Qwen3 0.6B (width {int(embed.shape[-1])}; Anima reads "
                         f"{QWEN3_06B['hidden_size']})")
    qwen = build_qwen3(state)
    adapter = M.build_adapter().to(torch.bfloat16)
    adapter.load_state_dict(asf.load_adapter_state(dit_path), strict=True)
    adapter.eval().requires_grad_(False)
    helper = resolve_helper_dir(tokenizer_path, models_dir)
    te = AnimaTextEncoder(qwen, adapter, load_qwen_tokenizer(helper), load_t5_tokenizer(helper),
                          asf.adapter_fingerprint(dit_path))
    te = _place(te, device)
    if next(te.adapter.parameters()).device.type == "cpu":
        # bf16 matmuls on the CPU die with an illegal instruction on some CPUs (seen on a GitHub Windows runner): the
        # adapter (about 100M weights) runs in fp32 there, on the file's bf16 values; its output is rounded to bf16 as on a GPU
        te.adapter.float()
    return te


@torch.no_grad()
def encode_prompts(text_encoder: AnimaTextEncoder, tokenizer, prompts: list[str],
                   max_length: int = MAX_TOKENS) -> list[torch.Tensor]:
    """The DiT's text context for each prompt: [Lt, 1024] bf16 on the CPU, Lt = the prompt's T5 tokens with the </s> (at
    most 512; `max_length` does not change that cap). Per prompt: the Qwen ids without special tokens (empty: the pad
    token, <|endoftext|>), Qwen3's last hidden state, the T5 ids (empty: just </s>), then the adapter on the two. The Qwen forward is
    batched (right-padded and masked: a causal model's real tokens never see the padding); the adapter runs one prompt
    at a time, so its rows never depend on the batch."""
    qtok = text_encoder.qwen_tokenizer
    t5 = tokenizer if tokenizer is not None else text_encoder.t5_tokenizer
    q_rows = [list(qtok(p, add_special_tokens=False, truncation=True, max_length=MAX_TOKENS).input_ids) or [QWEN_PAD]
              for p in prompts]
    t5_rows = [list(t5(p, truncation=True, max_length=MAX_TOKENS).input_ids) or [T5_EOS] for p in prompts]
    n = max(len(r) for r in q_rows)
    ids = torch.full((len(q_rows), n), QWEN_PAD, dtype=torch.long)  # (<|endoftext|>; padding is masked)
    mask = torch.zeros(len(q_rows), n, dtype=torch.long)
    for i, r in enumerate(q_rows):
        ids[i, : len(r)] = torch.tensor(r, dtype=torch.long)
        mask[i, : len(r)] = 1
    qdev = text_encoder.model.get_input_embeddings().weight.device
    hidden = text_encoder.model(input_ids=ids.to(qdev), attention_mask=mask.to(qdev), use_cache=False).last_hidden_state
    adev = next(text_encoder.adapter.parameters()).device
    adtype = next(text_encoder.adapter.parameters()).dtype
    out = []
    for i, (q, t) in enumerate(zip(q_rows, t5_rows)):
        src = hidden[i: i + 1, : len(q)].to(adev, torch.bfloat16).to(adtype)  # the DiT file's own dtype for it
        ctx = M.adapter_context(text_encoder.adapter, src, None, torch.tensor([t], dtype=torch.long, device=adev))
        out.append(ctx[0].to(torch.bfloat16).cpu().clone())
    return out


def encode_prompt(text_encoder, tokenizer, prompt: str, max_length: int = MAX_TOKENS) -> torch.Tensor:
    return encode_prompts(text_encoder, tokenizer, [prompt], max_length)[0]


# ---------------------------------------------------------------- download / config-driven entry points


def resolve_model_dir(model_path: str, models_dir: str = "models") -> Path:
    """A local folder holding the repo's split_files/ layout for a repo id or path; downloads the three files the trainer
    reads (about 5.7 GB) when it is a repo id. The community's Anima 2.9B (Gazingstars123/Anima-2.9B) holds only its DiT: it
    goes into the same layout beside Anima's own text encoder and VAE (about 7.0 GB in all)."""
    p = Path(model_path).expanduser()
    if p.is_dir():
        return p.resolve()
    local = Path(models_dir) / model_path.replace("/", "__")
    named = named_file(model_path)
    from huggingface_hub import hf_hub_download, snapshot_download

    if named is not None and named[1] != HF_FILES["transformer_file"]:
        # (2.9B: its DiT from its repo, the rest from Anima's; Turbo: a name, not a repo of its own, so its DiT from Anima's)
        wanted = [(named[0], named[1], local / "split_files" / "diffusion_models"),
                  (REPO, HF_FILES["text_encoder_file"], local), (REPO, HF_FILES["vae_file"], local)]
        if all((dest / (Path(f).name if dest.name == "diffusion_models" else f)).is_file() for _, f, dest in wanted):
            return local.resolve()
        log.info("Downloading %s to %s (the DiT, and Anima's text encoder and VAE)...", model_path, local)
        for repo, filename, dest in wanted:
            hf_hub_download(repo, filename, local_dir=str(dest))
        return local.resolve()
    if all((local / rel).is_file() for rel in HF_FILES.values()):
        return local.resolve()
    log.info("Downloading %s to %s (the DiT, text encoder and VAE, about 5.7 GB)...", model_path, local)
    snapshot_download(model_path, local_dir=str(local), allow_patterns=list(HF_FILES.values()))
    return local.resolve()


def _file_for(cfg: TrainConfig, model_dir: Path | None, field: str, what: str) -> Path:
    """The component's file: the config's own (model_source files) or the one in the downloaded repo copy."""
    if moss_loading._use_file(cfg, field):
        moss_loading._check_files(cfg, field)
        return Path(getattr(cfg, field))
    if model_dir is None:
        raise ValueError(f"No {what} file is set and no Hugging Face model to take it from: set the file (model "
                         f"source 'files') or the {REPO} repo id / a folder with its split_files/")
    path = Path(model_dir) / HF_FILES[field]
    if field == "transformer_file" and not path.is_file():  # (a folder with another DiT in it: the 2.9B's file)
        try:
            return _find_dit(Path(model_dir))
        except FileNotFoundError:
            pass
    if not path.is_file():
        raise FileNotFoundError(f"{path} does not exist: {model_dir} has no {HF_FILES[field]}")
    return path


def resolve_for_config(cfg: TrainConfig) -> Path | None:
    """Download / locate the repo copy when any component comes from it (single files cover the rest)."""
    if cfg.model_source == "files" and all(getattr(cfg, f) for f in HF_FILES):
        return None
    return resolve_model_dir(cfg.model_path, cfg.models_dir)


def get_transformer(cfg: TrainConfig, model_dir: Path | None, device: str | None = None) -> AnimaTransformer:
    path = _file_for(cfg, model_dir, "transformer_file", "diffusion model")
    if cfg.multi_gpu == "model_split" and device is None:
        # the trainer splits it right after loading: stay on the CPU and size "auto" for all the split GPUs
        from ..multigpu import parse_devices

        gpus = parse_devices(cfg.devices, cfg.device)
        return load_transformer_file(path, "cpu", cfg.transformer_quant, quant_devices=gpus)
    with sf.quantize_staged_on(sf.staging_gpu(cfg, device)):  # block swap: quantized on the GPU, kept in RAM
        return load_transformer_file(path, device or cfg.device, cfg.transformer_quant)


def get_vae(cfg: TrainConfig, model_dir: Path | None):
    from ..krea2 import single_file as ksf

    return ksf.load_vae_file(_file_for(cfg, model_dir, "vae_file", "VAE"), cfg.device)


def get_text_encoder(cfg: TrainConfig, model_dir: Path | None):
    """(AnimaTextEncoder, the T5 tokenizer). The adapter is read from the transformer file of the config."""
    te = load_text_encoder_file(_file_for(cfg, model_dir, "text_encoder_file", "text encoder"),
                                _file_for(cfg, model_dir, "transformer_file", "diffusion model"),
                                cfg.text_encoder_device, cfg.text_encoder_quant, cfg.tokenizer_path, cfg.models_dir)
    return te, te.t5_tokenizer


# ---------------------------------------------------------------- the text cache's tag


def local_transformer_path(cfg: TrainConfig) -> Path | None:
    """The DiT file the config reads, if it is on this machine now (nothing is downloaded): the config's own file in
    files mode, else the one in a local copy of the repo (a folder, or models/<repo>/ as resolve_model_dir lays it out).
    None when there is none."""
    try:
        if cfg.model_source == "files" and cfg.transformer_file:
            p = Path(cfg.transformer_file).expanduser()
            return p if p.is_file() else None
        if not cfg.model_path:
            return None
        p = Path(cfg.model_path).expanduser()
        for root in (p, Path(cfg.models_dir) / cfg.model_path.replace("/", "__")):
            if root.is_dir():
                try:
                    return _find_dit(root)
                except FileNotFoundError:
                    pass
    except OSError:  # (a name this OS cannot take as a path)
        return None
    return None


def text_cache_tag(cfg: TrainConfig) -> str:
    """The text cache's tag for this config: `_` + the fingerprint of the LLM adapter in the config's DiT file (the cache
    holds the adapter's output, so another adapter's rows must not be read: Anima Turbo's differs from Base's). A DiT
    file that is not on this machine yet (a repo id that is downloaded at the start) or not readable gets `_r` + a hash
    of the model path, a tag no fingerprint can equal; its caches are encoded again once the file is there."""
    path = local_transformer_path(cfg)
    if path is not None:
        try:
            return "_" + asf.adapter_fingerprint(path)
        except (OSError, ValueError):
            pass
    import hashlib

    return "_r" + hashlib.sha256(model_name_of_config(cfg).encode("utf-8")).hexdigest()[:11]
