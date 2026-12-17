"""Load Ostris MGIT from its one checkpoint file, and encode.

    ostris/ostris_mgit_preview
        ostris_mgit_preview.safetensors   (17 GB, bf16; config.json's weights_file names it)
            model.language_model.layers / norm, model.code_*   the transformer (mgit.model)
            model.language_model.embed_tokens                  the table of prompt tokens ("the text encoder" here)
            tokenizer_di.*                                     the image tokenizer ("the VAE", mgit.tokenizer)
            model.visual.*, model.final_layer2.*, ...          not read (SKIPPED)
        tokenizer/                        the prompt tokenizer (HiDream-O1's: Qwen3-VL's with <|boi_token|>)

Each part reads only its own tensors (safetensors maps the file), so the three together read the file once. Every size
comes from the tensor shapes: these weights are a preview and will change.

Text: MGIT has no text encoder of its own. A prompt is cut at 256 of its tokens, put through the chat template as one
user turn with the generation prompt, and ends with <|boi_token|>; the rows of the token table enter the transformer's
blocks, which run them. The cache holds those rows, [L, 4096] bf16. (ai-toolkit's get_prompt_embeds, Copyright Ostris,
MIT.)

Latents: the picture's codes, [B, 8, H/16, W/16] float32 whole numbers. Never bf16 (mgit.codes).
"""
from __future__ import annotations

import hashlib
import json
import logging
import struct
from pathlib import Path

import torch
from torch import nn

from ..moss import loading as moss_loading
from ..moss import single_file as sf
from ..moss.loading import pad_embeds  # noqa: F401 (rows -> [B, S, D] and a [B, S] bool mask, right padded)
from . import model as M
from . import tokenizer as T
from .codes import check_codes
from .model import MGITTransformer
from .tokenizer import LatentDI, from_house, to_house

log = logging.getLogger("rulztrainer")

REPO = "ostris/ostris_mgit_preview"
WEIGHTS_FILE = "ostris_mgit_preview.safetensors"
BOI_TOKEN = "<|boi_token|>"  # ends every prompt
MAX_TOKENS = 256  # a prompt's own tokens (without the chat template): the length the model was trained at
TOKENIZER_PREFIX = "tokenizer_di."
EMBED_KEY = "model.language_model.embed_tokens.weight"
# the file's names -> the facade's (mgit.model)
RENAMES = (("model.language_model.", ""), ("model.", ""))
# tensors nothing here reads: the vision tower (picture prompts), the training losses' heads, the parent model's ends
SKIPPED = ("model.visual.", "model.final_layer2.", "model.repa_head.", "model.x_embedder.", "model.t_embedder1.",
           "lm_head.")
CODE_VALUES = ("model.code_levels", "model.code_groups")  # read as values: the model keeps them as plain ints
FINGERPRINT_CHARS = 12
_MAX_HEADER = 100 * 1024 * 1024  # safetensors' own limit

# quantize the blocks' attention and MLP projections only; code_in, code_proj, code_head and the norms stay in bf16
QUANT_FILTER = lambda name: name.startswith("layers.") and name.endswith("_proj")  # noqa: E731
# "auto" by the GPU memory the model will live in (all GPUs of a model split). Measured peaks on an RTX 5090 (rank 16, 1
# MP, batch 1, every block checkpointed, feature loss, previews and probes included): bf16 19.2, int8 12.2, nvfp4 9.2 GB
AUTO_BF16_FROM_GB, AUTO_INT8_FROM_GB = 22, 14


# ---------------------------------------------------------------- the checkpoint file


def _read_header(path: Path) -> tuple[dict[str, dict], int]:
    """(the safetensors header without its metadata, where the tensors' bytes start)"""
    with open(path, "rb") as f:
        head = f.read(8)
        n = struct.unpack("<Q", head)[0] if len(head) == 8 else -1
        if path.suffix.lower() != ".safetensors" or not 0 < n < _MAX_HEADER:
            raise ValueError(f"{path.name} is not a .safetensors file: Ostris MGIT is read from {WEIGHTS_FILE}")
        header = json.loads(f.read(n).decode("utf-8"))
    header.pop("__metadata__", None)
    return header, 8 + n


def read_header(path: str | Path) -> dict[str, dict]:
    """{tensor name: {"dtype", "shape", "data_offsets"}} of a file, without reading the weights."""
    return _read_header(Path(path))[0]


def looks_like_mgit(keys) -> bool:
    """Do these tensor names look like an Ostris MGIT checkpoint (its code layers, which no other family has)?"""
    keys = set(keys)
    return {"model.code_in.weight", "model.code_proj.weight", "model.code_head.weight"} <= keys


def is_mgit_file(path: str | Path) -> bool:
    try:
        return looks_like_mgit(read_header(path))
    except (OSError, ValueError):
        return False


def facade_name(key: str) -> str | None:
    """The transformer's name for a tensor of the file, None for one it does not hold."""
    if key.startswith(SKIPPED) or key.startswith(TOKENIZER_PREFIX) or key in CODE_VALUES or key == EMBED_KEY:
        return None
    for old, new in RENAMES:
        if key.startswith(old):
            return new + key[len(old):]
    return key  # (a stranger: reported as unexpected)


def _check_file(path: Path) -> dict[str, dict]:
    header = read_header(path)
    if not looks_like_mgit(header):
        raise ValueError(f"{path.name} is not an Ostris MGIT checkpoint (it has no model.code_in / code_proj / "
                         "code_head)")
    low = sorted({v["dtype"] for k, v in header.items() if facade_name(k) and v["dtype"] not in ("BF16", "F32")})
    if low or any(k.endswith((".comfy_quant", ".weight_scale")) for k in header):
        raise ValueError(f"{path.name} stores quantized or low-precision weights ({', '.join(low) or 'ComfyUI quant'})"
                         f": training reads the bf16 file ({WEIGHTS_FILE}) and quantizes it itself")
    return header


def _read(path: Path, wanted) -> dict[str, torch.Tensor]:
    """The file's tensors whose name `wanted` gives a new name for, under that name, on the CPU (mapped, not copied)."""
    from safetensors import safe_open

    out = {}
    with safe_open(str(path), "pt") as f:
        for k in f.keys():
            name = wanted(k)
            if name is not None:
                out[name] = f.get_tensor(k)
    return out


def _tokenizer_name(key: str) -> str | None:
    return key[len(TOKENIZER_PREFIX):] if key.startswith(TOKENIZER_PREFIX) else None


def tokenizer_config(path: str | Path) -> T.LatentDIConfig | None:
    """The image tokenizer's sizes from the file's header and two small tensors; None when the file has none."""
    shapes = {_tokenizer_name(k): tuple(v["shape"]) for k, v in read_header(path).items() if _tokenizer_name(k)}
    if "quantizer._levels" not in shapes:
        return None
    small = _read(Path(path), lambda k: k if k.startswith(TOKENIZER_PREFIX + "quantizer.") else None)
    return T.config_from_shapes(shapes, small[TOKENIZER_PREFIX + "quantizer._levels"],
                                small[TOKENIZER_PREFIX + "quantizer._basis"])


_FINGERPRINTS: dict[tuple, str] = {}


def tokenizer_fingerprint(path: str | Path) -> str:
    """12 hex characters of a SHA-256 over the stored bytes of everything that turns a picture into codes
    (tokenizer_di.tae.encoder / encoder / quantizer, about 30 MB), each after its name, dtype and shape: codes made by
    another tokenizer are other pictures. Nothing else of the file is read. Cached per path, size and time."""
    p = Path(path)
    st = p.stat()
    key = (str(p.resolve()), st.st_size, st.st_mtime_ns)
    if key not in _FINGERPRINTS:
        header, base = _read_header(p)
        parts = tuple(TOKENIZER_PREFIX + s for s in ("tae.encoder.", "encoder.", "quantizer.", "attn_window"))
        entries = sorted((k, v) for k, v in header.items() if k.startswith(parts))
        if not entries:
            raise ValueError(f"{p.name} has no image tokenizer ({TOKENIZER_PREFIX}*)")
        h = hashlib.sha256()
        with open(p, "rb") as f:
            for name, info in entries:
                h.update(f"{name}|{info['dtype']}|{tuple(info['shape'])}\n".encode("utf-8"))
                start, end = info["data_offsets"]
                f.seek(base + start)
                data = f.read(end - start)
                if len(data) != end - start:
                    raise ValueError(f"{p.name} is truncated: {name} is cut short")
                h.update(data)
        _FINGERPRINTS[key] = h.hexdigest()[:FINGERPRINT_CHARS]
    return _FINGERPRINTS[key]


_ROWS_APART = 16  # the word table is 1.2 GB: every 16th row tells one table from another


def words_fingerprint(path: str | Path) -> str:
    """12 hex characters of a SHA-256 over the word table's dtype, shape and every 16th row (about 80 MB): the text cache
    holds rows of that table, and a retrained checkpoint has other ones. Cached per path, size and time."""
    p = Path(path)
    st = p.stat()
    key = ("words", str(p.resolve()), st.st_size, st.st_mtime_ns)
    if key not in _FINGERPRINTS:
        header, base = _read_header(p)
        info = header.get(EMBED_KEY)
        if info is None:
            raise ValueError(f"{p.name} has no {EMBED_KEY}: not a complete Ostris MGIT checkpoint")
        start, end = info["data_offsets"]
        row = (end - start) // max(1, info["shape"][0])
        h = hashlib.sha256(f"{info['dtype']}|{tuple(info['shape'])}\n".encode("utf-8"))
        with open(p, "rb") as f:
            for i in range(0, info["shape"][0], _ROWS_APART):
                f.seek(base + start + i * row)
                h.update(f.read(row))
        _FINGERPRINTS[key] = h.hexdigest()[:FINGERPRINT_CHARS]
    return _FINGERPRINTS[key]


def text_cache_tag(cfg) -> str:
    """The text cache's tag for this config: `_` + the fingerprint of the checkpoint's word table. A checkpoint that is
    not on this machine yet (a repo id, downloaded at the start) gets `_r` + a hash of its name, which no fingerprint can
    equal; what was cached under it is encoded again once the file is there (as Anima's, anima.loading)."""
    path = local_weights_path(cfg)
    if path is not None:
        try:
            return "_" + words_fingerprint(path)
        except (OSError, ValueError):
            pass
    name = (cfg.transformer_file if moss_loading._use_file(cfg, "transformer_file") else cfg.model_path) or ""
    return "_r" + hashlib.sha256(name.encode("utf-8")).hexdigest()[:11]


def check_sample_model(cfg, path: str) -> None:
    """ValueError when the sampling model `path` reads prompts or writes pictures in another way than the model that
    trains: its previews are given the training checkpoint's word rows and decoded by its image tokenizer, so another
    table or other codes would come out as a wrong picture without an error. Nothing is downloaded for it: a file that is
    not here yet is checked when it has been loaded."""
    ours, theirs = local_weights_path(cfg), _local_file(path, cfg.models_dir)
    if ours is None or theirs is None or ours.resolve() == theirs.resolve():
        return
    for what, read in (("word table", words_fingerprint), ("image tokenizer", tokenizer_fingerprint)):
        if read(ours) != read(theirs):
            raise ValueError(f"The sampling model {theirs.name} has another {what} than the model that trains "
                             f"({ours.name}): previews would come out wrong. Leave the sampling model empty, or choose a "
                             "checkpoint of the same release")


# ---------------------------------------------------------------- finding and downloading it


def _named_weights(folder: Path) -> str | None:
    """The checkpoint's file name as the folder's config.json gives it (a newer release may rename the file)."""
    try:
        name = json.loads((folder / "config.json").read_text(encoding="utf-8")).get("weights_file")
    except (OSError, ValueError, AttributeError):
        return None
    ok = isinstance(name, str) and name.endswith(".safetensors") and Path(name).name == name and "\\" not in name
    return name if ok else None


def find_weights(folder: str | Path) -> Path:
    """The checkpoint in a folder: config.json's weights_file, WEIGHTS_FILE, or its only .safetensors file."""
    folder = Path(folder)
    for name in (_named_weights(folder), WEIGHTS_FILE):
        if name and (folder / name).is_file():
            return folder / name
    files = sorted(folder.glob("*.safetensors"))
    if len(files) != 1:
        raise FileNotFoundError(f"expected one Ostris MGIT .safetensors checkpoint in {folder}, found {len(files)}")
    return files[0]


def _has_tokenizer(folder: Path) -> bool:
    return (folder / "tokenizer_config.json").is_file() or (folder / "tokenizer.json").is_file()


def resolve_model_dir(model_path: str, models_dir: str = "models") -> Path:
    """The folder of a repo id or path (a path to the checkpoint file stays that file). A repo id is downloaded to
    models_dir: its checkpoint (about 17 GB), its tokenizer/ and config.json, nothing else."""
    if not model_path.strip():  # (an empty path would be the current folder)
        raise ValueError(f"No Ostris MGIT checkpoint is set: choose the file (model source 'files') or the {REPO} repo")
    p = Path(model_path).expanduser()
    if p.exists():
        return p.resolve()
    local = Path(models_dir) / model_path.replace("/", "__")
    try:
        find_weights(local)
        if _has_tokenizer(local / "tokenizer"):
            return local.resolve()
    except FileNotFoundError:
        pass
    from huggingface_hub import snapshot_download

    from ..downloads import _snapshot_download

    snapshot_download(model_path, local_dir=str(local), allow_patterns=["config.json", "tokenizer/*"])
    name = _named_weights(local) or WEIGHTS_FILE
    _snapshot_download(model_path, f"Ostris MGIT ({name}, about 17 GB)", allow_patterns=[name], local_dir=str(local))
    find_weights(local)  # (a repo without it: say so here)
    return local.resolve()


def resolve_for_config(cfg) -> Path | None:
    """The model folder (or file) of the config, downloaded when it is a repo id; None when transformer_file names the
    checkpoint (model source "files"), which holds every part."""
    if moss_loading._use_file(cfg, "transformer_file"):
        return None
    return resolve_model_dir(cfg.model_path, cfg.models_dir)


def weights_path(cfg, model_dir: Path | None) -> Path:
    """The checkpoint file the config reads."""
    if moss_loading._use_file(cfg, "transformer_file"):
        moss_loading._check_files(cfg, "transformer_file")
        return Path(cfg.transformer_file)
    if model_dir is None:
        raise ValueError(f"No Ostris MGIT checkpoint is set: choose the file (model source 'files') or the {REPO} repo")
    p = Path(model_dir)
    return p if p.is_file() else find_weights(p)


def local_weights_path(cfg) -> Path | None:
    """The checkpoint file the config reads if it is on this machine now (nothing is downloaded), else None."""
    if moss_loading._use_file(cfg, "transformer_file"):
        try:
            p = Path(cfg.transformer_file).expanduser()
            return p if p.is_file() else None
        except OSError:
            return None
    return _local_file(cfg.model_path, cfg.models_dir)


def _local_file(path: str, models_dir: str) -> Path | None:
    """The checkpoint file of a file, a folder or a downloaded repo id, None when it is not on this machine."""
    if not path:
        return None
    try:
        p = Path(path).expanduser()
        if p.is_file():
            return p
        for root in (p, Path(models_dir) / path.replace("/", "__")):
            if root.is_dir():
                try:
                    return find_weights(root)
                except FileNotFoundError:
                    pass
    except OSError:  # (a name this OS cannot take as a path)
        pass
    return None


# ---------------------------------------------------------------- the transformer


def resolve_quant(quant: str, devices) -> str:
    """`auto`: bf16 with 22 GB+, int8_convrot from 14 GB, else nvfp4, counting the memory of every GPU the model is
    split over. A model loaded on the CPU (a sampling model) is sized for the smallest GPU, where it will run."""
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
        log.info("Ostris MGIT transformer: auto quantization -> %s for %.0f GB (%s)", fmt, total, where)
    return fmt


def _check_pair(model: MGITTransformer, tok: T.LatentDIConfig | None, name: str) -> None:
    """The transformer and the image tokenizer of a file must speak the same codes (ai-toolkit's check)."""
    if tok is None:
        return
    if model.code_levels != tuple(tok.levels) or model.code_groups != tok.groups or tok.spatial_compression != 16:
        raise ValueError(f"{name}: the transformer's code layers are for levels {list(model.code_levels)} with "
                         f"{model.code_groups} codes per 16 px, its image tokenizer writes {list(tok.levels)} with "
                         f"{tok.groups} codes per {tok.spatial_compression} px")


def check_keys(have, want, name: str = "") -> None:
    """ValueError listing the tensors `have` lacks or has too many of against `want`."""
    missing, extra = sorted(set(want) - set(have)), sorted(set(have) - set(want))
    if missing or extra:
        raise ValueError(f"{name or 'the checkpoint'} does not fit Ostris MGIT: missing {len(missing)} "
                         f"{missing[:5]}, unexpected {len(extra)} {extra[:5]}")


def load_transformer_file(path: str | Path, device, quant: str = "auto", dtype=torch.bfloat16, quant_devices=None,
                          min_dim: int = 1024) -> MGITTransformer:
    """The frozen transformer of an Ostris MGIT checkpoint. dtype: bf16 (fp32 in tests); min_dim: the smallest side of a
    Linear that is quantized."""
    path = Path(path)
    if dtype not in (torch.bfloat16, torch.float32):
        raise ValueError(f"Ostris MGIT runs in bf16 (or fp32), not {dtype}: its activations overflow fp16")
    header = _check_file(path)
    if any(k not in header for k in CODE_VALUES):
        raise ValueError(f"{path.name} has no {' / '.join(CODE_VALUES)}: not a complete Ostris MGIT checkpoint")
    values = _read(path, lambda k: k if k in CODE_VALUES else None)
    shapes = {facade_name(k): tuple(v["shape"]) for k, v in header.items() if facade_name(k)}
    with torch.device("meta"):
        model = MGITTransformer(**M.config_from_shapes(shapes, values["model.code_levels"].tolist(),
                                                       int(values["model.code_groups"])))
    check_keys(shapes, model.state_dict().keys(), path.name)
    _check_pair(model, tokenizer_config(path), path.name)
    quant = resolve_quant(quant, quant_devices or device)
    state = {k: v.to(dtype) for k, v in _read(path, facade_name).items()}
    sf.install_state(model, state, quant, dtype, min_dim, quant_filter=QUANT_FILTER,
                     **sf.quant_target(device, quant_devices))
    model = model.to(device).eval().requires_grad_(False)
    log.info("Loaded Ostris MGIT from %s: %d blocks, dim %d, %d codes, quant=%s", path.name, len(model.layers),
             model.dim, model.codebook_size, quant)
    return model


def get_transformer(cfg, model_dir: Path | None, device: str | None = None) -> MGITTransformer:
    path = weights_path(cfg, model_dir)
    if cfg.multi_gpu == "model_split" and device is None:
        # the trainer splits it right after loading: stay on the CPU and size "auto" for all the split GPUs
        from ..multigpu import parse_devices

        return load_transformer_file(path, "cpu", cfg.transformer_quant,
                                     quant_devices=parse_devices(cfg.devices, cfg.device))
    with sf.quantize_staged_on(sf.staging_gpu(cfg, device)):  # block swap: quantized on the GPU, kept in RAM
        return load_transformer_file(path, device or cfg.device, cfg.transformer_quant)


def load_any_transformer(path: str, device, quant: str = "auto", models_dir: str = "models") -> MGITTransformer:
    """A sampling model from a checkpoint file, a folder that holds one, or a repo id (downloaded)."""
    found = resolve_model_dir(path, models_dir)
    return load_transformer_file(found if found.is_file() else find_weights(found), device, quant)


# ---------------------------------------------------------------- the image tokenizer ("VAE")


def load_tokenizer_file(path: str | Path, device) -> LatentDI:
    """The frozen fp32 LatentDI of a checkpoint, its fingerprint on it."""
    state = _read(Path(path), _tokenizer_name)
    try:
        vae = T.build(state)
    except ValueError as e:
        raise ValueError(f"{Path(path).name}: {e}") from None
    vae.fingerprint = tokenizer_fingerprint(path)
    return vae.to(device)


def get_vae(cfg, model_dir: Path | None) -> LatentDI:
    return load_tokenizer_file(weights_path(cfg, model_dir), cfg.device)


@torch.no_grad()
def encode_images(vae: LatentDI, images: torch.Tensor) -> torch.Tensor:
    """Pictures [B, 3, H, W] in [-1, 1] (H, W multiples of 32) -> their codes [B, 8, H/16, W/16], float32."""
    return to_house(vae.encode(images.to(vae.device, vae.dtype)))


@torch.no_grad()
def decode_latents(vae: LatentDI, latents: torch.Tensor) -> torch.Tensor:
    """Codes [B, 8, h, w] -> pictures [B, 3, 16 h, 16 w] in [-1, 1], fp32. A hidden code (-1) is refused: it is no
    picture yet."""
    check_codes(latents, vae.cfg.codebook_size, what="codes to decode")
    return vae.decode(from_house(latents.to(vae.device))).float()


def features_path(latent_path: str | Path) -> Path:
    """Where the real picture's features for the decoded-picture loss are cached: beside its codes,
    <latent stem>_feat.safetensors (key "features": [patches, dim] bf16). The flipped latent has its own."""
    p = Path(latent_path)
    return p.with_name(p.name[: -len(".safetensors")] + "_feat.safetensors")


# ---------------------------------------------------------------- text


class MGITTextEncoder(nn.Module):
    """The checkpoint's table of prompt tokens, on the CPU: all of the text side that is not the transformer itself."""

    def __init__(self, weight: torch.Tensor):
        super().__init__()
        self.embed_tokens = nn.Embedding.from_pretrained(weight, freeze=True)

    def get_input_embeddings(self) -> nn.Embedding:
        return self.embed_tokens


def check_tokenizer(tokenizer, where: str = "") -> None:
    """Refuse a tokenizer without <|boi_token|> as one token (a plain Qwen one would spell it out, and every prompt
    would end in several wrong tokens without an error)."""
    ids = tokenizer.encode(BOI_TOKEN, add_special_tokens=False)
    if len(ids) != 1 or BOI_TOKEN not in tokenizer.get_vocab():
        raise ValueError(f"the prompt tokenizer {where} has no {BOI_TOKEN} token: it is not Ostris MGIT's (use the "
                         f"tokenizer/ folder of {REPO})")


def tokenizer_dir(cfg, weights: Path | None) -> Path:
    """The prompt tokenizer's folder: tokenizer_path, the tokenizer/ beside the checkpoint, the one of a downloaded repo
    copy, or the repo's (a few MB, fetched once)."""
    given = getattr(cfg, "tokenizer_path", "") or ""
    if given:
        p = Path(given).expanduser()
        for cand in (p / "tokenizer", p):
            if _has_tokenizer(cand):
                return cand
        raise FileNotFoundError(f"tokenizer_path {p} holds no tokenizer (tokenizer_config.json)")
    local = [weights.resolve().parent, weights.parent] if weights is not None else []
    for cand in (*local, Path(cfg.models_dir) / REPO.replace("/", "__")):
        if _has_tokenizer(cand / "tokenizer"):
            return cand / "tokenizer"
    from ..downloads import ensure_hf_snapshot

    repo = ensure_hf_snapshot(REPO, "the Ostris MGIT prompt tokenizer", allow_patterns=["tokenizer/*"])
    return Path(repo) / "tokenizer"


def get_tokenizer(cfg, model_dir: Path | None = None):
    from transformers import AutoTokenizer

    weights = None
    if model_dir is not None or moss_loading._use_file(cfg, "transformer_file"):
        weights = weights_path(cfg, model_dir)
    where = tokenizer_dir(cfg, weights)
    tokenizer = AutoTokenizer.from_pretrained(str(where))
    check_tokenizer(tokenizer, str(where))
    return tokenizer


def get_text_encoder(cfg, model_dir: Path | None):
    """(the token table on the CPU, the prompt tokenizer). text_encoder_device and text_encoder_quant do not apply: it
    is a lookup."""
    path = weights_path(cfg, model_dir)
    state = _read(path, lambda k: k if k == EMBED_KEY else None)
    if EMBED_KEY not in state:
        raise ValueError(f"{path.name} has no {EMBED_KEY}: not a complete Ostris MGIT checkpoint")
    return MGITTextEncoder(state[EMBED_KEY].to(torch.bfloat16)), get_tokenizer(cfg, model_dir)


def prompt_text(tokenizer, prompt: str, max_length: int = MAX_TOKENS) -> str:
    """The text the model reads for a prompt: cut at max_length of its own tokens (never more than 256, the trained
    length), as one user turn of the chat template, then <|boi_token|>."""
    limit = max(1, min(int(max_length), MAX_TOKENS))
    own = tokenizer.encode(prompt, add_special_tokens=False)
    if len(own) > limit:
        prompt = tokenizer.decode(own[:limit])
    text = tokenizer.apply_chat_template([{"role": "user", "content": prompt}], tokenize=False,
                                         add_generation_prompt=True)
    return text + BOI_TOKEN


def prompt_tokens(tokenizer, prompt: str, max_length: int = MAX_TOKENS) -> tuple[str, list, int, int]:
    """(the text encode_prompts reads, its token offsets, 0: the cache drops no leading token, the cached length)."""
    text = prompt_text(tokenizer, prompt, max_length)
    offsets = tokenizer(text, return_offsets_mapping=True, add_special_tokens=False)["offset_mapping"]
    return text, [tuple(o) for o in offsets], 0, len(offsets)


@torch.no_grad()
def encode_prompts(text_encoder: MGITTextEncoder, tokenizer, prompts: list[str],
                   max_length: int = MAX_TOKENS) -> list[torch.Tensor]:
    """Each prompt's rows of the token table, [L, 4096] bf16 on the CPU."""
    table = text_encoder.embed_tokens.weight
    out = []
    for prompt in prompts:
        ids = tokenizer.encode(prompt_text(tokenizer, prompt, max_length), add_special_tokens=False)
        out.append(table[torch.tensor(ids, dtype=torch.long, device=table.device)].to("cpu", torch.bfloat16).clone())
    return out


def encode_prompt(text_encoder, tokenizer, prompt: str, max_length: int = MAX_TOKENS) -> torch.Tensor:
    return encode_prompts(text_encoder, tokenizer, [prompt], max_length)[0]
