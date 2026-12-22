"""Load the base model for training (M1 contract 4.2, M0 contract section 1 rules 4-5).

    loaded = load(cfg.model, cfg.memory, torch.device("cuda:0"), log=log)
    loaded.model, loaded.tokenizer, loaded.info

* The weights load on the CPU with `from_pretrained(..., use_kernels=False, output_loading_info=True)`: use_kernels
  is on by default in transformers 5.25 and would swap module forwards for Hub kernels, and a weight the checkpoint
  lacks would otherwise stay at its random initial value without a word. Any missing (or shape-mismatched) weight is
  refused with its name; `assert_plain` checks that every module is plain torch.
* Gemma 4 checkpoints are multimodal (`model.language_model.*` keys): the text-only CausalLM class is chosen
  explicitly and loads them through `key_mapping` (without it every text weight comes back missing).
* int8 / 4bit bases are quantized on the CPU (rulzllm.model.quantize) and saved once as a prepared base
  (rulzllm.model.prepared); a later load checks the prepared base's manifest and loads it directly.
* `model.revision` pins a Hugging Face repo's branch, tag or commit: every download (metadata, weights) is of that
  snapshot, and from_pretrained reads the snapshot folder, so the tokenizer and weights are the pinned commit's.
* Then the model moves to the device: frozen, eval mode. With `block_swap`, the first `block_swap` decoder layers stay
  in RAM (apply_memory's SeamBlockSwap streams them in), so the whole model never has to fit on the card at once.
* Two copies (M3): `replicate(model, device)` makes the second card's copy from the placed one, card to card (no
  second load, no second CPU-side copy).
* Split model (M3): `load(..., layer_devices=[card per layer])` places each decoder layer on its card straight from
  the CPU and everything else on the primary (place), so the whole model never sits on one card.
"""
from __future__ import annotations

import json
import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch
from safetensors import SafetensorError
from torch import nn

from . import prepared
from .prepared import Source
from .quantize import MIN_DIM, configure_loaded, quant_format, quantize_decoder
from .seam import assert_plain, find_decoder, tied_embeddings

_log = logging.getLogger("rulzllm")

# multimodal checkpoints whose text CausalLM class must be named (AutoModelForCausalLM maps them to the multimodal
# class) and whose text weights sit under model.language_model.* (M0 seam.md "Read first: loading")
TEXT_CLASSES = {"gemma4": "Gemma4ForCausalLM", "gemma4_unified": "Gemma4UnifiedForCausalLM"}
GEMMA_KEY_MAPPING = {r"^model\.language_model\.": "model."}
META_PATTERNS = ["*.json", "*.txt", "*.model", "*.jinja", "*.tiktoken", "tokenizer*"]


class LoadError(RuntimeError):
    """A base model the trainer refuses to train on (missing weights, kernels swapped in, ...)."""


@dataclass
class ModelInfo:
    family: str  # text model type without "_text" (qwen3, granite, gemma4, qwen3_5, ...)
    model_type: str  # the checkpoint's config.json model_type (gemma4 for a multimodal Gemma 4 checkpoint)
    n_layers: int
    hidden: int
    vocab: int  # rows of the LM head
    tied: bool  # lm_head shares the input embedding's weight (or the config says so)
    softcap: float | None  # final_logit_softcapping (Gemma)
    logit_scale: float  # Granite divides the logits by logits_scaling; 1.0 elsewhere
    base_format: str  # bf16 | int8 | 4bit
    prepared_path: str | None  # the prepared base used or written (None for bf16, or when it could not be saved)


@dataclass
class Loaded:
    model: nn.Module
    tokenizer: Any
    info: ModelInfo


# ---------------------------------------------------------------------------------------------------- the source
def resolve_source(path: str, *, weights: bool, revision: str | None = None) -> Source:
    """A local folder (config.json inside) or a Hugging Face repo id, resolved to its cache snapshot. With `weights`
    the safetensors shards are fetched too (only needed when no usable prepared base exists). `revision`
    (model.revision: a branch, tag or commit) pins the repo's snapshot; None is the repo's main branch. Source.revision
    is the commit the snapshot resolved to, whatever was asked. A local folder has no revisions: `revision` is
    ignored there (load logs it)."""
    p = Path(path)
    if p.is_dir():
        if not (p / "config.json").is_file():
            raise LoadError(f"{p} has no config.json: not a model folder")
        return Source(p.resolve())
    if p.exists():
        raise LoadError(f"model.path {path} is a file; give the model folder or a Hugging Face repo id")
    from huggingface_hub import snapshot_download

    patterns = META_PATTERNS + (["*.safetensors"] if weights else [])
    kw = {"revision": str(revision)} if revision else {}
    snap = Path(snapshot_download(repo_id=str(path), allow_patterns=patterns, **kw))
    return Source(snap, repo_id=str(path), revision=snap.name, cache_root=snap.parents[1])


def text_model_class(config) -> tuple[Any, dict | None]:
    """(model class with .from_pretrained, key_mapping or None) for a checkpoint's config."""
    import transformers
    from transformers import AutoModelForCausalLM

    mt = getattr(config, "model_type", "")
    if mt in TEXT_CLASSES:
        return getattr(transformers, TEXT_CLASSES[mt]), GEMMA_KEY_MAPPING
    if mt.startswith("gemma4"):  # text-only Gemma 4 configs: the mapping is a no-op on keys without the prefix
        return AutoModelForCausalLM, GEMMA_KEY_MAPPING
    return AutoModelForCausalLM, None


def from_pretrained_checked(src: Source, dtype: torch.dtype, *, log=None) -> nn.Module:
    """from_pretrained on the CPU with use_kernels off and the loading info read: any missing or shape-mismatched
    weight is refused by name. Unexpected keys (vision towers, MTP heads) are logged and ignored."""
    from transformers import AutoConfig

    log = log or _log
    config = AutoConfig.from_pretrained(src.path)
    cls, key_mapping = text_model_class(config)
    kw: dict = dict(dtype=dtype, use_kernels=False, output_loading_info=True)
    if key_mapping:
        kw["key_mapping"] = key_mapping
    model, info = cls.from_pretrained(src.path, **kw)
    missing = sorted(info.get("missing_keys") or [])
    mismatched = info.get("mismatched_keys") or []
    if missing:
        raise LoadError(f"{len(missing)} weights of {type(model).__name__} are missing from {src.path}: "
                        f"{', '.join(missing[:12])}{' ...' if len(missing) > 12 else ''}. A missing weight would "
                        f"train from its random initial value; refusing.")
    if mismatched:
        names = [str(m[0] if isinstance(m, (tuple, list)) else m) for m in mismatched]
        raise LoadError(f"{len(names)} weights of {src.path} have the wrong shape: {', '.join(names[:12])}")
    unexpected = sorted(info.get("unexpected_keys") or [])
    if unexpected:
        log.info("Ignored %d checkpoint tensors the text model does not use (e.g. %s)", len(unexpected),
                 ", ".join(unexpected[:3]))
    return model


def restore_generation_config(model: nn.Module, src: Source, *, log=None) -> None:
    """Give a model built from the prepared base the generation config from_pretrained gives it: the source's
    generation_config.json, else the one of its config.json. The prepared base holds only the model's own (text)
    config, and Gemma 4 names its end of turn token in neither that nor the tokenizer: probe answers would run past
    it."""
    from transformers import GenerationConfig

    try:
        try:
            gen = GenerationConfig.from_pretrained(src.path)
        except OSError:  # missing or not JSON: what from_pretrained falls back to
            gen = GenerationConfig.from_model_config(
                json.loads((src.path / "config.json").read_text(encoding="utf-8")))
    except (OSError, ValueError, TypeError, AttributeError) as e:
        (log or _log).warning("Could not read the generation config of %s (%s); using the model config's", src.path, e)
        return
    model.generation_config = gen


# ------------------------------------------------------------------------------------------------------ placement
def ram_resident_prefixes(model: nn.Module, device: torch.device, block_swap: int) -> tuple[str, ...]:
    """Module path prefixes ("model.layers.0.", ...) of the decoder layers whose frozen weights stay in RAM: the first
    `block_swap` layers when the model runs on a GPU, none on the CPU."""
    _, layers, path = find_decoder(model)
    n_swap = min(int(block_swap), len(layers)) if torch.device(device).type != "cpu" else 0
    return tuple(f"{path}.{i}." for i in range(n_swap))


def norm_device(d) -> torch.device:
    """torch.device(d), with an unindexed "cuda" made the current card's ("cuda:N"), so the same card always
    compares equal (a tensor's device always carries its index)."""
    d = torch.device(d)
    if d.type == "cuda" and d.index is None:
        return torch.device("cuda", torch.cuda.current_device())
    return d


def placement(model: nn.Module, device: torch.device, layer_devices: list | None = None) -> dict[str, torch.device]:
    """{module path: the device its own weights go to}: `device` for every module, except (a split model) the
    modules of decoder layer i, which go to layer_devices[i] (norm_device: "cuda" is the current card)."""
    device = norm_device(device)
    out = {}
    layer_of: dict[str, torch.device] = {}
    if layer_devices is not None:
        _, layers, path = find_decoder(model)
        if len(layer_devices) != len(layers):
            raise ValueError(f"layer_devices gives {len(layer_devices)} devices for {len(layers)} decoder layers")
        layer_of = {f"{path}.{i}": norm_device(d) for i, d in enumerate(layer_devices)}
    for mn, _ in model.named_modules():
        target = device
        if layer_of:
            head = mn.split(".")
            for k in range(len(head), 0, -1):  # the decoder layer this module belongs to, if any
                hit = layer_of.get(".".join(head[:k]))
                if hit is not None:
                    target = hit
                    break
        out[mn] = target
    return out


@torch.no_grad()
def place(model: nn.Module, device: torch.device, *, block_swap: int = 0,
          layer_devices: list | None = None) -> None:
    """Move the model to `device`, except the frozen weights of the first `block_swap` decoder layers when the device
    is a GPU (they stay in RAM for SeamBlockSwap). Tensors are moved in place (`.data`), so tied weights stay one
    Parameter.

    `layer_devices` (a split model, M3): decoder layer i goes to layer_devices[i]; everything else (the embeddings,
    the rotary tables, the final norm, lm_head: a tied head stays one Parameter with its embedding) goes to `device`,
    the primary card. The model is placed one layer range at a time, so it never has to fit one card. Block swap
    does not combine with it."""
    device = norm_device(device) if layer_devices is not None else torch.device(device)
    if layer_devices is not None and int(block_swap or 0) > 0:
        raise ValueError("a split model does not combine with block_swap")
    targets = placement(model, device, layer_devices)
    layer_of = bool(layer_devices is not None)
    stay = ram_resident_prefixes(model, device, block_swap)
    for mn, mod in model.named_modules():
        if stay and (mn + ".").startswith(stay):
            continue
        target = targets[mn]
        for name, p in mod.named_parameters(recurse=False):
            if p is not None and p.device != target:
                p.data = p.data.to(target)
        for name, b in mod.named_buffers(recurse=False):
            if b is not None and b.device != target:
                mod._buffers[name] = b.to(target)
    if layer_of:
        for mn, mod in model.named_modules():  # a plain tensor attribute (none in the M1 families) follows too
            for k, v in list(vars(mod).items()):
                if isinstance(v, torch.Tensor) and not isinstance(v, nn.Parameter) and v.device != targets[mn]:
                    setattr(mod, k, v.to(targets[mn]))
        if tied_embeddings(model):
            emb = model.get_input_embeddings()
            w = getattr(getattr(emb, "base", emb), "weight", None)
            if w is not None and w.device != device:
                raise ValueError(f"lm_head is tied to the input embedding, which is on {w.device}, not on the "
                                 f"primary {device}")


@torch.no_grad()
def replicate(model: nn.Module, device: torch.device, *, block_swap: int = 0) -> nn.Module:
    """A second copy of a loaded base (load(): frozen, eval mode, placed) on `device`, for Two copies (M3 contract
    section 2.1). The module tree is deep-copied while every parameter and buffer is copied straight from where it is
    to `device` (from the primary card to the second one), so no second CPU-side copy of the model is ever made and
    the base is read and quantized once. The frozen weights are bit-identical to `model`'s; a weight shared by two
    modules (tied embedding and head) stays one Parameter in the copy.

    With `block_swap` on a GPU the first block_swap decoder layers stay in RAM, as place() leaves them: the copy gets
    its own Parameter / buffer objects over the SAME RAM storage (frozen weights are never written; block swap
    rebinds `.data` per Parameter object, so the two copies' swaps never see each other's), and its own block swap
    then pins its own copy. Call it before inject_lora and apply_memory: each copy gets its own LoRA, seam, memory
    state and activation offload."""
    import copy

    device = torch.device(device)
    stay = ram_resident_prefixes(model, device, block_swap)
    memo: dict[int, object] = {}
    for mn, mod in model.named_modules():
        in_ram = bool(stay) and (mn + ".").startswith(stay)
        for p in mod.parameters(recurse=False):
            if p is not None and id(p) not in memo:
                data = p.data if (in_ram and p.device.type == "cpu") else p.data.to(device, copy=True)
                memo[id(p)] = nn.Parameter(data, requires_grad=p.requires_grad)
        for b in mod.buffers(recurse=False):
            if b is not None and id(b) not in memo:
                memo[id(b)] = b if (in_ram and b.device.type == "cpu") else b.to(device, copy=True)
    out = copy.deepcopy(model, memo)
    for mn, mod in out.named_modules():  # a plain tensor attribute (none in the M1 families) follows the copy too
        in_ram = bool(stay) and (mn + ".").startswith(stay)
        for k, v in list(vars(mod).items()):
            if isinstance(v, torch.Tensor) and not isinstance(v, nn.Parameter) and not in_ram and v.device != device:
                setattr(mod, k, v.to(device))
    return out


# ------------------------------------------------------------------------------------------------------- info
def model_info(model: nn.Module, *, model_type: str, base_format: str, prepared_path: str | None) -> ModelInfo:
    tc = model.config.get_text_config() if hasattr(model.config, "get_text_config") else model.config
    _, layers, _ = find_decoder(model)
    head = model.get_output_embeddings()
    head_w = getattr(getattr(head, "base", head), "weight", None)
    vocab = int(head_w.shape[0]) if head_w is not None and head_w.dim() == 2 else int(tc.vocab_size)
    softcap = getattr(tc, "final_logit_softcapping", None)
    scale = getattr(tc, "logits_scaling", None)
    family = str(tc.model_type)
    if family.endswith("_text"):
        family = family[: -len("_text")]
    return ModelInfo(family=family, model_type=str(model_type), n_layers=len(layers), hidden=int(tc.hidden_size),
                     vocab=vocab, tied=bool(tied_embeddings(model) or getattr(tc, "tie_word_embeddings", False)),
                     softcap=float(softcap) if softcap else None, logit_scale=float(scale) if scale else 1.0,
                     base_format=base_format, prepared_path=prepared_path)


# ------------------------------------------------------------------------------------------------------- load
def load(cfg_model, cfg_memory, device: torch.device, *, log=None, dtype: torch.dtype = torch.bfloat16,
         min_dim: int = MIN_DIM, source: Source | None = None, layer_devices: list | None = None) -> Loaded:
    """The frozen base on `device` (eval mode), its tokenizer and ModelInfo (see the module docstring).

    `dtype` (bf16 for training; fp32 for exact CPU tests) and `min_dim` (the smallest Linear side that is quantized,
    RulZ AI Trainer's 1024; tests lower it) are keyword-only extras beyond the contract. `source`: model.path already
    resolved (resolve_source, by the trainer once per run): a hub repo's snapshot of one commit, whose metadata,
    prepared base and weights (fetched by that commit) are the ones loaded; None resolves it here. `layer_devices`
    (a split model): the card of every decoder layer, everything else on `device` (place)."""
    from transformers import AutoConfig, AutoTokenizer

    log = log or _log
    device = torch.device(device)
    base_format = cfg_model.base_format
    fmt = quant_format(base_format)
    revision = getattr(cfg_model, "revision", None)
    src = source if source is not None else resolve_source(cfg_model.path, weights=False, revision=revision)
    if revision and not src.is_hub:
        log.warning("model.revision %s is ignored: %s is a local folder, not a Hugging Face repo", revision, src.path)
    elif src.is_hub:
        log.info("%s at revision %s%s", src.repo_id, src.revision, f" (model.revision {revision})" if revision else "")
    tokenizer = AutoTokenizer.from_pretrained(src.path)
    model_type = str(getattr(AutoConfig.from_pretrained(src.path), "model_type", ""))

    model, prepared_path, folder = None, None, None
    if fmt != "none":
        folder = Path(cfg_model.prepared_dir) if cfg_model.prepared_dir else prepared.default_dir(src, base_format)
        prepared.remove_leftovers(folder, log=log)
        manifest = prepared.read_manifest(folder)
        want = prepared.wanted(src, base_format=base_format, dtype=dtype, min_dim=min_dim)
        why = "none there" if manifest is None else prepared.mismatch(manifest, want)
        if why is None:
            model = prepared.load(folder, manifest, dtype, log=log)  # refuses a shard that fails its sha256
            restore_generation_config(model, src, log=log)
            prepared_path = str(folder)
        else:
            prepared.check_replaceable(folder, src.path)  # before the long part
            log.info("No usable prepared base at %s (%s): quantizing on the CPU", folder, why)

    if model is None:
        if src.is_hub:  # the weights of the commit the metadata came from (a branch may move in between)
            src = resolve_source(cfg_model.path, weights=True, revision=src.revision)
        model = from_pretrained_checked(src, dtype, log=log)
        assert_plain(model)
        if fmt != "none":
            n = quantize_decoder(model, base_format, min_dim=min_dim, log=log)
            if n == 0:
                log.warning("No decoder Linear is large enough to quantize (min_dim %d): the base stays %s",
                            min_dim, str(dtype).replace("torch.", ""))
            header = prepared.wanted(src, base_format=base_format, dtype=dtype, min_dim=min_dim)
            header["source"] = prepared.source_identity(src, with_sha256=True)
            try:
                prepared.save(model, folder, header, log=log)
                prepared_path = str(folder)
            # a cache: training goes on without it, quantizing again next time (safetensors reports a full disk as
            # its own SafetensorError, which is not an OSError)
            except (OSError, SafetensorError) as e:
                log.warning("Could not save the prepared base to %s (%s); it will be quantized again next time",
                            folder, e)

    configure_loaded(model)
    assert_plain(model)
    model.requires_grad_(False)
    model.eval()
    place(model, device, block_swap=int(getattr(cfg_memory, "block_swap", 0) or 0), layer_devices=layer_devices)
    info = model_info(model, model_type=model_type, base_format=base_format, prepared_path=prepared_path)
    where = str(device)
    if layer_devices is not None:
        where = " + ".join(dict.fromkeys(str(torch.device(d)) for d in [device, *layer_devices])) + " (split)"
    log.info("Loaded %s (%s, %d layers, hidden %d, vocab %d, tied %s) as %s on %s", src.repo_id or src.path,
             info.family, info.n_layers, info.hidden, info.vocab, info.tied, base_format, where)
    return Loaded(model=model, tokenizer=tokenizer, info=info)
