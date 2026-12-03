"""PEFT folders: export our LoRA (save_peft) and import any plain PEFT LoRA (load_peft). Same agent as lora.py, so the
factors' format and their serialisation cannot drift apart. From the M0 export spike `spikes/export/llm_lora.py`.

Layout PEFT 0.22 writes (and reads), checked against PEFT itself in the tests:

    adapter_model.safetensors   base_model.model.<module path>.lora_A.weight [r, in]        Linear
                                base_model.model.<module path>.lora_B.weight [out, r]
                                base_model.model.<module path>.lora_embedding_A [r, vocab]   Embedding
                                base_model.model.<module path>.lora_embedding_B [dim, r]
                                metadata {"format": "pt"}
    adapter_config.json         every LoraConfig field PEFT 0.22 writes (task_type CAUSAL_LM)

save_peft is EXPORT ONLY (checkpoints keep the raw factors, LoraSet.raw_state). It writes plain LoRA that both PEFT and
llama.cpp's convert_lora_to_gguf.py read the same way: the converter ignores use_rslora, rank_pattern and
alpha_pattern and scales every tensor by lora_alpha / (that tensor's rank), so each layer's real scale is folded into
its lora_B (B' = B * scale / (lora_alpha / rank)) and use_rslora is written false. An rsLoRA adapter left unfolded
converts silently and is applied at 1/sqrt(r) of its strength (M0: 8.6 nats off). Only LoRA factors are written
(PEFT would also save full copies of a targeted embedding). `exclude_modules` lists every module PEFT's suffix
matching of target_modules would also wrap but that has no adapter (M0 fix 7a item 9).

Module paths follow the layout a user gets from `AutoModelForCausalLM.from_pretrained(<base>)`, which is what PEFT,
LLM Suite and the GGUF converter load the adapter onto. For most models that is our own layout. A Gemma 4 checkpoint
is multimodal: we train its text class (`model.layers.N...`, loaded through key_mapping) while AutoModelForCausalLM
builds Gemma4ForConditionalGeneration (`model.language_model.layers.N...`, plus vision / audio towers), so the export
renames `model.` to `model.language_model.` and its exclude_modules are computed on that model's own module list
(built on the meta device from the base config), so PEFT wraps no vision or audio module. load_peft reads both
layouts.
"""
from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Callable

import torch
from safetensors import safe_open
from torch import nn

from rulzllm.common.atomic import save_safetensors, writing

from .load import TEXT_CLASSES
from .lora import (LoraEmbedding, LoraLinear, LoraSet, candidate_modules, head_and_embedding_names, lora_scale,
                   peft_extra_matches, routing_modules, suffix_match, wrap, _run_device)
from .quantize import is_linear_like
from .seam import tied_embeddings

MM_TEXT_PREFIX = "model.language_model."  # where a multimodal checkpoint keeps the text decoder

PEFT_PREFIX = "base_model.model."
PEFT_VERSION = "0.22.0"
CONFIG_FILE = "adapter_config.json"
WEIGHTS_FILE = "adapter_model.safetensors"


def peft_config_dict(*, r: int, lora_alpha: float, target_modules: list[str], base_model_name_or_path: str | None,
                     exclude_modules: list[str] | None = None, rank_pattern: dict | None = None) -> dict:
    """adapter_config.json with every field PEFT 0.22 writes for a plain LoraConfig (same key set as PEFT's own
    save_pretrained; checked by tests/test_model_peft.py)."""
    return {
        "alora_invocation_tokens": None,
        "alpha_pattern": {},
        "arrow_config": None,
        "astra_config": None,
        "auto_mapping": None,
        "base_model_name_or_path": base_model_name_or_path,
        "bias": "none",
        "corda_config": None,
        "ensure_weight_tying": False,
        "eva_config": None,
        "exclude_modules": exclude_modules or None,
        "fan_in_fan_out": False,
        "inference_mode": True,
        "init_lora_weights": True,
        "kasa_config": None,
        "layer_replication": None,
        "layers_pattern": None,
        "layers_to_transform": None,
        "loftq_config": {},
        "lora_alpha": lora_alpha,
        "lora_bias": False,
        "lora_dropout": 0.0,
        "lora_ga_config": None,
        "megatron_config": None,
        "megatron_core": "megatron.core",
        "modules_to_save": None,
        "monteclora_config": None,
        "peft_type": "LORA",
        "peft_version": PEFT_VERSION,
        "qalora_group_size": 16,
        "r": r,
        "rank_pattern": rank_pattern or {},
        "revision": None,
        "target_modules": sorted(target_modules),
        "target_parameters": None,
        "task_type": "CAUSAL_LM",
        "trainable_token_indices": None,
        "use_bdlora": None,
        "use_dora": False,
        "use_qalora": False,
        "use_rslora": False,
        "velora_config": None,
    }


def _json_number(x: float) -> int | float:
    """32.0 -> 32 (PEFT's LoraConfig types lora_alpha as int; a fractional alpha stays a float)."""
    return int(x) if float(x).is_integer() else float(x)


# ------------------------------------------------------------------------------------------------------- layout
def to_multimodal_name(name: str) -> str:
    """Our text-class path -> the multimodal checkpoint's path ("model.layers.3.mlp" ->
    "model.language_model.layers.3.mlp"; lm_head stays where it is)."""
    return MM_TEXT_PREFIX + name[len("model."):] if name.startswith("model.") else name


def export_rename(info) -> Callable[[str], str]:
    """How our module paths are written for this base: renamed into the multimodal layout when the base checkpoint is
    one of the multimodal families load() reads through key_mapping (Gemma 4), unchanged otherwise."""
    return to_multimodal_name if getattr(info, "model_type", "") in TEXT_CLASSES else (lambda n: n)


def user_module_names(base_path) -> list[str] | None:
    """Module paths of the model `AutoModelForCausalLM.from_pretrained(base_path)` gives a user, built from the base
    config on the meta device (no weights read, no memory). None when the base config cannot be read."""
    if base_path is None:
        return None
    try:
        from transformers import AutoConfig, AutoModelForCausalLM

        config = AutoConfig.from_pretrained(str(base_path))
        with torch.device("meta"):
            model = AutoModelForCausalLM.from_config(config)
    except Exception:  # noqa: BLE001  (no config to read: fall back to our own layout)
        return None
    return [n for n, _ in model.named_modules() if n]


# ------------------------------------------------------------------------------------------------------- export
def save_peft(lora_set: LoraSet, info, base_path, out_dir) -> Path:
    """Write `out_dir`/adapter_config.json + adapter_model.safetensors (fp32 factors, plain LoRA with every layer's
    scale folded into lora_B; module paths in the layout AutoModelForCausalLM gives users of the base; see the module
    docstring). Each file is written whole or not at all. Returns out_dir."""
    out = Path(out_dir)
    if not lora_set.layers:
        raise ValueError("no LoRA layers to export")
    tied = bool(getattr(info, "tied", False))
    if tied and any(isinstance(m, LoraEmbedding) or n.rsplit(".", 1)[-1] == "lm_head"
                    for n, m in lora_set.layers.items()):
        raise ValueError("an lm_head / embedding adapter on a tied model cannot be exported (llama.cpp refuses or "
                         "crashes on it)")
    rename = export_rename(info)
    ours = {name: rename(name) for name in lora_set.layers}
    targets = sorted({n.rsplit(".", 1)[-1] for n in lora_set.layers})
    user = user_module_names(base_path)
    if user is not None:
        missing = sorted(set(ours.values()) - set(user))
        if missing:
            raise ValueError(f"exported module paths do not exist in the base model's own layout: {missing[:5]}")
        mine = set(ours.values())
        exclude = [n for n in user if n not in mine and not any(n.startswith(m + ".") for m in mine)
                   and suffix_match(n, targets)]
    else:
        exclude = [rename(n) for n in lora_set.peft_exclude]
    r, alpha = int(lora_set.rank), float(lora_set.alpha)
    tensors: dict[str, torch.Tensor] = {}
    rank_pattern: dict[str, int] = {}
    for name, m in lora_set.layers.items():
        key = ours[name]
        fold = m.scale / lora_scale(m.rank, alpha, False)
        a = m.lora_A.detach().to("cpu", torch.float32).contiguous()
        b = m.lora_B.detach().to("cpu", torch.float32)
        b = (b if fold == 1.0 else b * fold).contiguous()
        if m.rank != r:
            rank_pattern[re.escape(key)] = int(m.rank)
        if isinstance(m, LoraEmbedding):
            tensors[f"{PEFT_PREFIX}{key}.lora_embedding_A"] = a
            tensors[f"{PEFT_PREFIX}{key}.lora_embedding_B"] = b
        else:
            tensors[f"{PEFT_PREFIX}{key}.lora_A.weight"] = a
            tensors[f"{PEFT_PREFIX}{key}.lora_B.weight"] = b
    cfg = peft_config_dict(r=r, lora_alpha=_json_number(alpha), target_modules=targets,
                           base_model_name_or_path=str(base_path) if base_path is not None else None,
                           exclude_modules=exclude, rank_pattern=rank_pattern)
    out.mkdir(parents=True, exist_ok=True)
    save_safetensors(tensors, out / WEIGHTS_FILE, metadata={"format": "pt"})
    with writing(out / CONFIG_FILE) as tmp:
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump(cfg, f, indent=2, sort_keys=True)
            f.write("\n")
    return out


# ------------------------------------------------------------------------------------------------------- import
_UNSUPPORTED = ("use_dora", "modules_to_save", "target_parameters", "trainable_token_indices", "layer_replication",
                "layers_to_transform", "layers_pattern", "use_qalora", "alora_invocation_tokens", "use_bdlora")


def pattern_value(pattern: dict | None, name: str, default):
    """PEFT 0.22's rank_pattern / alpha_pattern lookup (peft.utils.other.get_pattern_key): the first key, in the
    dict's order, for which re.match(rf"(.*\\.)?({key})$", name) matches; keys are regular expressions."""
    for key, value in (pattern or {}).items():
        if re.match(rf"(.*\.)?({key})$", name):
            return value
    return default


def _excluded(name: str, exclude) -> bool:
    """PEFT's exclude_modules: a string is a regex that must match the whole path; a list matches exactly or by
    suffix."""
    if not exclude:
        return False
    if isinstance(exclude, str):
        return re.fullmatch(exclude, name) is not None
    return suffix_match(name, exclude)


def _targeted(name: str, module: nn.Module, targets, is_head: bool) -> bool:
    """PEFT's target_modules: a string is a regex for the whole path ("all-linear" = every Linear but the output
    layer); a list matches exactly or by suffix."""
    if isinstance(targets, str):
        if targets == "all-linear":
            return is_linear_like(module) and not is_head
        return re.fullmatch(targets, name) is not None
    return suffix_match(name, targets)


def _file_layout(model: nn.Module, by_module: dict) -> Callable[[str], str]:
    """Our module path -> the path an adapter file uses. A file written for a multimodal checkpoint's layout
    (model.language_model.*, as save_peft exports Gemma 4 and as PEFT saves it on Gemma4ForConditionalGeneration)
    loaded into our text class: renamed; otherwise the same path."""
    ours_mm = any(n.startswith(MM_TEXT_PREFIX) for n, _ in model.named_modules())
    file_mm = any(k.startswith(MM_TEXT_PREFIX) for k in by_module)
    return to_multimodal_name if file_mm and not ours_mm else (lambda n: n)


def _read_state(folder: Path) -> dict[str, torch.Tensor]:
    st = folder / WEIGHTS_FILE
    if st.is_file():
        with safe_open(str(st), "pt") as f:
            return {k: f.get_tensor(k) for k in f.keys()}
    bin_file = folder / "adapter_model.bin"
    if bin_file.is_file():
        return torch.load(bin_file, map_location="cpu", weights_only=True)
    raise FileNotFoundError(f"{folder} has neither {WEIGHTS_FILE} nor adapter_model.bin")


_KEY = re.compile(r"^(?P<mod>.+?)\.(?P<part>lora_A\.weight|lora_B\.weight|lora_embedding_A|lora_embedding_B)$")


def load_peft(model: nn.Module, folder) -> LoraSet:
    """Inject our LoRA into `model` from a PEFT LoRA folder (PEFT-made or ours) and load its factors. Ranks and alphas
    follow rank_pattern / alpha_pattern as PEFT reads them (regexes); the factors are copied into the new layers'
    parameters in place, so they stay on the layers' devices. Refuses what this module cannot represent (DoRA, bias,
    modules_to_save, target_parameters, ...), adapters on lm_head / the embedding of a tied model, and any
    difference between the modules the config selects and the tensors in the file."""
    folder = Path(folder)
    cfg = json.loads((folder / CONFIG_FILE).read_text(encoding="utf-8"))
    if cfg.get("peft_type") != "LORA":
        raise ValueError(f"not a LoRA adapter: peft_type={cfg.get('peft_type')}")
    for key in _UNSUPPORTED:
        if cfg.get(key):
            raise ValueError(f"unsupported adapter_config field {key}={cfg[key]!r}")
    if cfg.get("bias", "none") != "none" or cfg.get("lora_bias"):
        raise ValueError("adapters with bias are not supported")
    targets = cfg.get("target_modules")
    if not targets:
        raise ValueError("adapter_config has no target_modules")
    exclude = cfg.get("exclude_modules")
    r, alpha, rslora = int(cfg["r"]), float(cfg["lora_alpha"]), bool(cfg.get("use_rslora"))

    by_module: dict[str, dict[str, torch.Tensor]] = {}
    for k, t in _read_state(folder).items():
        stem = k[len(PEFT_PREFIX):] if k.startswith(PEFT_PREFIX) else None
        m = _KEY.match(stem) if stem else None
        if m is None:
            raise ValueError(f"unsupported tensor {k} (only lora_A / lora_B of Linear and Embedding layers)")
        part = m.group("part").split(".")[0].replace("lora_embedding_", "lora_")
        by_module.setdefault(m.group("mod"), {})[part] = t

    fname = _file_layout(model, by_module)  # our path -> the path the file uses (text or multimodal layout)
    head_names = head_and_embedding_names(model)
    names = [n for n, mod in candidate_modules(model)
             if _targeted(fname(n), mod, targets, n in head_names) and not _excluded(fname(n), exclude)]
    selected = {fname(n) for n in names}
    missing, extra = sorted(selected - set(by_module)), sorted(set(by_module) - selected)
    if missing or extra:
        raise ValueError(f"adapter {folder} does not fit the model: selected but not in the file {missing[:5]}, in "
                         f"the file but not selected / not a Linear or Embedding {extra[:5]}")
    if tied_embeddings(model) and head_names.intersection(names):
        raise ValueError(f"adapter has {sorted(head_names.intersection(names))} on a model whose lm_head is tied to "
                         f"its input embedding: not supported")
    routers = sorted(routing_modules(model).intersection(names))
    if routers:
        raise ValueError(f"adapter has MoE routing Linears {routers[:4]}: routers are never adapted here")

    for p in model.parameters():
        p.requires_grad_(False)
    run_dev = _run_device(model)
    layers: dict[str, nn.Module] = {}
    with torch.no_grad():
        for name in names:
            key = fname(name)
            rank = int(pattern_value(cfg.get("rank_pattern"), key, r))
            a_val = float(pattern_value(cfg.get("alpha_pattern"), key, alpha))
            w = wrap(model, name, rank, a_val, rslora, run_dev)
            a, b = by_module[key].get("lora_A"), by_module[key].get("lora_B")
            if a is None or b is None:
                raise ValueError(f"{name}: the file lacks lora_A or lora_B")
            if tuple(a.shape) != tuple(w.lora_A.shape) or tuple(b.shape) != tuple(w.lora_B.shape):
                raise ValueError(f"{name}: lora_A {tuple(a.shape)} / lora_B {tuple(b.shape)} do not fit rank {rank} "
                                 f"on {tuple(w.lora_A.shape)} / {tuple(w.lora_B.shape)}")
            w.lora_A.copy_(a.to(w.lora_A.device, torch.float32))
            w.lora_B.copy_(b.to(w.lora_B.device, torch.float32))
            layers[name] = w
    suffixes = sorted({n.rsplit(".", 1)[-1] for n in layers})
    return LoraSet(layers=layers, rank=r, alpha=alpha, rslora=rslora, targets=targets,
                   exclude=list(exclude) if isinstance(exclude, list) else ([exclude] if exclude else []),
                   peft_exclude=peft_extra_matches(model, suffixes, layers))
