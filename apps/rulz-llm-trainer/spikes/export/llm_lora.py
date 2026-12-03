"""A small LLM LoRA for the M0.3 export spike, built on the ideas of rulzllm/common/lora.py (frozen base wrapped, the
adapter in fp32, export as a real PEFT folder) but with LLM module names and PEFT's own layout:

    base_model.model.<module>.lora_A.weight   [r, in]   (fp32 or bf16)
    base_model.model.<module>.lora_B.weight   [out, r]
    adapter_config.json                        the LoraConfig fields PEFT 0.22 writes

Unlike lora.py's diffusers "peft" format, alpha is NOT folded into lora_B here: the folder carries the real
lora_alpha and use_rslora, so PEFT applies exactly the scale we trained with.

GGUF caveat (measured in this spike, see _research/llm-trainer-m0/export.md): llama.cpp's convert_lora_to_gguf.py reads
only `lora_alpha` and the runtime scales every tensor by alpha / rank_of_that_tensor; `use_rslora`, `rank_pattern` and
`alpha_pattern` are ignored. `export_peft(..., plain_scale=True)` therefore writes an equivalent plain-LoRA folder:
each lora_B is multiplied by (its real scale) * rank / lora_alpha and use_rslora is off, which PEFT and llama.cpp
both read the same way.

The base may be an nn.Linear (fp32 / bf16) or a RulZ QuantLinear (rulzllm.common.quant): only `in_features`,
`out_features` and `forward` are used.
"""
from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Iterable

import torch
from safetensors import safe_open
from safetensors.torch import save_file
from torch import nn

PEFT_PREFIX = "base_model.model."
PEFT_VERSION = "0.22.0"


def lora_scale(rank: int, alpha: float, rslora: bool) -> float:
    return alpha / math.sqrt(rank) if rslora else alpha / rank


class LLMLoRALinear(nn.Module):
    """y = base(x) + (x A^T B^T) * scale, the adapter in fp32 (PEFT's order of operations, so fp32 results match)."""

    def __init__(self, base: nn.Module, rank: int, alpha: float, rslora: bool = False):
        super().__init__()
        self.base = base
        self.in_features, self.out_features = int(base.in_features), int(base.out_features)
        self.rank, self.alpha, self.rslora = int(rank), float(alpha), bool(rslora)
        self.lora_A = nn.Parameter(torch.empty(self.rank, self.in_features))
        self.lora_B = nn.Parameter(torch.zeros(self.out_features, self.rank))
        nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5))  # PEFT's default init: B = 0, delta 0 at step 0
        for p in self.base.parameters():
            p.requires_grad_(False)

    @property
    def scale(self) -> float:
        return lora_scale(self.rank, self.alpha, self.rslora)

    def delta_weight(self) -> torch.Tensor:
        return (self.lora_B.float() @ self.lora_A.float()) * self.scale

    def forward(self, x):
        out = self.base(x)
        xa = x.to(self.lora_A.dtype)
        added = nn.functional.linear(nn.functional.linear(xa, self.lora_A), self.lora_B) * self.scale
        return (out + added).to(out.dtype)  # summed in fp32, rounded once (PEFT's order; bf16 bases match exactly)


def _linear_like(m: nn.Module) -> bool:
    return isinstance(m, nn.Linear) or (hasattr(m, "in_features") and hasattr(m, "out_features")
                                        and type(m).__name__ == "QuantLinear")


def inject_lora(model: nn.Module, rank: int, alpha: float, targets: Iterable[str], rslora: bool = False,
                exclude: Iterable[str] = ()) -> dict[str, LLMLoRALinear]:
    """Wrap every Linear / QuantLinear whose last name part is in `targets` (PEFT's suffix match). Returns
    {module path: wrapper}. The model's own parameters are frozen."""
    targets, exclude = set(targets), set(exclude)
    for p in model.parameters():
        p.requires_grad_(False)
    injected: dict[str, LLMLoRALinear] = {}
    for name, mod in list(model.named_modules()):
        if not name or name.rsplit(".", 1)[-1] not in targets or name in exclude or not _linear_like(mod):
            continue
        if isinstance(mod, LLMLoRALinear):
            continue
        parent_name, _, child = name.rpartition(".")
        parent = model.get_submodule(parent_name) if parent_name else model
        wrapper = LLMLoRALinear(mod, rank, alpha, rslora)
        setattr(parent, child, wrapper)
        injected[name] = wrapper
    if not injected:
        raise ValueError(f"no Linear matched targets {sorted(targets)}")
    model._rulz_lora_targets = sorted(targets)  # what export writes as target_modules
    return injected


@torch.no_grad()
def randomize(injected: dict[str, LLMLoRALinear], seed: int = 0, std: float = 0.5) -> None:
    """Random nonzero A and B (B is zero after init), so the adapter changes the outputs visibly."""
    g = torch.Generator().manual_seed(seed)
    for m in injected.values():
        m.lora_A.copy_(torch.randn(m.lora_A.shape, generator=g) * std / math.sqrt(m.in_features) * 4)
        m.lora_B.copy_(torch.randn(m.lora_B.shape, generator=g) * std / math.sqrt(m.rank))


def peft_config_dict(*, r: int, lora_alpha: float, target_modules: list[str], use_rslora: bool,
                     base_model_name_or_path: str | None) -> dict:
    """adapter_config.json with every field PEFT 0.22 writes for a plain LoraConfig (same key set; checked by
    test_golden_export.test_config_matches_peft)."""
    return {
        "alora_invocation_tokens": None,
        "alpha_pattern": {},
        "arrow_config": None,
        "astra_config": None,
        "auto_mapping": None,  # PEFT writes it only for task_type None on a custom class
        "base_model_name_or_path": base_model_name_or_path,
        "bias": "none",
        "corda_config": None,
        "ensure_weight_tying": False,
        "eva_config": None,
        "exclude_modules": None,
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
        "rank_pattern": {},
        "revision": None,
        "target_modules": sorted(target_modules),
        "target_parameters": None,
        "task_type": "CAUSAL_LM",
        "trainable_token_indices": None,
        "use_bdlora": None,
        "use_dora": False,
        "use_qalora": False,
        "use_rslora": use_rslora,
        "velora_config": None,
    }


def export_peft(injected: dict[str, LLMLoRALinear], folder, *, base_model_name_or_path: str | None = None,
                target_modules: list[str] | None = None, dtype=torch.float32, plain_scale: bool = False,
                model: nn.Module | None = None) -> Path:
    """Write `folder`/adapter_config.json + adapter_model.safetensors. All wrappers must share rank, alpha and rslora
    (the spike's scope; per-module ranks would need rank_pattern, which llama.cpp ignores).

    plain_scale: write a plain-LoRA folder (use_rslora false) with each lora_B pre-multiplied so that
    lora_alpha / r * B' == our scale * B. Identical for PEFT; the only form llama.cpp applies correctly for rsLoRA."""
    mods = list(injected.values())
    ranks, alphas, rs = {m.rank for m in mods}, {m.alpha for m in mods}, {m.rslora for m in mods}
    if len(ranks) != 1 or len(alphas) != 1 or len(rs) != 1:
        raise ValueError("export_peft needs one rank, alpha and rslora setting for all modules")
    r, alpha, rslora = ranks.pop(), alphas.pop(), rs.pop()
    fold = 1.0
    if plain_scale and rslora:
        fold = lora_scale(r, alpha, True) / lora_scale(r, alpha, False)  # = sqrt(r)
        rslora = False
    tensors = {}
    for name, m in injected.items():
        tensors[f"{PEFT_PREFIX}{name}.lora_A.weight"] = m.lora_A.detach().to("cpu", dtype).contiguous()
        b = m.lora_B.detach().to("cpu", torch.float32) * fold
        tensors[f"{PEFT_PREFIX}{name}.lora_B.weight"] = b.to(dtype).contiguous()
    if target_modules is None:
        target_modules = getattr(model, "_rulz_lora_targets", None) if model is not None else None
        target_modules = target_modules or sorted({n.rsplit(".", 1)[-1] for n in injected})
    cfg = peft_config_dict(r=r, lora_alpha=alpha, target_modules=list(target_modules), use_rslora=rslora,
                           base_model_name_or_path=base_model_name_or_path)
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    with open(folder / "adapter_config.json", "w", encoding="utf-8") as f:
        json.dump(cfg, f, indent=2, sort_keys=True)
        f.write("\n")
    save_file(tensors, str(folder / "adapter_model.safetensors"), metadata={"format": "pt"})
    return folder


def _pattern_value(pattern: dict, name: str, default):
    """PEFT's rank_pattern / alpha_pattern lookup (key is a regex-free suffix match in the plain case)."""
    for key, value in pattern.items():
        if name == key or name.endswith("." + key):
            return value
    return default


def load_peft(model: nn.Module, folder) -> dict[str, LLMLoRALinear]:
    """Inject our LoRA into `model` from a PEFT LoRA folder (PEFT-made or ours) and load its weights. Refuses what
    this module cannot represent (DoRA, bias, embeddings, modules_to_save, target_parameters, non-LoRA types)."""
    folder = Path(folder)
    with open(folder / "adapter_config.json", encoding="utf-8") as f:
        cfg = json.load(f)
    if cfg.get("peft_type") != "LORA":
        raise ValueError(f"not a LoRA adapter: peft_type={cfg.get('peft_type')}")
    for key in ("use_dora", "modules_to_save", "target_parameters", "trainable_token_indices", "layer_replication"):
        if cfg.get(key):
            raise ValueError(f"unsupported adapter_config field {key}={cfg[key]!r}")
    if cfg.get("bias", "none") != "none" or cfg.get("lora_bias"):
        raise ValueError("adapters with bias are not supported")
    targets = cfg["target_modules"]
    if isinstance(targets, str):
        raise ValueError("regex target_modules are not supported in the spike")
    r, alpha, rslora = int(cfg["r"]), float(cfg["lora_alpha"]), bool(cfg.get("use_rslora"))
    with safe_open(str(folder / "adapter_model.safetensors"), "pt") as f:
        state = {k: f.get_tensor(k) for k in f.keys()}
    by_module: dict[str, dict[str, torch.Tensor]] = {}
    for k, t in state.items():
        if not k.startswith(PEFT_PREFIX):
            raise ValueError(f"unexpected key {k}")
        stem = k[len(PEFT_PREFIX):]
        for part in ("lora_A", "lora_B"):
            suffix = f".{part}.weight"
            if stem.endswith(suffix):
                by_module.setdefault(stem[: -len(suffix)], {})[part] = t
                break
        else:
            raise ValueError(f"unsupported tensor {k} (only lora_A / lora_B of Linear layers)")
    injected = inject_lora(model, r, alpha, targets, rslora)
    missing = set(injected) - set(by_module)
    extra = set(by_module) - set(injected)
    if missing or extra:
        raise ValueError(f"module mismatch: missing in file {sorted(missing)[:5]}, not in model {sorted(extra)[:5]}")
    with torch.no_grad():
        for name, m in injected.items():
            rank = int(_pattern_value(cfg.get("rank_pattern") or {}, name, r))
            m.alpha = float(_pattern_value(cfg.get("alpha_pattern") or {}, name, alpha))
            a, b = by_module[name]["lora_A"], by_module[name]["lora_B"]
            if a.shape[0] != rank:
                raise ValueError(f"{name}: lora_A rank {a.shape[0]} != config rank {rank}")
            m.rank = rank
            m.lora_A.data = a.float().clone()
            m.lora_B.data = b.float().clone()
    return injected
