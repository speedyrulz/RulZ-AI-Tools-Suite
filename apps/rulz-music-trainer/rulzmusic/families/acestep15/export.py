"""Export of an ACE-Step 1.5 LoRA: one `.safetensors` for ComfyUI and a PEFT adapter folder for ACE-Step's own UI.

Both carry the keys `base_model.model.<module>.lora_A.weight` [r, in] and `.lora_B.weight` [out, r], where `<module>`
is the module's name inside `model.decoder` (for example `layers.0.self_attn.q_proj`). Alpha / rank is folded into
lora_B, so the files are read at scale 1 and hold no alpha key. ComfyUI maps `base_model.model.<k>` onto
`diffusion_model.decoder.<k>.weight`.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import torch

from ... import __version__
from ...common.atomic import save_safetensors
from ...common.lora import PEFT_CONFIG_TEMPLATE, PEFT_PREFIX, SAVE_DTYPES, LoRALinear, export_state_dict

ACE_PREFIX = "base_model.model."
TRAINER_NAME = "RulZ Music Trainer"
BASE_MODELS = {
    "base": "ACE-Step/acestep-v15-base",
    "sft": "ACE-Step/acestep-v15-sft",
    "turbo": "ACE-Step/Ace-Step1.5 (acestep-v15-turbo)",
}
INFERENCE = {  # shift and steps a LoRA should be used with, per variant
    "turbo": {"shift": 3.0, "steps": 8},
    "base": {"shift": 1.0, "steps": 50},
    "sft": {"shift": 1.0, "steps": 50},
}
LORA_INIT = "lora_A kaiming_uniform(a=sqrt(5)), lora_B zeros (PEFT convention)"


def _check_plain_lora(injected: dict[str, LoRALinear]) -> dict[str, LoRALinear]:
    live = {n: m for n, m in injected.items() if getattr(m, "trainable", True)}
    if not live:
        raise ValueError("no trainable LoRA modules to export")
    bad = sorted(n for n, m in live.items() if m.kind != "lora" or getattr(m, "dora", False))
    if bad:
        raise ValueError(f"only plain LoRA exports as ace_peft / PEFT, not LoKr, OFT or DoRA: {bad[:3]}")
    return live


def ace_peft_state_dict(injected: dict[str, LoRALinear], dtype: torch.dtype = torch.float32
                        ) -> dict[str, torch.Tensor]:
    """{base_model.model.<module>.lora_A.weight / lora_B.weight}: lora_B already times alpha / rank."""
    live = _check_plain_lora(injected)
    state = export_state_dict(live, dtype, "peft")
    return {ACE_PREFIX + key[len(PEFT_PREFIX):]: value for key, value in state.items()}


def ace_peft_metadata(injected: dict[str, LoRALinear], variant: str = "base", stage: str = "acoustic",
                      **extra: Any) -> dict[str, str]:
    """Metadata strings of the single file: base model, variant, stage, rank, original alpha, folding, trainer, and the
    shift and steps to sample with. `extra` entries (trigger, rights, ...) are stored as `rulzmusic_<name>`."""
    live = _check_plain_lora(injected)
    ranks = sorted({m.rank for m in live.values()})
    alphas = sorted({float(m.alpha) for m in live.values()})
    inference = INFERENCE[variant]
    meta = {
        "format": "pt",
        "rulzmusic_base_model": BASE_MODELS[variant],
        "rulzmusic_variant": variant,
        "rulzmusic_stage": stage,
        "rulzmusic_rank": str(ranks[0] if len(ranks) == 1 else max(ranks)),
        "rulzmusic_alpha": str(alphas[0] if len(alphas) == 1 else max(alphas)),
        "rulzmusic_alpha_folded": "alpha / rank is folded into lora_B; read at scale 1 (alpha = rank)",
        "rulzmusic_lora_init": LORA_INIT,
        "rulzmusic_trainer": TRAINER_NAME,
        "rulzmusic_trainer_version": __version__,
        "rulzmusic_inference_shift": str(inference["shift"]),
        "rulzmusic_inference_steps": str(inference["steps"]),
    }
    if len(ranks) > 1 or len(alphas) > 1:
        meta["rulzmusic_alpha_by_module"] = json.dumps({n: float(m.alpha) for n, m in live.items()}, sort_keys=True)
        meta["rulzmusic_rank_by_module"] = json.dumps({n: m.rank for n, m in live.items()}, sort_keys=True)
    for key, value in extra.items():
        meta[f"rulzmusic_{key}"] = value if isinstance(value, str) else json.dumps(value)
    return meta


def _dtype(dtype: torch.dtype | str) -> torch.dtype:
    return SAVE_DTYPES[dtype] if isinstance(dtype, str) else dtype


def save_ace_peft(injected: dict[str, LoRALinear], path: str | Path, variant: str = "base",
                  dtype: torch.dtype | str = torch.float32, **extra: Any) -> Path:
    """Write the single `.safetensors` (keys and metadata as described in the module docstring)."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    save_safetensors(ace_peft_state_dict(injected, _dtype(dtype)), path,
                     metadata=ace_peft_metadata(injected, variant, **extra))
    return path


def peft_adapter_config(injected: dict[str, LoRALinear], variant: str = "base") -> dict[str, Any]:
    """adapter_config.json of the PEFT folder: lora_alpha = r because alpha is folded into lora_B."""
    live = _check_plain_lora(injected)
    config = dict(PEFT_CONFIG_TEMPLATE)
    rank = max(m.rank for m in live.values())
    config["r"] = rank
    config["lora_alpha"] = float(rank)
    config["target_modules"] = sorted({name.rsplit(".", 1)[-1] for name in live})
    config["rank_pattern"] = {n: m.rank for n, m in live.items() if m.rank != rank}
    config["alpha_pattern"] = {n: float(m.rank) for n, m in live.items() if m.rank != rank}
    config["peft_type"] = "LORA"
    config["task_type"] = "FEATURE_EXTRACTION"  # the type ACE-Step's own trainer wraps the decoder with
    config["base_model_name_or_path"] = BASE_MODELS[variant]
    return config


def save_peft_folder(injected: dict[str, LoRALinear], folder: str | Path, variant: str = "base",
                     dtype: torch.dtype | str = torch.float32, **extra: Any) -> Path:
    """Write `adapter_model.safetensors` (same keys as the single file) and `adapter_config.json`."""
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    save_safetensors(ace_peft_state_dict(injected, _dtype(dtype)), folder / "adapter_model.safetensors",
                     metadata={"format": "pt"})
    config = peft_adapter_config(injected, variant)
    (folder / "adapter_config.json").write_text(json.dumps(config, indent=2, sort_keys=True) + "\n",
                                                encoding="utf-8")
    return folder
