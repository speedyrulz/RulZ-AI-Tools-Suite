"""YuE2 LoRA files: ComfyUI's layout (ai-toolkit's YuE2 exporter), `diffusion_model.<NAR path>` and
`text_encoders.<AR path>` with `.lora_A.weight` / `.lora_B.weight`, alpha / rank folded into lora_B. The metadata
records the base model, the settings, the rights and the YuE2 licence (CC BY-NC 4.0)."""
from __future__ import annotations

import json
import os
from dataclasses import asdict
from pathlib import Path
from typing import Any

import torch

from .stage import YuE2Settings, comfy_state_dict

TRAINER_NAME = "RulZ Music Trainer"
BASE_MODEL = "m-a-p/YuE2-3B (ComfyUI repack Comfy-Org/YuE2)"
LICENSE_NOTE = "YuE2 weights are under CC BY-NC 4.0 (non-commercial); this LoRA is a derivative of them."


def write_lora(path: Path, pairs: dict[str, tuple[torch.Tensor, torch.Tensor]], settings: YuE2Settings,
               meta: dict[str, Any]) -> Path:
    """Write the ComfyUI file atomically (a temp file, then replace); returns its path."""
    from safetensors.torch import save_file

    tensors = comfy_state_dict(pairs, float(settings.alpha) / int(settings.rank))
    info = {"trainer": TRAINER_NAME, "family": "yue2", "base_model": BASE_MODEL, "license": LICENSE_NOTE,
            "settings": json.dumps({k: (list(v) if isinstance(v, tuple) else v) for k, v in asdict(settings).items()
                                    if k != "license_accepted"}),
            **{k: (v if isinstance(v, str) else json.dumps(v)) for k, v in meta.items()}}
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.tmp")
    save_file(tensors, str(tmp), metadata=info)
    os.replace(tmp, path)
    return path


def pairs_from_checkpoint(tensors: dict[str, torch.Tensor], net: str = "yue2") -> dict[str, tuple[torch.Tensor, torch.Tensor]]:
    """The loop's checkpoint tensors (`<net>.<module>.lora_down.weight` / `.lora_up.weight`) as {module: (down, up)}."""
    prefix = net + "."
    found: dict[str, dict[str, torch.Tensor]] = {}
    for key, value in tensors.items():
        for part in ("lora_down", "lora_up"):
            suffix = f".{part}.weight"
            if key.startswith(prefix) and key.endswith(suffix):
                found.setdefault(key[len(prefix):-len(suffix)], {})[part] = value
                break
        else:
            raise ValueError(f"unexpected checkpoint parameter: {key}")
    pairs = {}
    for module, got in found.items():
        if set(got) != {"lora_down", "lora_up"}:
            raise ValueError(f"incomplete LoRA tensors for {module}")
        pairs[module] = (got["lora_down"], got["lora_up"])
    if not pairs:
        raise ValueError("checkpoint contains no adapters")
    return pairs
