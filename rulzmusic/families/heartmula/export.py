"""HeartMuLa LoRA files. HeartMuLa has no LoRA format of its own (heartlib has no adapter code and ComfyUI has no
built-in HeartMuLa nodes), so two layouts are written:

- `<name>.safetensors`: keys `<module>.lora_A.weight` / `.lora_B.weight` named after heartlib's own parameters
  (`backbone.layers.0.attn.q_proj`), alpha / rank folded into lora_B, for loaders that merge such files.
- `<name>_peft/`: a PEFT adapter folder (`adapter_config.json`, `adapter_model.safetensors`) for
  `peft.PeftModel.from_pretrained(<heartlib HeartMuLa>, folder)`.

The metadata records the base model, the settings and the rights. HeartMuLa's weights are Apache-2.0."""
from __future__ import annotations

import json
import os
import shutil
from dataclasses import asdict
from pathlib import Path
from typing import Any

import torch

from .stage import HeartMuLaSettings

TRAINER_NAME = "RulZ Music Trainer"
BASE_MODEL = "HeartMuLa/HeartMuLa-oss-3B-happy-new-year"
LICENSE_NOTE = "HeartMuLa weights and heartlib code are under Apache-2.0."


def _settings_json(settings: HeartMuLaSettings) -> str:
    return json.dumps({k: (list(v) if isinstance(v, tuple) else v) for k, v in asdict(settings).items()})


def write_lora(out_dir: Path, name: str, pairs: dict[str, tuple[torch.Tensor, torch.Tensor]],
               settings: HeartMuLaSettings, meta: dict[str, Any]) -> dict[str, Path]:
    """Write both layouts atomically (temp files, then replace); returns {"lora": file, "peft_folder": folder}."""
    from safetensors.torch import save_file

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    rank, alpha = int(settings.rank), float(settings.alpha)
    scale = alpha / rank
    info = {"trainer": TRAINER_NAME, "family": "heartmula", "base_model": BASE_MODEL, "license": LICENSE_NOTE,
            "settings": _settings_json(settings),
            **{k: (v if isinstance(v, str) else json.dumps(v)) for k, v in meta.items()}}
    folded, peft = {}, {}
    for module, (down, up) in sorted(pairs.items()):
        a = down.detach().to("cpu", torch.float32)
        b = up.detach().to("cpu", torch.float32)
        folded[f"{module}.lora_A.weight"] = a.to(torch.bfloat16).contiguous()
        folded[f"{module}.lora_B.weight"] = (b * scale).to(torch.bfloat16).contiguous()
        peft[f"base_model.model.{module}.lora_A.weight"] = a.contiguous()
        peft[f"base_model.model.{module}.lora_B.weight"] = b.contiguous()
    lora = out_dir / f"{name}.safetensors"
    tmp = lora.with_name(f".{lora.name}.tmp")
    save_file(folded, str(tmp), metadata=info)
    os.replace(tmp, lora)

    folder = out_dir / f"{name}_peft"
    staging = out_dir / f".{name}_peft.tmp"
    if staging.exists():
        shutil.rmtree(staging)
    staging.mkdir()
    targets = sorted({m.rsplit(".", 1)[-1] for m in pairs})
    config = {"peft_type": "LORA", "task_type": None, "base_model_name_or_path": BASE_MODEL, "r": rank,
              "lora_alpha": alpha, "lora_dropout": float(settings.dropout), "bias": "none",
              "target_modules": targets, "layers_to_transform": None, "fan_in_fan_out": False,
              "init_lora_weights": True, "use_dora": False, "use_rslora": False, "modules_to_save": None}
    (staging / "adapter_config.json").write_text(json.dumps(config, indent=2), encoding="utf-8")
    save_file(peft, str(staging / "adapter_model.safetensors"), metadata={"format": "pt", **info})
    if folder.exists():
        old = out_dir / f".{name}_peft.old"
        if old.exists():
            shutil.rmtree(old)
        folder.rename(old)
        staging.rename(folder)
        shutil.rmtree(old)
    else:
        staging.rename(folder)
    return {"lora": lora, "peft_folder": folder}


def pairs_from_checkpoint(tensors: dict[str, torch.Tensor], net: str = "heartmula"
                          ) -> dict[str, tuple[torch.Tensor, torch.Tensor]]:
    """The loop's checkpoint tensors (`<net>.<module>.lora_down.weight` / `.lora_up.weight`) as {module: (down, up)}."""
    from ..yue2.export import pairs_from_checkpoint as pairs

    return pairs(tensors, net=net)
