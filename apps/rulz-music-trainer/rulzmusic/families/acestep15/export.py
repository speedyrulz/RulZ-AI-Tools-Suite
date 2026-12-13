"""Export of an ACE-Step 1.5 adapter: one `.safetensors` for ComfyUI, and for plain LoRA also a PEFT adapter folder
for ACE-Step's own UI.

LoRA: the keys `base_model.model.<module>.lora_A.weight` [r, in] and `.lora_B.weight` [out, r], where `<module>` is the
module's name inside `model.decoder` (for example `layers.0.self_attn.q_proj`). Alpha / rank is folded into lora_B, so
the files are read at scale 1 and hold no alpha key. ComfyUI maps `base_model.model.<k>` onto
`diffusion_model.decoder.<k>.weight`.

LoKr: `lycoris_<module with "." as "_">.lokr_w1`, `.lokr_w2` and `.alpha` (1: the factors are full matrices), the
LyCORIS keys ComfyUI's ACEStep15 key map reads.

DoRA (on LoRA or LoKr) adds `<same stem>.dora_scale` [1, in] in fp32: the magnitude on the input axis, which is how
ComfyUI's weight_decompose reads a [1, in] scale. Only plain LoRA can be a PEFT folder: PEFT has no LoKr and cannot
read DoRA's input axis. The single file is the one that loads in ComfyUI in all four combinations.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import torch

from ... import __version__
from ...common.atomic import save_safetensors, writing
from ...common.lora import PEFT_PREFIX, SAVE_DTYPES, LoRALinear, export_state_dict

ACE_PREFIX = "base_model.model."
TRAINER_NAME = "RulZ Music Trainer"
BASE_MODELS = {
    "base": "ACE-Step/acestep-v15-base",
    "sft": "ACE-Step/acestep-v15-sft",
    "turbo": "ACE-Step/Ace-Step1.5 (acestep-v15-turbo)",
    "xl-base": "ACE-Step/acestep-v15-xl-base",
    "xl-sft": "ACE-Step/acestep-v15-xl-sft",
    "xl-turbo": "ACE-Step/acestep-v15-xl-turbo",
}
BASE_REPOS = {  # valid Hugging Face repo ids, and the folder inside the repo that holds the DiT ("" = the repo root)
    "base": ("ACE-Step/acestep-v15-base", ""),
    "sft": ("ACE-Step/acestep-v15-sft", ""),
    "turbo": ("ACE-Step/Ace-Step1.5", "acestep-v15-turbo"),
    "xl-base": ("ACE-Step/acestep-v15-xl-base", ""),
    "xl-sft": ("ACE-Step/acestep-v15-xl-sft", ""),
    "xl-turbo": ("ACE-Step/acestep-v15-xl-turbo", ""),
}
ADAPTER_INFO_NAME = "rulzmusic_adapter.json"
INFERENCE = {  # shift and steps a LoRA should be used with, per variant
    "turbo": {"shift": 3.0, "steps": 8},
    "base": {"shift": 1.0, "steps": 50},
    "sft": {"shift": 1.0, "steps": 50},
    "xl-turbo": {"shift": 3.0, "steps": 8},
    "xl-base": {"shift": 1.0, "steps": 50},
    "xl-sft": {"shift": 1.0, "steps": 50},
}
LYCORIS_PREFIX = "lycoris_"
STATE_SUFFIXES = (".lora_A.weight", ".lora_B.weight", ".lokr_w1", ".lokr_w2", ".alpha", ".dora_scale")
LORA_INIT = "lora_A kaiming_uniform(a=sqrt(5)), lora_B zeros (PEFT convention)"
LOKR_INIT = "lokr_w1 kaiming_uniform(a=sqrt(5)), lokr_w2 zeros (delta 0 at step 0)"


def _live(injected: dict[str, LoRALinear]) -> dict[str, LoRALinear]:
    live = {n: m for n, m in injected.items() if getattr(m, "trainable", True)}
    if not live:
        raise ValueError("no trainable adapter modules to export")
    bad = sorted(n for n, m in live.items() if m.kind not in ("lora", "lokr"))
    if bad:
        raise ValueError(f"only LoRA and LoKr (with or without DoRA) export as ace_peft, not OFT: {bad[:3]}")
    return live


def is_plain_lora(injected: dict[str, LoRALinear]) -> bool:
    """True when every live module is a LoRA without DoRA: the only adapter a PEFT folder can hold."""
    live = {n: m for n, m in injected.items() if getattr(m, "trainable", True)}
    return bool(live) and all(m.kind == "lora" and not getattr(m, "dora", False) for m in live.values())


def _check_plain_lora(injected: dict[str, LoRALinear]) -> dict[str, LoRALinear]:
    live = _live(injected)
    bad = sorted(n for n, m in live.items() if m.kind != "lora" or getattr(m, "dora", False))
    if bad:
        raise ValueError(f"only plain LoRA exports as a PEFT folder, not LoKr or DoRA: {bad[:3]}")
    return live


def ace_peft_state_dict(injected: dict[str, LoRALinear], dtype: torch.dtype = torch.float32
                        ) -> dict[str, torch.Tensor]:
    """The single-file state dict. LoRA: {base_model.model.<module>.lora_A.weight / lora_B.weight}, lora_B already
    times alpha / rank. LoKr: {lycoris_<module>.lokr_w1 / lokr_w2 / alpha}. With DoRA also `.dora_scale` [1, in] (fp32)
    under the same stem."""
    live = _live(injected)
    state = export_state_dict(live, dtype, "peft")
    out: dict[str, torch.Tensor] = {}
    for key, value in state.items():
        stem = key[len(PEFT_PREFIX):]
        suffix = next(s for s in STATE_SUFFIXES if stem.endswith(s))
        module = stem[:-len(suffix)]
        if live[module].kind == "lokr":
            out[f"{LYCORIS_PREFIX}{module.replace('.', '_')}{suffix}"] = value
        else:
            out[ACE_PREFIX + stem] = value
    return out


def ace_peft_metadata(injected: dict[str, LoRALinear], variant: str = "base", stage: str = "acoustic",
                      **extra: Any) -> dict[str, str]:
    """Metadata strings of the single file: base model, variant, stage, adapter (lora or lokr), DoRA, the LoRA's rank,
    original alpha and folding or the LoKr factor, trainer, and the shift and steps to sample with. `extra` entries
    (trigger, rights, ...) are stored as `rulzmusic_<name>`."""
    live = _live(injected)
    kind = next(iter(live.values())).kind
    inference = INFERENCE[variant]
    meta = {
        "format": "pt",
        "rulzmusic_base_model": BASE_MODELS[variant],
        "rulzmusic_variant": variant,
        "rulzmusic_stage": stage,
        "rulzmusic_adapter": kind,
        "rulzmusic_dora": "true" if any(getattr(m, "dora", False) for m in live.values()) else "false",
        "rulzmusic_trainer": TRAINER_NAME,
        "rulzmusic_trainer_version": __version__,
        "rulzmusic_inference_shift": str(inference["shift"]),
        "rulzmusic_inference_steps": str(inference["steps"]),
    }
    if kind == "lokr":
        meta["rulzmusic_lokr_factor"] = str(max(m.factor for m in live.values()))
        meta["rulzmusic_lokr_init"] = LOKR_INIT
        meta["rulzmusic_lokr_alpha"] = "alpha key 1: full-matrix factors, read at scale 1"
    else:
        ranks = sorted({m.rank for m in live.values()})
        alphas = sorted({float(m.alpha) for m in live.values()})
        meta["rulzmusic_rank"] = str(ranks[0] if len(ranks) == 1 else max(ranks))
        meta["rulzmusic_alpha"] = str(alphas[0] if len(alphas) == 1 else max(alphas))
        meta["rulzmusic_alpha_folded"] = "alpha / rank is folded into lora_B; read at scale 1 (alpha = rank)"
        meta["rulzmusic_lora_init"] = LORA_INIT
        if len(ranks) > 1 or len(alphas) > 1:
            meta["rulzmusic_alpha_by_module"] = json.dumps({n: float(m.alpha) for n, m in live.items()},
                                                           sort_keys=True)
            meta["rulzmusic_rank_by_module"] = json.dumps({n: m.rank for n, m in live.items()}, sort_keys=True)
    if meta["rulzmusic_dora"] == "true":
        meta["rulzmusic_dora_axis"] = "input axis: <stem>.dora_scale [1, in], ComfyUI's weight_decompose"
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
    """adapter_config.json of the PEFT folder: lora_alpha = r because alpha is folded into lora_B. Only keys that
    every PEFT version knows (no keys of newer versions, no extra keys), and a valid repo id as the base model; the
    folder inside the repo (turbo) goes to `rulzmusic_adapter.json`, not here."""
    live = _check_plain_lora(injected)
    rank = max(m.rank for m in live.values())
    config: dict[str, Any] = {
        "peft_type": "LORA",
        "task_type": "FEATURE_EXTRACTION",  # the type ACE-Step's own trainer wraps the decoder with
        "r": rank,
        "lora_alpha": float(rank),
        "lora_dropout": 0.0,
        "target_modules": sorted({name.rsplit(".", 1)[-1] for name in live}),
        "bias": "none",
        "fan_in_fan_out": False,
        "base_model_name_or_path": BASE_REPOS[variant][0],
    }
    rank_pattern = {n: m.rank for n, m in live.items() if m.rank != rank}
    if rank_pattern:
        config["rank_pattern"] = rank_pattern
        config["alpha_pattern"] = {n: float(r) for n, r in rank_pattern.items()}
    return config


def save_peft_folder(injected: dict[str, LoRALinear], folder: str | Path, variant: str = "base",
                     dtype: torch.dtype | str = torch.float32, **extra: Any) -> Path:
    """Write `adapter_model.safetensors` (same keys as the single file), `adapter_config.json` and
    `rulzmusic_adapter.json` (the base repo, the folder inside it, the variant; the same facts are in the weights'
    header as `rulzmusic_*` entries)."""
    _check_plain_lora(injected)  # before anything is written: LoKr and DoRA leave no empty folder behind
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    repo, subfolder = BASE_REPOS[variant]
    info = {"base_model": repo, "base_model_subfolder": subfolder, "variant": variant, "trainer": TRAINER_NAME}
    for key in ("rights_source", "rights_note"):  # the dataset's rights travel with the adapter
        if key in extra:
            info[key] = str(extra[key])
    save_safetensors(ace_peft_state_dict(injected, _dtype(dtype)), folder / "adapter_model.safetensors",
                     metadata={"format": "pt", **{f"rulzmusic_{k}": v for k, v in info.items()}})
    config = peft_adapter_config(injected, variant)
    for name, data in (("adapter_config.json", config), (ADAPTER_INFO_NAME, info)):
        with writing(folder / name) as tmp:  # whole or not at all, as the weights (same bytes as before)
            tmp.write_text(json.dumps(data, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return folder


# ---------------------------------------------------------------- full fine-tune (M10): extracted LoRA factors
class FactorModule:
    """One extracted layer in the shape the exporters above read from a LoRALinear: plain LoRA (`kind` "lora", no
    DoRA), `adapter_params()` with `lora_down` [r, in] and `lora_up` [out, r], `rank` and `alpha` (alpha = rank, so the
    scale folded into lora_B is 1). The rank is the layer's own: a layer smaller than the requested rank is capped."""

    kind = "lora"
    dora = False
    trainable = True

    def __init__(self, down: torch.Tensor, up: torch.Tensor, rank: int, alpha: float):
        self.rank, self.alpha = int(rank), float(alpha)
        self.scale = self.alpha / self.rank
        self._parts = {"lora_down": down, "lora_up": up}

    def adapter_params(self) -> dict[str, torch.Tensor]:
        return self._parts


def factor_modules(factors: dict[tuple[str, str], Any], root: str = "decoder") -> dict[str, FactorModule]:
    """{decoder module name: FactorModule} from one rank's `{(root, name): LoraFactors}`; any other root is refused."""
    out: dict[str, FactorModule] = {}
    for (r, name), f in factors.items():
        if r != root:
            raise ValueError(f"ACE-Step 1.5 exports the {root!r} root only, not {r!r}")
        out[name] = FactorModule(f.down, f.up, f.rank, f.alpha)
    return out


def finetune_export(factors: dict[int, dict[tuple[str, str], Any]], out_dir: str | Path, name: str, *,
                    variant: str, step: int, final: bool, partial: bool, meta: dict | None = None,
                    dtype: torch.dtype | str = torch.float32) -> list[Path]:
    """Write one LoRA per rank through the normal exporters: `<name>-ft-r<rank>.safetensors` (ComfyUI's single file)
    and the PEFT folder `<name>-ft-r<rank>_peft`; a non-final save is `<name>-ft-step<step:06d>-r<rank>`. Keys,
    folding and metadata are those of a trained LoRA; rank and alpha are per layer (see peft_adapter_config for the
    folder's rank_pattern). `meta` entries (strings or JSON-able) are stored as `rulzmusic_<key>`, plus the fine-tune's
    own `finetune`, `finetune_rank`, `finetune_step`, `finetune_final`, `finetune_partial`. Needs no model."""
    out_dir = Path(out_dir)
    extra = {k: v for k, v in (meta or {}).items() if k not in ("variant", "dtype")}
    paths: list[Path] = []
    for rank in sorted(factors):
        modules = factor_modules(factors[rank])
        if not modules:
            raise ValueError(f"no layer has an extracted LoRA at rank {rank}")
        stem = f"{name}-ft-r{rank}" if final else f"{name}-ft-step{int(step):06d}-r{rank}"
        info = dict(extra, finetune="full fine-tune of the selected decoder Linear weights, extracted as LoRA",
                    finetune_rank=str(rank), finetune_step=str(int(step)), finetune_final=str(bool(final)).lower(),
                    finetune_partial=str(bool(partial)).lower())
        single = save_ace_peft(modules, out_dir / f"{stem}.safetensors", variant, dtype, **info)
        folder = save_peft_folder(modules, out_dir / f"{stem}_peft", variant, dtype, **info)
        paths += [single, folder]
    return paths
