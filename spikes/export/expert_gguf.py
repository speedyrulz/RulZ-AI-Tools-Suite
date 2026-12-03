"""Routed-expert LoRA to a GGUF adapter, which convert_lora_to_gguf.py cannot do (it stops with "Unprocessed experts").

llama.cpp's runtime does apply LoRA to 3D expert tensors (build_lora_mm_id: mul_mat_id on lora_a then lora_b, scale
alpha / rank), so the missing piece is only the file. This spike:

1. converts everything except the expert tensors with convert_lora_to_gguf.py (it keeps the per-arch name mapping);
2. appends, with gguf-py, per expert stack:
     blk.N.ffn_gate_exps.weight.lora_a  [E, r, H]   lora_b [E, I, r]   (first half of gate_up's rows)
     blk.N.ffn_up_exps.weight.lora_a    [E, r, H]   lora_b [E, I, r]   (second half; lora_a is shared, so copied)
     blk.N.ffn_down_exps.weight.lora_a  [E, r, I]   lora_b [E, H, r]
   (PyTorch order; GGUF ne is the reverse, which is what llama-adapter.cpp validates.)

PEFT 0.22's on-disk names for target_parameters are ambiguous: two targeted parameters of one module are nested
wrappers, saved as "<module>.lora_A" (outer) and "<module>.base_layer.lora_A" (inner), with no parameter name. Which is
which is recovered here from the loaded PEFT model (ParamWrapper.parameter_name), not from the file. PEFT's layout of
one ParamWrapper (peft/tuners/lora/layer.py, get_delta_weight): lora_A [E*r, in] reshaped (E, r, in); lora_B
[out, r*E] reshaped (out, r, E) - expert-minor on B, expert-major on A.

Only Qwen3-MoE's fused layout (experts.gate_up_proj [E, 2I, H], experts.down_proj [E, H, I]) is handled.
"""
from __future__ import annotations

import json
import shutil
from pathlib import Path

import numpy as np
import torch
from safetensors import safe_open
from safetensors.torch import save_file

from gguf_tools import ConvertResult, convert_lora

PREFIX = "base_model.model."


def expert_param_names(peft_model) -> dict[str, str]:
    """{saved key stem (no prefix, no .lora_A.weight): targeted parameter name} for every ParamWrapper."""
    from peft.tuners.lora.layer import ParamWrapper

    out = {}
    for name, mod in peft_model.named_modules():
        if isinstance(mod, ParamWrapper):
            out[name.removeprefix(PREFIX)] = mod.parameter_name
    return out


def per_expert(a: torch.Tensor, b: torch.Tensor, n_exp: int) -> tuple[torch.Tensor, torch.Tensor]:
    """PEFT ParamWrapper factors -> A [E, r, in], B [E, out, r]."""
    a3 = a.reshape(n_exp, -1, a.shape[-1])
    b3 = b.reshape(b.shape[0], -1, n_exp).permute(2, 0, 1)
    return a3.contiguous(), b3.contiguous()


def convert_with_experts(peft_folder: Path, base_dir: Path, out: Path, peft_model, n_experts: int,
                         moe_intermediate: int) -> tuple[ConvertResult, dict]:
    peft_folder, out = Path(peft_folder), Path(out)
    cfg = json.loads((peft_folder / "adapter_config.json").read_text("utf-8"))
    if cfg.get("use_rslora") or cfg.get("rank_pattern") or cfg.get("alpha_pattern"):
        raise ValueError("fold rsLoRA / rank or alpha patterns first: the GGUF has one alpha and scales by alpha / r")
    names = expert_param_names(peft_model)
    with safe_open(str(peft_folder / "adapter_model.safetensors"), "pt") as f:
        state = {k: f.get_tensor(k) for k in f.keys()}
    experts, rest = {}, {}
    for k, t in state.items():
        stem = k.removeprefix(PREFIX).rsplit(".lora_", 1)[0]
        if stem in names:
            experts.setdefault(stem, {})["A" if ".lora_A." in k else "B"] = t
        else:
            rest[k] = t
    # 1. everything else through llama.cpp's converter
    tmp = out.parent / (out.stem + "_nonexpert")
    if tmp.exists():
        shutil.rmtree(tmp)
    tmp.mkdir(parents=True)
    cfg2 = dict(cfg, target_parameters=None)
    (tmp / "adapter_config.json").write_text(json.dumps(cfg2, indent=2), encoding="utf-8")
    save_file(rest, str(tmp / "adapter_model.safetensors"), metadata={"format": "pt"})
    part = out.parent / (out.stem + "_nonexpert.gguf")
    conv = convert_lora(tmp, base_dir, part)
    if not conv.ok:
        return conv, {}
    # 2. the expert tensors
    added: dict[str, np.ndarray] = {}
    for stem, ab in sorted(experts.items()):
        param = names[stem]
        block = int(stem.split("layers.", 1)[1].split(".", 1)[0])
        a, b = per_expert(ab["A"].float(), ab["B"].float(), n_experts)
        if param == "gate_up_proj":
            i = moe_intermediate
            if b.shape[1] != 2 * i:
                raise ValueError(f"{stem}: gate_up lora_B out {b.shape[1]} != 2 * {i}")
            added[f"blk.{block}.ffn_gate_exps.weight.lora_a"] = a.numpy()
            added[f"blk.{block}.ffn_gate_exps.weight.lora_b"] = b[:, :i].contiguous().numpy()
            added[f"blk.{block}.ffn_up_exps.weight.lora_a"] = a.numpy().copy()
            added[f"blk.{block}.ffn_up_exps.weight.lora_b"] = b[:, i:].contiguous().numpy()
        elif param == "down_proj":
            added[f"blk.{block}.ffn_down_exps.weight.lora_a"] = a.numpy()
            added[f"blk.{block}.ffn_down_exps.weight.lora_b"] = b.numpy()
        else:
            raise ValueError(f"{stem}: unhandled expert parameter {param}")
    _append_tensors(part, out, added)
    return ConvertResult(True, 0, out, conv.log_tail, conv.command), {"expert_tensors_added": sorted(added)}


def _append_tensors(src: Path, dst: Path, added: dict[str, np.ndarray]) -> None:
    """Copy src's KV and tensors to dst with gguf-py, plus `added` (float32)."""
    import gguf

    reader = gguf.GGUFReader(str(src))
    arch = reader.fields[gguf.Keys.General.ARCHITECTURE].contents()
    writer = gguf.GGUFWriter(str(dst), arch)
    for field in reader.fields.values():
        if field.name == gguf.Keys.General.ARCHITECTURE or field.name.startswith("GGUF."):
            continue
        vtype = field.types[0]
        sub = field.types[-1] if vtype == gguf.GGUFValueType.ARRAY else None
        writer.add_key_value(field.name, field.contents(), vtype, sub_type=sub)
    for t in reader.tensors:
        if t.tensor_type != gguf.GGMLQuantizationType.F32:
            raise ValueError(f"{t.name}: only F32 adapters are handled ({t.tensor_type.name})")
        writer.add_tensor(t.name, np.asarray(t.data, dtype=np.float32).reshape(
            tuple(int(x) for x in reversed(t.shape.tolist()))))
    for name, arr in added.items():
        writer.add_tensor(name, np.ascontiguousarray(arr, dtype=np.float32))
    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_tensors_to_file()
    writer.close()
