"""The logits check's Hugging Face reference in fp32 without holding the whole model in fp32.

An 8B base is 33 GB in fp32, and the forward needs one decoder layer of it at a time. `load_streamed` lets transformers
map every weight to its place in the checkpoint's own safetensors files (its disk offload: nothing is copied or written),
then reads a unit's weights, cast to fp32 as from_pretrained casts them, right before the unit runs and lets them go
right after. A unit is a whole decoder layer, an embedding or the head: a layer rather than each Linear, because some
models read a submodule's weight without calling the submodule (Qwen3.5's conv1d).

Between runs a parameter is a placeholder of the right shape and dtype on the CPU that takes four bytes and reads as NaN:
PEFT puts its adapters on it as on any weight, and a weight used outside its unit gives NaN logits (`hf_logprobs`
refuses those), never a wrong number.
"""
from __future__ import annotations

import warnings
from dataclasses import dataclass, field
from pathlib import Path

from .gguf import ExportError


def _placeholder(shape):
    import torch

    return torch.full((1,), float("nan"), dtype=torch.float32).expand(shape)


def _where(hook, name: str) -> tuple[str, str] | None:
    """(safetensors file, tensor name in it) of a weight that accelerate's hook would read, None when it has none: a
    weight the checkpoint does not store, or stores only under the name it is tied to."""
    prefixed = getattr(hook, "weights_map", None)
    entry = getattr(getattr(prefixed, "dataset", None), "index", {}).get(getattr(prefixed, "prefix", "") + name)
    if not entry or not entry.get("safetensors_file"):
        return None
    return entry["safetensors_file"], entry.get("weight_name", name)


def _read(file: str, name: str):
    """One tensor in fp32, read (not mapped): Windows reserves memory for the whole file for every mapping, and a tensor
    that is fp32 already would keep its mapping."""
    import torch
    from safetensors import safe_open

    with safe_open(file, framework="pt", device="cpu", backend="pread") as f:
        return f.get_tensor(name).to(torch.float32)


@dataclass
class Unit:
    """Weights that come and go together: (module, parameter name, safetensors file, the tensor's name in it)."""
    rows: list[tuple] = field(default_factory=list)

    @property
    def bytes(self) -> int:
        return sum(4 * m._parameters[k].numel() for m, k, _, _ in self.rows)

    def load(self, *_):
        for m, k, file, name in self.rows:
            m._parameters[k].data = _read(file, name)

    def drop(self, *_):
        for m, k, _, _ in self.rows:
            m._parameters[k].data = _placeholder(m._parameters[k].shape)


def _device_map(base_path: Path) -> dict[str, str]:
    """The decoder's layers and embeddings and the head on "disk", the rest (final norm, rotary) on the CPU.
    TypeError for a model without such a decoder."""
    from accelerate import init_empty_weights
    from transformers import AutoConfig, AutoModelForCausalLM

    from rulzllm.model.seam import find_decoder

    with init_empty_weights(include_buffers=False):
        model = AutoModelForCausalLM.from_config(AutoConfig.from_pretrained(str(base_path)))
    decoder, _, _ = find_decoder(model)
    out = {}

    def walk(mod, prefix: str) -> None:
        for name, m in mod.named_children():
            if m is decoder or any(c is decoder for c in m.modules()):  # (a multimodal model nests its text decoder)
                walk(m, f"{prefix}{name}.")
            else:
                big = any(p.dim() > 1 for p in m.parameters())
                out[prefix + name] = "disk" if big else "cpu"

    walk(model, "")
    return out


def load_streamed(base_path) -> tuple[object, int] | None:
    """(the fp32 model in eval mode, the most fp32 bytes it holds at once), or None when this base cannot be streamed:
    a layout this does not know, or weights that are not in its safetensors files as they are used
    (transformers fuses the experts of most MoE models). ExportError names a damaged weight file."""
    import torch
    from accelerate.hooks import remove_hook_from_module
    from safetensors import SafetensorError
    from transformers import AutoModelForCausalLM

    from rulzllm.model.load import damaged_shards
    from rulzllm.model.seam import find_decoder

    try:
        where = _device_map(Path(base_path))
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            model = AutoModelForCausalLM.from_pretrained(str(base_path), dtype=torch.float32, use_kernels=False,
                                                         device_map=where).eval()
    except SafetensorError as e:  # its message names no file
        bad = damaged_shards(Path(base_path))
        if not bad:
            raise
        raise ExportError(f"{base_path}: {', '.join(bad)} is damaged or incomplete (not a whole .safetensors file)") from e
    except (ValueError, TypeError, ImportError):  # (transformers: "needed to be re-saved", or a quantized base's
        return None                               # missing package; find_decoder: another layout)
    _, layers, _ = find_decoder(model)
    layer_of = {id(m): i for i, layer in enumerate(layers) for m in layer.modules()}
    units: dict[object, tuple[object, Unit]] = {}
    for m in list(model.modules()):
        hook = m.__dict__.get("_hf_hook")
        names = [k for k, p in m._parameters.items() if p is not None and p.is_meta]
        found = {k: _where(hook, k) for k in names}
        if None in found.values():
            return None
        if hook is not None:
            hook.offload = False  # (its detach would read every weight back)
            remove_hook_from_module(m)
        if not names:
            continue
        i = layer_of.get(id(m))
        owner = m if i is None else layers[i]
        unit = units.setdefault(id(owner), (owner, Unit()))[1]
        for k in names:
            unit.rows.append((m, k, *found[k]))
            m._parameters[k] = torch.nn.Parameter(_placeholder(m._parameters[k].shape), requires_grad=False)
    left = [*model.parameters(), *model.buffers()]
    if not units or any(t.is_meta for t in left):
        return None
    for owner, unit in units.values():
        owner.register_forward_pre_hook(unit.load)
        owner.register_forward_hook(unit.drop, always_call=True)
    model.__dict__.pop("hf_device_map", None)  # everything is on the CPU now (PEFT would dispatch it again)
    streamed = {id(m._parameters[k]) for _, u in units.values() for m, k, _, _ in u.rows}
    resident = sum(t.numel() * t.element_size() for t in left if id(t) not in streamed)
    return model, resident + max(u.bytes for _, u in units.values())
