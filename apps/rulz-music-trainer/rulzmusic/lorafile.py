"""LoRA files for Try it: what a file is, whether it can be used, and its tensors. Imports no torch.

Only the `.safetensors` files this app writes for ACE-Step 1.5 (LoRA, LoKr) and Stable Audio 3 (LoRA, DoRA) are taken,
LoRAs extracted from a full fine-tune included. `inspect` decides from the file's header alone, a JSON block of names and
shapes: nothing in a file is ever unpickled or run, whatever its name says. A file that is not one of these is refused
with a sentence for the user (LoraFileError).

Whether every layer of the file is in the model is only known once the model is there: the stages call `check_fit`.
"""
from __future__ import annotations

import json
import math
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from .families.acestep15.settings import TRAIN_VARIANTS
from .families.stableaudio3.settings import REPOS
from .publish import FAMILY_NAMES

MAX_HEADER = 16 * 1024 * 1024  # bytes; the header of a real LoRA is well under 1 MB
MAX_FILES = 2
VARIANTS = {"acestep15": TRAIN_VARIANTS, "stableaudio3": tuple(REPOS)}
KEYS = {
    "acestep15": (re.compile(r"base_model\.model\.(.+)\.(lora_A|lora_B)\.weight"),
                  re.compile(r"lycoris_(.+)\.(lokr_w1|lokr_w2|alpha)")),
    "stableaudio3": (re.compile(r"((?:model|conditioners)\..+)\.parametrizations\.weight\.0\."
                                r"(lora_A|lora_B|magnitude|baked_vnorm_row)"),),
}
DTYPES = ("F16", "BF16", "F32")
ADAPTERS = {"lora": "LoRA", "lokr": "LoKr", "dora-rows": "DoRA"}


class LoraFileError(ValueError):
    """A sentence for the user: why this LoRA file cannot be used."""


@dataclass(frozen=True)
class LoraFile:
    path: Path
    family: str
    variant: str
    adapter: str  # lora, lokr or dora-rows
    alpha: float | None  # None: already folded into the factors (they are used at scale 1)
    modules: dict[str, dict[str, tuple[str, tuple[int, ...]]]]  # {module as the file names it: {part: (key, shape)}}

    @property
    def name(self) -> str:
        return self.path.name

    def label(self) -> str:
        return (f"{FAMILY_NAMES[self.family]} ({self.variant}), {ADAPTERS[self.adapter]}, {len(self.modules)} layers")

    def tensors(self) -> dict[str, dict[str, Any]]:
        """{module: {part: float32 tensor on the CPU}}. Copies, so the file is not kept open. A LoraFileError when a
        weight is not a finite number: strength 0 would not give the base model back."""
        import torch
        from safetensors import safe_open

        with safe_open(str(self.path), framework="pt", device="cpu") as f:
            out = {module: {part: f.get_tensor(key).to(torch.float32, copy=True) for part, (key, _) in parts.items()}
                   for module, parts in self.modules.items()}
        for module, parts in out.items():
            if not all(bool(torch.isfinite(t).all()) for t in parts.values()):
                raise LoraFileError(f"{self.name} is damaged: layer {module[:80]} has numbers that are not finite.")
        return out


def read_header(path: Path) -> tuple[dict[str, str], dict[str, dict]]:
    """(metadata, {key: {"dtype", "shape", "data_offsets"}}) of a safetensors file. ValueError when it is anything else
    or cut short."""
    size = path.stat().st_size
    with open(path, "rb") as f:
        length = int.from_bytes(f.read(8), "little")
        if not 2 <= length <= min(MAX_HEADER, size - 8):
            raise ValueError("no safetensors header")
        try:
            header = json.loads(f.read(length).decode("utf-8"))
        except RecursionError:
            raise ValueError("a header nested too deeply") from None
    if not isinstance(header, dict):
        raise ValueError("the header is not a table")
    meta = header.pop("__metadata__", None) or {}
    if not isinstance(meta, dict) or not all(isinstance(v, str) for v in meta.values()):
        raise ValueError("the metadata is not text")
    end = 0
    for entry in header.values():
        if not isinstance(entry, dict) or not isinstance(entry.get("dtype"), str):
            raise ValueError("a damaged entry")
        numbers = [entry.get("shape"), entry.get("data_offsets")]
        if not all(isinstance(n, list) and all(type(v) is int and v >= 0 for v in n) for n in numbers) \
                or len(entry["data_offsets"]) != 2:
            raise ValueError("a damaged entry")
        end = max(end, entry["data_offsets"][1])
    if 8 + length + end != size:
        raise ValueError("the file is cut short or has something added")
    return meta, header


def inspect(path: str | Path) -> LoraFile:
    """What the LoRA file at `path` is, or a LoraFileError saying why it cannot be used. For Stable Audio 3's ComfyUI file
    it is the `_sa3` file of the same export, which holds the whole adapter."""
    path = Path(str(path).strip().strip('"')).absolute()  # Windows' "Copy as path" adds the quotes
    name = path.name
    if path.suffix.lower() != ".safetensors":
        raise LoraFileError(f"{name} is not a .safetensors file: only those are loaded.")
    try:
        if not path.is_file():
            raise LoraFileError(f"There is no file {path}.")
        meta, header = read_header(path)
    except LoraFileError:
        raise
    except (OSError, ValueError) as e:
        raise LoraFileError(f"{name} is not a whole, real .safetensors file ({e}).") from None
    family = meta.get("rulzmusic_family") or meta.get("family") or ""
    variant = meta.get("rulzmusic_variant", "")
    if meta.get("rulzmusic_finetune") == "delta":
        raise LoraFileError(f"{name} is a full fine-tune's change file, not a LoRA: choose a LoRA extracted from it.")
    if family in FAMILY_NAMES and family not in KEYS:
        raise LoraFileError(f"{name} is a {FAMILY_NAMES[family]} LoRA: only ACE-Step 1.5 and Stable Audio 3 files can be "
                            "tried here. Use the run's checkpoint instead.")
    if not family and meta.get("rulzmusic_base_model", "").startswith("ACE-Step/"):
        family = "acestep15"  # its exports name the base model, not the family
    if family not in KEYS or not variant:
        raise LoraFileError(f"{name} does not say it was made by RulZ Music Trainer: files from other tools cannot be "
                            "tried yet.")
    if variant not in VARIANTS[family]:
        raise LoraFileError(f"{name} is for the {FAMILY_NAMES[family]} model {variant!r}, which cannot be tried here.")
    if meta.get("rulzmusic_layout") == "comfyui":
        return _official(path, meta)
    if family == "acestep15" and (meta.get("rulzmusic_dora") == "true" or any(k.endswith(".dora_scale") for k in header)):
        raise LoraFileError(f"{name} is an ACE-Step DoRA, which cannot be loaded from a file yet: use the run's checkpoint "
                            "instead.")
    modules = _modules(name, family, header)
    adapter = _adapter(name, modules)
    alpha = None
    if family == "stableaudio3":
        try:
            alpha = float(meta.get("rulzmusic_alpha", ""))
        except ValueError:
            alpha = math.nan
        if not (math.isfinite(alpha) and alpha > 0) or adapter != meta.get("rulzmusic_adapter"):
            raise LoraFileError(f"{name} is damaged: its settings do not match its contents.")
    return LoraFile(path, family, variant, adapter, alpha, modules)


def _official(path: Path, meta: dict[str, str]) -> LoraFile:
    """The `_sa3` file that was written together with a Stable Audio 3 ComfyUI file."""
    other = path.with_name(f"{path.stem}_sa3.safetensors")
    if not other.is_file():
        raise LoraFileError(f"{path.name} is the ComfyUI copy of a Stable Audio 3 LoRA. Try it needs {other.name}, which was "
                            "saved next to it.")
    try:
        theirs = read_header(other)[0]
    except (OSError, ValueError) as e:
        raise LoraFileError(f"{other.name} is not a whole, real .safetensors file ({e}).") from None

    def facts(m: dict[str, str]) -> dict[str, str]:
        return {k: v for k, v in m.items() if k not in ("rulzmusic_layout", "lora_config")}

    if theirs.get("rulzmusic_layout") == "comfyui" or facts(theirs) != facts(meta):
        raise LoraFileError(f"{other.name} is from another export than {path.name}: choose the one you want by its own "
                            "_sa3 file.")
    return inspect(other)


def _modules(name: str, family: str, header: dict[str, dict]) -> dict[str, dict]:
    modules: dict[str, dict] = {}
    for key, entry in header.items():
        found = next((m for m in (p.fullmatch(key) for p in KEYS[family]) if m), None)
        if found is None or entry["dtype"] not in DTYPES:
            raise LoraFileError(f"{name} holds something this app does not write ({key[:80]!r}): it cannot be tried.")
        modules.setdefault(found[1], {})[found[2]] = (key, tuple(entry["shape"]))
    if not modules:
        raise LoraFileError(f"{name} holds no LoRA.")
    return modules


def _adapter(name: str, modules: dict[str, dict]) -> str:
    """The one kind all of a file's layers are, each with all its parts and with shapes that go together."""
    kinds = set()
    for module, parts in modules.items():
        shapes = {part: shape for part, (_, shape) in parts.items()}
        if {"lora_A", "lora_B"} <= set(shapes):
            a, b = shapes["lora_A"], shapes["lora_B"]
            ok = len(a) == len(b) == 2 and a[0] == b[1] and min(a + b) > 0 \
                and all(shapes.get(k, b[:1]) == b[:1] for k in ("magnitude", "baked_vnorm_row"))
            kinds.add("dora-rows" if "magnitude" in shapes else "lora")
        else:
            w1, w2 = shapes.get("lokr_w1", ()), shapes.get("lokr_w2", ())
            ok = len(w1) == len(w2) == 2 and min(w1 + w2) > 0
            kinds.add("lokr")
        if not ok:
            raise LoraFileError(f"{name} is damaged: the parts of layer {module[:80]} do not go together.")
    if len(kinds) != 1:
        raise LoraFileError(f"{name} is damaged: it mixes kinds of adapters.")
    return kinds.pop()


def check_pair(files: list[LoraFile]) -> None:
    """Whether the files can be stacked (LoraFileError otherwise)."""
    for other in files[1:]:
        if (other.family, other.variant) != (files[0].family, files[0].variant):
            raise LoraFileError(f"{files[0].name} is for {FAMILY_NAMES[files[0].family]} ({files[0].variant}) and "
                                f"{other.name} for {FAMILY_NAMES[other.family]} ({other.variant}): two LoRAs must be for "
                                "the same model.")
        if other.path.resolve() == files[0].path.resolve():
            raise LoraFileError(f"{other.name} is chosen twice.")


def check_fit(file: LoraFile, sizes: dict[str, tuple[int, int]]) -> None:
    """Refuse a file unless every one of its layers is in the model with the same size. `sizes`: {module as the file
    names it: (out, in)} of the model's layers."""
    wrong = []
    for module, parts in file.modules.items():
        if file.adapter == "lokr":
            (a, b), (c, d) = parts["lokr_w1"][1], parts["lokr_w2"][1]
            size = (a * c, b * d)
        else:
            size = (parts["lora_B"][1][0], parts["lora_A"][1][1])
        if sizes.get(module) != size:
            wrong.append(module)
    if wrong:
        raise LoraFileError(f"{file.name} does not fit this model: {len(wrong)} of its {len(file.modules)} layers are not in "
                            f"it with the same size (for example {sorted(wrong)[0][:80]}).")
