"""ACE-Step 1.5 side of the full fine-tune (M10): which decoder layers are trained, what the deltas are relative to,
and how much GPU memory the run needs besides the window.

The controller itself (rulzmusic.common.finetune) knows no family. Here: the same decoder Linear layers `inject_lora`
would wrap (names under `layers.`, last component in the configured targets), found on the bare model; the identity of
the exact DiT weights and their precision; and an estimate of the activations and the sample renders.
"""
from __future__ import annotations

import hashlib
import json
import struct
from pathlib import Path
from typing import Any, Iterable

import torch
from torch import nn

from ...common import quant as Q
from ...common.finetune import DeltaIdentity, FineTuneError

FAMILY = "acestep15"
ROOT = "decoder"  # the root id: `model.decoder`; slot names are relative to it, as the LoRA export's module names
SAMPLE_BYTES = 1 << 20  # content sampled from each end and the middle of a weights file's data
GIB = 2**30

# Used for the reserve only when neither a loaded model nor a config.json says otherwise: (hidden, intermediate, layers).
DEFAULT_DIMS = {"2b": (2048, 6144, 24), "xl": (2560, 9728, 32)}
RENDER_BYTES = 4 * GIB  # sample renders: the text encoder, VAE, condition encoder and tokenizers move to the GPU
MARGIN_BYTES = 1 * GIB


def is_enabled(cfg: Any) -> bool:
    """True when `cfg` (a dict or an object, e.g. LoopConfig / the run config) carries `finetune` with enabled on.
    The value may be a dict or an object with `.enabled` (core.config.FinetuneConfig)."""
    section = cfg.get("finetune") if isinstance(cfg, dict) else getattr(cfg, "finetune", None)
    if section is None:
        return False
    flag = section.get("enabled") if isinstance(section, dict) else getattr(section, "enabled", False)
    return flag is True


def _matches(name: str, targets: Iterable[str]) -> bool:
    return name.startswith("layers.") and name.rsplit(".", 1)[-1] in set(targets)


def find_slots(decoder: nn.Module, targets: Iterable[str]) -> list[tuple[str, str]]:
    """The ordered `(ROOT, name)` slots of the decoder layers `inject_lora` would wrap for `targets`: `layers.*`
    modules named by a target. Each must be a bare nn.Linear or a QuantLinear (an injected adapter, or any other type, is
    refused). Raises FineTuneError when nothing matches."""
    targets = tuple(targets)
    slots: list[tuple[str, str]] = []
    for name, mod in decoder.named_modules():
        if not _matches(name, targets):
            continue
        if isinstance(mod, Q.QuantLinear) or type(mod) is nn.Linear:
            slots.append((ROOT, name))
        elif hasattr(mod, "in_features") and hasattr(mod, "out_features"):
            raise FineTuneError(f"decoder.{name} is a {type(mod).__name__}, not a bare Linear or QuantLinear: a "
                                "fine-tune loads the model without adapters")
    if not slots:
        raise FineTuneError(f"no decoder layer matches the fine-tune targets {tuple(targets)}")
    return slots


def _file_digest(digest: "hashlib._Hash", path: Path) -> None:
    """Name, size, the whole safetensors header (tensor names, shapes, dtypes, offsets) and three samples of the
    weight data (start, middle, end). Not the modification time: a copied file stays the same file."""
    size = path.stat().st_size
    digest.update(f"{path.name}:{size};".encode("utf-8"))
    with open(path, "rb") as f:
        head = f.read(8)
        if path.suffix == ".safetensors" and len(head) == 8:
            (n,) = struct.unpack("<Q", head)
            if n < size:
                digest.update(f.read(n))
                data_start = 8 + n
            else:
                data_start = 0
        else:
            data_start = 0
        span = max(0, size - data_start)
        for pos in (data_start, data_start + max(0, span // 2 - SAMPLE_BYTES // 2), max(data_start, size - SAMPLE_BYTES)):
            f.seek(pos)
            digest.update(f.read(SAMPLE_BYTES))


def weights_fingerprint(files: Iterable[Path]) -> str:
    """sha256 over the exact DiT weight files (ordered by name): header and sampled content, see `_file_digest`."""
    digest = hashlib.sha256()
    for path in sorted((Path(p) for p in files), key=lambda p: p.name):
        _file_digest(digest, path)
    return digest.hexdigest()


def model_fingerprint(decoder: nn.Module, slots: Iterable[tuple[str, str]]) -> str:
    """The fallback when no weight files are known (a stage built from a model factory): sha256 of the selected
    layers' stored bytes (dense weight, or quantized data and scales), so it covers the exact weights and precision."""
    digest = hashlib.sha256()
    for _, name in slots:
        mod = decoder.get_submodule(name)
        digest.update(name.encode("utf-8"))
        tensors = (mod.qdata, mod.scale) if isinstance(mod, Q.QuantLinear) else (mod.weight,)
        for t in tensors:
            t = t.detach().to("cpu").contiguous()
            digest.update(str(t.dtype).encode("utf-8") + str(tuple(t.shape)).encode("utf-8"))
            digest.update(t.view(torch.uint8).numpy().tobytes() if t.numel() else b"")
    return digest.hexdigest()


def identity_for(variant: str, precision: str, model_dtype: str, weights_hash: str) -> DeltaIdentity:
    """family acestep15, the variant, and `<precision>/<model dtype>:<weights hash>` as the base fingerprint."""
    return DeltaIdentity(FAMILY, variant, f"{precision}/{model_dtype}:{weights_hash}")


def model_dims(variant: str, model: nn.Module | None, dit_dir: Path | None) -> tuple[int, int, int]:
    """(hidden size, intermediate size, decoder layers): from the loaded model's config, else the DiT folder's
    config.json, else a default for the 2B or XL models (an estimate)."""
    config = getattr(model, "config", None)
    if config is not None and hasattr(config, "hidden_size"):
        return int(config.hidden_size), int(config.intermediate_size), int(config.num_hidden_layers)
    if dit_dir is not None and (Path(dit_dir) / "config.json").is_file():
        try:
            raw = json.loads((Path(dit_dir) / "config.json").read_text(encoding="utf-8"))
            return int(raw["hidden_size"]), int(raw["intermediate_size"]), int(raw["num_hidden_layers"])
        except (OSError, ValueError, KeyError, TypeError):
            pass
    return DEFAULT_DIMS["xl" if variant.startswith("xl-") else "2b"]


def reserve_bytes(*, frames: int, batch_size: int, dims: tuple[int, int, int], dtype_bytes: int,
                  checkpointing: bool, patch_size: int = 2) -> int:
    """An ESTIMATE (not a measurement) of the GPU bytes a fine-tune needs besides the trained window and the resident
    trunk: the decoder's activations for the longest training clip, the sample renders that run during training, and
    a margin.

    Activations: tokens = batch x frames / patch size. Per layer, autograd keeps about 22 hidden-wide tensors and 3
    intermediate-wide ones (norms, q/k/v/o, attention output, the cross-attention path, the MLP's gate / up / product)
    at the model's dtype. With gradient checkpointing only each layer's input stays (one tensor) plus one layer's
    worth being recomputed. Renders: RENDER_BYTES, a fixed figure for the text encoder, VAE and condition encoder.
    Plus MARGIN_BYTES and 15% of the sum for fragmentation."""
    hidden, inter, layers = dims
    tokens = max(1, int(batch_size)) * max(1, -(-int(frames) // patch_size))
    per_layer = tokens * (22 * hidden + 3 * inter) * dtype_bytes
    if checkpointing:
        activations = layers * tokens * hidden * dtype_bytes + per_layer
    else:
        activations = layers * per_layer
    total = activations + RENDER_BYTES + MARGIN_BYTES
    return int(total * 1.15)
